import json
from pathlib import Path

import numpy as np
import pandas as pd

from scale_dataset import PROJECT, OUTPUT, TARGET_CODES


def train_model(features, labels, eligible, codes):
    means, variances, counts = [], [], []
    for code in codes:
        samples = features[eligible & (labels == code)]
        if not len(samples):
            raise ValueError(f"No training rows for {code}")
        means.append(samples.mean(axis=0, dtype=np.float64))
        variances.append(samples.var(axis=0, dtype=np.float64))
        counts.append(len(samples))
    return np.array(means), np.maximum(variances, 1e-9), np.log(np.asarray(counts) / sum(counts))


def predict(features, model, codes):
    means, variances, log_priors = model
    scores = np.empty((len(features), len(codes)))
    for i, (mean, var, prior) in enumerate(zip(means, variances, log_priors)):
        scores[:, i] = prior - 0.5 * (np.log(var) + (features - mean) ** 2 / var).sum(axis=1)
    return np.asarray(codes)[scores.argmax(axis=1)]


def evaluate(actual, predicted, codes):
    matrix = np.array([[(actual[predicted == code] == label).sum()
                        for code in codes] for label in codes])
    correct = matrix.diagonal()
    support = matrix.sum(axis=1)
    predicted_count = matrix.sum(axis=0)
    recall = np.divide(correct, support, out=np.zeros(len(codes)), where=support > 0)
    f1 = np.divide(2 * correct, support + predicted_count, out=np.zeros(len(codes)),
                   where=(support + predicted_count) > 0)
    return {
        "codes": list(codes),
        "rows": int(support.sum()),
        "balanced_accuracy": float(recall[support > 0].mean()),
        "macro_f1": float(f1[(support + predicted_count) > 0].mean()),
        "recall_by_code": {code: float(r) for code, r in zip(codes, recall)},
        "confusion_matrix_actual_by_predicted": matrix.tolist(),
    }


def main():
    output = PROJECT / "baseline_output"
    output.mkdir(exist_ok=True)
    models = {}
    saved_parameters = {}
    with np.load(OUTPUT / "train.npz") as train:
        features = train["X"]
        for target, codes in TARGET_CODES.items():
            model = train_model(features, train[target], train[f"{target}_valid"], codes)
            models[target] = model
            for parameter, value in zip(("means", "variances", "log_priors"), model):
                saved_parameters[f"{target}_{parameter}"] = value
            saved_parameters[f"{target}_codes"] = np.asarray(codes)
    np.savez(output / "gaussian_nb_model.npz", **saved_parameters)
    report = {"model": "Gaussian Naive Bayes", "evaluation": "Provisional row-order splits"}
    for split in ("validation", "test"):
        report[split] = {}
        with np.load(OUTPUT / f"{split}.npz") as data:
            features = data["X"]
            predictions = {"row_index": data["row_index"]}
            with np.load(output / "gaussian_nb_model.npz") as saved:
                for target, codes in TARGET_CODES.items():
                    model = tuple(saved[f"{target}_{parameter}"]
                                  for parameter in ("means", "variances", "log_priors"))
                    predicted = predict(features, model, saved[f"{target}_codes"])
                    actual = data[target]
                    eligible = data[f"{target}_valid"]
                    predictions[f"{target}_actual"] = actual
                    predictions[f"{target}_predicted"] = predicted
                    predictions[f"{target}_eligible"] = eligible
                    report[split][target] = evaluate(actual[eligible], predicted[eligible], codes)
            if split == "test":
                pd.DataFrame(predictions).to_csv(output / "test_predictions.csv", index=False)
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for target, metrics in report["test"].items():
        print(f"{target}: macro-F1 {metrics['macro_f1']:.3f}, "
              f"balanced accuracy {metrics['balanced_accuracy']:.3f}")


if __name__ == "__main__":
    main()

