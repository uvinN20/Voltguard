import csv
import json
import sys
from pathlib import Path
import warnings

PROJECT = Path(__file__).resolve().parent
local_dependencies = PROJECT / ".comparison_deps"
if local_dependencies.is_dir():
    sys.path.insert(0, str(local_dependencies))

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from scale_dataset import OUTPUT, TARGET_CODES
from train_fault_baseline import evaluate


def main():
    destination = PROJECT / "model_comparison"
    with (PROJECT / "baseline_output" / "metrics.json").open() as file:
        baseline = json.load(file)
    report = {
        "split": "Existing provisional 60/20/20 row-order split",
        "selection": "Highest validation macro-F1 per target. Ties favor no class weights.",
        "targets": {},
    }
    table = []
    with (
        np.load(OUTPUT / "train.npz") as train,
        np.load(OUTPUT / "validation.npz") as validation,
        np.load(OUTPUT / "test.npz") as test,
        threadpool_limits(limits=4),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("error", ConvergenceWarning)
        train_features, validation_features, test_features = (
            part["X"] for part in (train, validation, test)
        )
        for target, codes in TARGET_CODES.items():
            mask_train, mask_val, mask_test = (
                part[f"{target}_valid"] for part in (train, validation, test)
            )
            x_train, y_train = train_features[mask_train], train[target][mask_train]
            x_val, y_val = validation_features[mask_val], validation[target][mask_val]
            candidates = []
            validation_results = {}
            for weight in (None, "balanced"):
                model = LogisticRegression(class_weight=weight, max_iter=1500)
                model.fit(x_train, y_train)
                result = evaluate(y_val, model.predict(x_val), codes)
                validation_results[str(weight)] = result
                candidates.append((result["macro_f1"], weight, model))
                print(f"{target} {weight}: validation macro-F1 {result['macro_f1']:.4f}", flush=True)

            _, weight, model = max(candidates, key=lambda candidate: candidate[0])
            y_test = test[target][mask_test]
            result = evaluate(y_test, model.predict(test_features[mask_test]), codes)
            reference = baseline["test"][target]
            expected_support = [int((y_test == code).sum()) for code in codes]
            assert reference["codes"] == list(codes)
            assert np.asarray(reference["confusion_matrix_actual_by_predicted"]).sum(axis=1).tolist() == expected_support
            assert result["rows"] == reference["rows"]
            report["targets"][target] = {
                "selected_class_weight": weight,
                "validation_candidates": validation_results,
                "logistic_regression_test": result,
                "gaussian_naive_bayes_test": reference,
            }
            for name, score in (("Gaussian Naive Bayes", reference), ("Logistic Regression", result)):
                matrix = np.asarray(score["confusion_matrix_actual_by_predicted"])
                table.append({
                    "target": target, "model": name, "test_rows": score["rows"],
                    "accuracy": float(matrix.trace() / matrix.sum()),
                    "balanced_accuracy": score["balanced_accuracy"], "macro_f1": score["macro_f1"],
                })

    destination.mkdir(exist_ok=True)
    with (destination / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    (destination / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(destination, flush=True)


if __name__ == "__main__":
    main()

