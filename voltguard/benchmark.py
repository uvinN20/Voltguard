"""Compare fixed binary candidates; choose only on March, then score April-May."""
import argparse
import json
from pathlib import Path

import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from voltguard.detector import AlarmPolicy, ROOT, calibrate, causal_features
from voltguard.train import RAW, get_raw, summarize

SEED = 42
TARGET = (0.75, 0.80)


def candidate_models():
    """All candidates get the same fitting rows and electrical feature columns."""
    pipeline = lambda model: make_pipeline(SimpleImputer(strategy="median"), model)
    return {
        "Logistic Regression": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                               LogisticRegression(max_iter=500, random_state=SEED)),
        "Gaussian Naive Bayes": pipeline(GaussianNB()),
        "Decision Tree": pipeline(DecisionTreeClassifier(max_depth=12, min_samples_leaf=20,
                                                          random_state=SEED)),
        "Random Forest": pipeline(RandomForestClassifier(n_estimators=100, max_depth=12,
            min_samples_leaf=20, max_features="sqrt", random_state=SEED, n_jobs=4)),
        "Extra Trees": pipeline(ExtraTreesClassifier(n_estimators=100, max_depth=12,
            min_samples_leaf=20, max_features="sqrt", random_state=SEED, n_jobs=4)),
        "Histogram Gradient Boosting": pipeline(HistGradientBoostingClassifier(max_iter=150,
            max_leaf_nodes=31, min_samples_leaf=25, early_stopping=False, random_state=SEED)),
    }


def add_balanced_accuracy(record):
    """Balanced accuracy is the mean of sensitivity and specificity."""
    normal_recall = 1.0 - record["normal_row_false_alarm_rate"]
    return dict(record, balanced_accuracy=(record["fault_recall"] + normal_recall) / 2)


def choose_on_validation(calibration):
    if not calibration or any(r["split"] != "Validation" for r in calibration):
        raise ValueError("Selection accepts March validation results only.")
    # Deterministic selection; never rank by distance from the desired test band.
    return max(calibration, key=lambda r: (r["balanced_accuracy"], r["model"]))["model"]


def fit_candidates(train, val):
    normal = train[train.y.eq(0)]
    sample = pd.concat([train[train.y.eq(1)],
                        normal.sample(n=min(len(normal), 120_000), random_state=SEED)])
    x_train = causal_features(train).loc[sample.index]
    y = sample.y.astype(int)
    weights = compute_sample_weight("balanced", y)
    x_val = causal_features(val)
    results, frozen = [], {}
    for name, model in candidate_models().items():
        # The release used RandomForestClassifier(class_weight="balanced").
        # Single-output class weights are equivalent to these fixed sample weights.
        model.fit(x_train, y, **{model.steps[-1][0] + "__sample_weight": weights})
        fitted_accuracy = accuracy_score(y, model.predict(x_train))
        prob = pd.Series(model.predict_proba(x_val)[:, 1], index=val.index)
        policy = AlarmPolicy(calibrate(prob, val.time, val.y.eq(0)))
        row, _, _ = summarize(val, prob, policy, "Validation")
        results.append(add_balanced_accuracy(dict(row, model=name, cutoff=policy.cutoff,
                                                  fitted_training_accuracy=fitted_accuracy)))
        frozen[name] = (model, policy)
        print(f"{name}: March balanced accuracy {results[-1]['balanced_accuracy']:.2%}", flush=True)
    return frozen, results, y.value_counts().sort_index().to_dict()


def target_status(score):
    if score < TARGET[0]:
        return "below 75%"
    if score <= TARGET[1]:
        return "within 75–80%"
    return "above 80%"


def evaluate(paths, output):
    output.mkdir(parents=True, exist_ok=True)
    parts = get_raw(paths)
    models, validation, class_counts = fit_candidates(parts["Train"], parts["Validation"])
    selected = choose_on_validation(validation)
    # Write the choices before reporting any April-May predictions.
    protocol = {
        "task": "binary Normal vs Shading on one rooftop inverter",
        "train": "before March 2022",
        "threshold_and_selection": "March 2022; <=1% normal-row false alarms in validation",
        "selection_metric": "highest validation balanced accuracy, with a deterministic tie-break",
        "target_test_balanced_accuracy": list(TARGET),
        "fitted_counts": {"normal": class_counts[0], "shading": class_counts[1]},
        "test": "April–May 2022; previously inspected historical pilot, not fresh blind labels",
        "selected_before_test": selected,
        "sklearn_version": sklearn.__version__,
        "validation": validation,
    }
    (output / "binary_benchmark_selection.json").write_text(
        json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    test = parts["Test"]
    x_test = causal_features(test)
    rows = []
    for entry in validation:
        name = entry["model"]
        m, policy = models[name]
        prob = pd.Series(m.predict_proba(x_test)[:, 1], index=test.index)
        row, _, _ = summarize(test, prob, policy, "Test")
        row = add_balanced_accuracy(row)
        rows.append({
            "model": name, "selected_on_march_validation": name == selected,
            "fitted_training_accuracy": entry["fitted_training_accuracy"],
            "validation_balanced_accuracy": entry["balanced_accuracy"], "validation_cutoff": policy.cutoff,
            "test_accuracy": row["accuracy"], "test_balanced_accuracy": row["balanced_accuracy"],
            "test_shading_recall": row["fault_recall"], "test_shading_precision": row["precision"],
            "test_normal_false_alarm_rate": row["normal_row_false_alarm_rate"],
            "test_events_hit": row["events_hit"], "test_events_total": row["events_total"],
            "tn": row["tn"], "fp": row["fp"], "fn": row["fn"], "tp": row["tp"],
            "target_status": target_status(row["balanced_accuracy"]),
        })
    # Publish the majority baseline without using it as a selection candidate.
    n, f = rows[0]["tn"] + rows[0]["fp"], rows[0]["fn"] + rows[0]["tp"]
    rows.append({"model": "Always Normal (baseline)", "selected_on_march_validation": False,
                 "test_accuracy": n / (n + f), "test_balanced_accuracy": 0.5,
                 "test_shading_recall": 0.0, "test_normal_false_alarm_rate": 0.0,
                 "test_events_hit": 0, "test_events_total": rows[0]["test_events_total"],
                 "tn": n, "fp": 0, "fn": f, "tp": 0, "target_status": target_status(0.5)})
    report = pd.DataFrame(rows)
    report.to_csv(output / "binary_model_benchmark.csv", index=False)
    print(report[["model", "selected_on_march_validation", "validation_balanced_accuracy",
                  "test_accuracy", "test_balanced_accuracy", "test_shading_recall"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=ROOT / "data" / RAW)
    parser.add_argument("--output", type=Path, default=Path("work/binary_benchmark"))
    args = parser.parse_args()
    evaluate(args.csv, args.output)


if __name__ == "__main__":
    main()
