"""Compare six electrical subtype classifiers using only March to select one."""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.utils.class_weight import compute_sample_weight

from experiments import models, resample
from preprocess import ELEC

CLASSES = ("Normal", "Constant partial", "Intermittent partial")
ENC = {name: idx for idx, name in enumerate(CLASSES)}
MARCH, APRIL, JUNE = "2022-03-01", "2022-04-01", "2022-06-01"


def metrics(actual, predictions):
    indices = list(ENC.values())
    recalls = recall_score(actual, predictions, labels=indices, average=None, zero_division=0)
    return {
        "accuracy": accuracy_score(actual, predictions),
        "balanced_accuracy": balanced_accuracy_score(actual, predictions),
        "macro_f1": f1_score(actual, predictions, labels=indices, average="macro", zero_division=0),
        "recall_by_class": dict(zip(CLASSES, recalls.tolist())),
    }


def evaluate(minutes):
    eligible = minutes.loc[minutes.eligible]
    dev = eligible.loc[eligible.day.lt(MARCH) & eligible.y.isin(CLASSES)]
    val = eligible.loc[eligible.day.ge(MARCH) & eligible.day.lt(APRIL)]
    if set(dev.y) != set(CLASSES) or set(val.y) != set(CLASSES):
        raise ValueError("Expected all three declared classes in development and validation.")
    train = resample(dev)
    y = train.y.map(ENC)
    trials, fitted = {}, {}
    for name, model in models().items():
        weights = ({"xgbclassifier__sample_weight": compute_sample_weight("balanced", y)}
                   if name == "XGBoost" else {})
        fitted[name] = model.fit(train[ELEC], y, **weights)
        trials[name] = metrics(val.y.map(ENC), model.predict(val[ELEC]))
    selected = max((name for name in trials if name != "Always Normal"),
                   key=lambda name: (trials[name]["macro_f1"], name))
    # The choice above is frozen before scoring the test data. The same
    # historical test dates were inspected in earlier project iterations.
    test = eligible.loc[eligible.day.ge(APRIL) & eligible.day.lt(JUNE)]
    if set(test.y) != set(CLASSES) or not dev.day.max() < val.day.min() <= val.day.max() < test.day.min():
        raise ValueError("Expected disjoint, ordered periods with the three declared test classes.")
    return {
        "protocol": "historical chronological recheck, not fresh external validation",
        "inputs": "22 electrical features from completed minute bins",
        "excluded_training_condition": "Uniform shading; absent in March and April-May",
        "selection": "highest March macro F1 of six candidates; ties by model name",
        "selected_model": selected,
        "cohorts": {name: dict(first_day=p.day.min(), last_day=p.day.max(),
                               class_counts=p.y.value_counts().sort_index().to_dict())
                    for name, p in [("train_sample", train), ("validation", val), ("test", test)]},
        "march_validation": trials,
        "april_may_selected_test": metrics(test.y.map(ENC), fitted[selected].predict(test[ELEC])),
        "april_may_always_normal": metrics(test.y.map(ENC), [0] * len(test)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("work/aligned_minutes.csv.gz"))
    parser.add_argument("--output", type=Path, default=Path("work/forward_evaluation.json"))
    args = parser.parse_args()
    minutes = pd.read_csv(args.input, usecols=["day", "y", "eligible", *ELEC], float_precision="round_trip")
    result = evaluate(minutes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("selected_model", "april_may_selected_test")}, indent=2))


if __name__ == "__main__":
    main()
