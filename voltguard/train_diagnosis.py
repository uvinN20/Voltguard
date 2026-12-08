"""Train the upload-diagnosis bundle on pre-March minute bins and score later dates."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import make_pipeline

from research.preprocess import CLASSES, ELEC, S, W
from voltguard.detector import ROOT
from voltguard.diagnosis import CARD, MIN_GTI, MODEL, PEER, WEATHER, Models

MARCH, APRIL, JUNE = "2022-03-01", "2022-04-01", "2022-06-01"
SEED = 42


def grouped_scores(truth, predictions):
    matrix = confusion_matrix(truth, predictions, labels=CLASSES)
    counts = matrix.sum(axis=1)
    seen = [label for label, count in zip(CLASSES, counts) if count]
    recalls = {label: float(matrix[i, i] / counts[i]) if counts[i] else None
               for i, label in enumerate(CLASSES)}
    return {
        "minutes": len(truth), "accuracy": accuracy_score(truth, predictions),
        "macro_f1_present_classes": f1_score(truth, predictions, labels=seen, average="macro", zero_division=0),
        "balanced_accuracy_present_classes": float(np.mean([recalls[x] for x in seen])),
        "recall": recalls, "class_counts": dict(zip(CLASSES, counts.tolist())), "confusion_counts": matrix.tolist(),
    }


def build(input_path, root):
    cols = list(dict.fromkeys([*ELEC, *W, "peer_pg", "day", "y", "eligible"]))
    rows = pd.read_csv(input_path, usecols=cols, float_precision="round_trip")
    d = rows.loc[rows.eligible & rows[S].notna().all(axis=1)]
    training = d.loc[d.day.lt(MARCH)]
    validation = d.loc[d.day.ge(MARCH) & d.day.lt(APRIL)]
    test = d.loc[d.day.ge(APRIL) & d.day.lt(JUNE)]
    if not training.day.max() < validation.day.min() <= validation.day.max() < test.day.min():
        raise ValueError("Diagnosis bundle requires disjoint pre-March, March and April–May periods.")
    good = training.loc[training.y.eq("Normal")]
    fit = pd.concat([training.loc[training.y.ne("Normal")],
                     good.sample(min(len(good), 6000), random_state=SEED)]).sort_index()
    if set(fit.y) != set(CLASSES):
        raise ValueError("All four documented conditions must be represented in subtype training.")
    condition = make_pipeline(SimpleImputer(strategy="median"),
        RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=8,
                               class_weight="balanced", random_state=SEED, n_jobs=4))
    condition.fit(fit[ELEC], fit.y)
    condition[-1].set_params(n_jobs=1)

    healthy = good.dropna(subset=[*W, "peer_pg", "Pg"])
    def power(fields):
        return HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=20, min_samples_leaf=40,
                     early_stopping=False, random_state=SEED).fit(healthy[list(fields)], healthy.Pg)
    weather, weather_peer = power(WEATHER), power(PEER)
    models = Models(condition, weather, weather_peer)
    artifacts = root / "artifacts"
    evidence = root / "evidence" / "proposal"
    artifacts.mkdir(parents=True, exist_ok=True)
    evidence.mkdir(parents=True, exist_ok=True)
    file = artifacts / MODEL
    joblib.dump(models, file, compress=3)
    with file.open("rb") as fp:
        digest = hashlib.file_digest(fp, "sha256").hexdigest()
    card = {
        "model_sha256": digest, "sklearn_version": sklearn.__version__,
        "fit_period": "before March 2022", "condition_classes": CLASSES, "condition_input_columns": ELEC,
        "condition_training_counts": fit.y.value_counts().sort_index().to_dict(),
        "healthy_reference_matched_training_minutes": len(healthy),
        "power_input_columns": {"weather": WEATHER, "weather_peer": PEER},
        "power_minimum_gti_w_m2": MIN_GTI,
        "scope": "Academic shading estimates at one rooftop; not hardware-fault classification.",
    }
    (artifacts / CARD).write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    scores = {"scope": "Historical chronology, not a new blind or external test.",
              "condition_classes_in_confusion_order": CLASSES}
    for name, subset in [("march_validation", validation), ("april_may_test", test)]:
        meal = subset.dropna(subset=[*PEER, "Pg"])
        common = meal.loc[meal.y.eq("Normal") & meal.GTI.ge(MIN_GTI)]
        scores[name] = {"condition": grouped_scores(subset.y, condition.predict(subset[ELEC])),
                        "healthy_matched_daylight_minutes": len(common)}
        for key, trained, fields in [("weather_power", weather, WEATHER),
                                      ("weather_peer_power", weather_peer, PEER)]:
            prediction = np.maximum(0, trained.predict(common[list(fields)]))
            scores[name][key] = {"mae_w": mean_absolute_error(common.Pg, prediction),
                                 "rmse_w": root_mean_squared_error(common.Pg, prediction)}
    (evidence / "live_diagnosis_evaluation.json").write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(scores["april_may_test"], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aligned", type=Path, default=Path("work/aligned_minutes.csv.gz"))
    parser.add_argument("--output-root", type=Path, default=ROOT)
    args = parser.parse_args()
    build(args.aligned, args.output_root)


if __name__ == "__main__":
    main()
