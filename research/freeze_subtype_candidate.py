"""Freeze the already-selected Extra Trees candidate without changing its recipe."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from research.preprocess import CLASSES, S
from research.subtype_target import APRIL, JUNE, FIELDS, scores, train
from voltguard.detector import ROOT, TIMEZONE
from voltguard.subtype_features import richer_features, subminute
from voltguard.train import MD5

DIRECTORY = "artifacts/independent_test"
MODEL = "extra_trees.joblib"
CARD = "candidate.json"
SELECTION = "evidence/proposal/subtype_target/selection.json"
HISTORICAL = "evidence/proposal/subtype_target/historical_test.json"


def hash_file(path, algorithm):
    with path.open("rb") as src:
        return hashlib.file_digest(src, algorithm).hexdigest()


def freeze(aligned, original, destination):
    if hash_file(original, "md5") != MD5:
        raise ValueError("Use the original checksum-verified dt2 electrical archive.")
    selected = json.loads((ROOT / SELECTION).read_text(encoding="utf-8"))["selected"]
    recipe, multipliers = selected["choice"], selected["probability_multipliers"]
    if recipe != ["ExtraTrees", "weather-reference", "class"] or multipliers != [.5, 1., 2., .5]:
        raise ValueError("The published selection differs from the expected locked recipe.")
    fields = FIELDS[recipe[1]]
    mins = pd.read_csv(aligned, float_precision="round_trip", low_memory=False)
    mins["bin_start"] = pd.to_datetime(mins.bin_start, utc=True).dt.tz_convert(TIMEZONE)
    mins.index = mins.bin_start.dt.strftime("%Y-%m-%d %H:%M")
    raw = pd.read_csv(original, usecols=["time", "Pg", "Ia", "Va"])
    raw = raw.loc[raw.time.lt(JUNE)]
    feats = richer_features(mins, subminute(raw))
    feats = feats.loc[feats.eligible & feats[S].notna().all(axis=1) & feats.day.lt(JUNE)]
    development = feats.loc[feats.day.lt(APRIL)]
    historical = feats.loc[feats.day.ge(APRIL)]
    candidate = train(development, recipe)
    candidate[-1].set_params(n_jobs=1)
    result = scores(candidate, historical, fields, multipliers)
    expected = json.loads((ROOT / HISTORICAL).read_text(encoding="utf-8"))
    if result["confusion_counts"] != expected["confusion_counts"]:
        raise RuntimeError("The frozen candidate does not reproduce the published historical result.")

    destination.mkdir(parents=True, exist_ok=True)
    joblib.dump(candidate, destination / MODEL, compress=3)
    card = {
        "candidate_id": "voltguard-et-subtype-v1",
        "model_sha256": hash_file(destination / MODEL, "sha256"),
        "sklearn_version": sklearn.__version__,
        "recipe": recipe, "class_order": CLASSES, "features": fields,
        "probability_multipliers": multipliers, "training_ends_exclusive": APRIL,
        "development_rows": len(development),
        "original_dt2_md5": MD5,
        "aligned_minutes_sha256": hash_file(aligned, "sha256"),
        "selection_sha256": hash_file(ROOT / SELECTION, "sha256"),
        "historical_balanced_accuracy_present_classes": result["balanced_accuracy_present_classes"],
        "historical_confusion_counts": result["confusion_counts"],
        "independent_test": "Pending real, independently labelled data",
    }
    (destination / CARD).write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    print(f"Frozen {card['candidate_id']}: historical confusion matrix reproduced exactly.")
    print(f"SHA-256: {card['model_sha256']}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--aligned", type=Path, required=True)
    p.add_argument("--dt2", type=Path, required=True)
    p.add_argument("--output", type=Path, default=ROOT / DIRECTORY)
    args = p.parse_args()
    freeze(args.aligned, args.dt2, args.output)


if __name__ == "__main__":
    main()
