"""Make a measured, whole-day resplit; balance the training objective only."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from research.preprocess import CLASSES, ELEC, EXTRA, LABEL, S, W, make_features
from voltguard.detector import TIMEZONE
from voltguard.team_labels import V2_MD5, digest, utc
from voltguard.train_diagnosis import grouped_scores

FEATURES = ELEC + EXTRA
SEED = 42
SPLITS = ("train", "validation", "test")


def measured_minutes(team_csv, official_csv, context_csv):
    if digest(official_csv, "md5") != V2_MD5:
        raise ValueError("Use the official checksum-matched v2 dt2 CSV.")
    clock = pd.read_csv(team_csv, usecols=["time"]).time
    clock = utc(clock, "Team source timestamps").sort_values(ignore_index=True)
    if not clock.is_unique or len(clock) != 1_938_517:
        raise ValueError("Use the verified merged team CSV with 1,938,517 unique timestamps.")
    # Recover the source of the legacy 70% training window, not the previously
    # scaled export. Keep all real, distinct raw timestamps (including 24
    # recordings that had identical features after the old transformation).
    allowed = clock.iloc[:int(len(clock) * .70)]
    main = pd.read_csv(official_csv, usecols=["time", "Fault", *S])
    main["time"] = utc(main.time, "Official timestamps")
    main = main.loc[main.time.isin(allowed)].sort_values("time")
    if len(main) != len(allowed) or not main.time.is_unique:
        raise ValueError("The verified source timestamps do not align with official dt2.")
    positive = main.Fault.gt(0)
    seconds = main.time.diff().dt.total_seconds()
    runs = (positive & (~positive.shift(fill_value=False) | seconds.gt(60))).cumsum()
    local = main.time.dt.tz_convert(TIMEZONE)
    if local.loc[positive].dt.date.groupby(runs.loc[positive]).nunique().gt(1).any():
        raise ValueError("A documented fault episode crosses midnight; a whole-day split would divide it.")
    grouped = main.groupby(local.dt.strftime("%Y-%m-%d %H:%M"), sort=True)
    raw = grouped[S].mean()
    raw["n"] = grouped.size()
    raw["y"] = grouped.Fault.first().map(LABEL)
    known = grouped.Fault.count().eq(raw.n) & grouped.Fault.nunique().eq(1)
    good = known & grouped[S].count().ge(6).all(axis=1) & raw.y.isin(CLASSES)
    ctx = pd.read_csv(context_csv, usecols=["bin_start", *W, "peer_pg", "peer_n"])
    t = pd.to_datetime(ctx.pop("bin_start"), utc=True, format="ISO8601").dt.tz_convert(TIMEZONE)
    ctx.index = t.dt.strftime("%Y-%m-%d %H:%M")
    if not ctx.index.is_unique:
        raise ValueError("The one-minute context table contains duplicate timestamps.")
    engineered = make_features(raw.join(ctx))
    # Numerical rounding is fixed before any split or fitting; exported CSVs
    # contain the same feature precision that the experiment uses.
    # Use the common observed context period for all conditions. Months after
    # the context archive ends contain Normal only; keeping those minutes
    # would make absent weather a shortcut for predicting Normal.
    within_context_period = engineered.bin_start.between(t.min(), t.max())
    eligible = engineered.loc[good & within_context_period,
                              ["bin_start", "bin_end", "day", "y", *FEATURES]].copy()
    eligible[FEATURES] = eligible[FEATURES].round(8)
    audit = {"source_electrical_rows": len(main), "minute_bins_before_quality_checks": len(raw),
             "eligible_measured_minutes": len(eligible), "excluded_minutes": len(raw)-len(eligible),
             "outside_context_period": int((~within_context_period).sum()),
             "first_context_minute": t.min().isoformat(), "last_context_minute": t.max().isoformat(),
             "official_label_source": "Zenodo record 7291380 (v2 dt2, checksum verified)",
             "context_sha256": digest(context_csv)}
    return eligible, audit


def split_whole_days(d):
    grouped = d.loc[d.y.ne("Normal")].groupby("day").y.agg(["first", "nunique"])
    if not grouped["nunique"].eq(1).all():
        raise ValueError("Multiple positive classes on a date require a reviewed grouped split.")
    assignment = {}
    for label in CLASSES[1:]:
        these = sorted(grouped.index[grouped["first"].eq(label)])
        if len(these) < 2:
            raise ValueError(f"Not enough independent dates for {label}.")
        if len(these) == 2:
            # With two dates, one remains in training and the other in test.
            assignment.update({these[0]: "train", these[1]: "test"})
            continue
        n = min(max(1, round(len(these) * .2)), (len(these)-1)//2)
        assignment.update({day: "train" for day in these[:-2*n]})
        assignment.update({day: "validation" for day in these[-2*n:-n]})
        assignment.update({day: "test" for day in these[-n:]})
    for day in sorted(d.day.unique()):
        if day not in assignment:
            # Stable across processes; a normal-only day's rows stay together.
            value = int.from_bytes(hashlib.sha256(f"real-v1:{day}".encode()).digest()[:4], "big") % 100
            assignment[day] = "train" if value < 65 else ("validation" if value < 82 else "test")
    out = d.assign(split=d.day.map(assignment))
    for split in ("train", "test"):
        if set(out.y[out.split.eq(split)]) != set(CLASSES):
            raise ValueError(f"Missing a documented condition in {split}.")
    if not {"Normal", "Constant partial", "Intermittent partial"}.issubset(
            set(out.y[out.split.eq("validation")])):
        raise ValueError("Validation needs the three conditions with enough source dates.")
    return out


def balance_train(training):
    if not training.split.eq("train").all():
        raise ValueError("Balancing is allowed for training rows only.")
    frequency = training.groupby("y")["y"].transform("size")
    if set(training.y) != set(CLASSES) or not len(training):
        raise ValueError("Training must contain all four conditions.")
    weighted = training.assign(sample_weight=len(training) / (len(CLASSES)*frequency))
    count = int(frequency.min())
    # Optional tiny balanced inspection sample, not the proposed main model.
    sample = training.groupby("y", sort=True).sample(n=count, random_state=SEED).sort_index()
    return weighted, sample


def compare(data, weighted):
    first, val, test = (data.loc[data.split.eq(s)] for s in SPLITS)
    candidates = {}
    for name, weights in [("unweighted", None), ("class_weighted", weighted.sample_weight)]:
        model = make_pipeline(SimpleImputer(strategy="median"),
                              ExtraTreesClassifier(n_estimators=85, max_depth=12,
                                                   min_samples_leaf=8, n_jobs=4, random_state=SEED))
        params = {"extratreesclassifier__sample_weight": weights.to_numpy()} if weights is not None else {}
        model.fit(first[FEATURES], first.y, **params)
        pred = model.predict(val[FEATURES])
        candidates[name] = (model, grouped_scores(val.y, pred))
    selected = max(candidates,
                   key=lambda name: candidates[name][1]["balanced_accuracy_present_classes"])
    return {"selection": "highest validation balanced accuracy among classes present, before scoring test",
            "selected": selected, "validation": {name: result for name, (_, result) in candidates.items()},
            "selected_test": grouped_scores(test.y, candidates[selected][0].predict(test[FEATURES])),
            "baseline_test": grouped_scores(test.y, candidates["unweighted"][0].predict(test[FEATURES])),
            "scope": "Historical held-out dates from the same previously used rooftop. Not blind or chronological."}


def build(team_csv, official_csv, context_csv, output):
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new output directory to avoid replacing a previous split.")
    eligible, audit = measured_minutes(team_csv, official_csv, context_csv)
    data = split_whole_days(eligible)
    weighted, sample = balance_train(data.loc[data.split.eq("train")])
    evidence = {"audit": audit, "feature_columns_in_model_order": FEATURES, "splits": {}}
    for name in SPLITS:
        part = data.loc[data.split.eq(name)]
        counts = part.y.value_counts().to_dict()
        dates = part.groupby("y").day.nunique().to_dict()
        evidence["splits"][name] = {
            "minutes": len(part), "unique_dates": int(part.day.nunique()),
            "counts": {k: counts.get(k, 0) for k in CLASSES},
            "condition_dates": {k: dates.get(k, 0) for k in CLASSES}}
    evidence["balanced_sample_training_minutes_per_condition"] = len(sample) // len(CLASSES)
    evidence["weighted_training_total_by_condition"] = weighted.groupby("y").sample_weight.sum().to_dict()
    evidence["labels"] = list(CLASSES)
    evidence["synthetic_rows"] = 0
    output.mkdir(parents=True, exist_ok=True)
    # Freeze the day assignment before any test predictions are made.
    data[["day", "split"]].drop_duplicates().sort_values("day").to_csv(output / "day_split.csv", index=False)
    chunks = {"train_weighted": weighted, "train_equal_rows_optional": sample,
              "validation_real": data.loc[data.split.eq("validation")],
              "test_real": data.loc[data.split.eq("test")]}
    for filename, rows in chunks.items():
        exported = rows.rename(columns={"day": "local_date", "y": "condition"}).copy()
        for col in ("bin_start", "bin_end"):
            exported[col] = exported[col].dt.tz_convert("UTC").dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        exported.to_csv(output / f"{filename}.csv.gz", index=False, compression="gzip")
    evidence["benchmark"] = compare(data, weighted)
    (output / "report.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(evidence, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("team_csv", "official_csv", "context_csv", "output"):
        parser.add_argument("--" + field.replace("_", "-"), required=True, type=Path)
    args = parser.parse_args()
    build(**vars(args))


if __name__ == "__main__":
    main()
