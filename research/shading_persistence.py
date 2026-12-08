"""Validation-only comparison of causal shading persistence features."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from research.real_balanced_data import FEATURES, SEED
from research.preprocess import CLASSES
from voltguard.detector import TIMEZONE
from voltguard.team_labels import digest
from voltguard.train_diagnosis import grouped_scores

NORMAL, UNIFORM, CONSTANT, INTERMITTENT = CLASSES
REQUIRED_VALIDATION = {NORMAL, CONSTANT, INTERMITTENT}
TIME = "bin_start"
META = [TIME, "local_date", "condition"]
WINDOWS = (5, 15, 30)
AUDIT_COLUMNS = ("peer_ratio", "peer_ratio_spread_15", "GTI", "Va")


def load_development(directory):
    """Check frozen whole-day membership; never open the test CSV."""
    manifest = pd.read_csv(directory / "day_split.csv", dtype=str)
    if (set(manifest.columns) != {"day", "split"} or not manifest.day.is_unique
            or not manifest.day.str.fullmatch(r"\d{4}-\d{2}-\d{2}", na=False).all()
            or set(manifest.split) != {"train", "validation", "test"}):
        raise ValueError("Expected the original disjoint train/validation/test day manifest.")
    hashes = {"day_split.csv": digest(directory / "day_split.csv")}
    parts = []
    for split, name, labels in [
        ("train", "train_weighted.csv.gz", set(CLASSES)),
        ("validation", "validation_real.csv.gz", REQUIRED_VALIDATION),
    ]:
        path = directory / name
        frame = pd.read_csv(path, usecols=META + FEATURES, float_precision="round_trip")
        t = pd.to_datetime(frame[TIME], utc=True, format="ISO8601")
        minutes = t.dt.floor("min")
        local_date = t.dt.tz_convert(TIMEZONE).dt.strftime("%Y-%m-%d")
        dates = set(manifest.loc[manifest.split.eq(split), "day"])
        if (not t.is_unique or t.isna().any() or not t.eq(minutes).all()
                or not local_date.eq(frame.local_date).all()
                or dates != set(frame.local_date) or labels != set(frame.condition)):
            raise ValueError(f"{split} timestamps, days or conditions do not match the research split.")
        if not np.isfinite(frame[FEATURES].to_numpy()).all(where=frame[FEATURES].notna().to_numpy()):
            raise ValueError(f"{split} contains infinite measurements.")
        parts.append(frame.assign(**{TIME: t}).sort_values(TIME).reset_index(drop=True))
        hashes[name] = digest(path)
    return (*parts, hashes)


def persistence(frame):
    """Build trailing features, restarting at midnight and at recording gaps."""
    base = frame.loc[:, FEATURES].copy()
    block = (frame.local_date.ne(frame.local_date.shift())
             | frame[TIME].diff().ne(pd.Timedelta(minutes=1))).cumsum()
    # Power relative to same-minute reference generation; denominator floors
    # suppress dawn/night ratios. The peer is nominally matched, not perfect.
    relative = base.Pg.div(base.peer_pg.where(base.peer_pg.ge(60)))
    ratio_wx = base.Pg.div(base.GTI.where(base.GTI.ge(100)))
    added = {
        "peer_ratio": relative,
        "peer_power_diff": (base.Pg - base.peer_pg).where(relative.notna()),
        "irradiance_ratio": ratio_wx,
    }
    for name, values in {"peer_ratio": relative, "irradiance_ratio": ratio_wx,
                         "Va": base.Va, "Ia": base.Ia}.items():
        for window in WINDOWS:
            g = values.groupby(block).rolling(window, min_periods=window)
            added[f"{name}_mean_{window}"] = g.mean().droplevel(0)
            added[f"{name}_spread_{window}"] = (g.max() - g.min()).droplevel(0)
    for window in WINDOWS:
        g = relative.diff().abs().where(block.eq(block.shift())).groupby(block)
        added[f"peer_ratio_step_mean_{window}"] = g.rolling(
            window - 1, min_periods=window - 1).mean().droplevel(0)
    return pd.concat([base, pd.DataFrame(added, index=base.index)], axis=1)


def weights(target):
    return len(target) / (target.nunique() * target.groupby(target).transform("size"))


def extra_trees():
    return make_pipeline(SimpleImputer(strategy="median"),
                         ExtraTreesClassifier(n_estimators=85, max_depth=12,
                                              min_samples_leaf=8, n_jobs=4, random_state=SEED))


def boosted():
    return HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=20,
                                          min_samples_leaf=20, l2_regularization=1.0,
                                          early_stopping=False, random_state=SEED)


def train(model, X, y):
    weight_arg = "extratreesclassifier__sample_weight" if hasattr(model, "named_steps") else "sample_weight"
    return model.fit(X, y, **{weight_arg: weights(y).to_numpy()})


def day_context(rows, features):
    context = []
    for (label, day), group in rows.loc[rows.condition.isin([CONSTANT, INTERMITTENT])].groupby(
            ["condition", "local_date"]):
        values = features.loc[group.index, list(AUDIT_COLUMNS)]
        medians = values.median()
        context.append({"condition": label, "local_date": day, "minutes": len(values),
                        "available_minutes": values.count().to_dict(),
                        "median": {k: float(v) if pd.notna(v) else None
                                   for k, v in medians.items()}})
    return context


def compare(train_rows, valid_rows):
    a, b = persistence(train_rows), persistence(valid_rows)
    y = train_rows.condition
    truth = valid_rows.condition
    candidate_predictions = {}
    with threadpool_limits(limits=4):
        for name, maker, cols in [
            ("baseline_extra_trees", extra_trees, FEATURES),
            ("persistence_extra_trees", extra_trees, list(a)),
            ("persistence_hist_gradient_boosting", boosted, list(a)),
        ]:
            candidate_predictions[name] = train(maker(), a[cols], y).predict(b[cols])
        # Separate the Normal-vs-shaded decision from the three-way subtype
        # classification. Both estimators are fitted only to training rows.
        shade = y.ne(NORMAL)
        flag = train(extra_trees(), a, shade).predict(b)
        hierarchical = np.full(len(b), NORMAL, dtype=object)
        model = train(boosted(), a.loc[shade], y.loc[shade])
        if flag.any():
            hierarchical[flag] = model.predict(b.loc[flag])
        candidate_predictions["persistence_two_stage"] = hierarchical

    result = {}
    for name, pred in candidate_predictions.items():
        result[name] = grouped_scores(truth, pred)
        c = valid_rows.loc[truth.eq(CONSTANT), ["local_date"]].copy()
        c["prediction"] = pred[truth.eq(CONSTANT)]
        result[name]["constant_dates"] = {
            str(day): {str(label): int(count) for label, count in rows.prediction.value_counts().items()}
            for day, rows in c.groupby("local_date")
        }
    selected = max(result, key=lambda k: result[k]["balanced_accuracy_present_classes"])
    return {"scope": "Historical validation only; selection score, not a test or external estimate.",
            "selection_rule": "Largest balanced accuracy on the three represented validation classes.",
            "selected_on_validation": selected, "new_features": [col for col in a if col not in FEATURES],
            "day_context": {"train": day_context(train_rows, a), "validation": day_context(valid_rows, b)},
            "models": result}


def build(directory, output):
    train_rows, valid_rows, hashes = load_development(directory)
    report = compare(train_rows, valid_rows)
    report.update({"sha256_development_inputs": hashes, "sklearn_version": sklearn.__version__,
                   "synthetic_training_rows": 0, "test_scored": False,
                   "train_minutes": len(train_rows), "validation_minutes": len(valid_rows),
                   "train_dates": int(train_rows.local_date.nunique()),
                   "validation_dates": int(valid_rows.local_date.nunique()),
                   "confusion_order": CLASSES})
    serialized = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with output.open("x", encoding="utf-8") as f:
        f.write(serialized)
    print(serialized, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Real-only PR #10 split directory")
    parser.add_argument("--output", required=True, type=Path, help="New validation metrics JSON")
    args = parser.parse_args()
    build(args.data, args.output)


if __name__ == "__main__":
    main()
