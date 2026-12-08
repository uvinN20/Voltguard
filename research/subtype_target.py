"""Select subtype recipes on development only, then score April–May once."""
import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from research.preprocess import CLASSES, ELEC, S
from voltguard.subtype_features import CONTEXT_FEATURES, ELECTRICAL_FEATURES, richer_features, subminute
from voltguard.train import MD5
from voltguard.train_diagnosis import grouped_scores

SEED = 42
MARCH, APRIL, JUNE = "2022-03-01", "2022-04-01", "2022-06-01"
FIELDS = {"electrical-22": ELEC, "electrical-temporal": ELECTRICAL_FEATURES, "weather-reference": CONTEXT_FEATURES}
OPTIONS = [
    ("RF", "electrical-22", "class"),
    *((m, f, w) for m, f, w in product(("RF", "ExtraTrees", "HistGB", "HierarchicalHistGB"),
                                     ("electrical-temporal", "weather-reference"), ("class", "fault-day"))),
]
CODE = {name: n for n, name in enumerate(CLASSES)}
# Normal, Constant and Intermittent costs can vary. Uniform weight stays fixed
# because March has no uniform-shading examples.
MODIFIERS = np.array([(n, 1., c, i) for n, c, i in product((.5, .7, 1., 1.4, 2.), repeat=3)])


class Hierarchical:
    def __init__(self):
        self.first = algorithm("HistGB")
        self.second = algorithm("HistGB")

    def fit(self, x, y, weights):
        shade = y != 0
        self.first.fit(x, shade.astype(int), sample_weight=weights)
        self.second.fit(x.loc[shade], y[shade], sample_weight=weights[shade])
        return self

    def predict_proba(self, x):
        p = self.first.predict_proba(x)[:, 1]
        return np.column_stack([1 - p, self.second.predict_proba(x) * p[:, None]])


def algorithm(name):
    if name == "HierarchicalHistGB":
        return Hierarchical()
    if name == "HistGB":
        return HistGradientBoostingClassifier(max_iter=105, max_leaf_nodes=21, min_samples_leaf=28,
                                           early_stopping=False, l2_regularization=.3, random_state=SEED)
    forest = RandomForestClassifier if name == "RF" else ExtraTreesClassifier
    return make_pipeline(SimpleImputer(strategy="median"), forest(n_estimators=85,
           max_depth=12, min_samples_leaf=8, max_features="sqrt", random_state=SEED, n_jobs=4))


def sample(frame, fields, mode):
    normal = frame.loc[frame.y.eq("Normal")]
    shade = frame.loc[frame.y.ne("Normal")]
    all_rows = pd.concat([normal.sample(min(len(normal), 12000), random_state=SEED), shade]).sort_index()
    y = all_rows.y.map(CODE).to_numpy()
    if mode == "class":
        counts = all_rows.groupby("y").y.transform("size")
    else:
        # Each condition has the same total weight; days have an equal share
        # of a fault condition's weight, regardless of episode duration.
        by_day = all_rows.groupby(["y", "day"]).y.transform("size")
        days = all_rows.groupby("y").day.transform("nunique")
        counts = by_day * days
    w = 1 / counts.to_numpy()
    return all_rows[fields], y, w / w.mean()


def train(frame, choice):
    name, kind, weight = choice
    x, y, w = sample(frame, FIELDS[kind], weight)
    m = algorithm(name)
    if name == "HierarchicalHistGB":
        return m.fit(x, y, w)
    if name == "HistGB":
        return m.fit(x, y, sample_weight=w)
    return m.fit(x, y, **{m.steps[-1][0] + "__sample_weight": w})


def optimize(probs, truth):
    y = truth.map(CODE).to_numpy()
    den = np.bincount(y, minlength=4)
    seen = den > 0
    costs = 1 / den[seen]
    best = None
    for m in MODIFIERS:
        pred = (probs * m).argmax(axis=1)
        match = pred == y
        scores = np.bincount(y[match], minlength=4)[seen] * costs
        key = (float(scores.mean()), -float(np.square(np.log(m)).sum()))
        if best is None or key > best[0]:
            best = (key, m)
    return best[0][0], best[1]


def scores(model, data, fields, multipliers):
    probs = model.predict_proba(data[fields])
    pred = np.asarray(CLASSES)[(probs * multipliers).argmax(axis=1)]
    return grouped_scores(data.y, pred)


def parameters(d):
    train_set = d.loc[d.day.lt(MARCH)]
    val = d.loc[d.day.ge(MARCH)]
    if not train_set.day.max() < val.day.min() or val.day.max() >= APRIL:
        raise ValueError("Selection is confined to pre-April development data.")
    reports = []
    for choice in OPTIONS:
        m = train(train_set, choice)
        probs = m.predict_proba(val[FIELDS[choice[1]]])
        best, mod = optimize(probs, val.y)
        observed = grouped_scores(val.y, np.asarray(CLASSES)[(probs * mod).argmax(axis=1)])
        reports.append(dict(choice=choice, probability_multipliers=mod.tolist(), march=observed))
        print(*choice, f"{best:.4f}", observed["recall"], "mult", mod, flush=True)
    win = max(reports, key=lambda r: r["march"]["balanced_accuracy_present_classes"])
    return {"selected": win, "all_candidates": reports, "selection": "March only; maximize mean recall of classes present"}



def validation_groups(dev, *, require_uniform=True):
    faults = dev.loc[dev.y.ne("Normal")].groupby("day").y.agg(["first", "nunique"])
    if not faults["nunique"].eq(1).all():
        raise ValueError("Cannot stratify a fault date with multiple documented conditions.")
    group = {d: i % 2 for _, days in faults.groupby("first")
             for i, d in enumerate(sorted(days.index))}
    dates = pd.to_datetime(dev.day)
    normal = (dates.sub(dates.min()).dt.days // 7) % 2
    fold = dev.day.map(group).fillna(normal).astype(int)
    required = set(CLASSES) if require_uniform else set(CLASSES) - {"Uniform shading"}
    if any(not required.issubset(set(dev.loc[fold.eq(j), "y"])) for j in (0, 1)):
        raise ValueError("A fold lacks one of the required validation conditions.")
    return fold


def grouped_parameters(dev):
    if not dev.day.max() < APRIL:
        raise ValueError("Selection is confined to pre-April development data.")
    fold = validation_groups(dev)
    reports = []
    # The costs are selected on pooled out-of-fold predictions. A development
    # reading is never scored by a candidate fitted on its own day.
    for choice in OPTIONS:
        probs = np.zeros((len(dev), len(CLASSES)))
        for j in (0, 1):
            inside = fold.eq(j).to_numpy()
            fitted = train(dev.loc[~inside], choice)
            probs[inside] = fitted.predict_proba(dev.loc[inside, FIELDS[choice[1]]])
        best, mod = optimize(probs, dev.y)
        pred = np.asarray(CLASSES)[(probs * mod).argmax(axis=1)]
        reports.append(dict(choice=choice, probability_multipliers=mod.tolist(),
                            grouped_development=grouped_scores(dev.y, pred),
                            fold_scores=[grouped_scores(dev.y[fold.eq(j)], pred[fold.eq(j)]) for j in (0, 1)]))
        print(*choice, f"{best:.4f}", reports[-1]["grouped_development"]["recall"], "mult", mod, flush=True)
    win = max(reports, key=lambda r: r["grouped_development"]["balanced_accuracy_present_classes"])
    return {"selected": win, "all_candidates": reports,
            "fold_by_day": dict(zip(dev.day, fold)),
            "selection": "highest OOF balanced accuracy in whole-date two-fold development data only"}




def nested_retrospective(data):
    """Whole dates held out one outer fold at a time, not a forward/blind test."""
    choices = [(m, f, w) for m, f, w in product(
               ("RF", "ExtraTrees", "HierarchicalHistGB"), ("weather-reference",), ("class", "fault-day"))]
    outer = validation_groups(data)
    predictions = np.empty(len(data), dtype=object)
    folds = []
    for outer_id in (0, 1):
        heldout = outer.eq(outer_id)
        development = data.loc[~heldout]
        # Only one uniform date is left within the outer training set. It
        # always stays in inner training; otherwise one candidate cannot fit
        # the four-class task. Its whole date is excluded from inner scoring.
        uniform_days = set(development.loc[development.y.eq("Uniform shading"), "day"])
        selectable = development.loc[~development.day.isin(uniform_days)]
        inner = validation_groups(selectable, require_uniform=False)
        attempts = []
        for choice in choices:
            probs = np.zeros((len(selectable), len(CLASSES)))
            for inner_id in (0, 1):
                part = inner.eq(inner_id).to_numpy()
                part_days = set(selectable.loc[part, "day"])
                fit = train(development.loc[~development.day.isin(part_days)], choice)
                probs[part] = fit.predict_proba(selectable.loc[part, FIELDS[choice[1]]])
            score, mod = optimize(probs, selectable.y)
            attempts.append((score, choice, mod))
        score, choice, mod = max(attempts, key=lambda a: a[0])
        locked = train(development, choice)
        pred = np.asarray(CLASSES)[(locked.predict_proba(data.loc[heldout, FIELDS[choice[1]]])
                                    * mod).argmax(axis=1)]
        predictions[heldout.to_numpy()] = pred
        folds.append({"outer_fold": outer_id, "selected": choice, "multipliers": mod.tolist(),
                      "inner_balanced_accuracy_three_classes": score,
                      "outer_test": grouped_scores(data.y.loc[heldout], pred)})
        print(f"Outer fold {outer_id}:", json.dumps(folds[-1]), flush=True)
    return {"scope": "Nested retrospective whole-day evaluation on reused archive; not blind or chronological",
            "pooled": grouped_scores(data.y, predictions), "folds": folds,
            "outer_fold_by_date": dict(zip(data.day, outer))}



def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--aligned", type=Path, required=True)
    p.add_argument("--dt2", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--select-only", action="store_true")
    p.add_argument("--validation", choices=("march", "grouped", "nested"), default="grouped")
    args = p.parse_args()
    with args.dt2.open("rb") as source:
        if hashlib.file_digest(source, "md5").hexdigest() != MD5:
            raise ValueError("Use the original v1 dt2 file for this historical benchmark.")
    raw = pd.read_csv(args.dt2, usecols=["time", "Pg", "Ia", "Va"])
    raw = raw.loc[raw.time.lt("2022-06-01")]
    minute = pd.read_csv(args.aligned, float_precision="round_trip", low_memory=False)
    minute["bin_start"] = pd.to_datetime(minute.bin_start, utc=True).dt.tz_convert("Indian/Reunion")
    minute.index = minute.bin_start.dt.strftime("%Y-%m-%d %H:%M")
    feats = richer_features(minute, subminute(raw))
    feats = feats.loc[feats.eligible & feats[S].notna().all(axis=1)]
    feats = feats.loc[feats.day.lt(JUNE)]
    dev = feats.loc[feats.day.lt(APRIL)]
    args.output.mkdir(parents=True, exist_ok=True)
    if args.validation == "nested":
        report = nested_retrospective(feats)
        (args.output / "nested_retrospective.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return
    path = args.output / "selection.json"
    if path.exists():
        selection = json.loads(path.read_text(encoding="utf-8"))
    else:
        selection = (grouped_parameters if args.validation == "grouped" else parameters)(dev)
        path.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    if args.select_only:
        return
    win = selection["selected"]
    final = train(dev, win["choice"])
    test = feats.loc[feats.day.ge(APRIL)]
    report = scores(final, test, FIELDS[win["choice"][1]], win["probability_multipliers"])
    (args.output / "historical_test.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
