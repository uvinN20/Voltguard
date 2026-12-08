"""Recover verified row identities for the team's legacy Volt CSV exports."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler

V2_MD5 = "b97d75f39d9545578f5ee85733a514be"
DYNAMIC = {"Pg": "Power", "Ia": "PV_Current", "Ig": "Grid_Current",
           "Va": "PV_Voltage", "Vg": "Grid_Voltage"}
BASE = ["DTI", "GTI", "TA", "TPV", "Ia", "Ig", "Pg", "Va", "Vg"]
FEATURES = [*BASE, "Panel_Ambient_Temp_Difference", "TPV_Rolling_Std_1min",
            "TPV_Rolling_Std_5min", "Current_Difference", "Voltage_Difference",
            *(f"{n}_Change_Rate" for n in DYNAMIC.values()), "Fg"]
FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def digest(path, algorithm="sha256"):
    with path.open("rb") as f:
        return hashlib.file_digest(f, algorithm).hexdigest()


def utc(values, context):
    values = values.astype(str).str.strip()
    if not values.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True).all():
        raise ValueError(f"{context} needs an explicit timezone offset on every timestamp.")
    return pd.to_datetime(values, format="ISO8601", utc=True, errors="raise")


def recreate(raw):
    d = pd.read_csv(raw, usecols=["time", *BASE, "Fg"])
    d["time"] = utc(d.time, "Source")
    d = d.sort_values("time", kind="stable", ignore_index=True)
    if not d.time.is_unique:
        raise ValueError("Cannot assign a unique source row when timestamps are duplicated.")
    gap = d.time.diff().dt.total_seconds()
    segment = gap.gt(60).cumsum()
    d["Panel_Ambient_Temp_Difference"] = d.TPV - d.TA
    d["Current_Difference"] = d.Ia - d.Ig
    d["Voltage_Difference"] = d.Va - d.Vg
    for minute in (1, 5):
        d[f"TPV_Rolling_Std_{minute}min"] = np.nan
    for _, group in d.groupby(segment, sort=False):
        series = group.set_index("time").TPV
        for minute in (1, 5):
            d.loc[group.index, f"TPV_Rolling_Std_{minute}min"] = series.rolling(
                f"{60*minute}s", min_periods=3).std().to_numpy()
    for col, name in DYNAMIC.items():
        d[f"{name}_Change_Rate"] = d.groupby(segment)[col].diff().div(gap).where(gap.gt(0))
    return d


def verified_indices(restored, supplied, name):
    if list(supplied.columns) != FEATURES:
        raise ValueError(f"{name} does not have exactly the team's 20-feature export schema.")
    rebuilt = restored.drop_duplicates(keep="first")
    if supplied.shape != rebuilt.shape:
        raise ValueError(f"{name} row count differs after replaying the split and deduplication.")
    a, b = rebuilt.to_numpy(), supplied.to_numpy()
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(f"{name} has missing or non-finite feature values after replay.")
    if not np.allclose(a, b, atol=1e-10, rtol=1e-10, equal_nan=False):
        raise ValueError(f"{name} features/order differ from replay. No row map was exported.")
    return rebuilt.index, float(np.abs(a - b).max())


def recover(raw, official, validation, testing, output):
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Choose a new empty output directory.")
    if digest(official, "md5") != V2_MD5:
        raise ValueError("Archive labels must come from the checksum-matched v2 inverter-1 dt2 CSV.")
    archive = pd.read_csv(official, usecols=["time", "Fault"])
    archive["time"] = utc(archive.time, "Archive")
    archive = archive.set_index("time", verify_integrity=True).Fault
    data = recreate(raw)
    features, n = data[FEATURES], len(data)
    val, test = int(n * 0.70), int(n * 0.85)
    imputer = SimpleImputer(strategy="median")
    scaler = RobustScaler().fit(imputer.fit_transform(features.iloc[:val]))
    datasets = {}
    for name, supplied, lo, hi in [("validation", validation, val, test), ("testing", testing, test, n)]:
        original = features.iloc[lo:hi]
        values = scaler.transform(imputer.transform(original))
        replay = pd.DataFrame(values, columns=FEATURES, index=original.index)
        indexes, max_diff = verified_indices(replay, pd.read_csv(supplied), name)
        stamp = data.loc[indexes, "time"]
        codes = archive.reindex(pd.DatetimeIndex(stamp)).to_numpy()
        mapping = pd.DataFrame({"export_row": np.arange(1, len(indexes) + 1),
                                "time_utc": stamp.dt.strftime(FORMAT).to_numpy(),
                                "archive_fault_code": codes})
        datasets[name] = (mapping, {
            "export_sha256": digest(supplied), "rows": len(mapping), "matched_features": len(FEATURES),
            "first_utc": mapping.time_utc.iloc[0], "last_utc": mapping.time_utc.iloc[-1],
            "max_absolute_feature_difference": max_diff, "known_archive_rows": int(np.isfinite(codes).sum()),
            "archive_normal": int((codes == 0).sum()), "archive_fault_rows": int((codes > 0).sum()),
            "archive_unlabelled": int(pd.isna(codes).sum()),
        })
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"status": "Historical row alignment only; not an independent blind test.",
                "raw_archive_md5": V2_MD5, "source_file_sha256": digest(raw), "splits": {}}
    for name, (mapping, evidence) in datasets.items():
        file = output / f"{name}_row_map.csv"
        mapping.to_csv(file, index=False, lineterminator="\n")
        manifest["splits"][name] = dict(evidence, map_sha256=digest(file))
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def text_labels(values):
    series = values.astype("string").str.strip()
    if series.isna().any() or series.eq("").any() or series.str.match(r"^[=+@\-\t\r]").any():
        raise ValueError("Annotations need nonempty plain-text labels; use names such as Normal.")
    return series


def interval_labels(time, annotations):
    intervals = pd.read_csv(annotations, usecols=["start", "end", "label"])
    intervals["start"] = utc(intervals.start, "Manual interval start")
    intervals["end"] = utc(intervals.end, "Manual interval end")
    intervals["label"] = text_labels(intervals.label)
    intervals = intervals.sort_values("start", ignore_index=True)
    if intervals.empty or (intervals.end.le(intervals.start) | intervals.start.lt(intervals.end.shift())).any():
        raise ValueError("Provide non-overlapping positive-duration manual intervals.")
    matched = pd.merge_asof(pd.DataFrame({"time": time}), intervals, left_on="time", right_on="start")
    # A timestamp at an interval's end does not belong to that interval.
    return matched.label.where(matched.time.lt(matched.end))


def row_labels(n, annotations, export_hash):
    labels = pd.read_csv(annotations, dtype="string", usecols=["export_row", "export_sha256", "label"])
    if labels.empty or not labels.export_sha256.fillna("").str.lower().eq(export_hash).all():
        raise ValueError("Row annotations must carry the SHA-256 of this exact feature export.")
    if not labels.export_row.fillna("").str.fullmatch(r"[0-9]+").all():
        raise ValueError("Row annotations need whole, 1-based export row numbers.")
    rows = labels.export_row.astype(int)
    if rows.duplicated().any() or not rows.between(1, n).all():
        raise ValueError("A row number is repeated or outside this feature export.")
    return pd.Series(text_labels(labels.label).array, index=rows).reindex(range(1, n + 1)).reset_index(drop=True)


def join(export, mapping, manifest, split, output, *, intervals=None, manual_rows=None):
    if output.exists():
        raise ValueError("Choose a new output file so existing annotations are not overwritten.")
    evidence = json.loads(manifest.read_text(encoding="utf-8"))["splits"][split]
    if digest(export) != evidence["export_sha256"] or digest(mapping) != evidence["map_sha256"]:
        raise ValueError("The feature CSV or timestamp map does not match this verified manifest.")
    data, maps = pd.read_csv(export), pd.read_csv(mapping)
    n = evidence["rows"]
    if len(data) != n or len(maps) != n or not maps.export_row.eq(np.arange(1, n + 1)).all():
        raise ValueError("The timestamp map does not match the exact feature export row order.")
    times = utc(maps.time_utc, "Timestamp map")
    if not times.is_monotonic_increasing or not times.is_unique:
        raise ValueError("The recovered timestamps must be unique and chronological.")
    if intervals:
        manual = interval_labels(times, intervals)
    elif manual_rows:
        manual = row_labels(n, manual_rows, evidence["export_sha256"])
    else:
        manual = pd.Series(pd.NA, index=data.index, dtype="string")
    out = pd.concat([maps[["export_row", "time_utc", "archive_fault_code"]],
                     manual.rename("manual_label"), data], axis=1)
    out.to_csv(output, index=False)
    return {"rows": n, "manual_labels_joined": int(manual.notna().sum()),
            "blank_manual_labels": int(manual.isna().sum())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_subparsers(dest="action", required=True)
    restore = actions.add_parser("recover")
    for flag in ("raw", "official", "validation", "testing", "output"):
        restore.add_argument("--" + flag, required=True, type=Path)
    attach = actions.add_parser("attach")
    for flag in ("export", "mapping", "manifest", "output"):
        attach.add_argument("--" + flag, required=True, type=Path)
    attach.add_argument("--split", required=True, choices=("validation", "testing"))
    modes = attach.add_mutually_exclusive_group()
    modes.add_argument("--intervals", type=Path)
    modes.add_argument("--manual-rows", type=Path)
    a = vars(p.parse_args())
    task = a.pop("action")
    try:
        print(json.dumps((recover if task == "recover" else join)(**a), indent=2))
    except (ValueError, OSError, KeyError) as exc:
        p.exit(2, f"Alignment refused: {exc}\n")


if __name__ == "__main__":
    main()
