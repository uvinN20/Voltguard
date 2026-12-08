"""Score independently labelled telemetry without fitting or selecting anything."""
import argparse
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import confusion_matrix, f1_score

from research.preprocess import CLASSES, S
from voltguard.detector import ROOT
from voltguard.diagnosis import WEATHER, build_live_features, read_stream
from voltguard.subtype_features import CONTEXT_FEATURES, RAW_SIGNALS, richer_features, subminute

BUNDLE = ROOT / "artifacts/independent_test"
KNOWN_ARCHIVE_END = pd.Timestamp("2023-04-13T17:42:27+04:00").tz_convert("UTC")
KNOWN_ARCHIVE_SOURCES = ("7157425", "7291380", "7828879", "23114394")
KNOWN_ARCHIVE_MD5 = {"3648438f944539a68ab872fcaa81d76a", "b97d75f39d9545578f5ee85733a514be",
                     "79f7ca4af39347cf890b47f2b541e5f5"}
POLICY = {"target_balanced_accuracy": 0.75, "min_label_dates_per_condition": 2,
          "min_minutes_per_condition": 20, "min_matched_context_fraction_per_condition": 0.90}
ELECTRICAL_LIMIT, WEATHER_LIMIT, MAX_EVAL_BYTES = 500_000, 2_500_000, 256 * 1024 * 1024


def digest(path, algorithm="sha256"):
    with path.open("rb") as src:
        return hashlib.file_digest(src, algorithm).hexdigest()


def time_utc(values, source):
    strings = values.astype(str).str.strip()
    if not strings.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True).all():
        raise ValueError(f"{source}: timestamps require an explicit offset or Z.")
    times = pd.to_datetime(strings, format="ISO8601", utc=True, errors="coerce")
    if times.isna().any():
        raise ValueError(f"{source}: invalid timestamp.")
    return times


def read_provenance(path):
    if path.stat().st_size > 65536:
        raise ValueError("Provenance manifest exceeds 64 KiB.")
    p = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(p, dict):
        raise ValueError("Provenance manifest must be a JSON object.")
    for key in ["dataset_id", "source", "label_source", "timezone"]:
        if not isinstance(p.get(key), str) or not p[key].strip():
            raise ValueError(f"Provide provenance: {key}.")
    for key in ["real_measured_telemetry", "not_used_in_development", "labels_locked_before_scoring"]:
        if p.get(key) is not True:
            raise ValueError(f"Provenance must affirm {key}; no synthetic or reused validation rows.")
    if p.get("site_kind") not in {"original_site", "independent_site"}:
        raise ValueError("site_kind must be original_site or independent_site.")
    if any(code in p["source"] for code in KNOWN_ARCHIVE_SOURCES):
        raise ValueError("This is an already reviewed archive or a derivative, not a blind dataset.")
    ZoneInfo(p["timezone"])
    return p


def validate_site(times, site_kind):
    if site_kind == "original_site" and times.le(KNOWN_ARCHIVE_END).any():
        raise ValueError("Original-site blind inputs must come after the last known archive timestamp.")


def read_labels(path):
    labels = pd.read_csv(path, usecols=["start", "end", "condition"], nrows=100_001)
    if not 1 <= len(labels) <= 100_000:
        raise ValueError("Label file needs 1 to 100,000 independently verified intervals.")
    labels["start"] = time_utc(labels.start, "Labels start")
    labels["end"] = time_utc(labels.end, "Labels end")
    labels["condition"] = labels.condition.astype(str).str.strip()
    labels = labels.sort_values("start", ignore_index=True)
    if not set(labels.condition).issubset(CLASSES):
        raise ValueError("Use only the four documented condition names in the annotation file.")
    if (labels.end.le(labels.start) | labels.start.lt(labels.end.shift())).any():
        raise ValueError("Reference-label intervals must have positive duration and must not overlap.")
    return labels


def load_locked_model():
    card = json.loads((BUNDLE / "candidate.json").read_text(encoding="utf-8"))
    path = BUNDLE / "extra_trees.joblib"
    if card["model_sha256"] != digest(path):
        raise RuntimeError("Frozen candidate checksum mismatch; re-download the approved file.")
    if card["sklearn_version"] != sklearn.__version__:
        raise RuntimeError(f"Use scikit-learn {card['sklearn_version']} for this frozen candidate.")
    if card["features"] != CONTEXT_FEATURES or card["class_order"] != CLASSES:
        raise RuntimeError("Frozen feature names or class order do not match the evaluator.")
    model = joblib.load(path)
    if list(model.feature_names_in_) != CONTEXT_FEATURES or list(model.classes_) != [0, 1, 2, 3]:
        raise RuntimeError("Frozen model disagrees with its feature or class manifest.")
    return model, card


def match_complete_bins(out, labels):
    """Intervals use inclusive start and exclusive end; exclude partial bins."""
    scored = out.copy()
    scored["bin_start"] = pd.to_datetime(scored.bin_start, utc=True)
    scored["bin_end"] = pd.to_datetime(scored.bin_end, utc=True)
    annotated = pd.merge_asof(scored.sort_values("bin_start"), labels.sort_values("start"),
                              left_on="bin_start", right_on="start", direction="backward")
    return annotated.loc[annotated.condition.notna() & annotated.bin_end.le(annotated.end)].copy()


def report_coverage(rows, tz):
    """Measure label and context coverage without reading the model or producing scores."""
    day = rows.start.dt.tz_convert(tz).dt.date
    counts, dates, context, coverage_ok = {}, {}, {}, {}
    for name in CLASSES:
        part = rows.condition.eq(name)
        n = int(part.sum())
        captures = int(day.loc[part].nunique())
        fraction = float(rows.loc[part, "weather_reference_matched"].mean()) if n else None
        counts[name], dates[name], context[name] = n, captures, fraction
        coverage_ok[name] = bool(n >= POLICY["min_minutes_per_condition"]
                                and captures >= POLICY["min_label_dates_per_condition"]
                                and fraction is not None
                                and fraction >= POLICY["min_matched_context_fraction_per_condition"])
    return {
        "scored_minutes_by_condition": counts, "label_start_dates_by_condition": dates,
        "weather_reference_coverage_by_condition": context, "protocol_conditions_met": coverage_ok,
        "all_conditions_have_sufficient_coverage": all(coverage_ok.values()), "policy": POLICY,
    }


def report_metrics(rows, tz):
    labels, pred = rows.condition, rows.predicted_condition
    table = confusion_matrix(labels, pred, labels=CLASSES)
    counts = table.sum(axis=1)
    recalls = {name: float(table[i, i] / counts[i]) if counts[i] else None for i, name in enumerate(CLASSES)}
    present = [name for name in CLASSES if recalls[name] is not None]
    balanced_all = float(np.mean(list(recalls.values()))) if len(present) == len(CLASSES) else None
    coverage = report_coverage(rows, tz)
    return {
        "balanced_accuracy_all_four": balanced_all,
        "balanced_accuracy_present_classes": float(np.mean([recalls[n] for n in present])),
        "ordinary_accuracy": float(table.trace() / len(labels)),
        "macro_f1_present_classes": float(f1_score(labels, pred, labels=present, average="macro", zero_division=0)),
        "recall_by_condition": recalls, **coverage,
        "passes_75_percent_protocol": bool(coverage["all_conditions_have_sufficient_coverage"]
                                          and balanced_all is not None
                                          and balanced_all >= POLICY["target_balanced_accuracy"]),
        "confusion_class_order": CLASSES, "confusion_counts": table.tolist(),
    }


def prepare_inputs(electrical, weather, reference, annotations, manifest):
    """Pair usable telemetry and labels; this function never loads the classifier."""
    p = read_provenance(manifest)
    if digest(electrical, "md5") in KNOWN_ARCHIVE_MD5:
        raise ValueError("This exact electrical file is a previously inspected official archive.")
    labels = read_labels(annotations)
    validate_site(labels.start, p["site_kind"])
    main = read_stream(electrical, S, ELECTRICAL_LIMIT, max_bytes=MAX_EVAL_BYTES)
    if "time" not in main:
        raise ValueError("Missing electrical time column.")
    validate_site(time_utc(main.time, "Electrical"), p["site_kind"])
    wx = read_stream(weather, WEATHER, WEATHER_LIMIT, max_bytes=MAX_EVAL_BYTES)
    peer = read_stream(reference, ["Pg"], ELECTRICAL_LIMIT, max_bytes=MAX_EVAL_BYTES)

    mins = build_live_features(main, wx, peer, electrical_limit=ELECTRICAL_LIMIT, weather_limit=WEATHER_LIMIT)
    raw = main[["time", *RAW_SIGNALS]].copy()
    raw[list(RAW_SIGNALS)] = raw[list(RAW_SIGNALS)].apply(pd.to_numeric, errors="raise")
    all_features = richer_features(mins, subminute(raw))
    eligible = all_features.loc[all_features[S].notna().all(axis=1)].copy()
    eligible["weather_reference_matched"] = eligible[[*WEATHER, "peer_pg"]].notna().all(axis=1)
    matched = match_complete_bins(eligible, labels)
    counts = {
        "electrical_bins_total": len(all_features), "eligible_electrical_minutes": len(eligible),
        "eligible_unlabelled_minutes": len(eligible) - len(matched), "scored_labelled_minutes": len(matched),
    }
    return p, matched, counts


def preflight(electrical, weather, reference, annotations, manifest):
    """Verify real-data intake and report coverage, without producing model predictions."""
    p, rows, counts = prepare_inputs(electrical, weather, reference, annotations, manifest)
    return {"dataset_id": p["dataset_id"], **counts, **report_coverage(rows, p["timezone"])}


def evaluate(electrical, weather, reference, annotations, manifest, output, *, require_coverage=False):
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Choose a new output folder so the first result cannot be overwritten.")
    p, matched, counts = prepare_inputs(electrical, weather, reference, annotations, manifest)
    if matched.empty:
        raise ValueError("No eligible minute lies completely inside a labelled interval.")
    coverage = report_coverage(matched, p["timezone"])
    if require_coverage and not coverage["all_conditions_have_sufficient_coverage"]:
        raise ValueError("Coverage is below the fixed protocol. Use Check data first to see what is missing.")
    model, card = load_locked_model()
    probs = model.predict_proba(matched[CONTEXT_FEATURES])
    chosen = (probs * np.asarray(card["probability_multipliers"])).argmax(axis=1)
    matched["predicted_condition"] = np.asarray(CLASSES)[chosen]
    result = report_metrics(matched, p["timezone"])
    inputs = {"electrical": electrical, "weather": weather, "reference": reference,
              "labels": annotations, "provenance": manifest}
    result.update({
        "reported_provenance": p, "candidate_id": card["candidate_id"], "model_sha256": card["model_sha256"],
        "input_sha256": {key: digest(file) for key, file in inputs.items()},
        **counts,
        "scope_note": "Field provenance was attested by the data owner; code does not certify it.",
    })
    output.mkdir(parents=True, exist_ok=True)
    matched[["bin_start", "bin_end", "condition", "predicted_condition", "weather_reference_matched"]].to_csv(
        output / "labelled_predictions.csv", index=False)
    (output / "validation_report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("electrical", "weather", "reference", "labels", "provenance", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    a = parser.parse_args()
    try:
        r = evaluate(a.electrical, a.weather, a.reference, a.labels, a.provenance, a.output)
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        parser.exit(2, f"Blind evaluation not run: {exc}\n")
    print(json.dumps({k: r[k] for k in ("balanced_accuracy_all_four", "recall_by_condition",
                                        "passes_75_percent_protocol", "scored_labelled_minutes")}, indent=2))


if __name__ == "__main__":
    main()
