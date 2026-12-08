import json

import pandas as pd
import pytest

from research.preprocess import CLASSES, S
from voltguard.blind_eval import (KNOWN_ARCHIVE_END, load_locked_model, match_complete_bins,
                                  read_labels, read_provenance, report_metrics, validate_site)
from voltguard.detector import ROOT
from voltguard.diagnosis import build_live_features
from voltguard.subtype_features import CONTEXT_FEATURES, subminute, richer_features


def test_exact_frozen_candidate_and_real_sample_features():
    model, card = load_locked_model()
    expected = json.loads((ROOT / "evidence/proposal/subtype_target/historical_test.json").read_text())
    assert card["historical_confusion_counts"] == expected["confusion_counts"]
    assert card["independent_test"].startswith("Pending")
    real = pd.read_csv(ROOT / "data/sample/shading_event.csv")
    frame = richer_features(build_live_features(real), subminute(real))
    good = frame.loc[frame[S].notna().all(axis=1)]
    assert len(good) > 0
    assert model.predict_proba(good[CONTEXT_FEATURES]).shape == (len(good), 4)


def test_annotation_requires_whole_minute_and_independent_boundaries(tmp_path):
    file = tmp_path / "labels.csv"
    file.write_text("start,end,condition\n2026-01-01T10:00:10Z,2026-01-01T10:02:05Z,Normal\n")
    start = pd.date_range("2026-01-01 10:00:00", periods=3, freq="min", tz="UTC")
    out = pd.DataFrame({"bin_start": start, "bin_end": start + pd.Timedelta(minutes=1)})
    match = match_complete_bins(out, read_labels(file))
    assert match.bin_start.tolist() == [start[1]]
    file.write_text(file.read_text() + "2026-01-01T10:01:00Z,2026-01-01T10:03:00Z,Constant partial\n")
    with pytest.raises(ValueError, match="not overlap"):
        read_labels(file)


def test_old_site_data_and_unverified_manifest_refused(tmp_path):
    with pytest.raises(ValueError, match="last known archive"):
        validate_site(pd.Series([KNOWN_ARCHIVE_END]), "original_site")
    validate_site(pd.Series([KNOWN_ARCHIVE_END + pd.Timedelta(days=1)]), "original_site")
    meta = dict(dataset_id="fixture", source="independent field source", label_source="field log",
                timezone="UTC", site_kind="independent_site", real_measured_telemetry=False,
                not_used_in_development=True, labels_locked_before_scoring=True)
    path = tmp_path / "provenance.json"
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="no synthetic or reused"):
        read_provenance(path)
    path.write_text(json.dumps(dict(meta, real_measured_telemetry=True, source="https://zenodo.org/records/7828879")))
    with pytest.raises(ValueError, match="already reviewed"):
        read_provenance(path)


def test_missing_classes_and_inadequate_dates_cannot_pass():
    starts = [pd.Timestamp(day, tz="UTC") for day in ["2026-01-01", "2026-01-02"]]
    records = [(name, name, True, d) for name in CLASSES for d in starts for _ in range(10)]
    rows = pd.DataFrame(records, columns=["condition", "predicted_condition", "weather_reference_matched", "start"])
    report = report_metrics(rows, "UTC")
    assert report["passes_75_percent_protocol"]
    partial = report_metrics(rows.loc[rows.condition.ne("Uniform shading")], "UTC")
    assert partial["balanced_accuracy_all_four"] is None and not partial["passes_75_percent_protocol"]
    short = rows.assign(start=starts[0])
    assert not report_metrics(short, "UTC")["passes_75_percent_protocol"]
    missing_weather = rows.assign(weather_reference_matched=rows.condition.ne("Normal"))
    assert not report_metrics(missing_weather, "UTC")["passes_75_percent_protocol"]
