from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest

from research.preprocess import CLASSES, ELEC
from voltguard.detector import ROOT
from voltguard.diagnosis import diagnose, load_diagnosis, summarize_upload


SAMPLES = ROOT / "data" / "sample" / "diagnosis"


@pytest.fixture(scope="module")
def bundle():
    return load_diagnosis()[0]


@pytest.fixture
def inputs():
    return tuple(pd.read_csv(SAMPLES / f"synthetic_{name}.csv")
                 for name in ("electrical", "weather", "reference"))


def test_new_rows_score_and_power_difference_is_not_hardcoded(inputs, bundle):
    e, w, peer = inputs
    base = diagnose(e, bundle, w, peer)
    modified = e.assign(Pg=e.Pg - 80)
    changed = diagnose(modified, bundle, w, peer)
    assert len(base) == 6 and set(base.predicted_condition).issubset(CLASSES)
    assert base.power_estimate_source.eq("Weather + reference inverter").all()
    np.testing.assert_allclose(base.expected_ac_w, changed.expected_ac_w)
    np.testing.assert_allclose(changed.actual_ac_w, base.actual_ac_w - 80)
    assert summarize_upload(changed)["estimated_deficit_kwh"] > summarize_upload(base)["estimated_deficit_kwh"]
    np.testing.assert_allclose(base.estimated_positive_deficit_kwh,
                               (base.expected_ac_w - base.actual_ac_w).clip(lower=0) / 60000)


def test_weather_missing_offset_mismatch_and_low_daylight_are_not_filled(inputs, bundle):
    e, w, peer = inputs
    mismatch = w.assign(time=(pd.to_datetime(w.time, utc=True) + pd.Timedelta(days=1)).astype(str))
    for result in [diagnose(e, bundle, peer=peer), diagnose(e, bundle, mismatch, peer),
                   diagnose(e, bundle, w.assign(GTI=30), peer)]:
        assert result.predicted_condition.isin(CLASSES).all()
        assert result.expected_ac_w.isna().all()
        assert summarize_upload(result)["estimated_deficit_kwh"] is None


def test_missing_reference_uses_weather_only_for_affected_minutes(inputs, bundle):
    e, w, peer = inputs
    peer.loc[:11, "Pg"] = np.nan
    result = diagnose(e, bundle, w, peer)
    assert result.iloc[0].power_estimate_source == "Weather only"
    assert result.iloc[1:].power_estimate_source.eq("Weather + reference inverter").all()
    assert result.expected_ac_w.notna().all()


def test_timezone_alignment_and_target_ignored(inputs, bundle):
    e, w, peer = inputs
    before = diagnose(e, bundle, w, peer)
    utc_weather = w.assign(time=pd.to_datetime(w.time, utc=True).astype(str))
    after = diagnose(e.assign(Fault=99, y="never an input"), bundle, utc_weather, peer)
    pd.testing.assert_frame_equal(before, after)


def test_insufficient_coverage_and_invalid_duplicate_are_not_predictions(inputs, bundle):
    e, w, peer = inputs
    # Keep five reads in the first minute, rather than six qualified reads.
    thin = diagnose(e.drop(index=range(5, 12)), bundle, w, peer)
    assert thin.iloc[0].predicted_condition == "Insufficient electrical data"
    assert pd.isna(thin.iloc[0].estimated_positive_deficit_kwh)
    assert summarize_upload(thin)["power_minutes"] == 5
    duplicate = pd.concat([w, w.iloc[:1]])
    with pytest.raises(ValueError, match="unique"):
        diagnose(e, bundle, duplicate, peer)


def test_artifact_honors_scope_and_reports_missing_uniform_test_support(bundle):
    card = json.loads((ROOT / "artifacts/diagnosis_card.json").read_text())
    evidence = json.loads((ROOT / "evidence/proposal/live_diagnosis_evaluation.json").read_text())
    assert card["condition_input_columns"] == ELEC
    assert card["condition_training_counts"]["Uniform shading"] > 0
    assert evidence["april_may_test"]["condition"]["recall"]["Uniform shading"] is None


def test_streamlit_uploaded_three_csvs_produce_real_outputs(monkeypatch):
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    class Upload(BytesIO):
        @property
        def size(self):
            return len(self.getvalue())

    files = {label: Upload((SAMPLES / f"synthetic_{key}.csv").read_bytes())
             for label, key in [("Diagnosis electrical CSV", "electrical"), ("Weather CSV", "weather"),
                                ("Reference inverter CSV", "reference")]}
    monkeypatch.setattr(st, "file_uploader", lambda label, *args, **kwargs: files.get(label))
    view = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
    assert not view.exception and not view.error
    assert next(m for m in view.metric if m.label == "Minutes with power estimate").value == "6"
    assert next(m for m in view.metric if m.label == "Estimated positive deficit").value == "0.017 kWh"
    assert any("predicted_condition" in df.value.columns for df in view.dataframe
               if isinstance(df.value, pd.DataFrame))
    assert any(d.proto.label == "Download diagnosis CSV" for d in view.get("download_button"))
