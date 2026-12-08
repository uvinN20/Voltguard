from io import BytesIO

import pandas as pd

from research.preprocess import CLASSES
from voltguard import blind_eval, blind_panel
from voltguard.detector import ROOT


def report(ready):
    return {"dataset_id": "coverage-fixture",
            "label_start_dates_by_condition": dict.fromkeys(CLASSES, 2 if ready else 1),
            "scored_minutes_by_condition": dict.fromkeys(CLASSES, 20 if ready else 10),
            "weather_reference_coverage_by_condition": dict.fromkeys(CLASSES, 1.0),
            "protocol_conditions_met": dict.fromkeys(CLASSES, ready),
            "all_conditions_have_sufficient_coverage": ready,
            "policy": blind_eval.POLICY}


class Upload(BytesIO):
    def __init__(self, name):
        super().__init__(b"unit-test transport fixture")
        self.name = name
        self.file_id = "test-" + name
        self.size = len(self.getvalue())


def test_preflight_never_loads_or_scores_model(monkeypatch):
    start = pd.Series(pd.DatetimeIndex(["2026-01-01T12:00:00+00:00"]))
    frame = pd.DataFrame({"condition": ["Normal"], "start": start, "weather_reference_matched": [True]})

    def not_allowed():
        raise AssertionError("Preflight must not load the frozen classifier.")

    monkeypatch.setattr(blind_eval, "load_locked_model", not_allowed)
    monkeypatch.setattr(blind_eval, "prepare_inputs", lambda *a: ({"dataset_id": "coverage", "timezone": "UTC"}, frame, {}))
    checked = blind_eval.preflight(None, None, None, None, None)
    assert checked["dataset_id"] == "coverage"
    assert checked["scored_minutes_by_condition"]["Normal"] == 1
    assert not checked["all_conditions_have_sufficient_coverage"]
    assert "balanced_accuracy_all_four" not in checked


def config_uploads(monkeypatch):
    import streamlit as st
    uploads = {label: Upload(name + "." + ext) for name, label, ext, _ in blind_panel.FILES}
    monkeypatch.setattr(st, "file_uploader", lambda label, *a, **k: uploads.get(label))
    return uploads


def button(view, key):
    return next(b for b in view.button if b.key == key)


def test_dashboard_refuses_to_score_if_label_coverage_is_low(monkeypatch):
    from streamlit.testing.v1 import AppTest

    config_uploads(monkeypatch)
    calls = []

    def run(uploads, *, check_only):
        calls.append(check_only)
        assert check_only
        return {"coverage": report(False)}

    monkeypatch.setattr(blind_panel, "run_uploads", run)
    view = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
    assert not view.exception
    assert button(view, "blind_run").proto.disabled
    button(view, "blind_preflight").click().run()
    assert not view.exception and calls == [True]
    assert button(view, "blind_run").proto.disabled
    assert any("No model score was calculated" in w.value for w in view.warning)


def test_dashboard_runs_only_after_coverage_and_clears_score_if_upload_changes(monkeypatch):
    from streamlit.testing.v1 import AppTest

    uploads = config_uploads(monkeypatch)
    calls = []

    def run(_, *, check_only):
        calls.append(check_only)
        if check_only:
            return {"coverage": report(True)}
        full = {**report(True), "balanced_accuracy_all_four": .80, "passes_75_percent_protocol": True,
                "recall_by_condition": dict.fromkeys(CLASSES, .80)}
        return {"coverage": full, "score": full, "report_bytes": b"{}", "predictions_bytes": b"time,condition\n"}

    monkeypatch.setattr(blind_panel, "run_uploads", run)
    view = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
    button(view, "blind_preflight").click().run()
    assert not view.exception
    assert not button(view, "blind_run").proto.disabled
    button(view, "blind_run").click().run()
    assert not view.exception and calls == [True, False]
    assert next(m for m in view.metric if m.label == "Independent balanced accuracy").value == "80.00%"
    assert any("Download independent test report" == d.proto.label for d in view.get("download_button"))
    uploads["Blind weather CSV"] = Upload("replacement.csv")
    view.run()
    assert button(view, "blind_run").proto.disabled
    assert not any(m.label == "Independent balanced accuracy" for m in view.metric)


def test_uploaded_files_use_local_output_and_gate(monkeypatch):
    uploads = {name: Upload(name + "." + ext) for name, _, ext, _ in blind_panel.FILES}

    def evaluate(**kwargs):
        assert kwargs["require_coverage"] is True
        out = kwargs["output"]
        for name in uploads:
            assert kwargs[name].parent == out.parent
            assert kwargs[name].read_bytes() == uploads[name].getvalue()
        out.mkdir()
        (out / "validation_report.json").write_bytes(b'{"fixture":true}')
        (out / "labelled_predictions.csv").write_bytes(b"time")
        return report(True)

    monkeypatch.setattr(blind_panel, "evaluate", evaluate)
    result = blind_panel.run_uploads(uploads, check_only=False)
    assert result["report_bytes"] == b'{"fixture":true}'
    assert result["predictions_bytes"] == b"time"
