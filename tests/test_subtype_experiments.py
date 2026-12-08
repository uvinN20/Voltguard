import pandas as pd

from research.audit_archive_versions import audit
from research.preprocess import CLASSES
from research.subtype_target import validation_groups
from voltguard.subtype_features import CONTEXT_FEATURES, SUB_MINUTE, subminute


def test_from_raw_does_not_use_target_or_later_minute():
    times = pd.date_range("2022-02-10 11:00:00+04:00", periods=24, freq="5s")
    original = pd.DataFrame({"time": times.astype(str), "Pg": range(24),
                             "Ia": range(24), "Va": range(24), "Fault": 0})
    altered = original.assign(Fault=1)
    altered.loc[12:, "Pg"] += 500
    initial = subminute(original)
    result = subminute(altered)
    assert list(result.columns) == SUB_MINUTE
    pd.testing.assert_series_equal(initial.iloc[0], result.iloc[0])
    assert "Fault" not in CONTEXT_FEATURES


def test_development_validation_keeps_days_intact_and_both_uniform_days_apart():
    day, condition = [], []
    for i, name in enumerate(CLASSES):
        for j in (1, 2):
            local_day = f"2022-01-{1 + 7*(j-1):02d}" if name == "Normal" else f"2022-02-{i*3+j:02d}"
            day.extend([local_day] * 3)
            condition.extend([name] * 3)
    data = pd.DataFrame({"day": day, "y": condition})
    fold = validation_groups(data)
    assert data.assign(fold=fold).groupby("day").fold.nunique().eq(1).all()
    assert all(set(data.loc[fold.eq(i), "y"]) == set(CLASSES) for i in (0, 1))


def test_archive_audit_counts_new_normal_rows_without_inventing_faults():
    times = pd.date_range("2022-01-01", periods=4, tz="Indian/Reunion")
    old = pd.Series([0., 2.1], index=times[:2])
    new = pd.Series([0., 2.1, 0., 0.], index=times)
    delta = audit(old, new)
    assert delta["additional_timestamps"]["rows"] == 2
    assert delta["additional_timestamps"]["fault_rows"] == 0
    assert delta["label_changes_at_overlapping_timestamps"] == 0
    assert delta["additional_fault_dates"] == []


def test_dashboard_distinguishes_grouped_and_chronological_scores():
    from streamlit.testing.v1 import AppTest
    from voltguard.detector import ROOT

    view = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
    assert not view.exception
    metrics = {m.label: m.value for m in view.metric}
    assert metrics["Four-condition historical day-held-out score"] == "80.17%"
    assert metrics["April–May forward balanced accuracy"] == "73.54%"
