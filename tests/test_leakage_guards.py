import numpy as np
import pandas as pd
import pytest

from research.preprocess import ELEC, EXTRA, S, W, make_features
from voltguard.detector import FEATURES, SIGNALS, TIMEZONE, causal_features
from voltguard.train import chronological_parts


def readings(times, faults=None):
    frame = pd.DataFrame({
        name: np.arange(len(times), dtype=float) + 100 for name in SIGNALS
    })
    frame["time"] = pd.DatetimeIndex(times, tz=TIMEZONE)
    frame["Fault"] = faults if faults is not None else 0.0
    return frame


def minute_inputs():
    times = pd.date_range("2022-02-28 23:57", periods=7, freq="min")
    frame = pd.DataFrame({
        name: np.arange(len(times), dtype=float) + 100 for name in [*S, *W, "peer_pg"]
    }, index=times.strftime("%Y-%m-%d %H:%M"))
    frame["n"], frame["peer_n"], frame["y"] = 12, 12, "Normal"
    return frame


def test_binary_inputs_ignore_targets_and_future_rows():
    frame = readings(pd.date_range("2022-02-26 12:00", periods=5, freq="5s"))
    full = causal_features(frame)
    modified = frame.copy()
    modified["Fault"] = 4.0
    modified["split"], modified["event_id"], modified["y"] = "Test", 9, 1
    modified.loc[3:, list(SIGNALS)] += 999
    assert list(full.columns) == FEATURES
    pd.testing.assert_frame_equal(full.iloc[:3], causal_features(modified).iloc[:3])
    pd.testing.assert_frame_equal(full.iloc[:3], causal_features(frame.iloc[:3]))


def test_split_resets_history_and_uses_nonoverlapping_periods():
    frame = readings(["2022-02-28 23:59:55", "2022-03-01 00:00:00", "2022-04-01",
                      "2022-06-01"], [0.0, 1.0, 2.1, 0.0])
    parts = chronological_parts(frame)
    assert list(parts) == ["Train", "Validation", "Test", "Later"]
    for _, part in parts.items():
        assert causal_features(part).filter(like="delta").iloc[0].isna().all()


def test_split_rejects_fault_spanning_boundary_and_duplicate_timestamp():
    spanning = readings(["2022-02-28 23:59:55", "2022-03-01 00:00:00"], [1.0, 1.0])
    with pytest.raises(ValueError, match="fault event crossed"):
        chronological_parts(spanning)
    with pytest.raises(ValueError, match="sorted unique timestamps"):
        chronological_parts(readings(["2022-03-01", "2022-03-01"]))


def test_minute_features_reset_at_day_boundary_even_with_contiguous_readings():
    d = make_features(minute_inputs())
    assert d.iloc[2][["d_Pg", "avg3_Pg", "std3_Pg"]].notna().all()
    assert d.iloc[3][["d_Pg", "avg3_Pg", "std3_Pg"]].isna().all()
    assert d.iloc[4][["avg3_Pg", "std3_Pg"]].isna().all()
    assert d.iloc[5][["d_Pg", "avg3_Pg", "std3_Pg"]].notna().all()


def test_minute_features_ignore_labels_and_future_telemetry():
    raw = minute_inputs()
    modified = raw.copy()
    modified["y"] = "Intermittent partial"
    modified.iloc[5:, modified.columns.get_indexer([*S, *W, "peer_pg"])] += 999
    features = ELEC + EXTRA
    original = make_features(raw)[features]
    pd.testing.assert_frame_equal(original.iloc[:5], make_features(modified)[features].iloc[:5])
    pd.testing.assert_frame_equal(original.iloc[:5], make_features(raw.iloc[:5])[features])
