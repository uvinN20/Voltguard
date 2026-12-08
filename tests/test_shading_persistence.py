import numpy as np
import pandas as pd
import pytest

from research.shading_persistence import (
    CLASSES, FEATURES, REQUIRED_VALIDATION, TIME, load_development, persistence, weights,
)


def minutes(index):
    time = pd.Series(pd.DatetimeIndex(index, tz="UTC"))
    frame = pd.DataFrame(0.0, index=time.index, columns=FEATURES)
    frame[TIME] = time
    frame["local_date"] = time.dt.tz_convert("Indian/Reunion").dt.strftime("%Y-%m-%d")
    frame["condition"] = "Normal"
    frame["Pg"] = 50.0
    frame["GTI"] = 200.0
    frame["peer_pg"] = 100.0
    return frame


def test_rolling_is_causal_and_resets_at_day_or_gap():
    indexes = [*pd.date_range("2022-02-06 19:55", periods=10, freq="min"),
               *pd.date_range("2022-02-06 20:06", periods=5, freq="min")]
    frame = minutes(indexes)
    engineered = persistence(frame)
    assert engineered.loc[[4, 9, 14], "peer_ratio_mean_5"].tolist() == [.5, .5, .5]
    assert engineered.loc[[0, 5, 10], "peer_ratio_mean_5"].isna().all()
    assert engineered.loc[[4, 9, 14], "peer_ratio_step_mean_5"].tolist() == [0, 0, 0]
    frame.loc[4, "Pg"] = 25.0
    updated = persistence(frame)
    pd.testing.assert_frame_equal(engineered.iloc[:4], updated.iloc[:4])
    assert updated.loc[4, "peer_ratio_mean_5"] == pytest.approx(.45)
    assert updated.loc[4, "peer_ratio_step_mean_5"] == pytest.approx(.0625)
    assert updated.loc[9, "peer_ratio_mean_5"] == .5


def test_power_ratios_exclude_low_or_missing_denominators_and_metadata():
    frame = minutes(pd.date_range("2022-02-06 12:00", periods=5, freq="min"))
    frame.loc[:2, "GTI"] = [99, np.nan, 100]
    frame.loc[:2, "peer_pg"] = [59, np.nan, 60]
    result = persistence(frame)
    assert result[["peer_ratio", "irradiance_ratio", "peer_power_diff"]].iloc[:2].isna().all().all()
    assert result.loc[2, "irradiance_ratio"] == pytest.approx(.5)
    assert result.loc[2, "peer_power_diff"] == pytest.approx(-10)
    assert not {TIME, "local_date", "condition", "sample_weight"} & set(result)


def test_weights_equalize_total_influence_without_extra_rows():
    y = pd.Series(["a", "a", "b", "c", "c", "c"])
    w = weights(y)
    assert len(w) == len(y)
    assert w.groupby(y).sum().tolist() == [2, 2, 2]


def test_input_manifest_excludes_test_and_checks_local_dates(tmp_path):
    train = minutes(pd.date_range("2022-02-06 12:00", periods=4, freq="min"))
    valid = minutes(pd.date_range("2022-02-07 12:00", periods=3, freq="min"))
    train["condition"] = CLASSES
    valid["condition"] = sorted(REQUIRED_VALIDATION)
    train.to_csv(tmp_path / "train_weighted.csv.gz", index=False)
    valid.to_csv(tmp_path / "validation_real.csv.gz", index=False)
    manifest = tmp_path / "day_split.csv"
    manifest.write_text("day,split\n2022-02-06,train\n2022-02-07,validation\n2022-02-08,test\n")
    a, b, hashes = load_development(tmp_path)  # no test CSV exists
    assert a.local_date.unique().tolist() == ["2022-02-06"]
    assert b.local_date.unique().tolist() == ["2022-02-07"]
    assert len(hashes) == 3
    valid["local_date"] = "2022-02-08"
    valid.to_csv(tmp_path / "validation_real.csv.gz", index=False)
    with pytest.raises(ValueError, match="validation timestamps, days or conditions"):
        load_development(tmp_path)
