import pandas as pd
import pytest

from research.preprocess import CLASSES
from research.real_balanced_data import balance_train, split_whole_days


def test_holdout_uses_whole_fault_days_and_exposes_rare_uniform_limit():
    rows = []
    for i, label in enumerate(CLASSES[1:]):
        for j in range(2 if label == "Uniform shading" else 5):
            day = f"2022-02-{i*7+j+1:02d}"
            rows += [{"day": day, "y": label}, {"day": day, "y": "Normal"}]
    frame = split_whole_days(pd.DataFrame(rows))
    assert frame.groupby("day").split.nunique().eq(1).all()
    assert set(frame.loc[frame.split.eq("test"), "y"]) == set(CLASSES)
    assert set(frame.loc[frame.split.eq("train"), "y"]) == set(CLASSES)
    assert "Uniform shading" not in set(frame.loc[frame.split.eq("validation"), "y"])


def test_weights_equal_class_mass_without_copying_and_sample_uses_real_ids():
    raw = pd.DataFrame({"y": [label for i, label in enumerate(CLASSES) for _ in range(i + 2)],
                        "split": "train"})
    data, sample = balance_train(raw)
    assert data.index.equals(raw.index)
    assert data.groupby("y").sample_weight.sum().round(10).nunique() == 1
    assert (sample.y.value_counts() == 2).all()
    assert sample.index.is_unique and set(sample.index).issubset(raw.index)
    assert "sample_weight" not in sample


def test_refuses_to_balance_validation_or_test_rows():
    part = pd.DataFrame({"y": CLASSES, "split": ["train", "train", "validation", "test"]})
    with pytest.raises(ValueError, match="training rows only"):
        balance_train(part)
