import math

import pytest

from voltguard.benchmark import add_balanced_accuracy, candidate_models, choose_on_validation, target_status


def test_balanced_accuracy_is_not_majority_accuracy():
    scores = add_balanced_accuracy({"accuracy": 0.97, "fault_recall": 0.0,
                                    "normal_row_false_alarm_rate": 0.0})
    assert scores["balanced_accuracy"] == 0.5
    scores = add_balanced_accuracy({"fault_recall": 0.55, "normal_row_false_alarm_rate": 0.02})
    assert math.isclose(scores["balanced_accuracy"], 0.765)


def test_selection_uses_validation_not_target_band():
    rows = [{"split": "Validation", "model": "A", "balanced_accuracy": 0.76},
            {"split": "Validation", "model": "B", "balanced_accuracy": 0.82}]
    assert choose_on_validation(rows) == "B"
    assert target_status(0.748) == "below 75%"
    assert target_status(0.75) == target_status(0.80)
    assert target_status(0.801) == "above 80%"
    with pytest.raises(ValueError, match="validation results only"):
        choose_on_validation(rows + [{"split": "Test", "model": "C", "balanced_accuracy": 1.0}])


def test_candidates_use_independent_imputation():
    models = candidate_models()
    assert len(models) == 6
    assert all(p.steps[0][0] == "simpleimputer" for p in models.values())
    assert len({id(p.steps[0][1]) for p in models.values()}) == len(models)


def test_published_benchmark_matches_confusion_counts():
    import pandas as pd
    from voltguard.detector import ROOT

    rows = pd.read_csv(ROOT / "evidence/binary_model_benchmark.csv")
    assert rows.loc[rows.selected_on_march_validation, "model"].item() == "Extra Trees"
    for row in rows.itertuples():
        balanced = (row.tn / (row.tn + row.fp) + row.tp / (row.tp + row.fn)) / 2
        assert math.isclose(row.test_balanced_accuracy, balanced)
        assert math.isclose(row.test_accuracy, (row.tp + row.tn) / (row.tn + row.fp + row.fn + row.tp))


def test_dashboard_displays_primary_benchmark_score():
    from streamlit.testing.v1 import AppTest
    from voltguard.detector import ROOT

    view = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not view.exception
    assert any("March selected Extra Trees" in m.value and "91.40%" in m.value for m in view.markdown)
    assert any("demo still uses Random Forest" in c.value for c in view.caption)
