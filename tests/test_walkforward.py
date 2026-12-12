import pandas as pd

from macroquant.metrics import forecast_metrics
from macroquant.walkforward import prediction_model_groups


def test_state_failures_do_not_block_unrelated_model_families():
    groups = prediction_model_groups(5)
    assert ["M0", "M1", "M2", "M3", "M4", "M9"] in groups
    assert ["M5", "M7"] in groups
    assert ["M6", "M8", "M10"] in groups
    assert ["M11"] in groups
    assert ["M12"] in groups
    models = [model for group in groups for model in group if "_K" not in model]
    assert sorted(models, key=lambda model: int(model[1:])) == [f"M{i}" for i in range(13)]


def test_nonprimary_horizons_keep_baseline_without_hmm():
    assert prediction_model_groups(1) == [["M0", "M1", "M2", "M4", "M9"], ["M8"]]
    assert prediction_model_groups(10) == [["M0", "M1", "M2", "M4", "M9"], ["M8"]]
    assert prediction_model_groups(20) == [["M0", "M1", "M2", "M4", "M9"], ["M8"]]


def test_missing_m1_is_explicit_not_empty_metric_warnings():
    date = pd.Timestamp("2017-01-03")
    predictions = pd.DataFrame({"split": ["historical_oos"], "target": ["y30"], "horizon": [1], "model": ["M2"], "decision_date": [date], "prediction": [1.0], "actual": [0.5]})
    labels = pd.DataFrame({"target": ["y30"], "horizon": [1], "decision_date": [date], "exit_date": [pd.Timestamp("2017-01-05")], "eligible": [True]})
    result = forecast_metrics(predictions, labels)
    assert (result["status"] == "MISSING_M1_BASELINE").all()
    assert (result["n"] == 0).all()
