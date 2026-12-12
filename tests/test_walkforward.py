import json
import time

import pandas as pd

from macroquant.metrics import forecast_metrics
from macroquant.state_analysis import record_absent_hmm_analysis
from macroquant.walkforward import finalize_no_prediction_run, prediction_model_groups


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


def test_absent_main_hmm_has_explicit_analysis_outputs(tmp_path, monkeypatch):
    run = tmp_path / "runs" / "pit_test"
    for directory in ["states", "metrics"]:
        (run / directory).mkdir(parents=True)
    monkeypatch.setattr("macroquant.state_analysis.ROOT", tmp_path)
    record_absent_hmm_analysis("pit_test")
    assert pd.read_parquet(run / "states" / "state_probabilities.parquet").empty
    assert pd.read_csv(run / "metrics" / "conditional_transmission.csv").iloc[0]["status"] == "NO_VALID_MAIN_HMM"
    assert pd.read_csv(run / "metrics" / "state_semantics.csv").iloc[0]["status"] == "INCONCLUSIVE"


def test_no_valid_samples_is_a_structured_terminal_result(tmp_path, monkeypatch):
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "base.yaml").write_text("{}\n")
    (tmp_path / "config" / "series.yaml").write_text("{}\n")
    processed = tmp_path / "data" / "processed" / "proxy_lag10"
    processed.mkdir(parents=True)
    (processed / "input_manifest.json").write_text("{}\n")
    run = tmp_path / "runs" / "proxy_lag10_test"
    for directory in ["predictions", "states", "logs"]:
        (run / directory).mkdir(parents=True)
    monkeypatch.setattr("macroquant.walkforward.ROOT", tmp_path)
    monkeypatch.setattr("macroquant.pipeline.ROOT", tmp_path)
    result = finalize_no_prediction_run(
        "proxy_lag10_test", time.monotonic(),
        [{"fold": 2014, "state_kind": "hmm", "status": "success"}],
        [{"fold": 2014, "model": "M0", "status": "failed"}],
    )
    assert result == "proxy_lag10_test"
    assert pd.read_parquet(run / "predictions" / "predictions.parquet").empty
    frozen = json.loads((run / "predictions" / "model_selection.json").read_text())
    assert frozen["selection"] == {}
    assert json.loads((run / "execution_status.json").read_text())["status"] == "NO_VALID_SAMPLES"
