import json

import numpy as np
import pandas as pd
import pytest

import macroquant.features as features_module
from macroquant.backtest import cycles_for_split, momentum_signal, simulate_strategy
from macroquant.calendar import nyse_sessions
from macroquant.features import build_decision_features, macro_columns
from macroquant.models import SupervisedModel
from macroquant.quality import etf_return_table
from macroquant.walkforward import process_prediction_task


def market_frame(sessions):
    close = 100 * np.exp(np.arange(len(sessions)) * 0.0001)
    return pd.DataFrame({
        "Open": close,
        "High": close + 1,
        "Low": close - 1,
        "Close": close,
        "Adj Close": close,
        "Volume": 1000,
        "Dividends": 0.0,
        "Stock Splits": 0,
    }, index=sessions)


def stream_frame(sessions):
    from macroquant.download import load_config

    frame = pd.DataFrame({
        "observation_date": sessions,
        "first_emitted_on": sessions,
        "sequence_id": 0,
        "sequence_position": np.arange(len(sessions)),
        "y2": 2.0,
        "y10": 3.0,
        "y30": 4.0,
        "real10": 1.0,
        "bei5": 2.0,
        "wti": 50.0,
        "brent": 52.0,
    })
    for column in load_config("series")["emission_columns"] + ["dy10", "dy30"]:
        frame[column] = 0.01
    return frame


def single_date_features(stream, market, decision, monkeypatch):
    monkeypatch.setattr(features_module, "nyse_sessions", lambda *args: pd.DatetimeIndex([decision]))
    return build_decision_features(stream, market).iloc[0]


def test_real_date_counterexample_detects_legacy_momentum_offset():
    sessions = nyse_sessions()
    market_sessions = sessions[sessions >= pd.Timestamp("2005-01-03")]
    returns = pd.DataFrame(
        {"close_log_return": np.arange(1, len(market_sessions) + 1, dtype=float)},
        index=market_sessions,
    )
    decision = pd.Timestamp("2017-01-03")
    position = sessions.get_loc(decision)
    legacy = returns["close_log_return"].iloc[position - 19:position + 1]
    expected_dates = sessions[position - 19:position + 1]
    assert legacy.index.min() == pd.Timestamp("2017-01-06")
    assert legacy.index.max() == pd.Timestamp("2017-02-03")
    assert expected_dates.min() == pd.Timestamp("2016-12-05")
    assert expected_dates.max() == decision
    assert (legacy.index > decision).all()
    expected = returns["close_log_return"].reindex(expected_dates).sum()
    assert momentum_signal(returns, decision) == pytest.approx(expected)
    assert momentum_signal(returns, decision) != pytest.approx(legacy.sum())
    legacy5 = returns["close_log_return"].iloc[position - 4:position + 1]
    assert legacy5.index.min() == pd.Timestamp("2017-01-30")
    assert legacy5.index.max() == pd.Timestamp("2017-02-03")
    assert (legacy5.index > decision).all()


def test_real_date_feature_windows_and_source_audit(monkeypatch):
    sessions = nyse_sessions("2016-11-01", "2017-02-03")
    decision = pd.Timestamp("2017-01-03")
    stream = stream_frame(pd.DatetimeIndex([decision]))
    result = single_date_features(stream, market_frame(sessions), decision, monkeypatch)
    assert result["tlt_ret5_window_start"] == pd.Timestamp("2016-12-27")
    assert result["tlt_ret5_window_end"] == decision
    assert result["tlt_ret5_observation_count"] == 5
    assert result["tlt_vol20_window_start"] == pd.Timestamp("2016-12-05")
    assert result["tlt_vol20_observation_count"] == 20
    assert result["etf_input_max_source_date"] == decision
    assert result["macro_input_max_available_date"] == decision
    assert result["hmm_input_max_available_date"] == decision
    expected = etf_return_table(market_frame(sessions))["close_log_return"].reindex(
        nyse_sessions("2016-12-27", decision)
    )
    assert result["tlt_ret5"] == pytest.approx(expected.sum())


def test_etf_availability_is_recorded_without_macro_visibility(monkeypatch):
    sessions = nyse_sessions("2016-11-01", "2017-02-03")
    decision = pd.Timestamp("2017-01-03")
    stream = stream_frame(pd.DatetimeIndex([decision]))
    stream["first_emitted_on"] = pd.Timestamp("2017-01-04")
    result = single_date_features(stream, market_frame(sessions), decision, monkeypatch)
    assert not result["feature_valid"]
    assert pd.isna(result["macro_input_max_available_date"])
    assert pd.isna(result["hmm_input_max_available_date"])
    assert result["etf_input_max_source_date"] == decision
    assert result["feature_max_available_date"] == decision
    assert result["tlt_ret5_observation_count"] == 5


def test_future_mutation_invariance_for_features_momentum_and_fixed_model(monkeypatch):
    sessions = nyse_sessions("2016-11-01", "2017-02-03")
    decision_dates = nyse_sessions("2016-12-19", "2017-01-03")
    stream = stream_frame(decision_dates)
    market = market_frame(sessions)
    monkeypatch.setattr(features_module, "nyse_sessions", lambda *args: decision_dates)
    original = build_decision_features(stream, market)
    train = original[original["feature_valid"]]
    model = SupervisedModel("M4", 1.0).fit(train, np.arange(len(train), dtype=float))
    changed = market.copy()
    changed.loc[changed.index > decision_dates[-1], ["Open", "High", "Low", "Close", "Adj Close"]] = 1e12
    mutated = build_decision_features(stream, changed)
    columns = ["tlt_ret5", "tlt_vol20"] + macro_columns()
    pd.testing.assert_frame_equal(original[columns], mutated[columns], check_exact=True)
    valid = original["feature_valid"]
    np.testing.assert_array_equal(model.predict(original[valid]), model.predict(mutated[valid]))
    original_returns = etf_return_table(market)
    changed_returns = etf_return_table(changed)
    for date in decision_dates:
        assert momentum_signal(original_returns, date) == momentum_signal(changed_returns, date)


def test_prefix_equivalence_for_decision_features(monkeypatch):
    sessions = nyse_sessions("2016-11-01", "2017-02-03")
    decision = pd.Timestamp("2017-01-03")
    stream = stream_frame(pd.DatetimeIndex([decision]))
    market = market_frame(sessions)
    full = single_date_features(stream, market, decision, monkeypatch)
    prefix = single_date_features(stream, market.loc[:decision], decision, monkeypatch)
    for column in ["tlt_ret5", "tlt_vol20", "tlt_ret5_window_start", "tlt_vol20_window_start", "feature_max_available_date"]:
        assert full[column] == prefix[column]


def test_calendar_and_market_offset_invariance():
    full = nyse_sessions()
    decision = pd.Timestamp("2017-01-03")
    dates = nyse_sessions("2016-12-05", decision)
    values = pd.Series(np.linspace(-0.02, 0.03, len(dates)), index=dates)
    from macroquant.quality import historical_return_window

    left = historical_return_window(pd.DataFrame({"close_log_return": values}), decision, 20, full)
    shifted_calendar = full[full >= pd.Timestamp("2016-01-01")]
    right = historical_return_window(pd.DataFrame({"close_log_return": values}), decision, 20, shifted_calendar)
    earlier_dates = full[(full < dates[0])][-5:]
    extended_values = pd.concat([pd.Series(0.001, index=earlier_dates), values])
    shifted_market = historical_return_window(pd.DataFrame({"close_log_return": extended_values}), decision, 20, full)
    assert left.valid and right.valid and shifted_market.valid
    assert left.values.equals(right.values)
    assert left.values.equals(shifted_market.values)
    assert momentum_signal(pd.DataFrame({"close_log_return": values}), decision, full) == momentum_signal(pd.DataFrame({"close_log_return": extended_values}), decision, shifted_calendar)


def test_missing_session_invalidates_without_extending_window():
    sessions = nyse_sessions()
    decision = pd.Timestamp("2017-01-03")
    expected = sessions[sessions.get_loc(decision) - 19:sessions.get_loc(decision) + 1]
    values = pd.Series(0.001, index=expected).drop(expected[7])
    from macroquant.quality import historical_return_window

    result = historical_return_window(pd.DataFrame({"close_log_return": values}), decision, 20, sessions)
    assert not result.valid
    assert len(result.values) == 20
    assert result.observation_count == 19
    assert result.invalid_reason == "missing_return_observations"
    assert result.values.isna().sum() == 1
    assert momentum_signal(pd.DataFrame({"close_log_return": values}), decision, sessions) == 0.0


def test_independent_momentum_signal_positions_and_nav_from_raw_prices():
    market = market_frame(nyse_sessions("2016-10-03", "2017-02-03"))
    raw = market.loc[market.index >= pd.Timestamp("2016-12-01")].copy()
    raw.loc[pd.Timestamp("2017-01-17"), "Dividends"] = 0.25
    cycles = pd.DataFrame({
        "decision_date": pd.to_datetime(["2017-01-03", "2017-01-10"]),
        "entry_date": pd.to_datetime(["2017-01-04", "2017-01-11"]),
        "exit_date": pd.to_datetime(["2017-01-11", "2017-01-19"]),
    })
    returns = etf_return_table(raw)
    production_targets = {}
    for row in cycles.itertuples():
        signal = momentum_signal(returns, row.decision_date)
        production_targets[row.decision_date] = {"prediction": signal, "target": int(signal > 0)}
    production, _, _ = simulate_strategy(cycles, production_targets, returns, 0.0005, "MOM", "historical_oos")

    independent_targets = {}
    close_returns = np.log((raw["Close"] + raw["Dividends"]) / raw["Close"].shift(1))
    for decision in cycles["decision_date"]:
        expected_dates = nyse_sessions("2016-12-05", decision)[-20:]
        window = close_returns.reindex(expected_dates)
        assert len(window) == 20 and window.notna().all() and window.index.max() == decision
        independent_targets[decision] = int(window.sum() > 0)
    nav = 100000.0
    position = 0
    independent_nav = []
    entry_targets = {row.entry_date: independent_targets[row.decision_date] for row in cycles.itertuples()}
    for date in production["date"]:
        if position:
            previous_open = raw["Open"].shift(1).loc[date]
            nav *= (raw.at[date, "Open"] + raw.at[date, "Dividends"]) / previous_open
        if date in entry_targets:
            target = entry_targets[date]
        else:
            target = position
        if date == cycles["exit_date"].max():
            target = 0
        if target != position:
            nav = nav / 1.0005 if target else nav * 0.9995
        position = target
        independent_nav.append(nav)
    np.testing.assert_allclose(production["posttrade_nav"], independent_nav, rtol=0, atol=1e-8)


def test_prediction_generation_does_not_require_future_label_eligibility(tmp_path):
    decision_dates = pd.to_datetime(["2007-01-03", "2013-12-30", "2017-01-03", "2017-01-04"])
    features = pd.DataFrame({
        "decision_date": decision_dates,
        "feature_valid": True,
        "feature_max_available_date": decision_dates,
    })
    labels = pd.DataFrame({
        "decision_date": decision_dates,
        "target": "tlt",
        "horizon": 5,
        "entry_date": decision_dates + pd.Timedelta(days=1),
        "exit_date": pd.to_datetime(["2007-01-10", "2013-12-31", "2017-01-10", "2017-01-11"]),
        "label_available_date": pd.to_datetime(["2007-01-10", "2013-12-31", "2017-01-10", pd.NaT]),
        "label_value": [0.01, 0.02, 0.03, np.nan],
        "eligible": [True, True, True, False],
    })
    frames, diagnostics = process_prediction_task(features, labels, 2017, "historical_oos", "tlt", 5, ["M1"], None, {"models": tmp_path})
    assert len(frames) == 1
    assert len(frames[0]) == 2
    assert frames[0]["evaluation_eligible"].tolist() == [True, False]
    assert frames[0]["valid"].all()
    assert np.isnan(frames[0]["actual"].iloc[-1])
    assert diagnostics[0]["n_train"] == 2
    assert diagnostics[0]["n_scored"] == 1
    from macroquant.metrics import forecast_metrics
    metrics = forecast_metrics(frames[0], labels).iloc[0]
    assert metrics["n"] == 1
    assert metrics["n_predictions"] == 2
    assert metrics["coverage"] == pytest.approx(1.0)
    assert metrics["prediction_coverage"] == pytest.approx(1.0)


def test_p0_aggregation_includes_additional_run_ids(tmp_path, monkeypatch):
    from macroquant.p0_repair import collect_p0_results

    monkeypatch.setattr("macroquant.p0_repair.ROOT", tmp_path)
    directory = tmp_path / "runs" / "pit_additional"
    (directory / "metrics").mkdir(parents=True)
    (directory / "predictions").mkdir()
    pd.DataFrame([{
        "split": "historical_oos", "period": "ALL", "target": "tlt", "horizon": 5,
        "model": "M4", "n": 1, "RMSE": 0.01,
    }]).to_csv(directory / "metrics" / "forecast_metrics.csv", index=False)
    pd.DataFrame([{
        "split": "historical_oos", "model": "M4", "cost_bp": 5,
        "cash_opportunity_cost": False, "total_return": 0.01, "annual_returns": '{"2017": 0.01}',
    }]).to_csv(directory / "metrics" / "trade_metrics.csv", index=False)
    pd.DataFrame([{
        "split": "historical_oos", "target": "tlt", "horizon": 5, "model": "M4",
        "decision_date": pd.Timestamp("2017-01-03"), "prediction": 0.01, "actual": 0.02,
    }]).to_parquet(directory / "predictions" / "predictions.parquet", index=False)
    (directory / "predictions" / "model_selection.json").write_text('{"selection": {}}')
    collect_p0_results({}, ["pit_additional"])
    for name in ["p0_all_forecast_metrics.csv", "p0_before_after_trade_metrics.csv", "p0_prediction_coverage_comparison.csv"]:
        result = pd.read_csv(tmp_path / "reports" / name)
        assert result["run_id"].tolist() == ["pit_additional"]
        assert result["phase"].tolist() == ["P0_REPAIRED"]
