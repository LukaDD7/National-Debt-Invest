import json

import pandas as pd
import pytest

from macroquant.audit import verify_alfred_verifications, verify_nav_ledger
from macroquant.backtest import simulate_strategy
from macroquant.quality import etf_return_table


def test_independent_nav_arithmetic_and_tamper_detection(tmp_path, monkeypatch):
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    frame = pd.DataFrame({"Open": [100.0, 100.0, 102.0], "Close": [100.0, 100.0, 102.0], "High": [101.0, 101.0, 103.0], "Low": [99.0, 99.0, 101.0], "Adj Close": [100.0, 100.0, 102.0], "Volume": [1000] * 3, "Dividends": [0.0] * 3, "Stock Splits": [0.0] * 3}, index=dates)
    frame["distribution"] = 0.0
    frame["open_gross_return"] = frame["Open"].div(frame["Open"].shift(1))
    frame["close_log_return"] = 0.0
    cycles = pd.DataFrame([{"decision_date": dates[0], "entry_date": dates[1], "exit_date": dates[2]}])
    daily, _, _ = simulate_strategy(cycles, {dates[0]: {"target": 1}}, frame, 0.0005, "M8", "historical_oos")
    directory = tmp_path / "runs" / "proxy_test" / "backtest"
    directory.mkdir(parents=True)
    daily.to_parquet(directory / "daily_nav.parquet", index=False)
    monkeypatch.setattr("macroquant.audit.ROOT", tmp_path)
    monkeypatch.setattr("macroquant.availability.load_raw_frames", lambda track: ({}, {"tlt": frame}))
    result = verify_nav_ledger("proxy_test")
    assert result["days"] == 2 and result["max_nav_absolute_error"] == 0
    daily.loc[daily.index[-1], "fee"] += 0.01
    daily.to_parquet(directory / "daily_nav.parquet", index=False)
    with pytest.raises(AssertionError, match="Independent NAV arithmetic"):
        verify_nav_ledger("proxy_test")


def test_alfred_independent_verification_values_and_dates(tmp_path, monkeypatch):
    directory = tmp_path / "raw" / "TEST"
    directory.mkdir(parents=True)
    observation = {"date": "2020-01-02", "value": "4.5", "realtime_start": "2020-01-03", "realtime_end": "2020-01-04"}
    (directory / "page_000000.json").write_text(json.dumps({"observations": [observation]}))
    verification = tmp_path / "raw" / "verification.json"
    verification.write_text(json.dumps([{"observation_date": "2020-01-02", "first_nonmissing": observation}]))
    record = {"TEST": {"track": "pit", "raw_path": "raw/TEST", "verification_path": "raw/verification.json"}}
    monkeypatch.setattr("macroquant.audit.ROOT", tmp_path)
    monkeypatch.setattr("macroquant.audit.active_manifest", lambda track: record)
    result = verify_alfred_verifications("pit")
    assert len(result) == 1 and result[0]["value_match"] and result[0]["realtime_start_match"]
    verification.write_text(json.dumps([{"observation_date": "2020-01-02", "first_nonmissing": {**observation, "value": "4.6"}}]))
    result = verify_alfred_verifications("pit")
    assert not result[0]["value_match"]
