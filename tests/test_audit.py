import json

import pandas as pd
import pytest

from macroquant.audit import find_secret_leaks, successful_main_hmm_fold, verify_alfred_verifications, verify_nav_ledger, write_alfred_verification_audit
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


def test_real_hmm_audit_uses_actual_successful_fold_without_selecting_results(tmp_path, monkeypatch):
    run = tmp_path / "runs" / "pit_test" / "states"
    run.mkdir(parents=True)
    pd.DataFrame({"fold": [2014, 2017, 2018], "state_kind": ["hmm"] * 3, "status": ["success", "failed", "success"]}).to_csv(run / "fit_summary.csv", index=False)
    monkeypatch.setattr("macroquant.audit.ROOT", tmp_path)
    assert successful_main_hmm_fold("pit_test") == 2014
    pd.DataFrame({"fold": [2014], "state_kind": ["hmm"], "status": ["failed"]}).to_csv(run / "fit_summary.csv", index=False)
    assert successful_main_hmm_fold("pit_test") is None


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
    assert result[0]["status"] == "MISMATCH"


def test_alfred_distinguishes_missing_and_excluded_backfill(tmp_path, monkeypatch):
    directory = tmp_path / "raw" / "TEST"
    directory.mkdir(parents=True)
    other = {"date": "2020-01-03", "value": "4.5", "realtime_start": "2020-01-06", "realtime_end": "2020-01-07"}
    (directory / "page_000000.json").write_text(json.dumps({"observations": [other]}))
    verification = tmp_path / "raw" / "verification.json"
    verification.write_text(json.dumps([{"observation_date": "2020-01-02", "first_nonmissing": None}]))
    record = {"TEST": {"track": "pit", "raw_path": "raw/TEST", "verification_path": "raw/verification.json"}}
    monkeypatch.setattr("macroquant.audit.ROOT", tmp_path)
    monkeypatch.setattr("macroquant.audit.active_manifest", lambda track: record)
    assert verify_alfred_verifications("pit")[0]["status"] == "BOTH_MISSING"
    backfill = {"date": "2020-01-02", "value": "4.5", "realtime_start": "2020-02-01", "realtime_end": "2020-02-02"}
    verification.write_text(json.dumps([{"observation_date": "2020-01-02", "first_nonmissing": backfill}]))
    assert verify_alfred_verifications("pit")[0]["status"] == "BACKFILL_NOT_IN_OUTPUT4_EXCLUDED_OVER_14D"
    backfill["realtime_start"] = "2020-01-03"
    verification.write_text(json.dumps([{"observation_date": "2020-01-02", "first_nonmissing": backfill}]))
    assert verify_alfred_verifications("pit")[0]["status"] == "MISSING_INITIAL_WITHIN_ALLOWED_DELAY"


def test_alfred_audit_persists_classifications_and_blocking_count(tmp_path, monkeypatch):
    checks = [
        {"source_id": "A", "status": "MATCH"},
        {"source_id": "A", "status": "BOTH_MISSING"},
        {"source_id": "B", "status": "MISMATCH"},
    ]
    monkeypatch.setattr("macroquant.audit.ROOT", tmp_path)
    monkeypatch.setattr("macroquant.audit.verify_alfred_verifications", lambda track: checks)
    result = write_alfred_verification_audit()
    assert result["check_count"] == 3
    assert result["mismatch_count"] == 1
    assert result["blocking_checks"] == [checks[2]]
    assert result["status_counts"] == {"BOTH_MISSING": 1, "MATCH": 1, "MISMATCH": 1}
    saved = json.loads((tmp_path / "data" / "manifests" / "alfred_verification_audit.json").read_text())
    assert saved["status_counts"] == result["status_counts"]


def test_secret_scan_reports_matching_text_file(tmp_path, monkeypatch):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "leak.py").write_text("value = 'unit-test-secret'\n")
    monkeypatch.setattr("macroquant.audit.ROOT", tmp_path)
    monkeypatch.setenv("FRED_API_KEY", "unit-test-secret")
    assert find_secret_leaks("proxy_test") == ["src/leak.py"]


def test_secret_scan_detects_unredacted_url_without_environment(tmp_path, monkeypatch):
    (tmp_path / "data" / "manifests").mkdir(parents=True)
    path = tmp_path / "data" / "manifests" / "sources.jsonl"
    path.write_text("https://example.test/?api_key=unit-test-secret\n")
    monkeypatch.setattr("macroquant.audit.ROOT", tmp_path)
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    assert find_secret_leaks("proxy_test") == ["data/manifests/sources.jsonl"]
    path.write_text("https://example.test/?api_key=[REDACTED]\n")
    assert find_secret_leaks("proxy_test") == []
