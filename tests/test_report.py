import pandas as pd

from macroquant.report import markdown_table, research_status


def strict_evidence(tmp_path, data_pass):
    (tmp_path / "data" / "manifests").mkdir(parents=True)
    pd.DataFrame({
        "series": ["COMMON_STREAM"], "year": [2025],
        "common_coverage_pass_80pct": [data_pass],
        "decision_availability_pass_90pct": [data_pass],
    }).to_csv(tmp_path / "data" / "manifests" / "data_audit_pit.csv", index=False)
    run = tmp_path / "runs" / "pit_test"
    (run / "states").mkdir(parents=True)
    (run / "metrics").mkdir()
    pd.DataFrame({"state_kind": ["hmm"] * 13, "status": ["success"] * 13}).to_csv(run / "states" / "fit_summary.csv", index=False)
    pd.DataFrame({
        "split": ["historical_oos"], "candidate": ["M8"], "baseline": ["M4"],
        "target": ["y30"], "horizon": [5], "sample": ["all_valid_paired"],
        "effect": [1.0], "ci_lower": [0.1],
    }).to_csv(run / "metrics" / "paired_tests.csv", index=False)
    pd.DataFrame({
        "split": ["historical_oos"], "model": ["M8"], "cost_bp": [5],
        "cash_opportunity_cost": [False], "total_return": [0.1],
    }).to_csv(run / "metrics" / "trade_metrics.csv", index=False)
    pd.DataFrame({
        "split": ["historical_oos"] * 2, "candidate": ["M8"] * 2,
        "baseline": ["M4", "M7"], "effect": [0.001, 0.001], "ci_lower": [0.0001, 0.0001],
    }).to_csv(run / "metrics" / "paired_trade_tests.csv", index=False)


def test_markdown_table_supports_empty_or_missing_report_columns():
    text = markdown_table(pd.DataFrame({"state": [0]}), ["external_series", "state", "ci_lower"])
    assert "| external_series | state | ci_lower |" in text
    assert "| NaN | 0 | NaN |" in text
    assert markdown_table(pd.DataFrame(), ["state"]) == "无可用结果。"


def test_pit_incomplete_blocks_strict_evidence(tmp_path, monkeypatch):
    strict_evidence(tmp_path, False)
    monkeypatch.setattr("macroquant.report.ROOT", tmp_path)
    result = research_status("pit_test")
    assert result["DATA"] == "PIT_INCOMPLETE"
    assert result["PREDICTIVE_EVIDENCE"] == "NOT_ESTABLISHED"
    assert result["TRADABLE_CANDIDATE"] == "NOT_ESTABLISHED"


def test_complete_pit_can_support_preregistered_evidence(tmp_path, monkeypatch):
    strict_evidence(tmp_path, True)
    monkeypatch.setattr("macroquant.report.ROOT", tmp_path)
    result = research_status("pit_test")
    assert result["DATA"] == "DATA_PASS"
    assert result["PREDICTIVE_EVIDENCE"] == "SUPPORTED"
    assert result["TRADABLE_CANDIDATE"] == "SUPPORTED_PAPER_ONLY"
