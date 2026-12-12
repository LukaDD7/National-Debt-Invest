import numpy as np
import pandas as pd
import pytest

from macroquant.calendar import availability_after_sessions, nyse_sessions
from macroquant.quality import adjusted_close_reconciliation, etf_return_table, etf_structural_anomalies, read_fred_csv


def test_xnys_holiday_and_index_not_dropna():
    sessions = nyse_sessions("2024-12-20", "2025-01-05")
    assert pd.Timestamp("2024-12-25") not in sessions
    assert pd.Timestamp("2025-01-01") not in sessions
    reduced = sessions[sessions != pd.Timestamp("2024-12-26")]
    assert sessions[3] != reduced[3]


def test_dst_uses_new_york_session_date():
    sessions = nyse_sessions("2024-03-08", "2024-03-12")
    available = availability_after_sessions(pd.Series([pd.Timestamp("2024-03-08")]), 1, sessions)
    assert available.iloc[0] == pd.Timestamp("2024-03-11")


def test_early_close_is_official_session():
    import exchange_calendars as xcals
    calendar = xcals.get_calendar("XNYS", start="2004-12-01", end="2026-12-31")
    early = pd.Timestamp("2024-11-29")
    assert calendar.session_close(early) == pd.Timestamp("2024-11-29 18:00", tz="UTC")


def test_fred_missing_duplicate_and_conflict(tmp_path):
    path = tmp_path / "TEST.csv"
    path.write_text("DATE,TEST\n2020-01-01,4.5\n2020-01-02,.\n2020-01-02,.\n")
    frame = read_fred_csv(path, "TEST", "test")
    assert len(frame) == 2 and np.isnan(frame.loc[1, "value"])
    path.write_text("DATE,TEST\n2020-01-01,4.5\n2020-01-01,4.6\n")
    with pytest.raises(ValueError, match="Conflicting"):
        read_fred_csv(path, "TEST", "test")


def test_negative_oil_and_bp_units(tmp_path):
    path = tmp_path / "TEST.csv"
    path.write_text("DATE,TEST\n2020-04-20,-36.98\n2020-04-21,4.5\n")
    frame = read_fred_csv(path, "TEST", "test")
    assert frame.loc[0, "value"] == -36.98
    assert 100 * (frame.loc[1, "value"] - 0) == 450


def yahoo_frame(opens=(100.0, 99.0), dividends=(0.0, 1.0)):
    index = pd.DatetimeIndex(["2024-01-02", "2024-01-03"]).tz_localize("America/New_York")
    values = np.asarray(opens)
    return pd.DataFrame({
        "Open": values, "High": values + 1, "Low": values - 1, "Close": values,
        "Adj Close": values, "Volume": 1000, "Dividends": dividends, "Stock Splits": 0,
    }, index=index)


def test_adjusted_close_difference_over_10bp_is_flagged():
    frame = yahoo_frame(dividends=(0.0, 0.0))
    frame["Adj Close"] = [100.0, 100.0]
    flagged = adjusted_close_reconciliation({"tlt": frame})
    assert len(flagged) == 1
    assert flagged.iloc[0]["status"] == "REVIEW_REQUIRED"


def test_explicit_distribution_correction_preserves_raw_frame(monkeypatch):
    from macroquant.distribution_audit import apply_tlt_distribution_corrections
    frame = yahoo_frame(dividends=(0.0, 0.0))
    corrections = pd.DataFrame({"ticker": ["TLT"], "ex_date": [pd.Timestamp("2024-01-03")], "distribution": [0.260565]})
    monkeypatch.setattr("macroquant.distribution_audit.tlt_distribution_corrections", lambda: corrections)
    corrected = apply_tlt_distribution_corrections(frame)
    assert corrected.loc[corrected.index[1], "Dividends"] == 0.260565
    assert frame.loc[frame.index[1], "Dividends"] == 0


def test_distribution_belongs_to_previous_open_holder():
    result = etf_return_table(yahoo_frame())
    assert result.loc[pd.Timestamp("2024-01-03"), "open_gross_return"] == pytest.approx(1.0)


def test_split_and_structure_anomalies():
    frame = yahoo_frame()
    frame.loc[frame.index[0], "Stock Splits"] = 2
    reasons = etf_structural_anomalies(frame, "TLT")["reason"].tolist()
    assert "nonzero_split" in reasons
    frame.loc[frame.index[0], "Volume"] = 0
    assert "zero_volume" in etf_structural_anomalies(frame, "TLT")["reason"].tolist()
