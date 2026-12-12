from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .calendar import nyse_sessions
from .download import ROOT


def read_fred_csv(path: Path, series_id: str, internal_name: str) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str)
    date_column = "observation_date" if "observation_date" in frame else "DATE"
    if list(frame.columns) != [date_column, series_id]:
        raise ValueError(f"Unexpected FRED columns: {frame.columns.tolist()}")
    duplicated = frame.duplicated([date_column], keep=False)
    if duplicated.any():
        groups = frame.loc[duplicated].groupby(date_column)[series_id].nunique(dropna=False)
        if (groups > 1).any():
            raise ValueError(f"Conflicting duplicate observations in {series_id}")
        frame = frame.drop_duplicates([date_column])
    raw = frame[series_id].replace({".": np.nan, "": np.nan})
    values = pd.to_numeric(raw, errors="raise")
    result = pd.DataFrame({
        "observation_date": pd.to_datetime(frame[date_column]),
        "value": values.astype(float),
        "source_id": series_id,
        "series": internal_name,
    }).sort_values("observation_date")
    if not result["observation_date"].is_monotonic_increasing:
        raise ValueError(f"Unsorted dates in {series_id}")
    return result.reset_index(drop=True)


def read_alfred_initial(directory: Path, series_id: str, internal_name: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for path in sorted(directory.rglob("page_*.json")):
        rows.extend(json.loads(path.read_text()).get("observations", []))
    if not rows:
        raise ValueError(f"No ALFRED observations for {series_id}")
    frame = pd.DataFrame(rows)
    frame["value"] = frame["value"].replace({".": np.nan, "": np.nan})
    frame = frame.dropna(subset=["value"])
    frame["value"] = pd.to_numeric(frame["value"], errors="raise")
    frame["observation_date"] = pd.to_datetime(frame["date"])
    frame["realtime_start"] = pd.to_datetime(frame["realtime_start"])
    frame = frame.sort_values(["observation_date", "realtime_start"])
    frame = frame.drop_duplicates("observation_date", keep="first")
    return frame[["observation_date", "value", "realtime_start", "realtime_end"]].assign(
        source_id=series_id, series=internal_name
    ).reset_index(drop=True)


def read_yahoo(record: dict[str, Any], ticker: str) -> pd.DataFrame:
    parquet = record.get("parquet_path")
    if parquet:
        frame = pd.read_parquet(ROOT / parquet)
    else:
        frame = pd.read_csv(ROOT / record["raw_path"], index_col=0)
        frame.index = pd.to_datetime(frame.index, utc=True)
    index = pd.DatetimeIndex(frame.index)
    if index.tz is not None:
        index = index.tz_convert("America/New_York")
    frame.index = index.normalize().tz_localize(None)
    frame.index.name = "date"
    if not frame.index.is_unique:
        raise ValueError(f"Duplicate Yahoo sessions for {ticker}")
    return frame.sort_index()


def etf_structural_anomalies(frame: pd.DataFrame, ticker: str) -> pd.DataFrame:
    required = ["Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits"]
    missing_columns = sorted(set(required) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Missing {ticker} columns: {missing_columns}")
    distribution = frame["Dividends"].fillna(0) + frame.get("Capital Gains", 0)
    tests = {
        "missing_open": frame["Open"].isna(),
        "zero_volume": frame["Volume"].fillna(0) == 0,
        "nonpositive_ohlc": (frame[["Open", "High", "Low", "Close"]] <= 0).any(axis=1),
        "high_below_low": frame["High"] < frame["Low"],
        "open_outside_range": (frame["Open"] > frame["High"]) | (frame["Open"] < frame["Low"]),
        "close_outside_range": (frame["Close"] > frame["High"]) | (frame["Close"] < frame["Low"]),
        "negative_volume": frame["Volume"] < 0,
        "negative_distribution": distribution < 0,
        "nonzero_split": frame["Stock Splits"].fillna(0) != 0,
    }
    records = []
    for reason, mask in tests.items():
        for date in frame.index[mask.fillna(False)]:
            records.append({"ticker": ticker, "date": date, "reason": reason})
    return pd.DataFrame(records, columns=["ticker", "date", "reason"])


@dataclass(frozen=True)
class HistoricalReturnWindow:
    values: pd.Series
    expected_dates: pd.DatetimeIndex
    valid: bool
    invalid_reason: str | None

    @property
    def start_date(self) -> pd.Timestamp:
        return self.expected_dates[0] if len(self.expected_dates) else pd.NaT

    @property
    def end_date(self) -> pd.Timestamp:
        return self.expected_dates[-1] if len(self.expected_dates) else pd.NaT

    @property
    def observation_count(self) -> int:
        return int(self.values.notna().sum())

    @property
    def input_max_source_date(self) -> pd.Timestamp:
        observed = self.values.index[self.values.notna()]
        return observed.max() if len(observed) else pd.NaT


def historical_return_window(
    returns: pd.DataFrame,
    decision_date: pd.Timestamp,
    window: int,
    sessions: pd.DatetimeIndex | None = None,
) -> HistoricalReturnWindow:
    decision_date = pd.Timestamp(decision_date)
    sessions = nyse_sessions() if sessions is None else pd.DatetimeIndex(sessions)
    empty = pd.Series(dtype=float, name="close_log_return")
    if window < 1 or decision_date not in sessions:
        return HistoricalReturnWindow(empty, pd.DatetimeIndex([]), False, "invalid_decision_or_window")
    position = sessions.get_loc(decision_date)
    if not isinstance(position, (int, np.integer)):
        raise ValueError("Decision sessions must be unique")
    if position < window - 1:
        return HistoricalReturnWindow(empty, pd.DatetimeIndex([]), False, "insufficient_session_history")
    expected_dates = sessions[position - window + 1:position + 1]
    values = returns["close_log_return"].reindex(expected_dates)
    valid = (
        len(values) == window
        and values.index.max() == decision_date
        and bool((values.index <= decision_date).all())
        and bool(values.notna().all())
    )
    reason = None if valid else "missing_return_observations"
    return HistoricalReturnWindow(values, expected_dates, valid, reason)


def etf_return_table(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    index = pd.DatetimeIndex(result.index)
    if index.tz is not None:
        index = index.tz_convert("America/New_York")
    result.index = index.normalize().tz_localize(None)
    frame = result
    distributions = frame["Dividends"].fillna(0) + frame.get("Capital Gains", 0)
    if hasattr(distributions, "columns"):
        distributions = distributions.iloc[:, 0]
    result["distribution"] = distributions.fillna(0)
    result["close_gross_return"] = (frame["Close"] + result["distribution"]) / frame["Close"].shift(1)
    result["open_gross_return"] = (frame["Open"] + result["distribution"]) / frame["Open"].shift(1)
    result["close_log_return"] = np.log(result["close_gross_return"])
    result["adj_close_return"] = frame["Adj Close"].pct_change(fill_method=None)
    result["adj_minus_total_return"] = result["adj_close_return"] - (result["close_gross_return"] - 1)
    sessions = nyse_sessions()
    return result.reindex(sessions[(sessions >= frame.index.min()) & (sessions <= frame.index.max())])


def adjusted_close_reconciliation(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    records = []
    for ticker, frame in frames.items():
        returns = etf_return_table(frame)
        for date, row in returns.iterrows():
            difference = row["adj_minus_total_return"]
            if pd.notna(difference) and abs(difference) > 0.001:
                records.append({
                    "ticker": ticker.upper(), "date": date,
                    "adjusted_close_return": row["adj_close_return"],
                    "close_total_return": row["close_gross_return"] - 1,
                    "absolute_difference": abs(difference), "threshold": 0.001,
                    "status": "REVIEW_REQUIRED",
                })
    return pd.DataFrame(records, columns=["ticker", "date", "adjusted_close_return", "close_total_return", "absolute_difference", "threshold", "status"])


def annual_coverage(frame: pd.DataFrame, ticker: str) -> pd.DataFrame:
    sessions = nyse_sessions()
    records = []
    for year in range(2005, 2027):
        expected = sessions[(sessions.year == year) & (sessions >= frame.index.min()) & (sessions <= frame.index.max())]
        if not len(expected):
            continue
        actual = frame.index.intersection(expected)
        records.append({
            "series": ticker, "year": year, "expected_sessions": len(expected), "nonmissing": len(actual),
            "coverage": len(actual) / len(expected), "missing_sessions": len(expected.difference(actual)),
        })
    return pd.DataFrame(records)
