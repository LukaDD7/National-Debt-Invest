from __future__ import annotations

from functools import lru_cache

import exchange_calendars as xcals
import numpy as np
import pandas as pd


@lru_cache(maxsize=4)
def nyse_sessions(start: str = "2004-12-01", end: str = "2026-12-31") -> pd.DatetimeIndex:
    calendar = xcals.get_calendar("XNYS", start="2004-12-01", end="2026-12-31")
    sessions = calendar.sessions_in_range(pd.Timestamp(start), pd.Timestamp(end))
    index = pd.DatetimeIndex(sessions)
    if index.tz is not None:
        index = index.tz_convert(None)
    index = index.normalize()
    index.name = "date"
    return index


def first_session_after(date: pd.Timestamp, sessions: pd.DatetimeIndex | None = None) -> pd.Timestamp:
    sessions = sessions if sessions is not None else nyse_sessions()
    position = sessions.searchsorted(pd.Timestamp(date), side="right")
    if position >= len(sessions):
        return pd.NaT
    return sessions[position]


def session_on_or_after(date: pd.Timestamp, sessions: pd.DatetimeIndex | None = None) -> pd.Timestamp:
    sessions = sessions if sessions is not None else nyse_sessions()
    position = sessions.searchsorted(pd.Timestamp(date), side="left")
    if position >= len(sessions):
        return pd.NaT
    return sessions[position]


def availability_after_sessions(dates: pd.Series, lag: int, sessions: pd.DatetimeIndex | None = None) -> pd.Series:
    sessions = sessions if sessions is not None else nyse_sessions()
    positions = sessions.searchsorted(pd.DatetimeIndex(dates), side="right") + lag - 1
    values = np.full(len(dates), np.datetime64("NaT"), dtype="datetime64[ns]")
    valid = positions < len(sessions)
    values[valid] = sessions[positions[valid]].values
    return pd.Series(values, index=dates.index)


def session_distance(left: pd.Timestamp, right: pd.Timestamp, sessions: pd.DatetimeIndex | None = None) -> int:
    sessions = sessions if sessions is not None else nyse_sessions()
    return int(sessions.get_indexer([right])[0] - sessions.get_indexer([left])[0])


def decision_schedule(start: str, end: str, horizon: int = 5) -> pd.DatetimeIndex:
    sessions = nyse_sessions(start, end)
    return sessions[:: horizon]


def assert_session_index(index: pd.DatetimeIndex) -> None:
    sessions = nyse_sessions()
    if index.hasnans or not index.is_monotonic_increasing or not index.is_unique:
        raise ValueError("Invalid session index")
    missing = index.difference(sessions)
    if len(missing):
        raise ValueError(f"Non-XNYS dates in session index: {missing[:3].tolist()}")
