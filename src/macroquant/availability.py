from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .calendar import availability_after_sessions, first_session_after, nyse_sessions, session_on_or_after
from .download import ROOT, active_manifest, load_config, source_track
from .quality import read_alfred_initial, read_fred_csv, read_yahoo


def load_raw_frames(track: str) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    track = source_track(track)
    registry = load_config("series")["fred"]
    records = active_manifest(track)
    fred: dict[str, pd.DataFrame] = {}
    for series_id, metadata in registry.items():
        if track == "pit" and metadata["role"] == "monthly_external_validation":
            continue
        record = records[series_id]
        if track == "pit" and metadata["role"] != "monthly_external_validation" and record.get("track") not in {"pit", "both"}:
            raise ValueError(f"{series_id}: Track A snapshot cannot substitute for Track B initial releases")
        if track == "proxy" or metadata["role"] == "monthly_external_validation":
            fred[metadata["name"]] = read_fred_csv(ROOT / record["raw_path"], series_id, metadata["name"])
        else:
            fred[metadata["name"]] = read_alfred_initial(ROOT / record["raw_path"], series_id, metadata["name"])
    yahoo = {ticker.lower(): read_yahoo(records[ticker], ticker) for ticker in ["SPY", "TLT"]}
    from .distribution_audit import apply_tlt_distribution_corrections
    yahoo["tlt"] = apply_tlt_distribution_corrections(yahoo["tlt"])
    return fred, yahoo


def build_observations(track: str, fred: dict[str, pd.DataFrame], yahoo: dict[str, pd.DataFrame], lag: int | None = None) -> pd.DataFrame:
    config = load_config()
    lag = lag or config["availability"]["proxy_lag_sessions"]
    sessions = nyse_sessions()
    frames = []
    for name, frame in fred.items():
        current = frame.copy()
        if track == "proxy" or "realtime_start" not in current:
            current["available_date"] = availability_after_sessions(current["observation_date"], lag, sessions)
            basis = f"proxy_{lag}_xnys_sessions_after_observation"
            current["realtime_start"] = pd.NaT
        else:
            current["available_date"] = current["realtime_start"].map(lambda value: first_session_after(value, sessions))
            basis = "first_alfred_nonmissing_vintage_plus_strictly_next_xnys_session"
        current["track"] = track
        current["availability_basis"] = basis
        frames.append(current[["observation_date", "value", "available_date", "source_id", "series", "track", "availability_basis", "realtime_start"]])
    for name in ["spy", "tlt"]:
        current = yahoo[name]
        frame = pd.DataFrame({
            "observation_date": current.index,
            "value": current["Close"].values,
            "available_date": current.index,
            "source_id": name.upper(),
            "series": name,
            "track": track,
            "availability_basis": "same_session_close_at_23_59_new_york",
            "realtime_start": pd.NaT,
        })
        frames.append(frame)
    result = pd.concat(frames, ignore_index=True)
    result["observation_date"] = pd.to_datetime(result["observation_date"]).dt.tz_localize(None)
    result["available_date"] = pd.to_datetime(result["available_date"]).dt.tz_localize(None)
    return result.sort_values(["series", "observation_date"]).reset_index(drop=True)


def build_common_stream(observations: pd.DataFrame, track: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    config = load_config()
    core = load_config("series")["core_common"]
    selected = observations[observations["series"].isin(core) & observations["value"].notna()]
    values = selected.pivot(index="observation_date", columns="series", values="value")
    available = selected.pivot(index="observation_date", columns="series", values="available_date")
    sessions = nyse_sessions()
    candidates = []
    exclusions = []
    all_dates = values.index.union(available.index).sort_values()
    for date in all_dates:
        if date not in sessions:
            exclusions.append({"observation_date": date, "reason": "not_xnys_session"})
            continue
        if date not in values.index or values.loc[date, core].isna().any() or available.loc[date, core].isna().any():
            exclusions.append({"observation_date": date, "reason": "incomplete_core_observation"})
            continue
        row = {"observation_date": date}
        row.update({name: float(values.loc[date, name]) for name in core})
        first_available = pd.Timestamp(available.loc[date, core].max())
        row["first_available_date"] = first_available
        delay = (first_available - date).days
        row["availability_delay_days"] = delay
        if track == "pit":
            realtime = selected[selected["observation_date"] == date]["realtime_start"].dropna()
            if len(realtime) and (realtime < date).any():
                exclusions.append({"observation_date": date, "reason": "vintage_precedes_observation"})
                continue
            if delay > config["availability"]["max_pit_delay_calendar_days"]:
                exclusions.append({"observation_date": date, "reason": "pit_backfill_over_14_calendar_days", "available_date": first_available})
                continue
        row["first_emitted_on"] = session_on_or_after(max(date, first_available), sessions)
        candidates.append(row)
    candidates = sorted(candidates, key=lambda row: (row["first_emitted_on"], row["observation_date"]))
    accepted = []
    last_date = pd.Timestamp.min
    for row in candidates:
        if pd.isna(row["first_emitted_on"]):
            exclusions.append({"observation_date": row["observation_date"], "reason": "availability_beyond_calendar"})
            continue
        if row["observation_date"] <= last_date:
            exclusions.append({"observation_date": row["observation_date"], "reason": "late_observation_does_not_rewrite_history", "available_date": row["first_emitted_on"]})
            continue
        accepted.append(row)
        last_date = row["observation_date"]
    stream = pd.DataFrame(accepted).sort_values("observation_date").reset_index(drop=True)
    if stream.empty:
        raise ValueError("No complete common observations")
    positions = sessions.get_indexer(stream["observation_date"])
    gaps = np.diff(positions)
    stream["sequence_id"] = np.concatenate([[0], np.cumsum(gaps > config["availability"]["max_sequence_gap_sessions"])])
    stream["sequence_position"] = stream.groupby("sequence_id").cumcount()
    stream["observation_date"] = pd.to_datetime(stream["observation_date"])
    stream["first_emitted_on"] = pd.to_datetime(stream["first_emitted_on"])
    return stream, pd.DataFrame(exclusions)


def replay_prefix(stream: pd.DataFrame, decision_date: pd.Timestamp) -> pd.DataFrame:
    visible = stream[(stream["first_emitted_on"] <= decision_date) & (stream["observation_date"] <= decision_date)]
    if visible.empty:
        return visible.copy()
    accepted = []
    last_date = pd.Timestamp.min
    for _, row in visible.sort_values(["first_emitted_on", "observation_date"]).iterrows():
        if row["observation_date"] > last_date:
            accepted.append(row)
            last_date = row["observation_date"]
    return pd.DataFrame(accepted).sort_values("observation_date").reset_index(drop=True)
