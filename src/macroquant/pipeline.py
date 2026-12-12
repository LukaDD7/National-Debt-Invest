from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .availability import build_common_stream, build_observations, load_raw_frames
from .calendar import nyse_sessions
from .download import ROOT, active_manifest, load_config, proxy_lag, source_track
from .features import add_emissions, build_decision_features
from .labels import build_labels
from .quality import adjusted_close_reconciliation, annual_coverage, etf_structural_anomalies


def processed_directory(track: str) -> Path:
    return ROOT / "data" / "processed" / track


def prepare_track(track: str) -> dict[str, Path]:
    fred, yahoo = load_raw_frames(track)
    observations = build_observations(source_track(track), fred, yahoo, lag=proxy_lag(track))
    for name, frame in fred.items():
        availability = observations[observations["series"] == name][["observation_date", "available_date"]]
        fred[name] = frame.drop(columns=["available_date"], errors="ignore").merge(availability, on="observation_date", how="left", validate="one_to_one")
    stream, exclusions = build_common_stream(observations, source_track(track))
    stream = add_emissions(stream, yahoo["spy"])
    features = build_decision_features(stream, yahoo["tlt"])
    labels = build_labels(fred, yahoo["tlt"])
    directory = processed_directory(track)
    directory.mkdir(parents=True, exist_ok=True)
    outputs = {
        "observations": directory / "observations.parquet",
        "common_stream": directory / "common_stream.parquet",
        "decision_features": directory / "decision_features.parquet",
        "labels": directory / "labels.parquet",
        "exclusions": directory / "exclusions.parquet",
    }
    observations.to_parquet(outputs["observations"], index=False)
    stream.to_parquet(outputs["common_stream"], index=False)
    features.to_parquet(outputs["decision_features"], index=False)
    labels.to_parquet(outputs["labels"], index=False)
    exclusions.to_parquet(outputs["exclusions"], index=False)
    anomalies = pd.concat([etf_structural_anomalies(frame, ticker) for ticker, frame in yahoo.items()], ignore_index=True)
    anomalies.to_csv(directory / "structural_anomalies.csv", index=False)
    reconciliation = adjusted_close_reconciliation(yahoo)
    reconciliation.to_csv(directory / "adjusted_close_reconciliation.csv", index=False)
    from .distribution_audit import run_distribution_audit
    distribution_summary = run_distribution_audit(yahoo, directory)
    if distribution_summary["status"] != "PASS":
        raise ValueError(f"Unresolved issuer/Yahoo TLT distributions: {distribution_summary['unresolved_rows']}")
    severe = anomalies[anomalies["reason"].isin(["nonzero_split", "negative_distribution", "nonpositive_ohlc"])]
    if len(severe):
        raise ValueError(f"Unresolved ETF structural anomalies block labels and trading: {len(severe)}")
    manifest = active_manifest(source_track(track))
    (directory / "input_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return outputs


def load_prepared(track: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    directory = processed_directory(track)
    names = ["observations", "common_stream", "decision_features", "labels"]
    frames = [pd.read_parquet(directory / f"{name}.parquet") for name in names]
    return frames[0], frames[1], frames[2], frames[3]


def _longest_missing(mask: np.ndarray) -> int:
    longest = current = 0
    for value in mask:
        current = current + 1 if value else 0
        longest = max(longest, current)
    return longest


def audit_track(track: str) -> pd.DataFrame:
    observations, stream, features, _ = load_prepared(track) if processed_directory(track).joinpath("observations.parquet").exists() else (None, None, None, None)
    if observations is None:
        prepare_track(track)
        observations, stream, features, _ = load_prepared(track)
    sessions = pd.DatetimeIndex(pd.read_parquet(processed_directory(track) / "decision_features.parquet", columns=["decision_date"])["decision_date"])
    records = []
    for series, group in observations.groupby("series"):
        source_frequency = "monthly" if series in {"indpro", "cpiaucsl"} else "daily"
        for year in range(2005, 2027):
            current = group[group["observation_date"].dt.year == year]
            expected = sessions[sessions.year == year]
            if current.empty and year != 2026:
                continue
            delays = (current["available_date"] - current["observation_date"]).dt.days.dropna()
            records.append({
                "track": track, "series": series, "year": year, "source_frequency": source_frequency,
                "expected_sessions": len(expected) if source_frequency == "daily" else 12,
                "nonmissing": int(current["value"].notna().sum()),
                "missing_rate": float(1 - current["value"].notna().sum() / len(expected)) if source_frequency == "daily" and len(expected) else np.nan,
                "observation_start": current["observation_date"].min(), "observation_end": current["observation_date"].max(),
                "availability_delay_p50": delays.quantile(0.5) if len(delays) else np.nan,
                "availability_delay_p95": delays.quantile(0.95) if len(delays) else np.nan,
                "availability_delay_max": delays.max() if len(delays) else np.nan,
                "late_or_backfill": int((delays > 14).sum()),
                "anomalies": 0, "longest_consecutive_missing": _longest_missing(~series_values_on_sessions(current, expected)) if source_frequency == "daily" and len(expected) else np.nan,
            })
    _, yahoo = load_raw_frames(source_track(track))
    for ticker, frame in yahoo.items():
        coverage = annual_coverage(frame, ticker.upper())
        anomalies = etf_structural_anomalies(frame, ticker.upper())
        for _, row in coverage.iterrows():
            delays = pd.Series(dtype=float)
            records.append({
                "track": track, "series": ticker, "year": int(row["year"]), "source_frequency": "daily",
                "expected_sessions": int(row["expected_sessions"]), "nonmissing": int(row["nonmissing"]),
                "missing_rate": 1 - row["coverage"], "observation_start": frame.index.min(), "observation_end": frame.index.max(),
                "availability_delay_p50": 0, "availability_delay_p95": 0, "availability_delay_max": 0,
                "late_or_backfill": 0, "anomalies": int((anomalies["date"].dt.year == row["year"]).sum()) if len(anomalies) else 0,
                "longest_consecutive_missing": int(row["missing_sessions"]), "coverage_pass_99pct": bool(row["coverage"] >= 0.99),
            })
    for year in range(2007, 2027):
        common = stream[stream["observation_date"].dt.year == year]
        decisions = features[features["decision_date"].dt.year == year]
        expected = sessions[sessions.year == year]
        records.append({
            "track": track, "series": "COMMON_STREAM", "year": year, "source_frequency": "daily",
            "expected_sessions": len(expected), "nonmissing": common["observation_date"].nunique(),
            "missing_rate": 1 - common["observation_date"].nunique() / len(expected) if len(expected) else np.nan,
            "decision_availability": decisions["feature_valid"].mean() if len(decisions) else np.nan,
            "common_coverage_pass_80pct": common["observation_date"].nunique() / len(expected) >= 0.8 if len(expected) and year < 2026 else None,
            "decision_availability_pass_90pct": decisions["feature_valid"].mean() >= 0.9 if len(decisions) and year < 2026 else None,
            "observation_start": common["observation_date"].min(), "observation_end": common["observation_date"].max(),
        })
    result = pd.DataFrame(records)
    output = ROOT / "data" / "manifests" / f"data_audit_{track}.csv"
    result.to_csv(output, index=False)
    return result


def series_values_on_sessions(current: pd.DataFrame, expected: pd.DatetimeIndex) -> pd.Series:
    values = current.set_index("observation_date")["value"].reindex(expected)
    return values.notna().to_numpy()
