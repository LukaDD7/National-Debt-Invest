from __future__ import annotations

import numpy as np
import pandas as pd

from .calendar import nyse_sessions
from .download import load_config
from .quality import etf_return_table, historical_return_window


def add_emissions(stream: pd.DataFrame, spy: pd.DataFrame) -> pd.DataFrame:
    result = stream.copy().sort_values("observation_date").reset_index(drop=True)
    spy_returns = etf_return_table(spy)
    emission_columns = load_config("series")["emission_columns"]
    for column in emission_columns + ["dy10", "dy30", "wti_change_usd", "brent_change_usd", "wti_pct_change", "brent_pct_change", "equity"]:
        result[column] = np.nan
    for _, indices in result.groupby("sequence_id").groups.items():
        positions = list(indices)
        for previous_position, position in zip(positions[:-1], positions[1:]):
            previous = result.loc[previous_position]
            current = result.loc[position]
            result.loc[position, "oil_wti"] = np.arcsinh(current["wti"] / 20) - np.arcsinh(previous["wti"] / 20)
            result.loc[position, "oil_brent"] = np.arcsinh(current["brent"] / 20) - np.arcsinh(previous["brent"] / 20)
            result.loc[position, "usd_proxy"] = -np.log(current["eurusd"] / previous["eurusd"])
            result.loc[position, "vix_change"] = np.log(current["vix"] / previous["vix"])
            for target, source in [("dy2", "y2"), ("dreal10", "real10"), ("dbei5", "bei5"), ("dy10", "y10"), ("dy30", "y30")]:
                result.loc[position, target] = 100 * (current[source] - previous[source])
            result.loc[position, "wti_change_usd"] = current["wti"] - previous["wti"]
            result.loc[position, "brent_change_usd"] = current["brent"] - previous["brent"]
            if previous["wti"] > 0 and current["wti"] > 0:
                result.loc[position, "wti_pct_change"] = current["wti"] / previous["wti"] - 1
            if previous["brent"] > 0 and current["brent"] > 0:
                result.loc[position, "brent_pct_change"] = current["brent"] / previous["brent"] - 1
            sessions = nyse_sessions()
            interval = sessions[(sessions > previous["observation_date"]) & (sessions <= current["observation_date"])]
            returns = spy_returns.reindex(interval)["close_log_return"]
            if len(interval) and returns.notna().all():
                result.loc[position, "equity"] = returns.sum()
    return result


def _rolling_same_sequence(frame: pd.DataFrame, columns: list[str], window: int, operation: str) -> pd.DataFrame:
    grouped = frame.groupby("sequence_id", sort=False)[columns]
    if operation == "sum":
        return grouped.transform(lambda values: values.rolling(window, min_periods=window).sum())
    raise ValueError(operation)


def build_decision_features(stream: pd.DataFrame, tlt: pd.DataFrame) -> pd.DataFrame:
    config = load_config()
    emission = load_config("series")["emission_columns"]
    sum_columns = emission + ["dy10", "dy30"]
    stream = stream.copy()
    sums = _rolling_same_sequence(stream, sum_columns, 5, "sum")
    sums.columns = [f"{column}_sum5" for column in sums]
    stream = pd.concat([stream, sums], axis=1)
    returns = etf_return_table(tlt)
    sessions = nyse_sessions()
    sessions = sessions[(sessions >= pd.Timestamp("2006-01-01")) & (sessions <= pd.Timestamp(config["end_date"]))]
    records = []
    for date in sessions:
        last5 = historical_return_window(returns, date, 5)
        last20 = historical_return_window(returns, date, 20)
        observed_etf_dates = pd.concat([last5.values, last20.values]).dropna().index
        etf_max = observed_etf_dates.max() if len(observed_etf_dates) else pd.NaT
        record: dict[str, object] = {
            "decision_date": date,
            "feature_valid": False,
            "tlt_ret5": last5.values.sum() if last5.valid else np.nan,
            "tlt_vol20": last20.values.std(ddof=1) if last20.valid else np.nan,
            "tlt_ret5_window_start": last5.start_date,
            "tlt_ret5_window_end": last5.end_date,
            "tlt_ret5_observation_count": last5.observation_count,
            "tlt_ret5_expected_count": 5,
            "tlt_ret5_window_valid": last5.valid,
            "tlt_ret5_invalid_reason": last5.invalid_reason,
            "tlt_vol20_window_start": last20.start_date,
            "tlt_vol20_window_end": last20.end_date,
            "tlt_vol20_observation_count": last20.observation_count,
            "tlt_vol20_expected_count": 20,
            "tlt_vol20_window_valid": last20.valid,
            "tlt_vol20_invalid_reason": last20.invalid_reason,
            "etf_input_max_source_date": etf_max,
        }
        visible = stream[stream["first_emitted_on"] <= date]
        if visible.empty:
            record.update({
                "macro_input_max_available_date": pd.NaT,
                "hmm_input_max_available_date": pd.NaT,
                "feature_max_available_date": etf_max,
                "invalid_reason": "no_emitted_common_observation",
            })
            records.append(record)
            continue
        current = visible.iloc[-1]
        position = int(current["sequence_position"])
        age = (date - current["observation_date"]).days
        macro_max = pd.Timestamp(current["first_emitted_on"])
        record.update({
            "common_observation_date": current["observation_date"],
            "macro_input_max_available_date": macro_max,
            "etf_input_max_source_date": etf_max,
            "hmm_input_max_available_date": macro_max,
            "feature_max_available_date": max(macro_max, etf_max) if pd.notna(etf_max) else macro_max,
            "sequence_id": current["sequence_id"], "sequence_position": position,
            "obs_age_days": age,
        })
        if age > config["availability"]["max_observation_age_days"]:
            record["invalid_reason"] = "stale_observation_over_10_days"
        elif position < config["availability"]["min_common_emissions"]:
            record["invalid_reason"] = "fewer_than_5_same_sequence_emissions"
        for column in ["dy10", "dy30"]:
            record[f"{column}_1"] = current[column]
            record[f"{column}_5"] = current[f"{column}_sum5"]
        record["y30_level"] = current["y30"]
        for column in emission:
            record[f"{column}_1"] = current[column]
            record[f"{column}_5"] = current[f"{column}_sum5"]
        spread = current["brent"] - current["wti"]
        record["brent_wti_spread"] = spread
        same_sequence = stream[stream["sequence_id"] == current["sequence_id"]]
        current_index = same_sequence.index.get_loc(current.name)
        if current_index >= 5:
            previous = same_sequence.iloc[current_index - 5]
            record["spread_change5"] = spread - (previous["brent"] - previous["wti"])
        else:
            record["spread_change5"] = np.nan
        record["curve_10_2"] = 100 * (current["y10"] - current["y2"])
        record["curve_30_10"] = 100 * (current["y30"] - current["y10"])
        record["bei5_level"] = current["bei5"]
        record["real10_level"] = current["real10"]
        macro = macro_columns()
        if "invalid_reason" not in record and all(pd.notna(record.get(column)) for column in load_config("series")["basic_columns"] + macro):
            record["feature_valid"] = True
            record["invalid_reason"] = None
        elif "invalid_reason" not in record:
            record["invalid_reason"] = "incomplete_feature_window"
        records.append(record)
    return pd.DataFrame(records)


def macro_columns() -> list[str]:
    emission = load_config("series")["emission_columns"]
    return load_config("series")["basic_columns"] + [f"{column}_{suffix}" for column in emission for suffix in [1, 5]] + [
        "brent_wti_spread", "spread_change5", "curve_10_2", "curve_30_10", "bei5_level", "real10_level", "obs_age_days",
    ]


def oil_columns() -> list[str]:
    return [f"{column}_{suffix}" for column in ["oil_wti", "oil_brent"] for suffix in [1, 5]] + ["brent_wti_spread", "spread_change5"]
