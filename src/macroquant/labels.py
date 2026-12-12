from __future__ import annotations

import numpy as np
import pandas as pd

from .calendar import nyse_sessions
from .download import load_config
from .quality import etf_return_table


def build_labels(fred: dict[str, pd.DataFrame], tlt: pd.DataFrame) -> pd.DataFrame:
    config = load_config()
    sessions = nyse_sessions(config["training_start"], config["end_date"])
    full_sessions = nyse_sessions()
    returns = etf_return_table(tlt)
    values = {name: frame.set_index("observation_date")["value"] for name, frame in fred.items()}
    availability = {name: frame.set_index("observation_date")["available_date"] if "available_date" in frame else None for name, frame in fred.items()}
    records = []
    for date in sessions:
        position = full_sessions.get_loc(date)
        for horizon in config["horizons"]:
            if position + horizon + 1 >= len(full_sessions):
                continue
            entry = full_sessions[position + 1]
            exit_date = full_sessions[position + horizon + 1]
            for target in ["y30", "y10"]:
                endpoints = [entry, exit_date]
                series = values[target]
                present = all(endpoint in series.index and pd.notna(series.loc[endpoint]) for endpoint in endpoints)
                label = 100 * (series.loc[exit_date] - series.loc[entry]) if present else np.nan
                available = None
                if availability[target] is not None and present:
                    available = max(availability[target].loc[endpoint] for endpoint in endpoints)
                records.append({
                    "decision_date": date, "target": target, "horizon": horizon,
                    "entry_date": entry, "exit_date": exit_date, "label_available_date": available,
                    "label_value": label, "eligible": bool(present and available is not None and pd.notna(available)),
                    "invalid_reason": None if present else "missing_exact_fred_endpoint",
                })
            start_position = position + 2
            gross = returns["open_gross_return"].reindex(full_sessions[start_position: position + horizon + 2])
            present = len(gross) == horizon and gross.notna().all()
            label = float(np.prod(gross.values) - 1) if present else np.nan
            records.append({
                "decision_date": date, "target": "tlt", "horizon": horizon,
                "entry_date": entry, "exit_date": exit_date, "label_available_date": exit_date,
                "label_value": label, "eligible": bool(present),
                "invalid_reason": None if present else "missing_open_or_distribution_in_holding_interval",
            })
    return pd.DataFrame(records)


def training_labels(labels: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    eligible = labels["eligible"] & labels["label_available_date"].notna() & (labels["label_available_date"] <= cutoff) & (labels["exit_date"] <= cutoff)
    return labels[eligible].copy()
