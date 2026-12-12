from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .calendar import nyse_sessions
from .download import ROOT, load_config, source_track, track_from_run
from .pipeline import load_prepared
from .quality import etf_return_table, historical_return_window


def cycles_for_split(split: str, tlt: pd.DataFrame) -> pd.DataFrame:
    if split == "historical_oos":
        start, end = "2017-01-01", "2025-12-31"
    elif split == "review_2026":
        start, end = "2026-01-01", "2026-12-11"
    else:
        raise ValueError(split)
    sessions = nyse_sessions(start, end)
    full = nyse_sessions()
    records = []
    for decision in sessions[::5]:
        position = full.get_loc(decision)
        if position + 6 >= len(full):
            continue
        entry, exit_date = full[position + 1], full[position + 6]
        if entry > pd.Timestamp(end) or exit_date > pd.Timestamp(end) or exit_date > tlt.index.max():
            continue
        records.append({"decision_date": decision, "entry_date": entry, "exit_date": exit_date})
    return pd.DataFrame(records)


def signal_map(predictions: pd.DataFrame, split: str, target: str, model: str) -> dict[pd.Timestamp, dict[str, Any]]:
    selected = predictions[(predictions["split"] == split) & (predictions["target"] == target) & (predictions["horizon"] == 5) & (predictions["model"] == model) & predictions["valid"]]
    return {row.decision_date: {"prediction": row.prediction, "feature_max_available_date": row.feature_max_available_date} for row in selected.itertuples()}


def momentum_signal(returns: pd.DataFrame, decision: pd.Timestamp, sessions: pd.DatetimeIndex | None = None) -> float:
    window = historical_return_window(returns, decision, 20, sessions)
    if not window.valid:
        return 0.0
    return float(window.values.sum())


def simulate_strategy(
    cycles: pd.DataFrame,
    targets: dict[pd.Timestamp, dict[str, Any]],
    returns: pd.DataFrame,
    cost: float,
    model_id: str,
    split: str,
    cash_yields: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if cycles.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    first_entry = cycles["entry_date"].min()
    final_exit = cycles["exit_date"].max()
    dates = nyse_sessions(str(first_entry.date()), str(final_exit.date()))
    if len(dates) == 0 or dates[-1] != final_exit:
        raise ValueError("Invalid backtest calendar")
    price_slice = returns.reindex(dates)
    if price_slice["Open"].isna().any():
        missing = price_slice.index[price_slice["Open"].isna()].tolist()
        raise ValueError(f"Missing real TLT opens block backtest: {missing[:5]}")
    entry_rows = cycles.set_index("entry_date")
    nav = load_config()["initial_capital"]
    previous_position = 0
    previous_date = None
    active_signal: dict[str, Any] = {"prediction": np.nan, "signal_time": pd.NaT, "target": 0}
    daily_records = []
    order_records = []
    cycle_records = []
    for date in dates:
        previous_nav = nav
        position_before = previous_position
        distribution = float(price_slice.loc[date, "distribution"]) if pd.notna(price_slice.loc[date, "distribution"]) else np.nan
        gross_return = float(price_slice.loc[date, "open_gross_return"]) if pd.notna(price_slice.loc[date, "open_gross_return"]) else np.nan
        if previous_position == 1:
            if not np.isfinite(gross_return):
                raise ValueError(f"Missing open-to-open total return on {date}")
            nav *= gross_return
        elif previous_date is not None and cash_yields is not None:
            known = cash_yields[(cash_yields.index < previous_date) & cash_yields.notna()]
            if known.empty:
                raise ValueError(f"Missing known DGS3MO for cash sensitivity at {previous_date}")
            days = (date - previous_date).days
            nav *= 1 + float(known.iloc[-1]) / 100 * days / 365
        pretrade_nav = nav
        target = previous_position
        reason = "hold"
        signal_time = active_signal.get("signal_time", pd.NaT)
        predicted = active_signal.get("prediction", np.nan)
        if date in entry_rows.index:
            cycle = entry_rows.loc[date]
            signal = targets.get(cycle["decision_date"], {"prediction": np.nan, "feature_max_available_date": pd.NaT, "target": 0})
            target = int(signal.get("target", 0))
            predicted = signal.get("prediction", np.nan)
            signal_time = cycle["decision_date"]
            active_signal = {"prediction": predicted, "signal_time": signal_time, "target": target}
            reason = "scheduled_decision" if cycle["decision_date"] in targets else "abstain_missing_or_invalid_signal"
        if date == final_exit:
            target = 0
            reason = "final_forced_liquidation"
        fee = 0.0
        if target != previous_position:
            if target == 1:
                after_fee = nav / (1 + cost)
            else:
                after_fee = nav * (1 - cost)
            fee = pretrade_nav - after_fee
            nav = after_fee
        posttrade_nav = nav
        daily_records.append({
            "model": model_id, "split": split, "cost_bp": cost * 10000, "date": date,
            "pretrade_nav": pretrade_nav, "posttrade_nav": posttrade_nav,
            "position_before": position_before, "position_after": target,
            "gross_pnl": pretrade_nav - previous_nav, "fee": fee, "net_pnl": posttrade_nav - previous_nav,
            "daily_return": posttrade_nav / previous_nav - 1,
            "actual_open": float(price_slice.loc[date, "Open"]), "dividend": distribution,
            "signal_time": signal_time, "predicted_value": predicted,
            "trade_reason": reason, "cash_opportunity_cost": cash_yields is not None,
        })
        if date in entry_rows.index or target != previous_position or date == final_exit:
            order_records.append({
                "model": model_id, "split": split, "cost_bp": cost * 10000, "execution_date": date,
                "signal_time": signal_time, "predicted_value": predicted, "position_before": position_before,
                "position_after": target, "actual_open": float(price_slice.loc[date, "Open"]),
                "distribution": distribution, "fee": fee, "nav": nav, "trade_reason": reason,
                "cash_opportunity_cost": cash_yields is not None,
            })
        previous_position = target
        previous_date = date
    daily = pd.DataFrame(daily_records)
    ledger = daily.set_index("date")
    for cycle in cycles.itertuples():
        start_nav = float(ledger.loc[cycle.entry_date, "pretrade_nav"])
        exit_row = ledger.loc[cycle.exit_date]
        end_nav = float(exit_row["pretrade_nav"] * (1 - cost) if exit_row["position_before"] == 1 else exit_row["pretrade_nav"])
        cycle_records.append({
            "model": model_id, "split": split, "cost_bp": cost * 10000,
            "decision_date": cycle.decision_date, "entry_date": cycle.entry_date, "exit_date": cycle.exit_date,
            "cycle_return": end_nav / start_nav - 1, "start_nav": start_nav, "end_nav": end_nav,
            "cash_opportunity_cost": cash_yields is not None,
        })
    return daily, pd.DataFrame(order_records), pd.DataFrame(cycle_records)


def cash_yield_series(observations: pd.DataFrame) -> pd.Series | None:
    cash = observations[(observations["series"] == "y3m") & observations["value"].notna() & observations["available_date"].notna()]
    if cash.empty:
        return None
    return cash.groupby("available_date")["value"].last().sort_index()


def run_track_backtests(run_id: str) -> None:
    track = track_from_run(run_id)
    run_directory = ROOT / "runs" / run_id
    predictions = pd.read_parquet(run_directory / "predictions" / "predictions.parquet")
    observations, _, _, _ = load_prepared(track)
    from .availability import load_raw_frames
    _, yahoo = load_raw_frames(source_track(track))
    returns = etf_return_table(yahoo["tlt"])
    config = load_config()
    models = sorted(predictions[(predictions["target"] == "tlt") & (predictions["horizon"] == 5)]["model"].unique())
    cash_yields = cash_yield_series(observations)
    all_daily, all_orders, all_cycles = [], [], []
    momentum_input_records = []
    failures = []
    for split in ["historical_oos", "review_2026"]:
        cycles = cycles_for_split(split, yahoo["tlt"])
        if cycles.empty:
            failures.append({"split": split, "model": "ALL", "error": "No complete cycles"})
            continue
        strategies: list[tuple[str, dict[pd.Timestamp, dict[str, Any]]]] = []
        for model in models:
            signals = signal_map(predictions, split, "tlt", model)
            targets = {date: {**signal, "target": int(np.isfinite(signal["prediction"]) and signal["prediction"] > config["signal_threshold"])} for date, signal in signals.items()}
            strategies.append((model, targets))
        rate_signals = signal_map(predictions, split, "y30", "M8")
        strategies.append(("RATE_M8", {date: {**signal, "target": int(np.isfinite(signal["prediction"]) and signal["prediction"] < config["rate_signal_threshold_bp"])} for date, signal in rate_signals.items()}))
        momentum_targets = {}
        for row in cycles.itertuples():
            window = historical_return_window(returns, row.decision_date, 20)
            value = float(window.values.sum()) if window.valid else 0.0
            momentum_targets[row.decision_date] = {
                "prediction": value,
                "target": int(value > 0),
                "feature_max_available_date": window.input_max_source_date,
            }
            momentum_input_records.append({
                "split": split,
                "decision_date": row.decision_date,
                "entry_date": row.entry_date,
                "exit_date": row.exit_date,
                "mom_window_start": window.start_date,
                "mom_window_end": window.end_date,
                "mom_observation_count": window.observation_count,
                "mom_expected_count": 20,
                "mom_window_valid": window.valid,
                "mom_invalid_reason": window.invalid_reason,
                "mom_input_max_source_date": window.input_max_source_date,
                "prediction": value,
                "target": int(value > 0),
            })
        strategies.append(("MOM", momentum_targets))
        strategies.append(("BH", {date: {"prediction": np.nan, "target": 1} for date in cycles["decision_date"]}))
        strategies.append(("CASH", {}))
        for model, targets in strategies:
            for cost_bp in [config["cost_bp"]] + config["cost_sensitivity_bp"]:
                try:
                    daily, orders, cycle_returns = simulate_strategy(cycles, targets, returns, cost_bp / 10000, model, split)
                    all_daily.append(daily)
                    all_orders.append(orders)
                    all_cycles.append(cycle_returns)
                except Exception as exc:
                    failures.append({"split": split, "model": model, "cost_bp": cost_bp, "error": f"{type(exc).__name__}: {exc}"})
            if cash_yields is not None:
                try:
                    daily, orders, cycle_returns = simulate_strategy(cycles, targets, returns, config["cost_bp"] / 10000, model, split, cash_yields)
                    all_daily.append(daily)
                    all_orders.append(orders)
                    all_cycles.append(cycle_returns)
                except Exception as exc:
                    failures.append({"split": split, "model": model, "cash_sensitivity": True, "error": f"{type(exc).__name__}: {exc}"})
    if not all_daily:
        raise RuntimeError(f"All backtests failed: {failures}")
    pd.concat(all_daily, ignore_index=True).to_parquet(run_directory / "backtest" / "daily_nav.parquet", index=False)
    pd.concat(all_orders, ignore_index=True).to_parquet(run_directory / "backtest" / "orders.parquet", index=False)
    pd.concat(all_cycles, ignore_index=True).to_parquet(run_directory / "backtest" / "cycle_returns.parquet", index=False)
    pd.DataFrame(momentum_input_records).to_parquet(run_directory / "backtest" / "momentum_inputs.parquet", index=False)
    pd.DataFrame(failures).to_csv(run_directory / "backtest" / "failures.csv", index=False)
