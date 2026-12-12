from __future__ import annotations

import json
from typing import Iterable

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import pearsonr, spearmanr

from .calendar import nyse_sessions
from .download import ROOT, load_config, track_from_run


def forecast_statistics(frame: pd.DataFrame, m1: pd.DataFrame, coverage_denominator: int) -> dict[str, float | int]:
    actual = frame["actual"].to_numpy(dtype=float)
    prediction = frame["prediction"].to_numpy(dtype=float)
    error = prediction - actual
    baseline = m1.reindex(frame.index).to_numpy(dtype=float)
    sse = float(np.square(error).sum())
    baseline_sse = float(np.square(baseline - actual).sum())
    nonzero = actual != 0
    directional = ((prediction[nonzero] * actual[nonzero]) > 0).mean() if nonzero.any() else np.nan
    return {
        "n": len(frame), "RMSE": float(np.sqrt(np.mean(error ** 2))), "MAE": float(np.mean(np.abs(error))),
        "R2_OOS": 1 - sse / baseline_sse if baseline_sse > 0 else np.nan,
        "Pearson_IC": float(pearsonr(prediction, actual).statistic) if len(frame) > 1 and np.std(prediction) > 0 and np.std(actual) > 0 else np.nan,
        "Spearman_Rank_IC": float(spearmanr(prediction, actual).statistic) if len(frame) > 1 and np.std(prediction) > 0 and np.std(actual) > 0 else np.nan,
        "directional_accuracy": float(directional), "n_directional": int(nonzero.sum()),
        "bias": float(np.mean(error)), "coverage": len(frame) / coverage_denominator if coverage_denominator else np.nan,
    }


def forecast_metrics(predictions: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    records = []
    for (split, target, horizon), split_frame in predictions.groupby(["split", "target", "horizon"]):
        periods: list[tuple[str, pd.DataFrame]] = [("ALL", split_frame)]
        periods += [(str(year), group) for year, group in split_frame.groupby(split_frame["decision_date"].dt.year)]
        for period, period_frame in periods:
            if period == "ALL":
                eligible = labels[(labels["target"] == target) & (labels["horizon"] == horizon) & labels["eligible"] & labels["decision_date"].dt.year.isin(period_frame["decision_date"].dt.year.unique()) & (labels["decision_date"].dt.year == labels["exit_date"].dt.year)]
            else:
                eligible = labels[(labels["target"] == target) & (labels["horizon"] == horizon) & labels["eligible"] & (labels["decision_date"].dt.year == int(period)) & (labels["exit_date"].dt.year == int(period))]
            denominator = eligible["decision_date"].nunique()
            input_labels = labels[(labels["target"] == target) & (labels["horizon"] == horizon) & labels["decision_date"].dt.year.isin(period_frame["decision_date"].dt.year.unique())]
            if period != "ALL":
                input_labels = input_labels[input_labels["decision_date"].dt.year == int(period)]
            input_labels = input_labels[input_labels["decision_date"].dt.year == input_labels["exit_date"].dt.year]
            input_denominator = input_labels["decision_date"].nunique()
            m1 = period_frame[period_frame["model"] == "M1"].set_index("decision_date")["prediction"]
            for model, model_frame in period_frame.groupby("model"):
                model_frame = model_frame.drop_duplicates("decision_date").set_index("decision_date")
                common = model_frame.index.intersection(m1.index)
                aligned = model_frame.loc[common]
                baseline = m1.loc[common]
                scorable = aligned["actual"].notna() & aligned["prediction"].notna() & baseline.notna()
                aligned = aligned[scorable]
                baseline = baseline[scorable]
                common = aligned.index
                coverage_fields = {
                    "n_predictions": len(model_frame),
                    "prediction_coverage": model_frame.index.nunique() / input_denominator if input_denominator else np.nan,
                }
                if not len(period_frame[period_frame["model"] == "M1"]):
                    records.append({"split": split, "period": period, "target": target, "horizon": horizon, "model": model, "n": 0, "coverage": 0.0, **coverage_fields, "status": "MISSING_M1_BASELINE"})
                    continue
                if not len(common):
                    records.append({"split": split, "period": period, "target": target, "horizon": horizon, "model": model, "n": 0, "coverage": 0.0, **coverage_fields, "status": "NO_MATURED_PAIRED_LABELS"})
                    continue
                stats = forecast_statistics(aligned, baseline, denominator)
                records.append({"split": split, "period": period, "target": target, "horizon": horizon, "model": model, **coverage_fields, **stats, "status": "OK"})
    return pd.DataFrame(records)


def _segments(dates: pd.Series) -> list[np.ndarray]:
    sessions = nyse_sessions()
    records = []
    start = 0
    values = dates.reset_index(drop=True)
    for position in range(1, len(values)):
        year_change = values.iloc[position].year != values.iloc[position - 1].year
        left, right = values.iloc[position - 1], values.iloc[position]
        gap = sessions.get_indexer([right])[0] - sessions.get_indexer([left])[0] > 1
        if year_change or gap:
            records.append(np.arange(start, position))
            start = position
    records.append(np.arange(start, len(values)))
    return [segment for segment in records if len(segment)]


def moving_block_bootstrap(values: np.ndarray, dates: pd.Series, n_resamples: int = 2000, block_length: int = 20, seed: int = 42) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {"effect": np.nan, "ci_lower": np.nan, "ci_upper": np.nan, "n": 0}
    rng = np.random.default_rng(seed)
    segments = _segments(dates)
    lengths = np.asarray([len(segment) for segment in segments])
    replicate_sums = np.zeros(n_resamples)
    for segment, length in zip(segments, lengths):
        segment_values = values[segment]
        block = min(block_length, length)
        starts = np.arange(0, length - block + 1)
        blocks_needed = int(np.ceil(length / block))
        chosen = rng.choice(starts, size=(n_resamples, blocks_needed), replace=True)
        offsets = np.arange(block)
        indices = (chosen[:, :, None] + offsets[None, None, :]).reshape(n_resamples, -1)[:, :length]
        replicate_sums += segment_values[indices].sum(axis=1)
    replicates = replicate_sums / lengths.sum()
    return {
        "effect": float(values.mean()), "ci_lower": float(np.quantile(replicates, 0.025)),
        "ci_upper": float(np.quantile(replicates, 0.975)), "n": len(values),
    }


def paired_forecast_tests(predictions: pd.DataFrame) -> pd.DataFrame:
    config = load_config()
    comparisons = [("M4", "M3"), ("M6", "M4"), ("M8", "M4"), ("M8", "M7"), ("M12", "M8"), ("M10", "M9")]
    records = []
    for (split, target, horizon), frame in predictions.groupby(["split", "target", "horizon"]):
        for candidate, baseline in comparisons:
            left = frame[(frame["model"] == candidate) & frame["actual"].notna() & frame["prediction"].notna()].set_index("decision_date")
            right = frame[(frame["model"] == baseline) & frame["actual"].notna() & frame["prediction"].notna()].set_index("decision_date")
            common = left.index.intersection(right.index)
            if not len(common):
                records.append({"split": split, "target": target, "horizon": horizon, "candidate": candidate, "baseline": baseline, "status": "INCOMPLETE"})
                continue
            left, right = left.loc[common].sort_index(), right.loc[common].sort_index()
            difference = np.square(right["actual"] - right["prediction"]) - np.square(left["actual"] - left["prediction"])
            result = moving_block_bootstrap(difference.to_numpy(), left.index.to_series(), config["bootstrap"]["n_resamples"], config["bootstrap"]["block_length"], config["bootstrap"]["seed"])
            records.append({"split": split, "target": target, "horizon": horizon, "candidate": candidate, "baseline": baseline, "sample": "all_valid_paired", "status": "OK", **result})
            if split == "historical_oos" and horizon == 5:
                sessions = nyse_sessions("2017-01-01", "2025-12-31")
                fixed_dates = sessions[::5]
                mask = left.index.isin(fixed_dates)
                if mask.sum():
                    sensitivity = moving_block_bootstrap(difference.to_numpy()[mask], left.index.to_series()[mask], config["bootstrap"]["n_resamples"], config["bootstrap"]["block_length"], config["bootstrap"]["seed"])
                    records.append({"split": split, "target": target, "horizon": horizon, "candidate": candidate, "baseline": baseline, "sample": "fixed_5d_decisions", "status": "OK", **sensitivity})
    result = pd.DataFrame(records)
    if not result.empty:
        result["multiple_testing"] = "pre_registered_for_M8_vs_M4;_other_comparisons_unadjusted_exploratory"
    return result


def state_forecast_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    records = []
    main = predictions[predictions["state_probs"].notna() & predictions["actual"].notna() & predictions["prediction"].notna()].copy()
    for (split, target, horizon, model), frame in main.groupby(["split", "target", "horizon", "model"]):
        m1_all = main[(main["split"] == split) & (main["target"] == target) & (main["horizon"] == horizon) & (main["model"] == "M1")].set_index("decision_date")["prediction"]
        probabilities = frame["state_probs"].map(json.loads).map(lambda values: {key: value for key, value in values.items() if key.startswith("hmm_p_s")})
        if probabilities.map(len).eq(0).all():
            continue
        state = probabilities.map(lambda values: max(values, key=values.get) if values else None)
        for group, rows in frame.groupby(state):
            if not rows["state_probs"].iloc[0]:
                continue
            baseline = frame.loc[rows.index].copy()
            baseline["prediction"] = m1_all.reindex(rows["decision_date"]).to_numpy()
            scorable = baseline["prediction"].notna()
            rows = rows[scorable]
            baseline = baseline[scorable]
            if rows.empty:
                continue
            stats = forecast_statistics(rows, baseline["prediction"], len(rows))
            records.append({"split": split, "target": target, "horizon": horizon, "model": model, "map_state": group, **stats})
    return pd.DataFrame(records)


def trade_statistics(daily: pd.DataFrame, orders: pd.DataFrame, cycles: pd.DataFrame, bh: pd.DataFrame) -> dict[str, float | int | str]:
    daily = daily.sort_values("date").copy()
    nav = daily["posttrade_nav"].astype(float)
    returns = daily["daily_return"].astype(float)
    years = max((daily["date"].iloc[-1] - daily["date"].iloc[0]).days / 365.25, 1 / 365.25)
    total_return = nav.iloc[-1] / load_config()["initial_capital"] - 1
    cagr = (1 + total_return) ** (1 / years) - 1 if nav.iloc[-1] > 0 else np.nan
    volatility = returns.std(ddof=1) * np.sqrt(252)
    sharpe = np.sqrt(252) * returns.mean() / returns.std(ddof=1) if returns.std(ddof=1) > 0 else np.nan
    downside = np.sqrt(np.mean(np.minimum(returns, 0) ** 2))
    sortino = np.sqrt(252) * returns.mean() / downside if downside > 0 else np.nan
    nav_with_initial = np.concatenate([[load_config()["initial_capital"]], nav.to_numpy()])
    drawdown = nav_with_initial / np.maximum.accumulate(nav_with_initial) - 1
    max_drawdown = float(drawdown.min())
    worst = returns.nsmallest(max(1, int(np.ceil(len(returns) * 0.05))))
    annual = {}
    daily = daily.reset_index(drop=True)
    for year, group in daily.groupby(daily["date"].dt.year):
        group_start = int(group.index.min())
        start = load_config()["initial_capital"] if group_start == 0 else daily["posttrade_nav"].iloc[group_start - 1]
        annual[str(year)] = float(group["posttrade_nav"].iloc[-1] / start - 1)
    aligned = pd.DataFrame({"strategy": returns.to_numpy(), "bh": bh.set_index("date")["daily_return"].reindex(daily["date"]).to_numpy()}).dropna()
    beta = hac_intercept = np.nan
    if len(aligned) > 20 and aligned["bh"].std() > 0:
        fit = sm.OLS(aligned["strategy"], sm.add_constant(aligned["bh"])).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
        hac_intercept, beta = float(fit.params.iloc[0]), float(fit.params.iloc[1])
    return {
        "total_return": float(total_return), "CAGR": float(cagr), "annual_volatility": float(volatility),
        "Sharpe": float(sharpe), "Sortino": float(sortino), "max_drawdown": max_drawdown,
        "Calmar": float(cagr / abs(max_drawdown)) if max_drawdown < 0 else np.nan,
        "daily_95_CVaR": float(worst.mean()), "trade_count": int((orders["position_before"] != orders["position_after"]).sum()),
        "holding_days_fraction": float(daily["position_after"].mean()),
        "turnover": float(np.abs(daily["position_after"] - daily["position_before"]).sum()),
        "cost_total": float(orders["fee"].sum()), "winning_cycle_fraction": float((cycles["cycle_return"] > 0).mean()) if len(cycles) else np.nan,
        "annual_returns": json.dumps(annual, sort_keys=True), "BH_beta": beta, "BH_HAC_daily_intercept": hac_intercept,
    }


def trade_metrics(daily: pd.DataFrame, orders: pd.DataFrame, cycles: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    records = []
    paired_records = []
    config = load_config()
    for (split, model, cost_bp, cash), frame in daily.groupby(["split", "model", "cost_bp", "cash_opportunity_cost"]):
        bh = daily[(daily["split"] == split) & (daily["model"] == "BH") & (daily["cost_bp"] == cost_bp) & (daily["cash_opportunity_cost"] == cash)]
        order_frame = orders[(orders["split"] == split) & (orders["model"] == model) & (orders["cost_bp"] == cost_bp) & (orders["cash_opportunity_cost"] == cash)]
        cycle_frame = cycles[(cycles["split"] == split) & (cycles["model"] == model) & (cycles["cost_bp"] == cost_bp) & (cycles["cash_opportunity_cost"] == cash)]
        stats = trade_statistics(frame, order_frame, cycle_frame, bh)
        records.append({"split": split, "model": model, "cost_bp": cost_bp, "cash_opportunity_cost": cash, **stats})
    for split in daily["split"].unique():
        subset = daily[(daily["split"] == split) & (daily["cost_bp"] == config["cost_bp"]) & (~daily["cash_opportunity_cost"])]
        for candidate, baseline in [("M4", "M3"), ("M6", "M4"), ("M8", "M4"), ("M8", "M7"), ("M12", "M8"), ("M10", "M9")]:
            left = subset[subset["model"] == candidate].set_index("date")["daily_return"]
            right = subset[subset["model"] == baseline].set_index("date")["daily_return"]
            common = left.index.intersection(right.index)
            if len(common):
                difference = (left.loc[common] - right.loc[common]).sort_index()
                result = moving_block_bootstrap(difference.to_numpy(), difference.index.to_series(), config["bootstrap"]["n_resamples"], config["bootstrap"]["block_length"], config["bootstrap"]["seed"])
                paired_records.append({"split": split, "candidate": candidate, "baseline": baseline, "frequency": "daily_net_return", **result})
    return pd.DataFrame(records), pd.DataFrame(paired_records)


def run_track_metrics(run_id: str) -> None:
    track = track_from_run(run_id)
    run_directory = ROOT / "runs" / run_id
    predictions = pd.read_parquet(run_directory / "predictions" / "predictions.parquet")
    from .pipeline import load_prepared
    _, _, _, labels = load_prepared(track)
    forecast_metrics(predictions, labels).to_csv(run_directory / "metrics" / "forecast_metrics.csv", index=False)
    paired_forecast_tests(predictions).to_csv(run_directory / "metrics" / "paired_tests.csv", index=False)
    state_forecast_metrics(predictions).to_csv(run_directory / "metrics" / "state_forecast_metrics.csv", index=False)
    daily_path = run_directory / "backtest" / "daily_nav.parquet"
    if daily_path.exists():
        daily = pd.read_parquet(daily_path)
        orders = pd.read_parquet(run_directory / "backtest" / "orders.parquet")
        cycles = pd.read_parquet(run_directory / "backtest" / "cycle_returns.parquet")
        trades, paired_trades = trade_metrics(daily, orders, cycles)
        trades.to_csv(run_directory / "metrics" / "trade_metrics.csv", index=False)
        paired_trades.to_csv(run_directory / "metrics" / "paired_trade_tests.csv", index=False)
