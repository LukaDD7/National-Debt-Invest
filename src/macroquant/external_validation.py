from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests

from .download import ROOT


def oos_state_probabilities(run_id: str) -> pd.DataFrame:
    probabilities = pd.read_parquet(ROOT / "runs" / run_id / "states" / "state_probabilities.parquet")
    return probabilities[(probabilities["fold"] >= 2017) & (probabilities["fold"] <= 2025) & (probabilities["first_emitted_on"].dt.year == probabilities["fold"])].copy()


def month_block_indices(months: pd.PeriodIndex, n_resamples: int = 2000, block: int = 12, seed: int = 42) -> list[np.ndarray]:
    unique = np.asarray(months.unique().sort_values())
    positions = {month: np.flatnonzero(months == month) for month in unique}
    rng = np.random.default_rng(seed)
    output = []
    for _ in range(n_resamples):
        selected = []
        while sum(len(positions[month]) for month in selected) < len(months):
            start = int(rng.integers(0, max(1, len(unique) - block + 1)))
            selected.extend(unique[start:start + block])
        output.append(np.concatenate([positions[month] for month in selected])[:len(months)])
    return output


def correlation_ci(values: pd.DataFrame, x: str, y: str, months: pd.PeriodIndex) -> dict[str, float]:
    data = values[[x, y]].dropna()
    if len(data) < 3 or data[x].nunique() < 2 or data[y].nunique() < 2:
        return {"effect": np.nan, "ci_lower": np.nan, "ci_upper": np.nan, "p_raw": np.nan, "n": len(data)}
    months = months[data.index]
    x_rank = rankdata(data[x])
    y_rank = rankdata(data[y])
    effect = float(np.corrcoef(x_rank, y_rank)[0, 1])
    estimates = []
    for indices in month_block_indices(months):
        if len(np.unique(x_rank[indices])) < 2 or len(np.unique(y_rank[indices])) < 2:
            continue
        estimates.append(np.corrcoef(x_rank[indices], y_rank[indices])[0, 1])
    if not estimates:
        return {"effect": effect, "ci_lower": np.nan, "ci_upper": np.nan, "p_raw": np.nan, "n": len(data)}
    estimates = np.asarray(estimates)
    return {
        "effect": effect, "ci_lower": float(np.quantile(estimates, 0.025)), "ci_upper": float(np.quantile(estimates, 0.975)),
        "p_raw": float(min(1, 2 * min(np.mean(estimates <= 0), np.mean(estimates >= 0)))), "n": len(data),
    }


def kanzig_validation(run_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    path = ROOT / "data" / "raw" / "external" / "oilsupplynews_repo" / "oilSupplyNewsShocks_2025M12.xlsx"
    daily = pd.read_excel(path, sheet_name="Daily")
    monthly = pd.read_excel(path, sheet_name="Monthly")
    daily["observation_date"] = pd.to_datetime(daily["Date/Contract"])
    daily["month"] = daily["observation_date"].dt.to_period("M")
    monthly["month"] = monthly["Date"].map(lambda value: pd.Period(str(value).replace("M", "-"), freq="M"))
    probabilities = oos_state_probabilities(run_id)
    probabilities["month"] = probabilities["observation_date"].dt.to_period("M")
    records = []
    merged_daily = probabilities.merge(daily, on=["observation_date", "month"], how="inner")
    for state in range(4):
        p = f"p_s{state}"
        for variable in ["Front", "PC"]:
            result = correlation_ci(merged_daily, variable, p, merged_daily["month"])
            records.append({"external_series": f"KANZIG_DAILY_{variable}", "state": state, "frequency": "daily_event_month_block", **result, "n_positive": int((merged_daily[variable] > 0).sum()), "n_negative": int((merged_daily[variable] < 0).sum()), "control_group": "NONE_source_has_event_rows_only"})
        for sign, group in merged_daily[merged_daily["Front"] != 0].groupby(merged_daily["Front"] > 0):
            records.append({"external_series": "KANZIG_DAILY_FRONT_SIGN_GROUP", "state": state, "group": "positive" if sign else "negative", "n": len(group), "effect": group[p].mean(), "status": "DESCRIPTIVE"})
    monthly_p = probabilities.groupby("month")[[f"p_s{k}" for k in range(4)]].mean()
    monthly_merged = monthly_p.join(monthly.set_index("month"), how="inner")
    for state in range(4):
        for variable in ["Oil supply surprise series", "Oil supply news shock"]:
            frame = monthly_merged.reset_index(drop=True)
            result = correlation_ci(frame, variable, f"p_s{state}", frame["month"])
            records.append({"external_series": f"KANZIG_MONTHLY_{variable}", "state": state, "frequency": "monthly_block", **result})
    result = pd.DataFrame(records)
    testable = result["p_raw"].notna()
    if testable.any():
        result.loc[testable, "p_holm"] = multipletests(result.loc[testable, "p_raw"], method="holm")[1]
    metadata = {
        "file": str(path.relative_to(ROOT)), "daily_columns": daily.columns.tolist(), "monthly_columns": monthly.columns.tolist(),
        "daily_rows": len(daily), "monthly_rows": len(monthly),
        "Front": "Front-contract daily oil supply surprise on source event rows; sign retained as supplied",
        "PC": "Principal-component column supplied in Daily sheet; not mixed with VAR shock",
        "Oil supply surprise series": "Monthly aggregation supplied by author",
        "Oil supply news shock": "Separate monthly VAR-based shock supplied by author",
        "non_event_control": "Not constructed; source Daily sheet contains event rows and absent dates are not zeros",
        "units": "Source surprise/shock units retained; no economic sign reversal applied",
    }
    (ROOT / "data" / "manifests" / "kanzig_columns.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return result, pd.DataFrame([metadata])


def eia_validation(run_id: str) -> pd.DataFrame:
    path = ROOT / "data" / "raw" / "external" / "20261212T042721Z" / "EIA_COMMERCIAL_STOCKS.xls"
    raw = pd.read_excel(path, sheet_name="Data 1", skiprows=2)
    raw = raw.rename(columns={raw.columns[0]: "observation_date", raw.columns[1]: "inventory_thousand_barrels"})
    raw["observation_date"] = pd.to_datetime(raw["observation_date"])
    raw["inventory_thousand_barrels"] = pd.to_numeric(raw["inventory_thousand_barrels"], errors="coerce")
    raw = raw[["observation_date", "inventory_thousand_barrels"]].dropna().sort_values("observation_date")
    raw["week"] = raw["observation_date"].dt.to_period("W-FRI")
    raw["inventory_change"] = raw["inventory_thousand_barrels"].diff()
    probabilities = oos_state_probabilities(run_id)
    probabilities["week"] = probabilities["observation_date"].dt.to_period("W-FRI")
    weekly_p = probabilities.groupby("week")[[f"p_s{k}" for k in range(4)]].mean()
    merged = weekly_p.join(raw.set_index("week")["inventory_change"], how="inner").reset_index(drop=True)
    records = []
    for state in range(4):
        result = correlation_ci(merged, "inventory_change", f"p_s{state}", merged["week"].dt.asfreq("M"))
        records.append({"external_series": "EIA_WCESTUS1_COMMERCIAL_EX_SPR", "state": state, "frequency": "weekly_FRI_month_block", **result, "unit": "thousand barrels weekly change", "status": "ASSOCIATION_NOT_SURPRISE_NOT_CAUSAL"})
    return pd.DataFrame(records)


def run_external_validation(run_id: str) -> pd.DataFrame:
    kanzig, _ = kanzig_validation(run_id)
    eia = eia_validation(run_id)
    result = pd.concat([kanzig, eia], ignore_index=True)
    result["association_status"] = "INCONCLUSIVE"
    supported = (result["n"] >= 30) & (result["p_holm"] < 0.05) & ((result["ci_lower"] > 0) | (result["ci_upper"] < 0))
    result.loc[supported, "association_status"] = "SUPPORTED_ASSOCIATION"
    result.to_csv(ROOT / "runs" / run_id / "metrics" / "external_state_tests.csv", index=False)
    semantics = result[result["external_series"] != "KANZIG_DAILY_FRONT_SIGN_GROUP"].copy()
    semantics["hypothesis"] = "State probability is associated with the named external series; no causal shock label"
    semantics["supporting_evidence"] = semantics.apply(lambda row: f"effect={row.get('effect')}, CI=[{row.get('ci_lower')},{row.get('ci_upper')}]", axis=1)
    semantics["contradicting_evidence"] = ""
    semantics["status"] = semantics["association_status"]
    semantics.rename(columns={"effect": "effect", "ci_lower": "CI_lower", "ci_upper": "CI_upper"})[["state", "hypothesis", "supporting_evidence", "contradicting_evidence", "n", "effect", "CI_lower", "CI_upper", "status"]].to_csv(ROOT / "runs" / run_id / "metrics" / "state_semantics.csv", index=False)
    return result
