from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score

from .download import ROOT, load_config, track_from_run
from .features import macro_columns
from .pipeline import load_prepared
from .states import align_state_means


def consolidated_probabilities(run_id: str) -> pd.DataFrame:
    directory = ROOT / "runs" / run_id / "states"
    frames = []
    for path in sorted(directory.glob("fold_*_hmm_probabilities.parquet")):
        if "norates" in path.name or "_k" in path.name.replace("hmm_probabilities", ""):
            continue
        frame = pd.read_parquet(path)
        if "state_kind" in frame and not (frame["state_kind"] == "hmm").all():
            continue
        frames.append(frame)
    if not frames:
        raise FileNotFoundError("No main HMM probabilities")
    result = pd.concat(frames, ignore_index=True)
    result.to_parquet(directory / "state_probabilities.parquet", index=False)
    return result


def state_profiles(run_id: str) -> pd.DataFrame:
    track = track_from_run(run_id)
    _, stream, _, _ = load_prepared(track)
    probabilities = consolidated_probabilities(run_id)
    emission = load_config("series")["emission_columns"]
    records = []
    uncertainty = []
    for fold, fold_frame in probabilities.groupby("fold"):
        parameters = json.loads((ROOT / "runs" / run_id / "states" / f"fold_{fold}_hmm_params.json").read_text())
        scales = np.asarray(parameters["scaler_scale"])
        centers = np.asarray(parameters["scaler_mean"])
        merged = stream.merge(fold_frame, on=["observation_date", "first_emitted_on", "sequence_id"], how="inner")
        p_columns = [f"p_s{state}" for state in range(4)]
        for sample, mask in [("train", merged["observation_date"] < pd.Timestamp(f"{fold}-01-01")), ("evaluation", merged["first_emitted_on"].dt.year == fold)]:
            current = merged[mask & merged[emission].notna().all(axis=1)]
            if len(current):
                uncertainty.append(state_uncertainty(current, fold, sample))
            for state, p_column in enumerate(p_columns):
                valid = current[p_column].notna()
                current_state = current[valid]
                weights = current_state[p_column].to_numpy()
                if not len(current_state) or weights.sum() == 0:
                    continue
                for column in emission:
                    values = current_state[column].to_numpy()
                    mean = np.average(values, weights=weights)
                    variance = np.average((values - mean) ** 2, weights=weights)
                    records.append({
                        "fold": fold, "sample": sample, "state": state, "feature": column,
                        "weighted_mean": mean, "weighted_std": np.sqrt(variance),
                        "weighted_mean_scaled": (mean - centers[emission.index(column)]) / scales[emission.index(column)],
                        "weighted_std_scaled": np.sqrt(variance) / scales[emission.index(column)], "n": len(current_state),
                        "state_probability_share": weights.sum() / current[[f"p_s{k}" for k in range(4)]].sum().sum(),
                    })
    result = pd.DataFrame(records)
    result.to_parquet(ROOT / "runs" / run_id / "states" / "state_profiles.parquet", index=False)
    pd.concat(uncertainty, ignore_index=True).to_parquet(ROOT / "runs" / run_id / "states" / "state_uncertainty.parquet", index=False)
    return result


def state_uncertainty(current: pd.DataFrame, fold: int, sample: str) -> pd.DataFrame:
    emission = load_config("series")["emission_columns"]
    config = load_config()["bootstrap"]
    rng = np.random.default_rng(config["seed"])
    n_resamples = config["n_resamples"]
    k = 4
    numerator = np.zeros((n_resamples, k, len(emission)))
    denominator = np.zeros((n_resamples, k))
    for _, segment in current.groupby("sequence_id", sort=True):
        segment = segment.sort_values("observation_date")
        length = len(segment)
        block = min(config["block_length"], length)
        starts = np.arange(length - block + 1)
        needed = int(np.ceil(length / block))
        chosen = rng.choice(starts, size=(n_resamples, needed), replace=True)
        indices = (chosen[:, :, None] + np.arange(block)[None, None, :]).reshape(n_resamples, -1)[:, :length]
        weights = segment[[f"p_s{state}" for state in range(k)]].to_numpy()[indices]
        denominator += weights.sum(axis=1)
        values = segment[emission].to_numpy()
        for feature in range(len(emission)):
            numerator[:, :, feature] += (weights * values[indices, feature][:, :, None]).sum(axis=1)
    means = numerator / denominator[:, :, None]
    shares = denominator / denominator.sum(axis=1, keepdims=True)
    records = []
    for state in range(k):
        records.append({
            "fold": fold, "sample": sample, "state": state, "feature": "STATE_PROBABILITY_SHARE",
            "effect": current[f"p_s{state}"].mean(), "ci_lower": np.quantile(shares[:, state], 0.025),
            "ci_upper": np.quantile(shares[:, state], 0.975), "n": len(current),
            "n_resamples": n_resamples, "block_length": config["block_length"], "seed": config["seed"],
        })
        for feature, column in enumerate(emission):
            records.append({
                "fold": fold, "sample": sample, "state": state, "feature": column,
                "effect": np.average(current[column], weights=current[f"p_s{state}"]),
                "ci_lower": np.quantile(means[:, state, feature], 0.025),
                "ci_upper": np.quantile(means[:, state, feature], 0.975), "n": len(current),
                "n_resamples": n_resamples, "block_length": config["block_length"], "seed": config["seed"],
            })
    return pd.DataFrame(records)


def state_alignment(run_id: str) -> pd.DataFrame:
    directory = ROOT / "runs" / run_id / "states"
    reference_path = directory / "fold_2014_hmm_params.json"
    if not reference_path.exists():
        return pd.DataFrame()
    reference = json.loads(reference_path.read_text())
    reference_means = np.asarray(reference["means_original"])
    reference_scale = np.asarray(reference["scaler_scale"])
    probabilities = consolidated_probabilities(run_id)
    records = []
    for fold in sorted(probabilities["fold"].unique()):
        path = directory / f"fold_{fold}_hmm_params.json"
        if not path.exists():
            continue
        current = json.loads(path.read_text())
        mapping, distance = align_state_means(reference_means, np.asarray(current["means_original"]), reference_scale)
        inverse_mapping = np.empty(4, dtype=int)
        inverse_mapping[mapping] = np.arange(4)
        for aligned, native in enumerate(mapping):
            records.append({"fold": fold, "native_state": int(native), "aligned_state": aligned, "matching_total_squared_distance": distance})
        common = probabilities[probabilities["fold"].isin([2014, fold])]
        pivot = common.pivot_table(index="observation_date", columns="fold", values=[f"p_s{k}" for k in range(4)], aggfunc="first")
        if fold != 2014:
            left = probabilities[probabilities["fold"] == 2014].set_index("observation_date")
            right = probabilities[probabilities["fold"] == fold].set_index("observation_date")
            dates = left.index.intersection(right.index)
            dates = dates[(dates >= pd.Timestamp("2007-01-01")) & (dates <= pd.Timestamp("2013-12-31"))]
            if len(dates):
                left_map = left.loc[dates, [f"p_s{k}" for k in range(4)]].to_numpy().argmax(axis=1)
                right_raw = right.loc[dates, [f"p_s{k}" for k in range(4)]].to_numpy()
                right_map = inverse_mapping[right_raw.argmax(axis=1)]
                ari = adjusted_rand_score(left_map, right_map)
                for state in range(4):
                    records.append({"fold": fold, "native_state": state, "aligned_state": state, "common_dates": len(dates), "map_ari": ari, "probability_correlation": np.corrcoef(left.loc[dates, f"p_s{state}"], right.loc[dates, f"p_s{mapping[state]}"])[0, 1]})
    result = pd.DataFrame(records)
    result.to_parquet(directory / "state_alignment.parquet", index=False)
    return result


def conditional_transmission(run_id: str) -> pd.DataFrame:
    track = track_from_run(run_id)
    _, _, features, labels = load_prepared(track)
    probabilities = consolidated_probabilities(run_id)
    target = labels[(labels["target"] == "y30") & (labels["horizon"] == 5)]
    records = []
    for fold, fold_probabilities in probabilities.groupby("fold"):
        cutoff = pd.Timestamp(f"{fold - 1}-12-31")
        p = fold_probabilities[["observation_date"] + [f"p_s{k}" for k in range(4)]]
        data = features.merge(p, left_on="common_observation_date", right_on="observation_date").merge(target, on="decision_date")
        data = data[data["feature_valid"] & data["eligible"] & (data["decision_date"] >= pd.Timestamp("2007-01-01")) & (data["decision_date"] <= cutoff) & (data["label_available_date"] <= cutoff) & (data["exit_date"] <= cutoff)]
        controls = [column for column in macro_columns() if column != "oil_wti_1"]
        needed = controls + ["oil_wti_1"] + [f"p_s{k}" for k in range(4)]
        data = data.dropna(subset=needed + ["label_value"])
        if len(data) < 100:
            records.append({"fold": fold, "status": "FAILED_INSUFFICIENT_DATA", "n": len(data)})
            continue
        mean = data[["oil_wti_1"] + controls].mean()
        std = data[["oil_wti_1"] + controls].std(ddof=0)
        z = (data[["oil_wti_1"] + controls] - mean) / std
        x = z["oil_wti_1"].to_numpy()
        probabilities_train = data[[f"p_s{k}" for k in range(4)]].to_numpy()
        design = np.column_stack([np.ones(len(data)), x, probabilities_train[:, 1:], x[:, None] * probabilities_train[:, 1:], z[controls].to_numpy()])
        rank = np.linalg.matrix_rank(design)
        fit = sm.OLS(data["label_value"].to_numpy(), design).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
        interaction_indices = np.arange(5, 8)
        if rank < design.shape[1]:
            records.append({"fold": fold, "status": "RANK_DEFICIENT", "n": len(data), "rank": rank, "n_parameters": design.shape[1]})
            continue
        joint = fit.wald_test(np.eye(len(fit.params))[interaction_indices], use_f=False)
        for state in range(4):
            coefficient_index = 1 if state == 0 else 4 + state
            contrast = np.zeros(len(fit.params))
            contrast[1] = 1
            if state:
                contrast[4 + state] = 1
            effect = float(contrast @ fit.params)
            variance = float(contrast @ fit.cov_params() @ contrast)
            records.append({
                "fold": fold, "state": state, "n": len(data), "rank": rank, "n_parameters": design.shape[1],
                "oil_coefficient": effect, "ci_lower": effect - 1.96 * np.sqrt(variance), "ci_upper": effect + 1.96 * np.sqrt(variance),
                "joint_interaction_pvalue": float(joint.pvalue), "status": "OK" if rank == design.shape[1] else "RANK_DEFICIENT",
            })
    result = pd.DataFrame(records)
    result.to_csv(ROOT / "runs" / run_id / "metrics" / "conditional_transmission.csv", index=False)
    return result


def monthly_macro_validation(run_id: str) -> pd.DataFrame:
    track = track_from_run(run_id)
    observations, _, _, _ = load_prepared(track)
    probabilities = consolidated_probabilities(run_id)
    probabilities = probabilities[(probabilities["fold"] >= 2017) & (probabilities["fold"] <= 2025) & (probabilities["first_emitted_on"].dt.year == probabilities["fold"])]
    probabilities["month"] = probabilities["observation_date"].dt.to_period("M")
    monthly_p = probabilities.groupby("month")[[f"p_s{k}" for k in range(4)]].mean()
    records = []
    from .external_validation import correlation_ci
    for series in ["indpro", "cpiaucsl"]:
        values = observations[(observations["series"] == series) & observations["value"].notna()].copy()
        values["month"] = values["observation_date"].dt.to_period("M")
        monthly = values.groupby("month")["value"].last().pct_change(fill_method=None).rename("change")
        joined = monthly_p.join(monthly, how="inner").dropna().reset_index()
        for state in range(4):
            p = f"p_s{state}"
            result = correlation_ci(joined, "change", p, joined["month"])
            records.append({"external_series": series, "state": state, "frequency": "monthly_block", "spearman": result["effect"], **result, "status": "ASSOCIATION_NOT_CAUSAL"})
            for sign, group in joined[joined["change"] != 0].groupby(joined["change"] > 0):
                records.append({"external_series": series, "state": state, "group": "increase" if sign else "decrease", "n": len(group), "effect": group[p].mean(), "status": "DESCRIPTIVE_GROUP_MEAN"})
    result = pd.DataFrame(records)
    testable = result["p_raw"].notna()
    if testable.any():
        from statsmodels.stats.multitest import multipletests
        result.loc[testable, "p_holm"] = multipletests(result.loc[testable, "p_raw"], method="holm")[1]
    return result


def record_absent_hmm_analysis(run_id: str) -> None:
    run_directory = ROOT / "runs" / run_id
    probabilities = pd.DataFrame(columns=["fold", "observation_date", "first_emitted_on", "sequence_id", "state_kind", *[f"p_s{k}" for k in range(4)]])
    probabilities.to_parquet(run_directory / "states" / "state_probabilities.parquet", index=False)
    for name in ["state_profiles", "state_uncertainty", "state_alignment"]:
        pd.DataFrame().to_parquet(run_directory / "states" / f"{name}.parquet", index=False)
    pd.DataFrame([{"status": "NO_VALID_MAIN_HMM", "n": 0}]).to_csv(run_directory / "metrics" / "conditional_transmission.csv", index=False)
    pd.DataFrame([{"external_series": "ALL", "status": "NO_VALID_MAIN_HMM", "association_status": "INCONCLUSIVE", "n": 0}]).to_csv(run_directory / "metrics" / "state_tests.csv", index=False)
    pd.DataFrame([{"external_series": "ALL", "status": "NO_VALID_MAIN_HMM", "association_status": "INCONCLUSIVE", "n": 0}]).to_csv(run_directory / "metrics" / "external_state_tests.csv", index=False)
    pd.DataFrame([{"state": None, "hypothesis": "No valid main HMM; state association cannot be evaluated", "supporting_evidence": "", "contradicting_evidence": "All main HMM folds failed under the frozen validity rules", "n": 0, "effect": np.nan, "CI_lower": np.nan, "CI_upper": np.nan, "status": "INCONCLUSIVE"}]).to_csv(run_directory / "metrics" / "state_semantics.csv", index=False)


def run_state_analysis(run_id: str) -> None:
    fit_summary = pd.read_csv(ROOT / "runs" / run_id / "states" / "fit_summary.csv")
    if not ((fit_summary["state_kind"] == "hmm") & (fit_summary["status"] == "success")).any():
        record_absent_hmm_analysis(run_id)
        return
    state_profiles(run_id)
    state_alignment(run_id)
    conditional_transmission(run_id)
    validations = [monthly_macro_validation(run_id)]
    try:
        from .external_validation import run_external_validation
        validations.append(run_external_validation(run_id))
    except Exception as exc:
        validations.append(pd.DataFrame([{"external_series": "KANZIG_EIA", "status": "FAILED", "error": f"{type(exc).__name__}: {exc}"}]))
    result = pd.concat(validations, ignore_index=True)
    result.to_csv(ROOT / "runs" / run_id / "metrics" / "state_tests.csv", index=False)
    semantics = result[result.get("external_series", pd.Series(index=result.index, dtype=object)) != "KANZIG_DAILY_FRONT_SIGN_GROUP"].copy()
    semantics["hypothesis"] = "State probability is associated with the named external series; no causal shock label"
    semantics["supporting_evidence"] = semantics.apply(lambda row: f"effect={row.get('effect')}, CI=[{row.get('ci_lower')},{row.get('ci_upper')}]", axis=1)
    semantics["contradicting_evidence"] = ""
    if "association_status" not in semantics:
        semantics["association_status"] = "INCONCLUSIVE"
    semantics["association_status"] = semantics["association_status"].fillna("INCONCLUSIVE")
    if "p_holm" not in semantics:
        semantics["p_holm"] = np.nan
    supported = (semantics["n"] >= 30) & (semantics["p_holm"] < 0.05) & ((semantics["ci_lower"] > 0) | (semantics["ci_upper"] < 0))
    semantics.loc[supported, "association_status"] = "SUPPORTED_ASSOCIATION"
    semantics["status"] = semantics["association_status"]
    semantics.rename(columns={"ci_lower": "CI_lower", "ci_upper": "CI_upper"})[["state", "hypothesis", "supporting_evidence", "contradicting_evidence", "n", "effect", "CI_lower", "CI_upper", "status"]].to_csv(ROOT / "runs" / run_id / "metrics" / "state_semantics.csv", index=False)
