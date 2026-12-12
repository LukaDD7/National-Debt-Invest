from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml

from .download import ROOT, active_manifest, atomic_json, load_config, sha256_file, utc_now
from .features import macro_columns
from .models import SupervisedModel, candidate_parameters, common_required_columns
from .pipeline import load_prepared, prepare_track, processed_directory
from .states import StateBundle, align_state_means, artifact_sha256, attach_probabilities, fit_state_bundle


class Tee:
    def __init__(self, *streams: Any):
        self.streams = streams

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


def fold_cutoff(year: int) -> pd.Timestamp:
    from .calendar import nyse_sessions
    sessions = nyse_sessions(f"{year - 1}-01-01", f"{year - 1}-12-31")
    return sessions[-1]


def prediction_key(target: str, horizon: int, model_id: str) -> str:
    return f"{target}|h{horizon}|{model_id}"


def state_columns(kind: str, k: int) -> list[str]:
    return [f"p_s{state}" for state in range(k)]


def prediction_model_groups(horizon: int) -> list[list[str]]:
    if horizon != load_config()["primary_horizon"]:
        return [["M0", "M1", "M2", "M4", "M9"], ["M8"]]
    return [
        ["M0", "M1", "M2", "M3", "M4", "M9"],
        ["M5", "M7"],
        ["M6", "M8", "M10"],
        ["M11"],
        ["M12"],
    ] + [[f"M8_K{k}"] for k in load_config()["hmm"]["sensitivity_k"]]


def fit_fold_states(stream: pd.DataFrame, year: int, directories: dict[str, Path]) -> tuple[pd.DataFrame, dict[str, StateBundle], list[dict[str, Any]]]:
    config = load_config()
    cutoff = fold_cutoff(year)
    fold_end = pd.Timestamp(f"{year}-12-31")
    visible = stream[(stream["observation_date"] <= fold_end) & (stream["first_emitted_on"] <= fold_end)].copy()
    specifications = [("hmm", "hmm_", load_config("series")["emission_columns"], 4), ("gmm", "gmm_", load_config("series")["emission_columns"], 4)]
    specifications += [("hmm", "hmm_norates_", load_config("series")["emission_norates_columns"], 4)]
    specifications += [("hmm", f"hmm_k{k}_", load_config("series")["emission_columns"], k) for k in config["hmm"]["sensitivity_k"]]
    attached: pd.DataFrame | None = None
    bundles: dict[str, StateBundle] = {}
    state_records = []
    for kind, prefix, columns, k in specifications:
        artifact = directories["models"] / f"fold_{year}_{prefix}{kind}_k{k}.joblib"
        started = time.monotonic()
        try:
            bundle = fit_state_bundle(visible, columns, pd.Timestamp(config["training_start"]), cutoff, kind, k, artifact)
            probabilities = bundle.probabilities(visible)
            probabilities["fold"] = year
            probabilities["state_kind"] = prefix.rstrip("_")
            probabilities.to_parquet(directories["states"] / f"fold_{year}_{prefix}probabilities.parquet", index=False)
            diagnostics = bundle.diagnostics.copy()
            diagnostics["fold"] = year
            diagnostics["state_kind"] = prefix.rstrip("_")
            diagnostics.to_csv(directories["states"] / f"fold_{year}_{prefix}seed_diagnostics.csv", index=False)
            renamed = probabilities.rename(columns={column: f"{prefix}{column}" for column in state_columns(kind, k)})
            probability_columns = ["observation_date"] + [f"{prefix}{column}" for column in state_columns(kind, k)]
            if attached is None:
                attached = renamed[["observation_date", "first_emitted_on"] + probability_columns[1:]].copy()
            else:
                attached = attached.merge(renamed[probability_columns], on="observation_date", how="outer", validate="one_to_one")
            bundles[prefix] = bundle
            best = diagnostics[diagnostics["valid"]].sort_values(["train_loglikelihood", "seed"], ascending=[False, True]).iloc[0]
            n = int(diagnostics["valid"].sum())
            evaluation = probabilities[probabilities["first_emitted_on"].dt.year == year]
            evaluation_ll = evaluation["log_norm"].mean() if kind == "hmm" and len(evaluation) else np.nan
            state_records.append({
                "fold": year, "state_kind": prefix.rstrip("_"), "kind": kind, "k": k, "status": "success",
                "best_seed": int(best["seed"]), "valid_seeds": n, "train_loglikelihood": float(best["train_loglikelihood"]),
                "evaluation_mean_loglikelihood_per_observation": evaluation_ll,
                "elapsed_seconds": time.monotonic() - started, "artifact_hash": artifact_sha256(bundle),
            })
        except Exception as exc:
            state_records.append({
                "fold": year, "state_kind": prefix.rstrip("_"), "kind": kind, "k": k,
                "status": "failed", "error": f"{type(exc).__name__}: {exc}", "elapsed_seconds": time.monotonic() - started,
            })
            print(f"STATE_FAILURE fold={year} kind={prefix} K={k}: {exc}")
    if attached is None:
        attached = visible[["observation_date", "first_emitted_on"]].copy()
    return attached, bundles, state_records


def attach_fold_probabilities(features: pd.DataFrame, probabilities: pd.DataFrame) -> pd.DataFrame:
    columns = ["observation_date"] + [column for column in probabilities if column.startswith(("hmm_", "gmm_")) and column.endswith(tuple([f"p_s{k}" for k in range(6)]))]
    lookup = probabilities[columns].drop_duplicates("observation_date")
    return features.merge(lookup, left_on="common_observation_date", right_on="observation_date", how="left", validate="many_to_one").drop(columns=["observation_date"])


def models_with_available_inputs(features: pd.DataFrame, model_ids: list[str]) -> list[str]:
    available = []
    for model_id in model_ids:
        required = common_required_columns([model_id])
        if all(column in features for column in required) and features[required].notna().any().all():
            available.append(model_id)
    return available


def process_prediction_task(
    features: pd.DataFrame,
    labels: pd.DataFrame,
    year: int,
    split: str,
    target: str,
    horizon: int,
    model_ids: list[str],
    selected: dict[str, Any] | None,
    directories: dict[str, Path],
    m4_parameter: float | None = None,
) -> tuple[list[pd.DataFrame], list[dict[str, Any]]]:
    cutoff = fold_cutoff(year)
    task_labels = labels[(labels["target"] == target) & (labels["horizon"] == horizon)]
    data = features.merge(task_labels, on="decision_date", how="inner", validate="one_to_one")
    model_ids = models_with_available_inputs(data, model_ids)
    if not model_ids:
        return [], [{"fold": year, "target": target, "horizon": horizon, "model": "ALL", "status": "failed", "error": "No models have valid state inputs"}]
    diagnostics = []
    predictions = []
    input_complete = data["feature_valid"].fillna(False)
    for model_id in model_ids:
        required = common_required_columns([model_id])
        complete = input_complete & data[required].notna().all(axis=1) if required else input_complete
        train = data[
            complete
            & data["eligible"].fillna(False)
            & data["label_value"].notna()
            & (data["decision_date"] >= pd.Timestamp("2007-01-01"))
            & (data["decision_date"] <= cutoff)
            & (data["label_available_date"] <= cutoff)
            & (data["exit_date"] <= cutoff)
        ].copy()
        evaluate = data[complete & (data["decision_date"].dt.year == year) & (data["exit_date"].dt.year == year)].copy()
        if train.empty or evaluate.empty:
            diagnostics.append({"fold": year, "target": target, "horizon": horizon, "model": model_id, "status": "failed", "error": f"Empty train/evaluate: {len(train)}/{len(evaluate)}"})
            continue
        key = prediction_key(target, horizon, model_id)
        if selected is not None and key not in selected:
            diagnostics.append({"fold": year, "target": target, "horizon": horizon, "model": model_id, "status": "failed", "error": "No frozen validation selection"})
            continue
        parameters = candidate_parameters(model_id) if selected is None else [selected[key]["parameter"]]
        for parameter in parameters:
            started = time.monotonic()
            try:
                model = SupervisedModel(model_id=model_id, parameter=parameter, m4_parameter=m4_parameter).fit(train, train["label_value"].to_numpy(dtype=float))
                values = model.predict(evaluate)
                artifact_hash = None
                if selected is not None:
                    artifact = directories["models"] / f"fold_{year}_{target}_h{horizon}_{model_id}.joblib"
                    joblib.dump(model, artifact)
                    artifact_hash = sha256_file(artifact)
                frame = pd.DataFrame({
                    "fold": year, "split": split, "model": model_id, "target": target, "horizon": horizon,
                    "parameter": parameter, "decision_date": evaluate["decision_date"].to_numpy(),
                    "feature_max_available_date": evaluate["feature_max_available_date"].to_numpy(),
                    "entry_date": evaluate["entry_date"].to_numpy(), "exit_date": evaluate["exit_date"].to_numpy(),
                    "label_available_date": evaluate["label_available_date"].to_numpy(),
                    "prediction": values, "actual": evaluate["label_value"].to_numpy(), "valid": True,
                    "evaluation_eligible": (evaluate["eligible"].fillna(False) & evaluate["label_value"].notna()).to_numpy(),
                    "artifact_hash": artifact_hash, "expert_fallbacks": model.expert_fallbacks,
                })
                for column in [
                    "macro_input_max_available_date", "etf_input_max_source_date", "hmm_input_max_available_date",
                    "tlt_ret5_window_start", "tlt_ret5_window_end", "tlt_ret5_observation_count",
                    "tlt_vol20_window_start", "tlt_vol20_window_end", "tlt_vol20_observation_count",
                ]:
                    if column in evaluate:
                        frame[column] = evaluate[column].to_numpy()
                state_probability_columns = [column for column in evaluate if column.startswith(("hmm_", "gmm_")) and "_p_s" in column]
                frame["state_probs"] = [json.dumps({column: float(row[column]) for column in state_probability_columns if pd.notna(row[column])}, sort_keys=True) for _, row in evaluate.iterrows()]
                predictions.append(frame)
                scored = np.isfinite(values) & evaluate["label_value"].notna().to_numpy()
                diagnostics.append({
                    "fold": year, "target": target, "horizon": horizon, "model": model_id, "parameter": parameter,
                    "status": "success", "n_train": len(train), "n_evaluate": len(evaluate), "n_scored": int(scored.sum()),
                    "mse": float(np.mean((values[scored] - evaluate["label_value"].to_numpy()[scored]) ** 2)) if scored.any() else np.nan,
                    "elapsed_seconds": time.monotonic() - started, "expert_fallbacks": model.expert_fallbacks,
                })
            except Exception as exc:
                diagnostics.append({
                    "fold": year, "target": target, "horizon": horizon, "model": model_id, "parameter": parameter,
                    "status": "failed", "error": f"{type(exc).__name__}: {exc}", "elapsed_seconds": time.monotonic() - started,
                })
                print(f"MODEL_FAILURE fold={year} target={target} h={horizon} model={model_id} parameter={parameter}: {exc}")
    return predictions, diagnostics


def choose_frozen_parameters(candidates: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    valid = candidates[candidates["valid"] & (candidates["parameter"].notna() | candidates["model"].isin(["M0", "M1"]))].copy()
    valid = valid[valid["prediction"].notna() & valid["actual"].notna()].copy()
    if "evaluation_eligible" in valid:
        valid = valid[valid["evaluation_eligible"].fillna(False)].copy()
    valid["squared_error"] = (valid["prediction"] - valid["actual"]) ** 2
    grouped = valid.groupby(["target", "horizon", "model", "parameter"], dropna=False).agg(n=("squared_error", "size"), validation_mse=("squared_error", "mean")).reset_index()
    selection: dict[str, Any] = {}
    for (target, horizon, model), group in grouped.groupby(["target", "horizon", "model"]):
        best_mse = group["validation_mse"].min()
        tied = group[np.isclose(group["validation_mse"], best_mse, rtol=0, atol=1e-15)].copy()
        if model in {"M9", "M10"}:
            tied = tied.sort_values("parameter", ascending=True)
        else:
            tied = tied.sort_values("parameter", ascending=False, na_position="first")
        chosen = tied.iloc[0]
        parameter = None if pd.isna(chosen["parameter"]) else chosen["parameter"].item() if hasattr(chosen["parameter"], "item") else chosen["parameter"]
        selection[prediction_key(str(target), int(horizon), str(model))] = {
            "target": str(target), "horizon": int(horizon), "model": str(model), "parameter": parameter,
            "validation_mse": float(chosen["validation_mse"]), "validation_n": int(chosen["n"]),
        }
    return selection, grouped


def state_parameter_outputs(bundles: dict[str, StateBundle], year: int, directories: dict[str, Path]) -> None:
    for prefix, bundle in bundles.items():
        model = bundle.model
        means = bundle.scaler.inverse_transform(model.means_)
        record = {
            "fold": year, "state_kind": prefix.rstrip("_"), "kind": bundle.kind, "k": bundle.n_components,
            "native_state": list(range(bundle.n_components)), "means_original": means.tolist(),
            "means_scaled": model.means_.tolist(), "scaler_mean": bundle.scaler.mean_.tolist(), "scaler_scale": bundle.scaler.scale_.tolist(),
        }
        if bundle.kind == "hmm":
            variances = np.asarray(model.covars_) * np.square(bundle.scaler.scale_)[None, :]
            record.update({
                "variances_original": variances.tolist(), "startprob": model.startprob_.tolist(),
                "transmat": model.transmat_.tolist(), "expected_duration": (1 / (1 - np.diag(model.transmat_))).tolist(),
                "free_parameters": int((bundle.n_components - 1) + bundle.n_components * (bundle.n_components - 1) + 2 * bundle.n_components * len(bundle.columns)),
                "n_train": int(bundle.n_train),
                "bic": float(((bundle.n_components - 1) + bundle.n_components * (bundle.n_components - 1) + 2 * bundle.n_components * len(bundle.columns)) * np.log(bundle.n_train) - 2 * bundle.train_loglikelihood),
            })
        atomic_json(directories["states"] / f"fold_{year}_{prefix}params.json", record)


def git_commit() -> str:
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else "UNCOMMITTED"


def finalize_no_prediction_run(run_id: str, started: float, states: list[dict[str, Any]], diagnostics: list[dict[str, Any]]) -> str:
    run_directory = ROOT / "runs" / run_id
    candidates = pd.DataFrame(columns=["fold", "split", "model", "target", "horizon", "parameter", "decision_date", "prediction", "actual", "valid"])
    predictions = pd.DataFrame(columns=["fold", "split", "model", "target", "horizon", "parameter", "decision_date", "feature_max_available_date", "entry_date", "exit_date", "label_available_date", "prediction", "actual", "valid", "evaluation_eligible", "artifact_hash", "track"])
    for column in ["decision_date", "feature_max_available_date", "entry_date", "exit_date", "label_available_date"]:
        predictions[column] = pd.to_datetime(predictions[column])
    candidate_path = run_directory / "predictions" / "validation_candidates.parquet"
    candidates.to_parquet(candidate_path, index=False)
    track_from_run_id = run_id.rsplit("_", 1)[0]
    predictions["track"] = track_from_run_id
    predictions.to_parquet(run_directory / "predictions" / "predictions.parquet", index=False)
    pd.DataFrame(states).to_csv(run_directory / "states" / "fit_summary.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(run_directory / "logs" / "model_diagnostics.csv", index=False)
    frozen = {
        "track": track_from_run_id, "created_at_utc": utc_now(),
        "selection_rule": "minimum pooled 2014-2016 MSE; ties prefer stronger Ridge regularization or fewer trees",
        "config_sha256": sha256_file(ROOT / "config" / "base.yaml"), "series_sha256": sha256_file(ROOT / "config" / "series.yaml"),
        "validation_candidates_sha256": sha256_file(candidate_path), "git_commit": git_commit(), "selection": {},
    }
    frozen_path = run_directory / "predictions" / "model_selection.json"
    atomic_json(frozen_path, frozen)
    frozen_hash = sha256_file(frozen_path)
    frozen_path.with_suffix(".sha256").write_text(frozen_hash + "\n")
    print(f"FROZEN_SELECTION {frozen_hash}")
    reason = "No valid 2014-2016 candidates under the frozen feature validity and label maturity rules"
    atomic_json(run_directory / "execution_status.json", {"status": "NO_VALID_SAMPLES", "reason": reason, "prediction_count": 0})
    atomic_json(run_directory / "run_metadata.json", {
        "run_id": run_id, "track": track_from_run_id, "started": run_id, "completed_at_utc": utc_now(),
        "elapsed_seconds": time.monotonic() - started, "python": sys.version, "platform": platform.platform(),
        "machine": platform.machine(), "cpu_count": os.cpu_count(), "git_commit": git_commit(),
        "config_sha256": sha256_file(ROOT / "config" / "base.yaml"),
        "input_manifest_sha256": sha256_file(processed_directory(track_from_run_id) / "input_manifest.json"),
        "predictions_sha256": sha256_file(run_directory / "predictions" / "predictions.parquet"),
        "model_selection_sha256": frozen_hash, "execution_status": "NO_VALID_SAMPLES",
    })
    print(f"NO_VALID_SAMPLES {run_id}: {reason}")
    return run_id


def run_experiments(track: str) -> str:
    started = time.monotonic()
    run_id = f"{track}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    run_directory = ROOT / "runs" / run_id
    directories = {name: run_directory / name for name in ["config", "models", "predictions", "states", "backtest", "metrics", "logs"]}
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "config" / "base.yaml", directories["config"] / "base.yaml")
    shutil.copy2(ROOT / "config" / "series.yaml", directories["config"] / "series.yaml")
    log_path = directories["logs"] / "run.log"
    with log_path.open("a") as log:
        stdout, stderr = sys.stdout, sys.stderr
        tee_out, tee_err = Tee(stdout, log), Tee(stderr, log)
        with redirect_stdout(tee_out), redirect_stderr(tee_err):
            print(f"START {run_id} {utc_now()}")
            if not processed_directory(track).joinpath("decision_features.parquet").exists():
                prepare_track(track)
            _, stream, features, labels = load_prepared(track)
            all_candidates = []
            all_predictions = []
            all_diagnostics = []
            all_states = []
            validation_features: dict[int, pd.DataFrame] = {}
            config = load_config()
            for year in config["validation_years"]:
                print(f"VALIDATION_FOLD {year} START {utc_now()}")
                probabilities, bundles, state_records = fit_fold_states(stream, year, directories)
                all_states.extend(state_records)
                state_parameter_outputs(bundles, year, directories)
                fold_features = attach_fold_probabilities(features, probabilities)
                validation_features[year] = fold_features
                for target in config["targets"]:
                    for horizon in config["horizons"]:
                        for model_group in prediction_model_groups(horizon):
                            predictions, diagnostics = process_prediction_task(fold_features, labels, year, "validation", target, horizon, model_group, None, directories)
                            all_candidates.extend(predictions)
                            all_diagnostics.extend(diagnostics)
                pd.DataFrame(all_diagnostics).to_csv(directories["logs"] / "model_diagnostics.csv", index=False)
            if not all_candidates:
                return finalize_no_prediction_run(run_id, started, all_states, all_diagnostics)
            candidates = pd.concat(all_candidates, ignore_index=True)
            candidates_without_m12 = candidates[candidates["model"] != "M12"].copy()
            selection, _ = choose_frozen_parameters(candidates_without_m12)
            m12_candidates = []
            for year in config["validation_years"]:
                for target in config["targets"]:
                    m4_parameter = selection[prediction_key(target, 5, "M4")]["parameter"]
                    predictions, diagnostics = process_prediction_task(validation_features[year], labels, year, "validation", target, 5, ["M12"], None, directories, m4_parameter)
                    m12_candidates.extend(predictions)
                    all_diagnostics.extend(diagnostics)
            candidates = pd.concat([candidates_without_m12] + m12_candidates, ignore_index=True)
            candidate_path = directories["predictions"] / "validation_candidates.parquet"
            candidates.to_parquet(candidate_path, index=False)
            selection, candidate_mse = choose_frozen_parameters(candidates)
            candidate_mse.to_csv(directories["metrics"] / "validation_candidate_mse.csv", index=False)
            frozen = {
                "track": track, "created_at_utc": utc_now(), "selection_rule": "minimum pooled 2014-2016 MSE; ties prefer stronger Ridge regularization or fewer trees",
                "config_sha256": sha256_file(ROOT / "config" / "base.yaml"),
                "series_sha256": sha256_file(ROOT / "config" / "series.yaml"),
                "validation_candidates_sha256": sha256_file(candidate_path), "git_commit": git_commit(), "selection": selection,
            }
            frozen_path = directories["predictions"] / "model_selection.json"
            atomic_json(frozen_path, frozen)
            frozen_hash = sha256_file(frozen_path)
            frozen_path.with_suffix(".sha256").write_text(frozen_hash + "\n")
            print(f"FROZEN_SELECTION {frozen_hash}")
            for split, years in [("historical_oos", config["historical_years"]), ("review_2026", [config["review_year"]])]:
                for year in years:
                    print(f"{split.upper()}_FOLD {year} START {utc_now()}")
                    probabilities, bundles, state_records = fit_fold_states(stream, year, directories)
                    all_states.extend(state_records)
                    state_parameter_outputs(bundles, year, directories)
                    fold_features = attach_fold_probabilities(features, probabilities)
                    for target in config["targets"]:
                        for horizon in config["horizons"]:
                            for model_group in prediction_model_groups(horizon):
                                m4_parameter = selection[prediction_key(target, horizon, "M4")]["parameter"] if horizon == 5 else None
                                predictions, diagnostics = process_prediction_task(fold_features, labels, year, split, target, horizon, model_group, selection, directories, m4_parameter)
                                all_predictions.extend(predictions)
                                all_diagnostics.extend(diagnostics)
                    pd.DataFrame(all_diagnostics).to_csv(directories["logs"] / "model_diagnostics.csv", index=False)
            predictions = pd.concat(all_predictions, ignore_index=True)
            predictions["track"] = track
            predictions["artifact_hash"] = predictions["artifact_hash"].fillna("")
            predictions.to_parquet(directories["predictions"] / "predictions.parquet", index=False)
            pd.DataFrame(all_diagnostics).to_csv(directories["logs"] / "model_diagnostics.csv", index=False)
            pd.DataFrame(all_states).to_csv(directories["states"] / "fit_summary.csv", index=False)
            metadata = {
                "run_id": run_id, "track": track, "started": run_id, "completed_at_utc": utc_now(),
                "elapsed_seconds": time.monotonic() - started, "python": sys.version, "platform": platform.platform(),
                "machine": platform.machine(), "cpu_count": os.cpu_count(), "memory_bytes": os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") if hasattr(os, "sysconf") else None,
                "git_commit": git_commit(), "config_sha256": sha256_file(ROOT / "config" / "base.yaml"),
                "input_manifest_sha256": sha256_file(processed_directory(track) / "input_manifest.json"),
                "predictions_sha256": sha256_file(directories["predictions"] / "predictions.parquet"),
                "model_selection_sha256": frozen_hash,
            }
            atomic_json(run_directory / "run_metadata.json", metadata)
            print(f"WALKFORWARD_COMPLETE {run_id} seconds={metadata['elapsed_seconds']:.2f}")
            from .backtest import run_track_backtests
            from .metrics import run_track_metrics
            run_track_backtests(run_id)
            run_track_metrics(run_id)
            from .state_analysis import run_state_analysis
            run_state_analysis(run_id)
            from .report import generate_run_report
            generate_run_report(run_id)
            print(f"RUN_COMPLETE {run_id}")
    return run_id
