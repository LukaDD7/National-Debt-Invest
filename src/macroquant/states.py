from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from .download import load_config, sha256_file


@dataclass
class StateBundle:
    kind: str
    model: Any
    scaler: StandardScaler
    columns: list[str]
    diagnostics: pd.DataFrame
    artifact_path: Path | None = None

    @property
    def n_components(self) -> int:
        return int(self.model.n_components)

    def probabilities(self, stream: pd.DataFrame) -> pd.DataFrame:
        if self.kind == "hmm":
            return filter_stream(stream, self.model, self.scaler, self.columns)
        return gmm_probabilities(stream, self.model, self.scaler, self.columns)


def forward_step(
    x: np.ndarray,
    means: np.ndarray,
    variances: np.ndarray,
    startprob: np.ndarray,
    transmat: np.ndarray,
    prev: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    log_emit = -0.5 * np.sum(np.log(2 * np.pi * variances) + (x - means) ** 2 / variances, axis=1)
    prior = startprob if prev is None else prev @ transmat
    log_prior = np.full_like(prior, -np.inf, dtype=float)
    np.log(prior, out=log_prior, where=prior > 0)
    log_joint = log_prior + log_emit
    log_norm = logsumexp(log_joint)
    if not np.isfinite(log_norm):
        raise ValueError("Invalid HMM normalization")
    return np.exp(log_joint - log_norm), float(log_norm)


def diagonal_variances(model: GaussianHMM) -> np.ndarray:
    variances = np.asarray(model.covars_, dtype=float)
    if variances.shape == (model.n_components, model.n_features, model.n_features):
        variances = np.diagonal(variances, axis1=1, axis2=2)
    if variances.shape != (model.n_components, model.n_features):
        raise ValueError(f"Unexpected covariance shape {variances.shape}")
    return variances


def filter_stream(stream: pd.DataFrame, model: GaussianHMM, scaler: StandardScaler, columns: list[str]) -> pd.DataFrame:
    means = np.asarray(model.means_, dtype=float)
    variances = diagonal_variances(model)
    records = []
    for sequence_id, group in stream.groupby("sequence_id", sort=True):
        previous = None
        for index, row in group.sort_values("observation_date").iterrows():
            values = row[columns].to_numpy(dtype=float)
            record: dict[str, Any] = {
                "observation_date": row["observation_date"], "sequence_id": sequence_id,
                "first_emitted_on": row["first_emitted_on"],
            }
            if not np.isfinite(values).all():
                records.append(record)
                continue
            scaled = scaler.transform(values.reshape(1, -1))[0]
            previous, log_norm = forward_step(scaled, means, variances, model.startprob_, model.transmat_, previous)
            record.update({f"p_s{state}": previous[state] for state in range(model.n_components)})
            record["log_norm"] = log_norm
            records.append(record)
    return pd.DataFrame(records)


def gmm_probabilities(stream: pd.DataFrame, model: GaussianMixture, scaler: StandardScaler, columns: list[str]) -> pd.DataFrame:
    records = []
    for _, row in stream.iterrows():
        record: dict[str, Any] = {
            "observation_date": row["observation_date"], "sequence_id": row["sequence_id"],
            "first_emitted_on": row["first_emitted_on"],
        }
        values = row[columns].to_numpy(dtype=float)
        if np.isfinite(values).all():
            probabilities = model.predict_proba(scaler.transform(values.reshape(1, -1)))[0]
            record.update({f"p_s{state}": value for state, value in enumerate(probabilities)})
            record["log_norm"] = float(model.score_samples(scaler.transform(values.reshape(1, -1)))[0])
        records.append(record)
    return pd.DataFrame(records)


def training_arrays(stream: pd.DataFrame, columns: list[str], start: pd.Timestamp, cutoff: pd.Timestamp) -> tuple[np.ndarray, list[int], pd.DataFrame]:
    selected = stream[(stream["observation_date"] >= start) & (stream["observation_date"] <= cutoff) & (stream["first_emitted_on"] <= cutoff)].copy()
    selected = selected[selected[columns].notna().all(axis=1)]
    if selected.empty:
        raise ValueError("No complete training emissions")
    lengths = [len(group) for _, group in selected.groupby("sequence_id", sort=True) if len(group)]
    if sum(lengths) != len(selected):
        raise ValueError("Sequence lengths do not sum to observations")
    return selected[columns].to_numpy(dtype=float), lengths, selected


def _hmm_seed(
    seed: int,
    X: np.ndarray,
    lengths: list[int],
    n_components: int,
    config: dict[str, Any],
) -> tuple[dict[str, Any], GaussianHMM | None]:
    parameters = {key: config[key] for key in ["covariance_type", "n_iter", "tol", "min_covar", "startprob_prior", "transmat_prior", "implementation"]}
    model = GaussianHMM(n_components=n_components, random_state=seed, **parameters)
    diagnostic: dict[str, Any] = {"seed": seed, "n_components": n_components, "kind": "hmm"}
    try:
        model.fit(X, lengths=lengths)
        history = np.asarray(model.monitor_.history, dtype=float)
        score = float(model.score(X, lengths=lengths))
        filtered = []
        offset = 0
        variances = diagonal_variances(model)
        for length in lengths:
            previous = None
            for row in X[offset: offset + length]:
                previous, _ = forward_step(row, model.means_, variances, model.startprob_, model.transmat_, previous)
                filtered.append(previous)
            offset += length
        state_means = np.asarray(filtered).mean(axis=0)
        variances = diagonal_variances(model)
        diagnostic.update({
            "converged": bool(model.monitor_.converged), "iterations": len(history),
            "train_loglikelihood": score, "history": history.tolist(),
            "max_likelihood_decrease": float(max(0.0, -np.min(np.diff(history)))) if len(history) > 1 else 0.0,
            "min_state_probability": float(state_means.min()), "min_variance": float(variances.min()),
            "startprob_sum_error": float(abs(model.startprob_.sum() - 1)),
            "transmat_row_sum_error": float(np.abs(model.transmat_.sum(axis=1) - 1).max()),
            "finite_parameters": bool(np.isfinite(model.means_).all() and np.isfinite(model.transmat_).all() and np.isfinite(variances).all()),
        })
        diagnostic["valid"] = bool(
            diagnostic["converged"] and diagnostic["finite_parameters"]
            and diagnostic["startprob_sum_error"] <= 1e-8 and diagnostic["transmat_row_sum_error"] <= 1e-8
            and diagnostic["min_variance"] >= 1e-8 and diagnostic["max_likelihood_decrease"] <= 1e-3
            and diagnostic["min_state_probability"] >= 0.02
        )
        return diagnostic, model
    except Exception as exc:
        diagnostic.update({"valid": False, "error": f"{type(exc).__name__}: {exc}"})
        return diagnostic, None


def _gmm_seed(seed: int, X: np.ndarray, n_components: int, config: dict[str, Any]) -> tuple[dict[str, Any], GaussianMixture | None]:
    parameters = {key: config[key] for key in ["covariance_type", "reg_covar", "max_iter", "tol", "n_init"]}
    model = GaussianMixture(n_components=n_components, random_state=seed, **parameters)
    diagnostic: dict[str, Any] = {"seed": seed, "n_components": n_components, "kind": "gmm"}
    try:
        model.fit(X)
        responsibilities = model.predict_proba(X)
        diagnostic.update({
            "converged": bool(model.converged_), "iterations": int(model.n_iter_),
            "train_loglikelihood": float(model.score(X) * len(X)),
            "min_state_probability": float(responsibilities.mean(axis=0).min()),
            "min_variance": float(model.covariances_.min()),
            "finite_parameters": bool(np.isfinite(model.means_).all() and np.isfinite(model.covariances_).all()),
        })
        diagnostic["valid"] = bool(diagnostic["converged"] and diagnostic["finite_parameters"] and diagnostic["min_variance"] >= 1e-8 and diagnostic["min_state_probability"] >= 0.02)
        return diagnostic, model
    except Exception as exc:
        diagnostic.update({"valid": False, "error": f"{type(exc).__name__}: {exc}"})
        return diagnostic, None


def fit_state_bundle(
    stream: pd.DataFrame,
    columns: list[str],
    start: pd.Timestamp,
    cutoff: pd.Timestamp,
    kind: str = "hmm",
    n_components: int = 4,
    artifact_path: Path | None = None,
) -> StateBundle:
    config = load_config()
    X, lengths, _ = training_arrays(stream, columns, start, cutoff)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(X)
    if np.any(np.var(X, axis=0) == 0):
        raise ValueError("Zero-variance emission column")
    if kind not in {"hmm", "gmm"}:
        raise ValueError(kind)
    from joblib import Parallel, delayed
    seed_worker = _hmm_seed if kind == "hmm" else _gmm_seed
    arguments = (scaled, lengths, n_components, config["hmm"]) if kind == "hmm" else (scaled, n_components, config["gmm"])
    fitted = Parallel(n_jobs=load_config()["runtime"]["max_workers"])(
        delayed(seed_worker)(seed, *arguments) for seed in config["hmm"]["seeds"]
    )
    diagnostics = []
    candidates = []
    for diagnostic, model in fitted:
        diagnostics.append(diagnostic)
        if diagnostic["valid"] and model is not None:
            candidates.append((float(diagnostic["train_loglikelihood"]), -diagnostic["seed"], model))
    diagnostics_frame = pd.DataFrame(diagnostics)
    if not candidates:
        raise RuntimeError(f"No valid {kind.upper()} seed for K={n_components}")
    best = max(candidates, key=lambda item: (item[0], item[1]))[2]
    bundle = StateBundle(kind=kind, model=best, scaler=scaler, columns=columns, diagnostics=diagnostics_frame, artifact_path=artifact_path)
    bundle.n_train = len(X)
    bundle.train_loglikelihood = max(candidates, key=lambda item: (item[0], item[1]))[0]
    if artifact_path:
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, artifact_path)
        diagnostics_frame.to_csv(artifact_path.with_suffix(".seeds.csv"), index=False)
        bundle.artifact_path = artifact_path
    return bundle


def attach_probabilities(features: pd.DataFrame, probabilities: pd.DataFrame, prefix: str = "") -> pd.DataFrame:
    probability_columns = [column for column in probabilities if column.startswith("p_s")]
    lookup = probabilities[["observation_date"] + probability_columns].copy()
    if prefix:
        lookup = lookup.rename(columns={column: f"{prefix}{column}" for column in probability_columns})
        probability_columns = [f"{prefix}{column}" for column in probability_columns]
    result = features.merge(lookup, left_on="common_observation_date", right_on="observation_date", how="left", validate="many_to_one")
    return result.drop(columns=["observation_date"])


def align_state_means(reference: np.ndarray, current: np.ndarray, reference_scale: np.ndarray) -> tuple[np.ndarray, float]:
    reference = np.asarray(reference) / reference_scale
    current = np.asarray(current) / reference_scale
    distances = ((reference[:, None, :] - current[None, :, :]) ** 2).sum(axis=2)
    rows, columns = linear_sum_assignment(distances)
    mapping = np.empty(len(reference), dtype=int)
    mapping[rows] = columns
    return mapping, float(distances[rows, columns].sum())


def artifact_sha256(bundle: StateBundle) -> str:
    if bundle.artifact_path is None:
        raise ValueError("Bundle has not been saved")
    return sha256_file(bundle.artifact_path)
