from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .download import load_config
from .features import macro_columns, oil_columns

MAIN_MODELS = [f"M{number}" for number in range(13)]
SENSITIVITY_MODELS = ["M2", "M4", "M8", "M9"]


def probability_columns(source: str, k: int = 4) -> list[str]:
    return [f"{source}p_s{state}" for state in range(k)]


def model_probability_source(model_id: str) -> tuple[str | None, int]:
    if model_id in {"M5", "M7"}:
        return "gmm_", 4
    if model_id in {"M6", "M8", "M10", "M12"}:
        return "hmm_", 4
    if model_id == "M11":
        return "hmm_norates_", 4
    if model_id.startswith("M8_K"):
        return f"hmm_k{model_id.split('K')[1]}_", int(model_id.split("K")[1])
    return None, 0


def raw_feature_columns(model_id: str) -> list[str]:
    macro = macro_columns()
    basic = load_config("series")["basic_columns"]
    if model_id in {"M0", "M1"}:
        return []
    if model_id == "M2":
        return basic
    if model_id == "M3":
        return [column for column in macro if column not in oil_columns()]
    if model_id in {"M4", "M9", "M12"}:
        return macro
    if model_id in {"M5", "M6", "M10"}:
        source, k = model_probability_source(model_id)
        return macro + probability_columns(source or "", k)
    if model_id in {"M7", "M8", "M11"} or model_id.startswith("M8_K"):
        return macro
    raise ValueError(model_id)


def required_columns(model_id: str) -> list[str]:
    columns = raw_feature_columns(model_id)
    source, k = model_probability_source(model_id)
    if model_id in {"M7", "M8", "M11", "M12"} or model_id.startswith("M8_K"):
        columns = columns + probability_columns(source or "", k)
    return columns


@dataclass
class SupervisedModel:
    model_id: str
    parameter: float | int | None
    estimator: Any = None
    scaler: StandardScaler | None = None
    experts: list[Any] | None = None
    expert_fallbacks: int = 0
    mean_value: float = 0.0
    m4_parameter: float | None = None

    def design(self, frame: pd.DataFrame, fit: bool = False) -> np.ndarray:
        columns = raw_feature_columns(self.model_id)
        if self.model_id in {"M0", "M1"}:
            return np.empty((len(frame), 0))
        if self.model_id in {"M7", "M8", "M11"} or self.model_id.startswith("M8_K"):
            macro = frame[macro_columns()].to_numpy(dtype=float)
            if fit:
                self.scaler = StandardScaler().fit(macro)
            if self.scaler is None:
                raise ValueError("Missing interaction scaler")
            z = self.scaler.transform(macro)
            source, k = model_probability_source(self.model_id)
            probabilities = frame[probability_columns(source or "", k)].to_numpy(dtype=float)
            return np.column_stack([z, probabilities] + [z * probabilities[:, [state]] for state in range(k)])
        values = frame[columns].to_numpy(dtype=float)
        if self.model_id in {"M9", "M10"}:
            return values
        if fit:
            self.scaler = StandardScaler().fit(values)
        if self.scaler is None:
            raise ValueError("Missing model scaler")
        return self.scaler.transform(values)

    def fit(self, frame: pd.DataFrame, y: np.ndarray) -> "SupervisedModel":
        if self.model_id == "M0":
            self.mean_value = 0.0
            return self
        if self.model_id == "M1":
            self.mean_value = float(np.mean(y))
            return self
        design = self.design(frame, fit=True)
        if self.model_id in {"M9", "M10"}:
            parameters = dict(load_config()["models"]["lightgbm"])
            self.estimator = LGBMRegressor(n_estimators=int(self.parameter or 100), **parameters).fit(design, y)
            return self
        if self.model_id == "M12":
            source, k = model_probability_source(self.model_id)
            probabilities = frame[probability_columns(source or "", k)].to_numpy(dtype=float)
            self.experts = []
            self.expert_fallbacks = 0
            for state in range(k):
                weights = probabilities[:, state]
                ess = weights.sum() ** 2 / np.square(weights).sum() if np.square(weights).sum() > 0 else 0.0
                if ess < 100:
                    self.expert_fallbacks += 1
                    fallback_alpha = self.m4_parameter if self.m4_parameter is not None else self.parameter
                    expert = Ridge(alpha=float(fallback_alpha or 1), fit_intercept=True, solver="svd").fit(design, y)
                else:
                    expert = Ridge(alpha=float(self.parameter or 1), fit_intercept=True, solver="svd").fit(design, y, sample_weight=weights)
                self.experts.append(expert)
            return self
        self.estimator = Ridge(alpha=float(self.parameter or 1), fit_intercept=True, solver="svd").fit(design, y)
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        if self.model_id in {"M0", "M1"}:
            return np.full(len(frame), self.mean_value)
        design = self.design(frame)
        if self.model_id == "M12":
            if self.experts is None:
                raise ValueError("Experts have not been fitted")
            source, k = model_probability_source(self.model_id)
            probabilities = frame[probability_columns(source or "", k)].to_numpy(dtype=float)
            predictions = np.column_stack([expert.predict(design) for expert in self.experts])
            return np.sum(probabilities * predictions, axis=1)
        return np.asarray(self.estimator.predict(design), dtype=float)


def candidate_parameters(model_id: str) -> list[float | int | None]:
    if model_id in {"M0", "M1"}:
        return [None]
    if model_id in {"M9", "M10"}:
        return list(load_config()["models"]["lightgbm_n_estimators"])
    return list(load_config()["models"]["ridge_alphas"])


def active_models(horizon: int, supplements: bool = True) -> list[str]:
    models = MAIN_MODELS if horizon == load_config()["primary_horizon"] else SENSITIVITY_MODELS
    if horizon != load_config()["primary_horizon"]:
        return models
    if not supplements:
        return [f"M{number}" for number in range(11)]
    return models + [f"M8_K{k}" for k in load_config()["hmm"]["sensitivity_k"]]


def common_required_columns(model_ids: list[str]) -> list[str]:
    columns: list[str] = []
    for model_id in model_ids:
        for column in required_columns(model_id):
            if column not in columns:
                columns.append(column)
    return columns
