from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .models import FEATURE_COLUMNS, TARGET_COLUMN, epr_moga_predict


@dataclass(frozen=True)
class CandidateSpec:
    name: str
    parameter_grid: list[dict[str, Any]]


CANDIDATE_SPECS = {
    "nrmse_weighted_xgboost": CandidateSpec(
        "nrmse_weighted_xgboost",
        [
            {
                "max_depth": 5,
                "min_child_weight": child_weight,
                "reg_lambda": reg_lambda,
            }
            for child_weight in (1.0, 5.0)
            for reg_lambda in (1.0, 10.0)
        ],
    ),
    "epr_residual_elastic": CandidateSpec(
        "epr_residual_elastic",
        [
            {"alpha": alpha, "l1_ratio": ratio}
            for alpha in (1e-4, 1e-3, 1e-2, 1e-1)
            for ratio in (0.1, 0.9)
        ],
    ),
    "epr_residual_catboost": CandidateSpec(
        "epr_residual_catboost",
        [
            {"depth": depth, "l2_leaf_reg": l2}
            for depth in (3, 5)
            for l2 in (1.0, 10.0)
        ],
    ),
}


def nrmse_curve_weights(frame: pd.DataFrame) -> np.ndarray:
    grouped = frame.groupby("curve_id")[TARGET_COLUMN]
    counts = grouped.transform("size").to_numpy(dtype=float)
    ranges = (grouped.transform("max") - grouped.transform("min")).to_numpy(
        dtype=float
    )
    if np.any(ranges <= 0):
        raise ValueError("NRMSE weights require a positive target range per curve")
    weights = 1.0 / (counts * ranges**2)
    return weights / weights.mean()


def project_nonnegative_monotone(
    frame: pd.DataFrame, prediction: np.ndarray
) -> np.ndarray:
    if len(frame) != len(prediction):
        raise ValueError("Prediction length does not match frame")
    projected = np.empty(len(frame), dtype=float)
    for _, curve in frame.groupby("curve_id", sort=False):
        order = curve["se_over_b"].sort_values().index.to_numpy()
        local_positions = frame.index.get_indexer(order)
        if np.any(local_positions < 0):
            raise ValueError("Could not align curve rows for monotone projection")
        settlement = frame.iloc[local_positions]["se_over_b"].to_numpy(dtype=float)
        values = np.asarray(prediction, dtype=float)[local_positions]
        fitted = IsotonicRegression(increasing=True, y_min=0.0).fit_transform(
            settlement, values
        )
        if np.isclose(settlement[0], 0.0, atol=1e-12):
            fitted[0] = 0.0
            fitted = np.maximum.accumulate(fitted)
        projected[local_positions] = fitted
    if not np.isfinite(projected).all():
        raise ValueError("Projection produced non-finite predictions")
    return projected


def _candidate_features(frame: pd.DataFrame, *, include_anchor: bool) -> np.ndarray:
    values = frame[FEATURE_COLUMNS].to_numpy(dtype=float)
    if not include_anchor:
        return values
    anchor = epr_moga_predict(frame).reshape(-1, 1)
    return np.column_stack([values, anchor])


def _make_candidate_model(
    method: str, parameters: dict[str, Any], seed: int, thread_count: int
) -> Any:
    if method == "nrmse_weighted_xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(
            n_estimators=700,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="reg:squarederror",
            random_state=seed,
            n_jobs=thread_count,
            **parameters,
        )
    if method == "epr_residual_elastic":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "regressor",
                    ElasticNet(
                        alpha=parameters["alpha"],
                        l1_ratio=parameters["l1_ratio"],
                        max_iter=100_000,
                        random_state=seed,
                    ),
                ),
            ]
        )
    if method == "epr_residual_catboost":
        from catboost import CatBoostRegressor

        return CatBoostRegressor(
            iterations=700,
            learning_rate=0.03,
            loss_function="RMSE",
            random_seed=seed,
            thread_count=thread_count,
            verbose=False,
            allow_writing_files=False,
            **parameters,
        )
    raise ValueError(f"Unknown candidate method: {method}")


def fit_predict_candidate(
    method: str,
    parameters: dict[str, Any],
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    seed: int,
    thread_count: int,
) -> np.ndarray:
    if method not in CANDIDATE_SPECS:
        raise ValueError(f"Unknown candidate method: {method}")
    include_anchor = method.startswith("epr_residual_")
    model = _make_candidate_model(method, parameters, seed, thread_count)
    train_x = _candidate_features(train, include_anchor=include_anchor)
    test_x = _candidate_features(test, include_anchor=include_anchor)
    train_y = train[TARGET_COLUMN].to_numpy(dtype=float)
    if include_anchor:
        train_y = train_y - epr_moga_predict(train)
    weights = nrmse_curve_weights(train)
    if isinstance(model, Pipeline):
        model.fit(train_x, train_y, regressor__sample_weight=weights)
    else:
        model.fit(train_x, train_y, sample_weight=weights)
    prediction = np.asarray(model.predict(test_x), dtype=float)
    if include_anchor:
        prediction = epr_moga_predict(test) + prediction
    if not np.isfinite(prediction).all():
        raise ValueError(f"{method} produced non-finite predictions")
    return prediction
