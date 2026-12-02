from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    ConstantKernel,
    Matern,
    RationalQuadratic,
    RBF,
    WhiteKernel,
)
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


FEATURE_COLUMNS = [
    "d_over_b",
    "l_over_b",
    "n_piles",
    "s_over_b",
    "ks",
    "t_over_b",
    "se_over_b",
]
TARGET_COLUMN = "q_over_cu"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    parameter_grid: list[dict[str, Any]]
    supports_sample_weight: bool
    pipeline_weight_parameter: str | None = None


MODEL_SPECS = {
    "ridge": ModelSpec(
        "ridge",
        [{"alpha": value} for value in (1e-4, 1e-2, 1.0, 100.0)],
        True,
        "regressor__sample_weight",
    ),
    "elastic_net": ModelSpec(
        "elastic_net",
        [
            {"alpha": alpha, "l1_ratio": ratio}
            for alpha in (1e-4, 1e-3, 1e-2, 1e-1)
            for ratio in (0.1, 0.5, 0.9)
        ],
        True,
        "regressor__sample_weight",
    ),
    "gradient_boosting": ModelSpec(
        "gradient_boosting",
        [
            {
                "n_estimators": 400,
                "learning_rate": learning_rate,
                "max_depth": depth,
                "min_samples_leaf": leaf,
            }
            for learning_rate in (0.03, 0.08)
            for depth in (2, 3)
            for leaf in (2, 5)
        ],
        True,
    ),
    "hist_gradient_boosting": ModelSpec(
        "hist_gradient_boosting",
        [
            {
                "learning_rate": learning_rate,
                "max_leaf_nodes": leaves,
                "l2_regularization": l2,
            }
            for learning_rate in (0.03, 0.08)
            for leaves in (7, 15)
            for l2 in (0.0, 1.0)
        ],
        True,
    ),
    "random_forest": ModelSpec(
        "random_forest",
        [
            {"max_features": features, "min_samples_leaf": leaf}
            for features in (0.7, 1.0)
            for leaf in (1, 3, 5)
        ],
        True,
    ),
    "extra_trees": ModelSpec(
        "extra_trees",
        [
            {"max_features": features, "min_samples_leaf": leaf}
            for features in (0.7, 1.0)
            for leaf in (1, 3, 5)
        ],
        True,
    ),
    "svr_rbf": ModelSpec(
        "svr_rbf",
        [
            {"C": c_value, "epsilon": epsilon, "gamma": gamma}
            for c_value in (1.0, 10.0, 100.0)
            for epsilon in (0.01, 0.1)
            for gamma in ("scale", 0.1, 1.0)
        ],
        True,
        "regressor__sample_weight",
    ),
    "knn": ModelSpec(
        "knn",
        [
            {"n_neighbors": neighbors, "weights": weights, "p": p}
            for neighbors in (3, 5, 9, 15)
            for weights in ("uniform", "distance")
            for p in (1, 2)
        ],
        False,
    ),
    "gpr": ModelSpec(
        "gpr",
        [
            {"kernel_family": family, "noise": noise}
            for family in ("matern15", "matern25", "rbf", "rational_quadratic")
            for noise in (1e-4, 1e-2)
        ],
        False,
    ),
    "xgboost": ModelSpec(
        "xgboost",
        [
            {
                "max_depth": depth,
                "min_child_weight": child_weight,
                "reg_lambda": reg_lambda,
            }
            for depth in (2, 3, 5)
            for child_weight in (1.0, 5.0)
            for reg_lambda in (1.0, 10.0)
        ],
        True,
    ),
    "lightgbm": ModelSpec(
        "lightgbm",
        [
            {
                "num_leaves": leaves,
                "min_child_samples": child_samples,
                "reg_lambda": reg_lambda,
            }
            for leaves in (7, 15, 31)
            for child_samples in (5, 15)
            for reg_lambda in (0.0, 10.0)
        ],
        True,
    ),
    "catboost": ModelSpec(
        "catboost",
        [
            {
                "depth": depth,
                "l2_leaf_reg": l2,
            }
            for depth in (3, 5, 7)
            for l2 in (1.0, 10.0)
        ],
        True,
    ),
}


def epr_moga_predict(frame: pd.DataFrame) -> np.ndarray:
    d = frame["d_over_b"].to_numpy(dtype=float)
    length = frame["l_over_b"].to_numpy(dtype=float)
    n_piles = frame["n_piles"].to_numpy(dtype=float)
    spacing = frame["s_over_b"].to_numpy(dtype=float)
    ks = frame["ks"].to_numpy(dtype=float)
    thickness = frame["t_over_b"].to_numpy(dtype=float)
    settlement = frame["se_over_b"].to_numpy(dtype=float)

    if np.any(np.column_stack([d, length, n_piles, spacing, ks, thickness]) <= 0):
        raise ValueError(
            "EPR-MOGA Equation 8 is out of domain for non-positive geometry"
        )
    if np.any(settlement < 0):
        raise ValueError("Settlement must be non-negative")

    prediction = np.zeros(len(frame), dtype=float)
    positive = settlement > 0
    d_pos = d[positive]
    length_pos = length[positive]
    n_pos = n_piles[positive]
    spacing_pos = spacing[positive]
    ks_pos = ks[positive]
    thickness_pos = thickness[positive]
    settlement_pos = settlement[positive]
    prediction[positive] = (
        0.48125 * ks_pos**2 * np.sqrt(settlement_pos) / d_pos
        + 0.80541
        * np.sqrt(length_pos)
        * np.log(
            length_pos * n_pos**1.5 * spacing_pos * np.sqrt(settlement_pos)
        )
        + 0.17359
        * length_pos**2
        * ks_pos**2
        / spacing_pos
        * np.log(np.sqrt(length_pos) * ks_pos)
        + 1.9272
        * length_pos**2
        * spacing_pos
        * thickness_pos
        * np.sqrt(settlement_pos)
        + 3.0206 * np.sqrt(d_pos) / np.sqrt(ks_pos)
        + 337.9512
        * d_pos**2
        * n_pos
        * ks_pos**1.5
        * np.sqrt(thickness_pos)
        * np.sqrt(settlement_pos)
        * np.log(d_pos * n_pos**2 * ks_pos * np.sqrt(thickness_pos))
    )
    if not np.isfinite(prediction).all():
        raise ValueError("EPR-MOGA Equation 8 produced non-finite predictions")
    return prediction


def _gpr_kernel(family: str, noise: float, feature_count: int) -> Any:
    length_scale = np.ones(feature_count, dtype=float)
    if family == "matern15":
        core = Matern(length_scale=length_scale, nu=1.5)
    elif family == "matern25":
        core = Matern(length_scale=length_scale, nu=2.5)
    elif family == "rbf":
        core = RBF(length_scale=length_scale)
    elif family == "rational_quadratic":
        core = RationalQuadratic(length_scale=1.0, alpha=1.0)
    else:
        raise ValueError(f"Unknown GPR kernel family: {family}")
    return ConstantKernel(1.0, (1e-3, 1e3)) * core + WhiteKernel(
        noise_level=noise, noise_level_bounds=(1e-7, 1e1)
    )


def make_model(name: str, parameters: dict[str, Any], seed: int) -> Any:
    if name == "ridge":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("regressor", Ridge(alpha=parameters["alpha"])),
            ]
        )
    if name == "elastic_net":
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
    if name == "gradient_boosting":
        return GradientBoostingRegressor(random_state=seed, **parameters)
    if name == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(
            random_state=seed, max_iter=400, **parameters
        )
    if name == "random_forest":
        return RandomForestRegressor(
            n_estimators=700,
            random_state=seed,
            n_jobs=-1,
            max_depth=None,
            **parameters,
        )
    if name == "extra_trees":
        return ExtraTreesRegressor(
            n_estimators=700,
            random_state=seed,
            n_jobs=-1,
            max_depth=None,
            **parameters,
        )
    if name == "svr_rbf":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("regressor", SVR(kernel="rbf", **parameters)),
            ]
        )
    if name == "knn":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("regressor", KNeighborsRegressor(**parameters)),
            ]
        )
    if name == "gpr":
        kernel = _gpr_kernel(
            parameters["kernel_family"], parameters["noise"], len(FEATURE_COLUMNS)
        )
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "regressor",
                    GaussianProcessRegressor(
                        kernel=kernel,
                        normalize_y=True,
                        n_restarts_optimizer=1,
                        random_state=seed,
                    ),
                ),
            ]
        )
    if name == "xgboost":
        try:
            from xgboost import XGBRegressor
        except ImportError as error:
            raise RuntimeError(
                "xgboost is required for the registered strong baseline"
            ) from error
        return XGBRegressor(
            n_estimators=700,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="reg:squarederror",
            random_state=seed,
            n_jobs=-1,
            **parameters,
        )
    if name == "lightgbm":
        try:
            from lightgbm import LGBMRegressor
        except ImportError as error:
            raise RuntimeError(
                "lightgbm is required for the registered strong baseline"
            ) from error
        return LGBMRegressor(
            n_estimators=700,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            n_jobs=-1,
            verbosity=-1,
            **parameters,
        )
    if name == "catboost":
        try:
            from catboost import CatBoostRegressor
        except ImportError as error:
            raise RuntimeError(
                "catboost is required for the registered strong baseline"
            ) from error
        return CatBoostRegressor(
            iterations=700,
            learning_rate=0.03,
            loss_function="RMSE",
            random_seed=seed,
            thread_count=-1,
            verbose=False,
            allow_writing_files=False,
            **parameters,
        )
    raise ValueError(f"Unknown model: {name}")


def fit_model(
    model: Any,
    spec: ModelSpec,
    x: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray,
) -> Any:
    if not spec.supports_sample_weight:
        return model.fit(x, y)
    if spec.pipeline_weight_parameter:
        return model.fit(x, y, **{spec.pipeline_weight_parameter: sample_weight})
    return model.fit(x, y, sample_weight=sample_weight)
