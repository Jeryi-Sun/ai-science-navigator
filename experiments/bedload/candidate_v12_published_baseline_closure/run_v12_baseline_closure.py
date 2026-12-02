#!/usr/bin/env python3
"""Baseline-only closure for the frozen V11 bed-load candidate.

This module deliberately contains no candidate estimator. Candidate predictions
must be loaded from and hash-matched to the frozen V11 artifact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    BaggingRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import BayesianRidge, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import ExtraTreeRegressor


INPUT_COLUMNS = ["Width_m", "Slope", "Q_m3_s", "D16_m", "D50_m", "D84_m", "D90_m"]
LOG_INPUT_COLUMNS = [f"log10_{column}" for column in INPUT_COLUMNS]
DIRECT_2024 = [
    "random_forest",
    "catboost",
    "extra_trees",
    "gradient_boosting",
    "bayesian_ridge",
    "knn",
]
ENSEMBLE_MEMBERS = ["random_forest", "extra_trees", "gradient_boosting", "catboost"]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def append_failure(output_dir: Path, stage: str, error: BaseException, attempt: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at_utc": utc_now(),
        "stage": stage,
        "attempt": int(attempt),
        "error_type": type(error).__name__,
        "error": str(error),
        "traceback": traceback.format_exc(),
        "silent_fallback_used": False,
        "retry_then_raise": True,
    }
    with (output_dir / "failure_ledger.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def build_model_registry() -> dict[str, dict[str, Any]]:
    """Return the preregistered stable model/configuration registry."""
    return {
        "ridge": {
            "origin": "reference",
            "stochastic": False,
            "configs": [{"alpha": value} for value in [0.01, 0.1, 1.0, 10.0, 100.0]],
        },
        "bayesian_ridge": {
            "origin": "direct_2024",
            "stochastic": False,
            "configs": [
                {"alpha_1": 4.82e-4, "lambda_1": 1.0e-3},
                {"alpha_1": 1.0e-6, "lambda_1": 1.0e-6},
            ],
        },
        "knn": {
            "origin": "direct_2024",
            "stochastic": False,
            "configs": [
                {"n_neighbors": k, "weights": weight}
                for weight in ["uniform", "distance"]
                for k in [6, 15, 30, 60]
            ],
        },
        "random_forest": {
            "origin": "direct_2024",
            "stochastic": True,
            "configs": [
                {"n_estimators": 472, "max_depth": 29, "min_samples_leaf": 4},
                {"n_estimators": 500, "max_depth": None, "min_samples_leaf": 2},
                {"n_estimators": 500, "max_depth": 12, "min_samples_leaf": 5},
                {"n_estimators": 500, "max_depth": 6, "min_samples_leaf": 10},
            ],
        },
        "extra_trees": {
            "origin": "direct_2024",
            "stochastic": True,
            "configs": [
                {"n_estimators": 183, "max_depth": 17, "min_samples_leaf": 3},
                {"n_estimators": 500, "max_depth": None, "min_samples_leaf": 2},
                {"n_estimators": 500, "max_depth": 12, "min_samples_leaf": 5},
                {"n_estimators": 500, "max_depth": 6, "min_samples_leaf": 10},
            ],
        },
        "gradient_boosting": {
            "origin": "direct_2024",
            "stochastic": True,
            "configs": [
                {
                    "n_estimators": 406,
                    "max_depth": 6,
                    "min_samples_leaf": 6,
                    "learning_rate": 0.033,
                },
                {
                    "n_estimators": 500,
                    "max_depth": 2,
                    "min_samples_leaf": 5,
                    "learning_rate": 0.03,
                },
                {
                    "n_estimators": 400,
                    "max_depth": 3,
                    "min_samples_leaf": 10,
                    "learning_rate": 0.05,
                },
                {
                    "n_estimators": 250,
                    "max_depth": 2,
                    "min_samples_leaf": 20,
                    "learning_rate": 0.08,
                },
            ],
        },
        "catboost": {
            "origin": "direct_2024",
            "stochastic": True,
            "configs": [
                {"iterations": 461, "depth": 15, "learning_rate": 0.045},
                {"iterations": 600, "depth": 6, "learning_rate": 0.03},
                {"iterations": 500, "depth": 8, "learning_rate": 0.045},
                {"iterations": 400, "depth": 10, "learning_rate": 0.03},
            ],
        },
        "hist_gradient_boosting": {
            "origin": "adjacent_family",
            "stochastic": True,
            "configs": [
                {"max_leaf_nodes": 7, "min_samples_leaf": 30, "l2_regularization": 0.0},
                {"max_leaf_nodes": 15, "min_samples_leaf": 50, "l2_regularization": 1.0},
                {"max_leaf_nodes": 31, "min_samples_leaf": 100, "l2_regularization": 1.0},
                {"max_leaf_nodes": 15, "min_samples_leaf": 200, "l2_regularization": 10.0},
            ],
        },
        "xgboost": {
            "origin": "adjacent_family",
            "stochastic": True,
            "configs": [
                {
                    "n_estimators": 400,
                    "max_depth": 3,
                    "learning_rate": 0.03,
                    "min_child_weight": 10,
                    "subsample": 0.8,
                    "colsample_bytree": 0.9,
                },
                {
                    "n_estimators": 500,
                    "max_depth": 5,
                    "learning_rate": 0.03,
                    "min_child_weight": 20,
                    "subsample": 0.8,
                    "colsample_bytree": 0.9,
                },
                {
                    "n_estimators": 300,
                    "max_depth": 2,
                    "learning_rate": 0.05,
                    "min_child_weight": 10,
                    "subsample": 1.0,
                    "colsample_bytree": 1.0,
                },
            ],
        },
        "bagged_extra_tree": {
            "origin": "adjacent_family",
            "stochastic": True,
            "configs": [
                {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 2},
                {"n_estimators": 300, "max_depth": 12, "min_samples_leaf": 5},
                {"n_estimators": 300, "max_depth": 6, "min_samples_leaf": 10},
            ],
        },
        "rbf_svr": {
            "origin": "adjacent_family",
            "stochastic": False,
            "configs": [
                {"C": c, "epsilon": epsilon, "gamma": "scale"}
                for c in [1.0, 10.0, 100.0]
                for epsilon in [0.05, 0.1]
            ],
        },
    }


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    work = frame.copy()
    numeric = INPUT_COLUMNS + ["qb_Measured_g_s_m"]
    values = work[numeric].to_numpy(float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("all inputs and targets must be finite and strictly positive")
    logs = np.log10(work[INPUT_COLUMNS].to_numpy(float))
    for index, column in enumerate(LOG_INPUT_COLUMNS):
        work[column] = logs[:, index]
    work["observed_log10"] = np.log10(work["qb_Measured_g_s_m"].to_numpy(float))
    return work


def assign_group_folds(frame: pd.DataFrame, n_splits: int, seed: int) -> pd.Series:
    """Balanced deterministic fold assignment that never splits a site."""
    counts = frame.groupby("River_Name", as_index=False).size().rename(columns={"size": "rows"})
    if len(counts) < n_splits:
        raise ValueError("number of sites must be at least n_splits")
    rng = np.random.default_rng(seed)
    counts["tie"] = rng.random(len(counts))
    counts = counts.sort_values(["rows", "tie", "River_Name"], ascending=[False, True, True])
    fold_rows = [0] * n_splits
    fold_sites = [0] * n_splits
    assignment: dict[str, int] = {}
    for record in counts.itertuples(index=False):
        fold = min(range(n_splits), key=lambda value: (fold_sites[value], fold_rows[value], value))
        assignment[str(record.River_Name)] = fold
        fold_rows[fold] += int(record.rows)
        fold_sites[fold] += 1
    result = frame["River_Name"].astype(str).map(assignment)
    if result.isna().any():
        raise RuntimeError("failed to assign every site")
    return result.astype(int)


def mean_site_mae(frame: pd.DataFrame, prediction: np.ndarray) -> float:
    values = np.asarray(prediction, float)
    if len(frame) != len(values) or not np.isfinite(values).all():
        raise ValueError("prediction is non-finite or has the wrong length")
    errors = np.abs(frame["observed_log10"].to_numpy(float) - values)
    sites = pd.DataFrame(
        {"River_Name": frame["River_Name"].to_numpy(), "absolute_error": errors}
    ).groupby("River_Name")["absolute_error"].mean()
    return float(sites.mean())


def make_estimator(name: str, config: dict[str, Any], seed: int) -> Any:
    if name == "ridge":
        return Pipeline([("scale", StandardScaler()), ("model", Ridge(**config))])
    if name == "bayesian_ridge":
        return Pipeline([("scale", MinMaxScaler()), ("model", BayesianRidge(**config))])
    if name == "knn":
        return Pipeline([("scale", MinMaxScaler()), ("model", KNeighborsRegressor(**config))])
    if name == "random_forest":
        return RandomForestRegressor(**config, random_state=seed, n_jobs=8, max_features=1.0)
    if name == "extra_trees":
        return ExtraTreesRegressor(**config, random_state=seed, n_jobs=8, max_features=1.0)
    if name == "gradient_boosting":
        return GradientBoostingRegressor(**config, random_state=seed, loss="squared_error")
    if name == "catboost":
        from catboost import CatBoostRegressor

        return CatBoostRegressor(
            **config,
            random_seed=seed,
            loss_function="RMSE",
            verbose=False,
            allow_writing_files=False,
            thread_count=8,
        )
    if name == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(
            **config,
            random_state=seed,
            loss="absolute_error",
            learning_rate=0.05,
            max_iter=400,
        )
    if name == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(
            **config,
            random_state=seed,
            n_jobs=8,
            objective="reg:squarederror",
            reg_lambda=1.0,
            tree_method="hist",
        )
    if name == "bagged_extra_tree":
        tree = ExtraTreeRegressor(
            max_depth=config["max_depth"],
            min_samples_leaf=config["min_samples_leaf"],
            random_state=seed,
        )
        return BaggingRegressor(
            estimator=tree,
            n_estimators=config["n_estimators"],
            random_state=seed,
            n_jobs=8,
        )
    if name == "rbf_svr":
        return Pipeline([("scale", StandardScaler()), ("model", SVR(kernel="rbf", **config))])
    raise KeyError(f"unknown baseline family: {name}")


def retry_fit_predict(
    estimator_factory: Callable[[], Any],
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    output_dir: Path | None,
    stage: str,
) -> np.ndarray:
    last_error: BaseException | None = None
    for attempt in [1, 2]:
        try:
            estimator = estimator_factory()
            estimator.fit(x_train, y_train)
            prediction = np.asarray(estimator.predict(x_test), float).reshape(-1)
            if len(prediction) != len(x_test) or not np.isfinite(prediction).all():
                raise ValueError("estimator emitted invalid predictions")
            return prediction
        except BaseException as error:  # retry exact operation, then raise
            last_error = error
            if output_dir is not None:
                append_failure(output_dir, stage, error, attempt)
            if attempt == 2:
                raise
    raise RuntimeError("unreachable retry state") from last_error


def select_and_predict_family(
    name: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    specification: dict[str, Any],
    inner_splits: int,
    inner_seed: int,
    model_seeds: list[int],
    output_dir: Path | None,
    outer_fold: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Nested-select a baseline using train sites only, then predict outer test."""
    started = time.monotonic()
    train_work = train.reset_index(drop=True)
    test_work = test.reset_index(drop=True)
    inner_assignment = assign_group_folds(train_work, inner_splits, inner_seed)
    x_all = train_work[LOG_INPUT_COLUMNS].to_numpy(float)
    y_all = train_work["observed_log10"].to_numpy(float)
    x_test = test_work[LOG_INPUT_COLUMNS].to_numpy(float)
    config_records: list[dict[str, Any]] = []
    config_oof: list[np.ndarray] = []
    for config_index, config in enumerate(specification["configs"]):
        oof = np.full(len(train_work), np.nan, dtype=float)
        fold_scores: list[float] = []
        for inner_fold in range(inner_splits):
            validation_mask = inner_assignment.to_numpy() == inner_fold
            training_mask = ~validation_mask
            stage = (
                f"outer_{outer_fold}/{name}/config_{config_index}/inner_{inner_fold}"
            )
            prediction = retry_fit_predict(
                lambda n=name, c=dict(config): make_estimator(n, c, model_seeds[0]),
                x_all[training_mask],
                y_all[training_mask],
                x_all[validation_mask],
                output_dir,
                stage,
            )
            oof[validation_mask] = prediction
            fold_scores.append(
                mean_site_mae(train_work.loc[validation_mask], prediction)
            )
        if not np.isfinite(oof).all():
            raise RuntimeError(f"{name} config {config_index} did not cover all inner rows")
        score = mean_site_mae(train_work, oof)
        config_oof.append(oof)
        config_records.append(
            {
                "config_index": config_index,
                "config": config,
                "inner_oof_mean_site_mae_log10": score,
                "inner_fold_mean_site_mae_log10": fold_scores,
            }
        )
    selected_index = min(
        range(len(config_records)),
        key=lambda index: (config_records[index]["inner_oof_mean_site_mae_log10"], index),
    )
    selected_config = specification["configs"][selected_index]
    seeds = model_seeds if specification["stochastic"] else [model_seeds[0]]
    outer_seed_predictions = []
    seed_runtimes = []
    for seed in seeds:
        seed_started = time.monotonic()
        outer_seed_predictions.append(
            retry_fit_predict(
                lambda n=name, c=dict(selected_config), s=seed: make_estimator(n, c, s),
                x_all,
                y_all,
                x_test,
                output_dir,
                f"outer_{outer_fold}/{name}/final_seed_{seed}",
            )
        )
        seed_runtimes.append({"seed": seed, "runtime_seconds": time.monotonic() - seed_started})
    outer_prediction = np.mean(np.vstack(outer_seed_predictions), axis=0)
    record = {
        "outer_fold": outer_fold,
        "family": name,
        "origin": specification["origin"],
        "outer_train_rows": int(len(train_work)),
        "outer_train_sites": int(train_work["River_Name"].nunique()),
        "outer_test_rows": int(len(test_work)),
        "outer_test_sites": int(test_work["River_Name"].nunique()),
        "inner_splits": inner_splits,
        "inner_assignment_seed": inner_seed,
        "config_records": config_records,
        "selected_config_index": selected_index,
        "selected_config": selected_config,
        "selected_inner_oof_mean_site_mae_log10": config_records[selected_index][
            "inner_oof_mean_site_mae_log10"
        ],
        "final_seeds": seeds,
        "seed_runtimes": seed_runtimes,
        "runtime_seconds": time.monotonic() - started,
        "outer_test_targets_used_for_selection": False,
    }
    return outer_prediction, config_oof[selected_index], record


def load_observations(workbook: Path) -> pd.DataFrame:
    observations = pd.read_excel(workbook, sheet_name="Observational Data", usecols="A:K")
    observations = observations.rename(columns={observations.columns[0]: "Sample Number"})
    expected = [
        "Sample Number",
        "ID",
        "River_Name",
        "Width_m",
        "Slope",
        "Q_m3_s",
        "D16_m",
        "D50_m",
        "D84_m",
        "D90_m",
        "qb_Measured_g_s_m",
    ]
    if list(observations.columns) != expected:
        raise ValueError(f"unexpected observation schema: {list(observations.columns)!r}")
    observations["Sample Number"] = observations["Sample Number"].astype(int)
    if observations["Sample Number"].duplicated().any():
        raise ValueError("Sample Number is not unique")
    return add_features(observations)


def validate_and_merge_inputs(
    workbook: Path,
    fold_manifest_path: Path,
    candidate_path: Path,
    protocol: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    actual_hashes = {
        "workbook_sha256": sha256(workbook),
        "outer_manifest_sha256": sha256(fold_manifest_path),
        "candidate_predictions_sha256": sha256(candidate_path),
    }
    expected_hashes = {
        "workbook_sha256": protocol["data"]["workbook_sha256"],
        "outer_manifest_sha256": protocol["folds"]["outer_manifest_sha256"],
        "candidate_predictions_sha256": protocol["candidate"]["predictions_sha256"],
    }
    if actual_hashes != expected_hashes:
        raise RuntimeError(f"frozen input hash mismatch: {actual_hashes!r} != {expected_hashes!r}")
    observations = load_observations(workbook)
    folds = pd.read_csv(fold_manifest_path)
    candidate = pd.read_csv(candidate_path)
    fold_columns = ["Sample Number", "River_Name", "outer_fold"]
    candidate_columns = [
        "Sample Number",
        "River_Name",
        "outer_fold",
        "observed_log10",
        protocol["candidate"]["prediction_column"],
    ]
    if not set(fold_columns).issubset(folds) or not set(candidate_columns).issubset(candidate):
        raise ValueError("frozen artifacts are missing required columns")
    if folds["Sample Number"].duplicated().any() or candidate["Sample Number"].duplicated().any():
        raise ValueError("frozen artifacts contain duplicate Sample Number values")
    merged = observations.merge(
        folds[fold_columns], on=["Sample Number", "River_Name"], how="inner", validate="one_to_one"
    )
    candidate_small = candidate[candidate_columns].rename(
        columns={
            "outer_fold": "candidate_outer_fold",
            "observed_log10": "candidate_observed_log10",
        }
    )
    merged = merged.merge(
        candidate_small,
        on=["Sample Number", "River_Name"],
        how="inner",
        validate="one_to_one",
    )
    if len(merged) != protocol["data"]["expected_rows"]:
        raise RuntimeError(f"merged row count is {len(merged)}")
    if merged["River_Name"].nunique() != protocol["data"]["expected_sites"]:
        raise RuntimeError("merged site count mismatch")
    if not np.array_equal(
        merged["outer_fold"].to_numpy(int), merged["candidate_outer_fold"].to_numpy(int)
    ):
        raise RuntimeError("candidate and manifest outer folds differ")
    if not np.allclose(
        merged["observed_log10"], merged["candidate_observed_log10"], atol=1e-12, rtol=0.0
    ):
        raise RuntimeError("candidate artifact targets differ from workbook")
    if (merged.groupby("River_Name")["outer_fold"].nunique() > 1).any():
        raise RuntimeError("a site appears in more than one outer fold")
    rows_by_fold = merged.groupby("outer_fold").size().sort_index().tolist()
    sites_by_fold = merged.groupby("outer_fold")["River_Name"].nunique().sort_index().tolist()
    if rows_by_fold != protocol["folds"]["expected_outer_fold_rows"]:
        raise RuntimeError(f"outer row counts differ: {rows_by_fold}")
    if sites_by_fold != protocol["folds"]["expected_outer_fold_sites"]:
        raise RuntimeError(f"outer site counts differ: {sites_by_fold}")
    return merged, {**actual_hashes, "rows_by_fold": rows_by_fold, "sites_by_fold": sites_by_fold}


def run_tabular_closure(
    frame: pd.DataFrame,
    protocol: dict[str, Any],
    output_dir: Path,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    registry = build_model_registry()
    all_predictions: list[pd.DataFrame] = []
    ledger: list[dict[str, Any]] = []
    for outer_fold in range(protocol["folds"]["outer_splits"]):
        train = frame.loc[frame["outer_fold"] != outer_fold].copy()
        test = frame.loc[frame["outer_fold"] == outer_fold].copy()
        if set(train["River_Name"]) & set(test["River_Name"]):
            raise RuntimeError(f"site leakage in outer fold {outer_fold}")
        fold_output = test[
            [
                "Sample Number",
                "River_Name",
                "outer_fold",
                "observed_log10",
                protocol["candidate"]["prediction_column"],
            ]
        ].reset_index(drop=True)
        selected_inner_predictions: dict[str, np.ndarray] = {}
        fold_records: dict[str, dict[str, Any]] = {}
        for name, specification in registry.items():
            outer_prediction, inner_prediction, record = select_and_predict_family(
                name,
                train,
                test,
                specification,
                inner_splits=protocol["folds"]["inner_splits"],
                inner_seed=protocol["folds"]["assignment_seed"] + outer_fold,
                model_seeds=protocol["model_seeds"],
                output_dir=output_dir,
                outer_fold=outer_fold,
            )
            fold_output[name] = outer_prediction
            selected_inner_predictions[name] = inner_prediction
            fold_records[name] = record
            ledger.append(record)
        inner_ensemble = train[["River_Name", "observed_log10"]].reset_index(drop=True)
        for name in ENSEMBLE_MEMBERS:
            inner_ensemble[name] = selected_inner_predictions[name]
        outer_ensemble = fold_output[ENSEMBLE_MEMBERS]
        ensemble_predictions, ensemble_metadata = build_2024_ensembles(
            inner_ensemble, outer_ensemble
        )
        for name, values in ensemble_predictions.items():
            fold_output[name] = values
        best_family = min(
            DIRECT_2024,
            key=lambda name: (
                fold_records[name]["selected_inner_oof_mean_site_mae_log10"], name
            ),
        )
        fold_output["nested_best_published_tabular"] = fold_output[best_family]
        ledger.append(
            {
                "outer_fold": outer_fold,
                "family": "published_2024_ensembles",
                "origin": "direct_2024",
                "ensemble_metadata": ensemble_metadata,
                "nested_best_selected_family": best_family,
                "nested_best_selected_inner_oof_mean_site_mae_log10": fold_records[
                    best_family
                ]["selected_inner_oof_mean_site_mae_log10"],
                "outer_test_targets_used_for_selection": False,
            }
        )
        all_predictions.append(fold_output)
        partial = pd.concat(all_predictions, ignore_index=True).sort_values("Sample Number")
        partial.to_csv(output_dir / "tabular_predictions.partial.csv", index=False)
        write_json(output_dir / "baseline_selection_ledger.partial.json", ledger)
    result = pd.concat(all_predictions, ignore_index=True).sort_values("Sample Number")
    if len(result) != protocol["data"]["expected_rows"] or result["Sample Number"].duplicated().any():
        raise RuntimeError("tabular OOF predictions do not cover each row exactly once")
    return result, ledger


def build_2024_ensembles(
    inner_oof: pd.DataFrame, outer_base: pd.DataFrame
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    missing_inner = set(["River_Name", "observed_log10", *ENSEMBLE_MEMBERS]) - set(inner_oof)
    missing_outer = set(ENSEMBLE_MEMBERS) - set(outer_base)
    if missing_inner or missing_outer:
        raise ValueError(f"ensemble inputs missing: inner={missing_inner}, outer={missing_outer}")
    x_inner = inner_oof[ENSEMBLE_MEMBERS].to_numpy(float)
    x_outer = outer_base[ENSEMBLE_MEMBERS].to_numpy(float)
    y_inner = inner_oof["observed_log10"].to_numpy(float)
    if not np.isfinite(x_inner).all() or not np.isfinite(x_outer).all():
        raise ValueError("ensemble predictions must be finite")
    errors: dict[str, float] = {}
    for name in ENSEMBLE_MEMBERS:
        errors[name] = mean_site_mae(inner_oof, inner_oof[name].to_numpy(float))
    raw_weights = {name: 1.0 / max(error, 1e-12) for name, error in errors.items()}
    denominator = sum(raw_weights.values())
    weights = {name: value / denominator for name, value in raw_weights.items()}
    weighted = sum(weights[name] * outer_base[name].to_numpy(float) for name in ENSEMBLE_MEMBERS)
    voting = x_outer.mean(axis=1)
    counts = inner_oof.groupby("River_Name")["observed_log10"].transform("size").to_numpy(float)
    sample_weight = 1.0 / counts
    stacker = LinearRegression()
    stacker.fit(x_inner, y_inner, sample_weight=sample_weight)
    stacked = np.asarray(stacker.predict(x_outer), float)
    return {
        "voting_2024": voting,
        "inverse_inner_mae_2024": weighted,
        "linear_stacking_2024": stacked,
    }, {
        "inner_member_mean_site_mae": errors,
        "inverse_inner_mae_weights": weights,
        "stacking_coefficients": {
            name: float(value) for name, value in zip(ENSEMBLE_MEMBERS, stacker.coef_)
        },
        "stacking_intercept": float(stacker.intercept_),
        "outer_targets_used": False,
    }


def aggregate_seed_predictions(runs: pd.DataFrame, expected_seeds: list[int]) -> pd.DataFrame:
    required = {
        "Sample Number",
        "River_Name",
        "outer_fold",
        "seed",
        "official_ann_prediction",
    }
    if not required.issubset(runs):
        raise ValueError(f"ANN prediction columns missing: {required - set(runs)}")
    expected = set(int(value) for value in expected_seeds)
    coverage = runs.groupby("Sample Number")["seed"].agg(lambda values: set(map(int, values)))
    if not coverage.map(lambda values: values == expected).all():
        raise ValueError("each ANN row must have exactly the frozen seed set")
    if runs.duplicated(["Sample Number", "seed"]).any():
        raise ValueError("duplicate ANN row/seed prediction")
    identity = runs.groupby("Sample Number").agg(
        River_Name_count=("River_Name", "nunique"),
        outer_fold_count=("outer_fold", "nunique"),
    )
    if (identity != 1).any().any():
        raise ValueError("ANN seed runs disagree on row identity")
    aggregated = (
        runs.groupby(["Sample Number", "River_Name", "outer_fold"], as_index=False)[
            "official_ann_prediction"
        ]
        .mean()
        .rename(columns={"official_ann_prediction": "official_ann_2023"})
        .sort_values("Sample Number")
        .reset_index(drop=True)
    )
    return aggregated


def paired_site_statistics(
    improvements: np.ndarray,
    seed: int,
    bootstrap_count: int,
    permutation_count: int,
) -> dict[str, Any]:
    values = np.asarray(improvements, float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("paired improvements must be a finite one-dimensional array")
    rng = np.random.default_rng(seed)
    bootstrap = np.empty(bootstrap_count, dtype=float)
    for start in range(0, bootstrap_count, 1000):
        stop = min(start + 1000, bootstrap_count)
        indices = rng.integers(0, len(values), size=(stop - start, len(values)))
        bootstrap[start:stop] = values[indices].mean(axis=1)
    exceed = 0
    observed = abs(float(values.mean()))
    for start in range(0, permutation_count, 1000):
        stop = min(start + 1000, permutation_count)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(stop - start, len(values)))
        permuted = (signs * values).mean(axis=1)
        exceed += int(np.sum(np.abs(permuted) >= observed - 1e-15))
    return {
        "sites": int(len(values)),
        "mean_improvement": float(values.mean()),
        "median_improvement": float(np.median(values)),
        "standard_deviation": float(values.std(ddof=1)),
        "improved_site_count": int(np.sum(values > 0)),
        "improved_site_fraction": float(np.mean(values > 0)),
        "bootstrap_ci95": [
            float(np.quantile(bootstrap, 0.025)),
            float(np.quantile(bootstrap, 0.975)),
        ],
        "sign_flip_two_sided_p": float((exceed + 1) / (permutation_count + 1)),
        "bootstrap_resamples": int(bootstrap_count),
        "sign_flip_permutations": int(permutation_count),
    }


def evaluate_predictions(
    frame: pd.DataFrame,
    baseline_columns: list[str],
    protocol: dict[str, Any],
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    candidate = protocol["candidate"]["prediction_column"]
    methods = [candidate, *baseline_columns]
    required = {"Sample Number", "River_Name", "outer_fold", "observed_log10", *methods}
    if not required.issubset(frame):
        raise ValueError(f"evaluation columns missing: {required - set(frame)}")
    if frame["Sample Number"].duplicated().any():
        raise ValueError("each row must have exactly one OOF prediction")
    if (frame.groupby("River_Name")["outer_fold"].nunique() > 1).any():
        raise RuntimeError("a site appears in more than one outer fold")
    per_site_records = []
    per_fold_records = []
    summaries: dict[str, dict[str, Any]] = {}
    for method in methods:
        prediction = frame[method].to_numpy(float)
        if not np.isfinite(prediction).all():
            raise ValueError(f"{method} has non-finite predictions")
        work = frame[["Sample Number", "River_Name", "outer_fold", "observed_log10"]].copy()
        work["absolute_error"] = np.abs(prediction - work["observed_log10"].to_numpy(float))
        work["signed_error"] = prediction - work["observed_log10"].to_numpy(float)
        sites = work.groupby(["River_Name", "outer_fold"], as_index=False).agg(
            rows=("Sample Number", "size"),
            mae_log10=("absolute_error", "mean"),
            rmse_log10=("signed_error", lambda values: float(np.sqrt(np.mean(np.square(values))))),
            median_signed_error_log10=("signed_error", "median"),
        )
        sites.insert(0, "method", method)
        per_site_records.append(sites)
        fold_metrics = sites.groupby("outer_fold", as_index=False).agg(
            sites=("River_Name", "size"),
            mean_site_mae_log10=("mae_log10", "mean"),
            median_site_mae_log10=("mae_log10", "median"),
        )
        fold_metrics.insert(0, "method", method)
        per_fold_records.append(fold_metrics)
        worst_n = max(1, int(math.ceil(len(sites) / 4)))
        summaries[method] = {
            "rows": int(len(work)),
            "sites": int(len(sites)),
            "mean_site_mae_log10": float(sites["mae_log10"].mean()),
            "median_site_mae_log10": float(sites["mae_log10"].median()),
            "row_mae_log10": float(work["absolute_error"].mean()),
            "row_rmse_log10": float(np.sqrt(np.mean(np.square(work["signed_error"])))),
            "worst_quartile_site_mae_log10": float(
                sites.nlargest(worst_n, "mae_log10")["mae_log10"].mean()
            ),
            "within_factor_2_fraction": float(
                np.mean(work["absolute_error"].to_numpy(float) <= np.log10(2.0))
            ),
            "within_factor_10_fraction": float(np.mean(work["absolute_error"] <= 1.0)),
        }
    per_site = pd.concat(per_site_records, ignore_index=True)
    per_fold = pd.concat(per_fold_records, ignore_index=True)
    candidate_sites = per_site.loc[per_site["method"] == candidate, ["River_Name", "mae_log10"]]
    comparisons: dict[str, dict[str, Any]] = {}
    statistics = protocol["statistics"]
    for index, baseline in enumerate(baseline_columns):
        baseline_sites = per_site.loc[
            per_site["method"] == baseline, ["River_Name", "mae_log10"]
        ]
        paired = baseline_sites.merge(
            candidate_sites,
            on="River_Name",
            suffixes=("_baseline", "_candidate"),
            validate="one_to_one",
        )
        improvement = paired["mae_log10_baseline"] - paired["mae_log10_candidate"]
        baseline_score = summaries[baseline]["mean_site_mae_log10"]
        comparisons[baseline] = {
            "baseline": baseline,
            "candidate": candidate,
            "absolute_mean_site_mae_improvement_log10": float(
                baseline_score - summaries[candidate]["mean_site_mae_log10"]
            ),
            "relative_mean_site_mae_improvement": float(
                (baseline_score - summaries[candidate]["mean_site_mae_log10"]) / baseline_score
            ),
            "paired_site_statistics": paired_site_statistics(
                improvement.to_numpy(float),
                seed=int(statistics["random_seed"]) + index,
                bootstrap_count=int(statistics["bootstrap_resamples"]),
                permutation_count=int(statistics["sign_flip_permutations"]),
            ),
        }
    primary_name = protocol["primary_comparator"]
    if primary_name not in comparisons:
        raise ValueError(f"primary comparator {primary_name} was not evaluated")
    primary = comparisons[primary_name]
    candidate_fold = per_fold.loc[
        per_fold["method"] == candidate, ["outer_fold", "mean_site_mae_log10"]
    ]
    primary_fold = per_fold.loc[
        per_fold["method"] == primary_name, ["outer_fold", "mean_site_mae_log10"]
    ]
    fold_pair = primary_fold.merge(
        candidate_fold,
        on="outer_fold",
        suffixes=("_primary", "_candidate"),
        validate="one_to_one",
    )
    positive_folds = int(
        np.sum(
            fold_pair["mean_site_mae_log10_primary"]
            > fold_pair["mean_site_mae_log10_candidate"]
        )
    )
    better_than_all = all(
        summaries[candidate]["mean_site_mae_log10"] < summaries[name]["mean_site_mae_log10"]
        for name in baseline_columns
    )
    gate = protocol["claim_gate"]
    gate_checks = {
        "candidate_better_than_every_evaluated_baseline": better_than_all,
        "primary_relative_improvement_at_least_minimum": (
            primary["relative_mean_site_mae_improvement"]
            >= gate["primary_relative_improvement_minimum"]
        ),
        "primary_bootstrap_ci_lower_above_zero": (
            primary["paired_site_statistics"]["bootstrap_ci95"][0]
            > gate["bootstrap_ci_lower_strictly_above"]
        ),
        "primary_sign_flip_p_below_threshold": (
            primary["paired_site_statistics"]["sign_flip_two_sided_p"]
            < gate["sign_flip_p_strictly_below"]
        ),
        "positive_outer_folds_at_least_minimum": (
            positive_folds >= gate["positive_outer_folds_minimum"]
        ),
        "improved_site_fraction_above_minimum": (
            primary["paired_site_statistics"]["improved_site_fraction"]
            > gate["improved_site_fraction_strictly_above"]
        ),
    }
    strongest = min(
        baseline_columns, key=lambda name: summaries[name]["mean_site_mae_log10"]
    )
    metrics = {
        "created_at_utc": utc_now(),
        "primary_metric": "mean over sites of within-site MAE in log10(q_b)",
        "summaries": summaries,
        "comparisons": comparisons,
        "primary_comparator": primary_name,
        "primary_comparison": primary,
        "strongest_evaluated_baseline": strongest,
        "strongest_evaluated_baseline_mean_site_mae_log10": summaries[strongest][
            "mean_site_mae_log10"
        ],
        "candidate_better_than_every_evaluated_baseline": better_than_all,
        "positive_outer_fold_count_vs_primary": positive_folds,
        "gate_checks": gate_checks,
        "claim_gate_passed": bool(all(gate_checks.values())),
        "candidate_refit": False,
        "former_27_site_partition_is_independent_final": False,
    }
    return metrics, per_site, per_fold


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-check-only", action="store_true")
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--workbook", type=Path)
    parser.add_argument("--fold-manifest", type=Path)
    parser.add_argument("--candidate-predictions", type=Path)
    parser.add_argument("--output-dir", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_check_only:
        registry = build_model_registry()
        print(json.dumps({"status": "self_check_passed", "models": sorted(registry)}))
        return 0
    required = [
        args.protocol,
        args.workbook,
        args.fold_manifest,
        args.candidate_predictions,
        args.output_dir,
    ]
    if any(value is None for value in required):
        raise SystemExit("protocol, workbook, fold manifest, candidate predictions, and output dir are required")
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    failure_path = args.output_dir / "failure_ledger.jsonl"
    failure_path.touch(exist_ok=True)
    started = time.monotonic()
    try:
        frame, integrity = validate_and_merge_inputs(
            args.workbook, args.fold_manifest, args.candidate_predictions, protocol
        )
        predictions, ledger = run_tabular_closure(frame, protocol, args.output_dir)
        predictions.to_csv(args.output_dir / "tabular_predictions.csv", index=False)
        write_json(args.output_dir / "baseline_selection_ledger.json", ledger)
        write_json(
            args.output_dir / "data_manifest.json",
            {
                "created_at_utc": utc_now(),
                "integrity": integrity,
                "rows": int(len(frame)),
                "sites": int(frame["River_Name"].nunique()),
                "candidate_refit": False,
            },
        )
        frame[["Sample Number", "River_Name", "outer_fold"]].to_csv(
            args.output_dir / "fold_manifest.csv", index=False
        )
        write_json(
            args.output_dir / "run_config.json",
            {
                "created_at_utc": utc_now(),
                "protocol": protocol,
                "model_registry": build_model_registry(),
                "candidate_refit": False,
                "candidate_predictions_copied_only": True,
                "runtime_seconds": time.monotonic() - started,
            },
        )
        print(
            json.dumps(
                {
                    "status": "tabular_baseline_closure_complete",
                    "rows": len(predictions),
                    "sites": int(predictions["River_Name"].nunique()),
                    "runtime_seconds": time.monotonic() - started,
                    "output_dir": str(args.output_dir),
                }
            )
        )
        return 0
    except BaseException as error:
        append_failure(args.output_dir, "tabular_closure_top_level", error, 2)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
