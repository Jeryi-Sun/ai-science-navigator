#!/usr/bin/env python3
"""Leakage-safe pooled 134-site nested cross-validation."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


INPUT_COLUMNS = ["Width_m", "Slope", "Q_m3_s", "D16_m", "D50_m", "D84_m", "D90_m"]
LOG_INPUT_COLUMNS = [f"log10_{column}" for column in INPUT_COLUMNS]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def append_failure(output_dir: Path, stage: str, error: BaseException) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at_utc": utc_now(),
        "stage": stage,
        "error_type": type(error).__name__,
        "error": str(error),
        "traceback": traceback.format_exc(),
        "silent_fallback_used": False,
        "retry_then_raise": True,
    }
    with (output_dir / "failure_ledger.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def hgb_configs(protocol: dict[str, object]) -> list[dict[str, object]]:
    """Enumerate the frozen monotone-HGB capacity grid in stable order."""
    candidate = protocol["candidate"]
    records = []
    for index, (leaves, leaf_size, l2) in enumerate(
        itertools.product(
            candidate["max_leaf_nodes"],
            candidate["min_samples_leaf"],
            candidate["l2_regularization"],
        )
    ):
        records.append(
            {
                "config_index": index,
                "max_leaf_nodes": int(leaves),
                "min_samples_leaf": int(leaf_size),
                "l2_regularization": float(l2),
            }
        )
    return records


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the frozen log10 features and target."""
    work = frame.copy()
    numeric = INPUT_COLUMNS + ["qb_Measured_g_s_m"]
    values = work[numeric].to_numpy(float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("model inputs and targets must be finite and positive")
    logs = np.log10(work[INPUT_COLUMNS].to_numpy(float))
    for index, column in enumerate(LOG_INPUT_COLUMNS):
        work[column] = logs[:, index]
    work["observed_log10"] = np.log10(work["qb_Measured_g_s_m"].to_numpy(float))
    return work


def site_weights(frame: pd.DataFrame) -> np.ndarray:
    counts = frame.groupby("River_Name")["Sample Number"].transform("size").to_numpy(float)
    weights = 1.0 / counts
    return weights / weights.mean()


def mean_site_mae(frame: pd.DataFrame, prediction: np.ndarray) -> float:
    values = np.asarray(prediction, float)
    if len(frame) != len(values) or not np.isfinite(values).all():
        raise ValueError("prediction is non-finite or has the wrong length")
    errors = np.abs(frame["observed_log10"].to_numpy(float) - values)
    grouped = pd.DataFrame(
        {"River_Name": frame["River_Name"].to_numpy(), "absolute_error": errors}
    ).groupby("River_Name")["absolute_error"].mean()
    return float(grouped.mean())


def prediction_summary(frame: pd.DataFrame, prediction: np.ndarray) -> dict[str, float]:
    values = np.asarray(prediction, float)
    errors = np.abs(frame["observed_log10"].to_numpy(float) - values)
    sites = pd.DataFrame(
        {"River_Name": frame["River_Name"].to_numpy(), "absolute_error": errors}
    ).groupby("River_Name")["absolute_error"].mean()
    worst_n = max(1, int(np.ceil(len(sites) / 4)))
    return {
        "mean_site_mae_log10": float(sites.mean()),
        "worst_quartile_site_mae_log10": float(sites.nlargest(worst_n).mean()),
    }


def paired_site_statistics(
    values: np.ndarray,
    seed: int,
    bootstrap_count: int,
    permutation_count: int,
) -> dict[str, Any]:
    """Paired nonparametric inference with site as the independent unit."""
    improvements = np.asarray(values, float)
    if improvements.ndim != 1 or len(improvements) < 2 or not np.isfinite(improvements).all():
        raise ValueError("paired site improvements must be a finite one-dimensional array")
    rng = np.random.default_rng(seed)
    bootstrap = np.empty(bootstrap_count)
    for start in range(0, bootstrap_count, 1000):
        stop = min(start + 1000, bootstrap_count)
        indices = rng.integers(0, len(improvements), size=(stop - start, len(improvements)))
        bootstrap[start:stop] = improvements[indices].mean(axis=1)
    exceed = 0
    for start in range(0, permutation_count, 1000):
        stop = min(start + 1000, permutation_count)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(stop - start, len(improvements)))
        permuted = (signs * improvements).mean(axis=1)
        exceed += int(np.sum(np.abs(permuted) >= abs(improvements.mean())))
    return {
        "sites": int(len(improvements)),
        "mean_improvement": float(improvements.mean()),
        "median_improvement": float(np.median(improvements)),
        "standard_deviation": float(improvements.std(ddof=1)),
        "improved_site_count": int(np.sum(improvements > 0)),
        "improved_site_fraction": float(np.mean(improvements > 0)),
        "bootstrap_ci95": [
            float(np.quantile(bootstrap, 0.025)),
            float(np.quantile(bootstrap, 0.975)),
        ],
        "sign_flip_two_sided_p": float((exceed + 1) / (permutation_count + 1)),
        "bootstrap_resamples": int(bootstrap_count),
        "sign_flip_permutations": int(permutation_count),
    }


def aggregate_metrics(
    frame: pd.DataFrame, prediction_column: str
) -> tuple[dict[str, Any], pd.DataFrame]:
    work = frame[
        ["Sample Number", "River_Name", "observed_log10", prediction_column]
    ].copy()
    work["absolute_error"] = np.abs(work[prediction_column] - work["observed_log10"])
    work["signed_error"] = work[prediction_column] - work["observed_log10"]
    sites = work.groupby("River_Name", as_index=False).agg(
        rows=("Sample Number", "size"),
        mae_log10=("absolute_error", "mean"),
        rmse_log10=("signed_error", lambda values: float(np.sqrt(np.mean(np.square(values))))),
        median_signed_error_log10=("signed_error", "median"),
    )
    worst_n = max(1, int(np.ceil(len(sites) / 4)))
    return {
        "rows": int(len(work)),
        "sites": int(len(sites)),
        "mean_site_mae_log10": float(sites["mae_log10"].mean()),
        "median_site_mae_log10": float(sites["mae_log10"].median()),
        "row_mae_log10": float(work["absolute_error"].mean()),
        "row_rmse_log10": float(np.sqrt(np.mean(np.square(work["signed_error"])))),
        "worst_quartile_site_mae_log10": float(
            sites.nlargest(worst_n, "mae_log10")["mae_log10"].mean()
        ),
    }, sites


def projection_summary(frame: pd.DataFrame) -> dict[str, Any]:
    adjustment = np.abs(frame["candidate_prediction"] - frame["candidate_raw"]).to_numpy(float)
    violations = 0
    comparisons = 0
    for _, site in frame.groupby("River_Name"):
        ordered = site.sort_values(["Q_m3_s", "Sample Number"])
        differences = np.diff(ordered["candidate_prediction"].to_numpy(float))
        violations += int(np.sum(differences < -1e-12))
        comparisons += len(differences)
    return {
        "comparisons": int(comparisons),
        "monotonicity_violations": int(violations),
        "mean_absolute_adjustment": float(adjustment.mean()),
        "maximum_absolute_adjustment": float(adjustment.max()),
    }


def evaluate_pooled_oof(
    frame: pd.DataFrame, protocol: dict[str, object]
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Evaluate concatenated outer OOF predictions with site-level inference."""
    if frame["Sample Number"].duplicated().any():
        raise ValueError("each row must have exactly one outer OOF prediction")
    if (frame.groupby("River_Name")["outer_fold"].nunique() > 1).any():
        raise RuntimeError("a site appears in more than one outer-test fold")
    base_metrics, base_sites = aggregate_metrics(frame, "base_unweighted_ridge")
    candidate_metrics, candidate_sites = aggregate_metrics(frame, "candidate_prediction")
    paired = base_sites.merge(
        candidate_sites, on="River_Name", suffixes=("_base", "_candidate"), validate="one_to_one"
    )
    paired["absolute_improvement_log10"] = (
        paired["mae_log10_base"] - paired["mae_log10_candidate"]
    )
    statistics = protocol["statistics"]
    paired_stats = paired_site_statistics(
        paired["absolute_improvement_log10"].to_numpy(float),
        seed=int(statistics["random_seed"]),
        bootstrap_count=int(statistics["bootstrap_resamples"]),
        permutation_count=int(statistics["sign_flip_permutations"]),
    )
    relative_improvement = float(
        (base_metrics["mean_site_mae_log10"] - candidate_metrics["mean_site_mae_log10"])
        / base_metrics["mean_site_mae_log10"]
    )
    worst_quartile_relative_degradation = float(
        (candidate_metrics["worst_quartile_site_mae_log10"] - base_metrics["worst_quartile_site_mae_log10"])
        / base_metrics["worst_quartile_site_mae_log10"]
    )
    fold_records = []
    for fold in sorted(int(value) for value in frame["outer_fold"].unique()):
        subset = frame.loc[frame["outer_fold"] == fold]
        base_fold = aggregate_metrics(subset, "base_unweighted_ridge")[0]
        candidate_fold = aggregate_metrics(subset, "candidate_prediction")[0]
        improvement = float(
            base_fold["mean_site_mae_log10"] - candidate_fold["mean_site_mae_log10"]
        )
        fold_records.append(
            {
                "outer_fold": fold,
                "rows": int(len(subset)),
                "sites": int(subset["River_Name"].nunique()),
                "baseline_mean_site_mae_log10": base_fold["mean_site_mae_log10"],
                "candidate_mean_site_mae_log10": candidate_fold["mean_site_mae_log10"],
                "absolute_improvement_log10": improvement,
                "relative_improvement": float(
                    improvement / base_fold["mean_site_mae_log10"]
                ),
                "direction_positive": bool(improvement > 0),
            }
        )
    per_fold = pd.DataFrame(fold_records)
    positive_outer_fold_count = int(per_fold["direction_positive"].sum())
    projection = projection_summary(frame)
    gates = protocol["gates"]
    gate_results = {
        "relative_improvement": relative_improvement >= float(gates["relative_improvement_minimum"]),
        "bootstrap_ci95": paired_stats["bootstrap_ci95"][0] > 0,
        "sign_flip_p": paired_stats["sign_flip_two_sided_p"] < float(gates["sign_flip_p_strictly_below"]),
        "improved_site_fraction": paired_stats["improved_site_fraction"] >= float(gates["improved_site_fraction_minimum"]),
        "positive_outer_folds": positive_outer_fold_count >= int(gates["positive_outer_folds_minimum"]),
        "worst_quartile": worst_quartile_relative_degradation <= float(gates["worst_quartile_relative_degradation_maximum"]),
        "projected_monotonicity": projection["monotonicity_violations"] == int(gates["projected_monotonicity_violations"]),
        "mean_projection_adjustment": projection["mean_absolute_adjustment"] <= float(gates["mean_projection_adjustment_maximum_log10"]),
        "max_projection_adjustment": projection["maximum_absolute_adjustment"] <= float(gates["maximum_projection_adjustment_maximum_log10"]),
    }
    return {
        "base_metrics": base_metrics,
        "candidate_metrics": candidate_metrics,
        "relative_improvement": relative_improvement,
        "paired_site_statistics": paired_stats,
        "worst_quartile_relative_degradation": worst_quartile_relative_degradation,
        "positive_outer_fold_count": positive_outer_fold_count,
        "outer_fold_count": int(len(per_fold)),
        "projection": projection,
        "gate_results": gate_results,
        "all_pooled_nested_cv_gates_pass": bool(all(gate_results.values())),
    }, paired, per_fold


def attach_group_folds(
    frame: pd.DataFrame, n_splits: int, seed: int, column: str
) -> pd.DataFrame:
    counts = frame.groupby("River_Name", as_index=False).agg(rows=("Sample Number", "size"))
    assignments = assign_balanced_group_folds(counts, n_splits=n_splits, seed=seed).rename(
        columns={"outer_fold": column}
    )
    output = frame.merge(
        assignments[["River_Name", column]], on="River_Name", how="left", validate="many_to_one"
    )
    if output[column].isna().any() or (output.groupby("River_Name")[column].nunique() > 1).any():
        raise RuntimeError(f"incomplete or leaking {column} assignment")
    return output


def ridge_model(alpha: float) -> Pipeline:
    return Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=alpha))])


def select_alpha(
    train: pd.DataFrame, grid: list[float], n_splits: int, seed: int
) -> tuple[float, list[dict[str, Any]]]:
    folded = attach_group_folds(train, n_splits=n_splits, seed=seed, column="_alpha_fold")
    trials = []
    for alpha in grid:
        scores = []
        for fold in range(n_splits):
            fit = folded.loc[folded["_alpha_fold"] != fold]
            validation = folded.loc[folded["_alpha_fold"] == fold]
            if set(fit["River_Name"]) & set(validation["River_Name"]):
                raise RuntimeError("site leakage during Ridge alpha selection")
            model = ridge_model(float(alpha)).fit(fit[LOG_INPUT_COLUMNS], fit["observed_log10"])
            prediction = model.predict(validation[LOG_INPUT_COLUMNS])
            scores.append(mean_site_mae(validation, prediction))
        trials.append(
            {
                "alpha": float(alpha),
                "mean_inner_score": float(np.mean(scores)),
                "fold_scores": [float(value) for value in scores],
            }
        )
    selected = min(trials, key=lambda record: (record["mean_inner_score"], record["alpha"]))
    return float(selected["alpha"]), trials


def fit_base_predict(
    train: pd.DataFrame,
    test: pd.DataFrame,
    grid: list[float],
    selection_splits: int,
    seed: int,
) -> tuple[np.ndarray, float, list[dict[str, Any]]]:
    alpha, trials = select_alpha(train, grid, n_splits=selection_splits, seed=seed)
    model = ridge_model(alpha).fit(train[LOG_INPUT_COLUMNS], train["observed_log10"])
    prediction = np.asarray(model.predict(test[LOG_INPUT_COLUMNS]), float)
    if not np.isfinite(prediction).all():
        raise RuntimeError("Ridge produced a non-finite prediction")
    return prediction, alpha, trials


def strict_oof_ridge(
    train: pd.DataFrame,
    grid: list[float],
    oof_splits: int,
    seed: int,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    folded = attach_group_folds(train, n_splits=oof_splits, seed=seed, column="_oof_fold")
    folded["strict_oof_ridge"] = np.nan
    records = []
    for fold in range(oof_splits):
        fit = folded.loc[folded["_oof_fold"] != fold]
        validation = folded.loc[folded["_oof_fold"] == fold]
        if set(fit["River_Name"]) & set(validation["River_Name"]):
            raise RuntimeError("site leakage during strict OOF Ridge generation")
        selection_splits = min(oof_splits, fit["River_Name"].nunique())
        if selection_splits < 2:
            raise RuntimeError("not enough sites for nested Ridge alpha selection")
        prediction, alpha, trials = fit_base_predict(
            fit,
            validation,
            grid,
            selection_splits=selection_splits,
            seed=seed + 100 + fold,
        )
        folded.loc[validation.index, "strict_oof_ridge"] = prediction
        records.append(
            {
                "held_out_fold": fold,
                "fit_sites": int(fit["River_Name"].nunique()),
                "validation_sites": int(validation["River_Name"].nunique()),
                "selected_alpha": alpha,
                "alpha_trials": trials,
            }
        )
    if folded["strict_oof_ridge"].isna().any():
        raise RuntimeError("strict OOF Ridge coverage is incomplete")
    return folded, records


def fit_hgb_calibrator(
    calibration_train: pd.DataFrame,
    config: dict[str, object],
    protocol: dict[str, object],
) -> HistGradientBoostingRegressor:
    candidate = protocol["candidate"]
    model = HistGradientBoostingRegressor(
        loss=candidate["loss"],
        monotonic_cst=candidate["monotonic_cst"],
        learning_rate=float(candidate["learning_rate"]),
        max_iter=int(candidate["max_iter"]),
        random_state=int(candidate["random_state"]),
        max_leaf_nodes=int(config["max_leaf_nodes"]),
        min_samples_leaf=int(config["min_samples_leaf"]),
        l2_regularization=float(config["l2_regularization"]),
    )
    return model.fit(
        calibration_train[["strict_oof_ridge"]],
        calibration_train["observed_log10"],
        sample_weight=site_weights(calibration_train),
    )


def project_curves(frame: pd.DataFrame, prediction: np.ndarray) -> np.ndarray:
    work = frame.reset_index(drop=True)
    values = np.asarray(prediction, float)
    output = np.full(len(work), np.nan)
    for _, indices in work.groupby("River_Name").groups.items():
        positions = np.asarray(list(indices), int)
        site = work.iloc[positions].copy()
        site["_position"] = positions
        ordered = site.sort_values(["Q_m3_s", "Sample Number"])["_position"].to_numpy(int)
        output[ordered] = IsotonicRegression(increasing=True, out_of_bounds="clip").fit_transform(
            np.log10(work.iloc[ordered]["Q_m3_s"].to_numpy(float)), values[ordered]
        )
    if not np.isfinite(output).all():
        raise RuntimeError("curve projection coverage is incomplete")
    return output


def apply_candidate(
    frame: pd.DataFrame,
    base_prediction: np.ndarray,
    calibrator: HistGradientBoostingRegressor,
    protocol: dict[str, object],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    candidate = protocol["candidate"]
    base = np.asarray(base_prediction, float)
    calibrated = np.asarray(
        calibrator.predict(pd.DataFrame({"strict_oof_ridge": base})), float
    )
    weight = float(candidate["calibration_weight"])
    raw = base + weight * (calibrated - base)
    hard = project_curves(frame, raw)
    strength = float(candidate["projection_strength"])
    prediction = raw + strength * (hard - raw)
    if not np.isfinite(prediction).all():
        raise RuntimeError("candidate produced a non-finite prediction")
    return calibrated, raw, prediction


def run_outer_fold(
    train: pd.DataFrame,
    test: pd.DataFrame,
    protocol: dict[str, object],
    outer_fold: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Select the V8 capacity in inner CV and predict one untouched outer fold."""
    train = train.reset_index(drop=True).copy()
    test = test.reset_index(drop=True).copy()
    if set(train["River_Name"]) & set(test["River_Name"]):
        raise RuntimeError("site leakage between outer train and test")
    folds = protocol["folds"]
    grid = [float(value) for value in protocol["baseline"]["alpha_grid"]]
    inner_splits = int(folds["inner_splits"])
    subinner_splits = int(folds["subinner_splits"])
    base_seed = int(folds["assignment_seed"]) + outer_fold * 10000
    inner = attach_group_folds(
        train, n_splits=inner_splits, seed=base_seed, column="_inner_fold"
    )
    configs = hgb_configs(protocol)
    config_frames: dict[int, list[pd.DataFrame]] = {
        int(config["config_index"]): [] for config in configs
    }
    inner_records = []
    for inner_fold in range(inner_splits):
        inner_train = inner.loc[inner["_inner_fold"] != inner_fold].drop(columns="_inner_fold")
        inner_validation = inner.loc[inner["_inner_fold"] == inner_fold].drop(columns="_inner_fold")
        if set(inner_train["River_Name"]) & set(inner_validation["River_Name"]):
            raise RuntimeError("site leakage in candidate inner selection")
        calibration_train, oof_records = strict_oof_ridge(
            inner_train,
            grid,
            oof_splits=subinner_splits,
            seed=base_seed + 1000 + inner_fold * 100,
        )
        base_validation, alpha, alpha_trials = fit_base_predict(
            inner_train,
            inner_validation,
            grid,
            selection_splits=subinner_splits,
            seed=base_seed + 2000 + inner_fold * 100,
        )
        for config in configs:
            calibrator = fit_hgb_calibrator(calibration_train, config, protocol)
            _, _, prediction = apply_candidate(
                inner_validation, base_validation, calibrator, protocol
            )
            piece = inner_validation[["Sample Number", "River_Name", "observed_log10"]].copy()
            piece["prediction"] = prediction
            config_frames[int(config["config_index"])].append(piece)
        inner_records.append(
            {
                "inner_fold": inner_fold,
                "train_sites": int(inner_train["River_Name"].nunique()),
                "validation_sites": int(inner_validation["River_Name"].nunique()),
                "selected_base_alpha": alpha,
                "base_alpha_trials": alpha_trials,
                "strict_oof_records": oof_records,
                "validation_targets_used_for_candidate_selection_only": True,
                "validation_targets_used_for_candidate_fitting": False,
            }
        )
    ranking = []
    by_index = {int(config["config_index"]): config for config in configs}
    for config_index, pieces in config_frames.items():
        combined = pd.concat(pieces, ignore_index=True)
        summary = prediction_summary(combined, combined["prediction"].to_numpy(float))
        ranking.append({**by_index[config_index], **summary})
    ranking = sorted(
        ranking,
        key=lambda record: (
            record["mean_site_mae_log10"],
            record["worst_quartile_site_mae_log10"],
            record["config_index"],
        ),
    )
    selected_config = ranking[0]

    final_calibration_train, final_oof_records = strict_oof_ridge(
        train,
        grid,
        oof_splits=inner_splits,
        seed=base_seed,
    )
    final_calibrator = fit_hgb_calibrator(final_calibration_train, selected_config, protocol)
    base_test, final_alpha, final_alpha_trials = fit_base_predict(
        train,
        test,
        grid,
        selection_splits=inner_splits,
        seed=base_seed,
    )
    calibrated, raw, candidate = apply_candidate(test, base_test, final_calibrator, protocol)
    output = test.copy()
    output["outer_fold"] = int(outer_fold)
    output["base_unweighted_ridge"] = base_test
    output["candidate_calibrated"] = calibrated
    output["candidate_raw"] = raw
    output["candidate_prediction"] = candidate
    record = {
        "outer_fold": int(outer_fold),
        "outer_train_rows": int(len(train)),
        "outer_train_sites": int(train["River_Name"].nunique()),
        "outer_test_rows": int(len(test)),
        "outer_test_sites": int(test["River_Name"].nunique()),
        "selected_config": {
            key: selected_config[key]
            for key in ["config_index", "max_leaf_nodes", "min_samples_leaf", "l2_regularization"]
        },
        "inner_selected_score": float(selected_config["mean_site_mae_log10"]),
        "inner_ranking": ranking,
        "inner_records": inner_records,
        "final_selected_base_alpha": final_alpha,
        "final_base_alpha_trials": final_alpha_trials,
        "final_strict_oof_records": final_oof_records,
        "outer_test_targets_used_for_selection": False,
        "outer_test_targets_used_for_fitting": False,
    }
    return output, record


def load_pooled_rows(workbook: Path, pooled_manifest: Path) -> pd.DataFrame:
    frame = pd.read_excel(workbook, sheet_name="Observational Data", usecols="A:K")
    frame = frame.rename(columns={frame.columns[0]: "Sample Number"})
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
    if list(frame.columns) != expected:
        raise ValueError(f"unexpected workbook schema: {list(frame.columns)}")
    frame["Sample Number"] = frame["Sample Number"].astype(int)
    manifest = pd.read_csv(pooled_manifest)
    pooled = frame.merge(
        manifest,
        on=["Sample Number", "River_Name"],
        how="inner",
        validate="one_to_one",
    ).sort_values("Sample Number").reset_index(drop=True)
    if len(pooled) != 8117 or pooled["River_Name"].nunique() != 134:
        raise ValueError("pooled population mismatch")
    if pooled["Sample Number"].duplicated().any():
        raise RuntimeError("duplicate sample in pooled population")
    if (pooled.groupby("River_Name")["outer_fold"].nunique() > 1).any():
        raise RuntimeError("site leakage in pooled outer manifest")
    return pooled


def validate_preflight(
    args: argparse.Namespace, protocol: dict[str, object], run_config: dict[str, object]
) -> tuple[dict[str, str], dict[str, Any]]:
    paths = {
        "workbook": args.workbook,
        "source_fold_manifest": args.source_fold_manifest,
        "pooled_outer_fold_manifest": args.pooled_outer_fold_manifest,
        "v8_metrics": args.v8_metrics,
        "v8_protocol": args.v8_protocol,
        "v8_code": args.v8_code,
        "v6_metrics": args.v6_metrics,
        "v10_metrics": args.v10_metrics,
        "v11_protocol": args.protocol,
        "v11_code": Path(__file__),
    }
    actual_hashes = {name: sha256(path) for name, path in paths.items()}
    if actual_hashes != run_config["expected_sha256"]:
        raise ValueError(f"preflight hash mismatch: {actual_hashes}")
    if protocol["experiment_id"] != "BLT-SITE-POOLED-134-NESTED-HGB-L1-CURVE-11":
        raise ValueError("unexpected V11 experiment ID")
    if protocol["data"]["former_final_targets_previously_scored"] is not True:
        raise ValueError("protocol fails to disclose former-final reuse")
    if protocol["claim_policy"]["independent_confirmation_allowed"] is not False:
        raise ValueError("pooled reused-data protocol cannot allow independent confirmation")
    manifest = pd.read_csv(args.pooled_outer_fold_manifest)
    summary = {
        "rows": int(len(manifest)),
        "sites": int(manifest["River_Name"].nunique()),
        "folds": (
            manifest.groupby("outer_fold", as_index=False)
            .agg(rows=("Sample Number", "size"), sites=("River_Name", "nunique"))
            .to_dict("records")
        ),
        "site_cross_fold_count": int(
            (manifest.groupby("River_Name")["outer_fold"].nunique() > 1).sum()
        ),
    }
    if summary["rows"] != 8117 or summary["sites"] != 134:
        raise ValueError("pooled manifest preflight population mismatch")
    if summary["site_cross_fold_count"] != 0 or len(summary["folds"]) != 5:
        raise ValueError("pooled manifest preflight leakage or fold-count failure")
    return actual_hashes, summary


def main() -> None:
    if sys.argv[1:] == ["--self-check-only"]:
        counts = pd.DataFrame(
            {
                "River_Name": [f"self-check-{index:02d}" for index in range(10)],
                "rows": [index + 1 for index in range(10)],
            }
        )
        assignments = assign_balanced_group_folds(counts, n_splits=5, seed=20260717)
        print(
            json.dumps(
                {
                    "status": "self_check_passed",
                    "site_count": int(assignments["River_Name"].nunique()),
                    "fold_count": int(assignments["outer_fold"].nunique()),
                },
                sort_keys=True,
            )
        )
        return
    parser = argparse.ArgumentParser()
    parser.add_argument("--workbook", required=True, type=Path)
    parser.add_argument("--source-fold-manifest", required=True, type=Path)
    parser.add_argument("--pooled-outer-fold-manifest", required=True, type=Path)
    parser.add_argument("--v8-metrics", required=True, type=Path)
    parser.add_argument("--v8-protocol", required=True, type=Path)
    parser.add_argument("--v8-code", required=True, type=Path)
    parser.add_argument("--v6-metrics", required=True, type=Path)
    parser.add_argument("--v10-metrics", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--run-config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "failure_ledger.jsonl").touch(exist_ok=True)
    stage = "preflight_integrity"
    started = time.monotonic()
    try:
        protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
        run_config = json.loads(args.run_config.read_text(encoding="utf-8"))
        actual_hashes, manifest_summary = validate_preflight(args, protocol, run_config)
        if args.preflight_only:
            write_json(
                args.output_dir / "preflight_report.json",
                {
                    "created_at_utc": utc_now(),
                    "status": "preflight_passed_without_loading_workbook_targets",
                    "workbook_rows_materialized": False,
                    "actual_sha256": actual_hashes,
                    "manifest_summary": manifest_summary,
                },
            )
            print(json.dumps({"status": "preflight_passed_without_loading_workbook_targets"}))
            return
        if (args.output_dir / "metrics.json").exists():
            raise RuntimeError("V11 metrics already exist; result overwrite prohibited")

        stage = "load_pooled_reused_data"
        pooled = add_features(load_pooled_rows(args.workbook, args.pooled_outer_fold_manifest))
        predictions = []
        outer_records = []
        stage = "five_fold_nested_cross_validation"
        for outer_fold in range(int(protocol["folds"]["outer_splits"])):
            train = pooled.loc[pooled["outer_fold"] != outer_fold]
            test = pooled.loc[pooled["outer_fold"] == outer_fold]
            fold_predictions, fold_record = run_outer_fold(
                train, test, protocol, outer_fold=outer_fold
            )
            predictions.append(fold_predictions)
            outer_records.append(fold_record)
            print(
                json.dumps(
                    {
                        "outer_fold_completed": outer_fold,
                        "train_sites": fold_record["outer_train_sites"],
                        "test_sites": fold_record["outer_test_sites"],
                        "selected_config": fold_record["selected_config"],
                        "elapsed_seconds": time.monotonic() - started,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        oof = pd.concat(predictions, ignore_index=True).sort_values("Sample Number").reset_index(drop=True)
        if len(oof) != 8117 or oof["River_Name"].nunique() != 134:
            raise RuntimeError("outer OOF population coverage mismatch")
        if oof["Sample Number"].duplicated().any():
            raise RuntimeError("outer OOF prediction duplicated a row")
        if set(oof["Sample Number"]) != set(pooled["Sample Number"]):
            raise RuntimeError("outer OOF row set differs from pooled population")

        stage = "site_level_inference"
        pooled_metrics, per_site, per_fold = evaluate_pooled_oof(oof, protocol)
        all_pass = bool(pooled_metrics["all_pooled_nested_cv_gates_pass"])
        claim_status = (
            protocol["claim_policy"]["positive_status"]
            if all_pass
            else protocol["claim_policy"]["negative_status"]
        )

        stage = "write_artifact_contract"
        prediction_columns = [
            "Sample Number",
            "River_Name",
            "source_partition",
            "source_development_fold",
            "outer_fold",
            "Q_m3_s",
            "observed_log10",
            "base_unweighted_ridge",
            "candidate_calibrated",
            "candidate_raw",
            "candidate_prediction",
        ]
        oof[prediction_columns].to_csv(args.output_dir / "predictions.csv", index=False)
        per_site.to_csv(args.output_dir / "per_group_metrics.csv", index=False)
        per_fold.to_csv(args.output_dir / "per_fold_metrics.csv", index=False)
        write_json(args.output_dir / "outer_fold_records.json", outer_records)

        recommendations = per_site[
            ["River_Name", "rows_base", "mae_log10_base", "mae_log10_candidate", "absolute_improvement_log10"]
        ].copy()
        recommendations["preferred_observed_method"] = np.where(
            recommendations["absolute_improvement_log10"] > 0,
            protocol["experiment_id"],
            protocol["baseline"]["name"],
        )
        recommendations["interpretation"] = (
            "cross-validated descriptive result; not a deployment router"
        )
        recommendations.to_csv(args.output_dir / "recommendations.csv", index=False)

        write_json(
            args.output_dir / "data_manifest.json",
            {
                "workbook_sha256": actual_hashes["workbook"],
                "source_fold_manifest_sha256": actual_hashes["source_fold_manifest"],
                "pooled_outer_fold_manifest_sha256": actual_hashes["pooled_outer_fold_manifest"],
                "rows": 8117,
                "sites": 134,
                "source_development_sites": 107,
                "source_former_final_sites": 27,
                "former_final_targets_previously_scored": True,
                "independent_final_partition_remaining": False,
            },
        )
        write_json(
            args.output_dir / "fold_manifest.json",
            {
                "pooled_outer_fold_manifest_sha256": actual_hashes["pooled_outer_fold_manifest"],
                **manifest_summary,
                "outer_test_prediction_coverage_rows": int(len(oof)),
                "outer_test_prediction_coverage_sites": int(oof["River_Name"].nunique()),
                "each_site_predicted_in_exactly_one_outer_fold": True,
            },
        )
        write_json(
            args.output_dir / "run_config.json",
            {
                **run_config,
                "actual_sha256": actual_hashes,
                "outer_fold_records": outer_records,
                "elapsed_seconds": float(time.monotonic() - started),
                "silent_fallback_used": False,
            },
        )
        metrics = {
            "created_at_utc": utc_now(),
            "experiment_id": protocol["experiment_id"],
            "phase": protocol["phase"],
            "protocol_sha256": actual_hashes["v11_protocol"],
            "code_sha256": actual_hashes["v11_code"],
            "pooled_data_reuse_disclosed": True,
            "independent_confirmation": False,
            **pooled_metrics,
            "claim_status": claim_status,
            "allowed_claim_if_positive": protocol["claim_policy"]["allowed_claim_if_positive"],
            "prohibited_claims": protocol["claim_policy"]["prohibited_claims"],
        }
        write_json(args.output_dir / "metrics.json", metrics)
        write_json(
            args.output_dir / "sota_comparison.json",
            {
                "candidate": protocol["experiment_id"],
                "baseline": protocol["baseline"]["name"],
                "same_protocol": True,
                "scope": "pooled 134-site grouped nested cross-validation",
                "baseline_primary": pooled_metrics["base_metrics"]["mean_site_mae_log10"],
                "candidate_primary": pooled_metrics["candidate_metrics"]["mean_site_mae_log10"],
                "relative_improvement": pooled_metrics["relative_improvement"],
                "all_pooled_nested_cv_gates_pass": all_pass,
                "independent_final_confirmation": False,
                "sota_claim_allowed": False,
                "reason": "same dataset is pooled and former 27-site targets were previously observed",
            },
        )
        write_json(
            args.output_dir / "baseline_selection_ledger.json",
            {
                "baseline": protocol["baseline"]["name"],
                "selected_before_outer_oof_results": True,
                "outer_test_targets_used_for_baseline_selection": False,
                "candidate_family_selected_from_107_site_v8_screen": True,
                "post_oof_baseline_switch_allowed": False,
            },
        )
        write_json(
            args.output_dir / "negative_inconclusive_evidence.json",
            {
                "retained_runs": [
                    "bedload_candidate_v6_final_20260716_v1",
                    "bedload_candidate_v7_107_development_20260717_v1",
                    "bedload_candidate_v8_metric_aligned_screen_20260717_v1",
                    "bedload_candidate_v10_post_v6_batch_validation_20260717_v1"
                ],
                "former_final_reuse_hidden": False,
                "negative_results_hidden": False,
                "current_claim_status": claim_status,
            },
        )
        contract_files = [
            "data_manifest.json",
            "fold_manifest.json",
            "run_config.json",
            "metrics.json",
            "sota_comparison.json",
            "predictions.csv",
            "per_group_metrics.csv",
            "per_fold_metrics.csv",
            "outer_fold_records.json",
            "failure_ledger.jsonl",
            "recommendations.csv",
            "baseline_selection_ledger.json",
            "negative_inconclusive_evidence.json",
        ]
        write_json(
            args.output_dir / "artifact_contract.json",
            {
                "status": "complete",
                "required_file_count": len(contract_files),
                "all_required_files_present": all(
                    (args.output_dir / relative).exists() for relative in contract_files
                ),
                "artifact_sha256": {
                    relative: sha256(args.output_dir / relative) for relative in contract_files
                },
            },
        )
        print(json.dumps(metrics, indent=2, sort_keys=True))
    except Exception as error:
        append_failure(args.output_dir, stage, error)
        raise


def assign_balanced_group_folds(
    site_counts: pd.DataFrame, n_splits: int, seed: int
) -> pd.DataFrame:
    """Assign intact sites to deterministic row-balanced folds without targets."""
    required = {"River_Name", "rows"}
    if not required.issubset(site_counts.columns):
        raise ValueError(f"site counts must contain {sorted(required)}")
    work = site_counts[["River_Name", "rows"]].copy()
    if work["River_Name"].duplicated().any():
        raise ValueError("each site must appear exactly once")
    if n_splits < 2 or len(work) < n_splits:
        raise ValueError("invalid grouped fold count")
    work["rows"] = work["rows"].astype(int)
    if (work["rows"] <= 0).any():
        raise ValueError("site row counts must be positive")
    work["_tie"] = work["River_Name"].map(
        lambda name: hashlib.sha256(f"{seed}|{name}".encode("utf-8")).hexdigest()
    )
    work = work.sort_values(["rows", "_tie"], ascending=[False, True]).reset_index(drop=True)

    minimum = len(work) // n_splits
    remainder = len(work) % n_splits
    quotas = [minimum + (1 if fold < remainder else 0) for fold in range(n_splits)]
    fold_rows = [0] * n_splits
    fold_sites = [0] * n_splits
    assignments = []
    for record in work.itertuples(index=False):
        eligible = [fold for fold in range(n_splits) if fold_sites[fold] < quotas[fold]]
        selected = min(eligible, key=lambda fold: (fold_rows[fold], fold_sites[fold], fold))
        assignments.append(
            {"River_Name": record.River_Name, "rows": int(record.rows), "outer_fold": selected}
        )
        fold_rows[selected] += int(record.rows)
        fold_sites[selected] += 1
    output = pd.DataFrame(assignments).sort_values("River_Name").reset_index(drop=True)
    if output["River_Name"].nunique() != len(work):
        raise RuntimeError("grouped fold assignment lost or duplicated a site")
    return output


def build_pooled_outer_manifest(
    source_manifest: pd.DataFrame, n_splits: int, seed: int
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Build a row-level pooled outer-fold manifest without reading targets."""
    source_columns = ["Sample Number", "River_Name", "partition", "development_fold"]
    if not set(source_columns).issubset(source_manifest.columns):
        raise ValueError(f"source manifest must contain {source_columns}")
    source = source_manifest[source_columns].copy()
    if source["Sample Number"].duplicated().any():
        raise ValueError("Sample Number must be unique in the source manifest")
    site_counts = (
        source.groupby("River_Name", as_index=False)
        .agg(rows=("Sample Number", "size"))
    )
    assignments = assign_balanced_group_folds(site_counts, n_splits=n_splits, seed=seed)
    pooled = source.rename(
        columns={
            "partition": "source_partition",
            "development_fold": "source_development_fold",
        }
    ).merge(
        assignments[["River_Name", "outer_fold"]],
        on="River_Name",
        how="left",
        validate="many_to_one",
    )
    pooled = pooled.sort_values("Sample Number").reset_index(drop=True)
    if pooled["outer_fold"].isna().any() or len(pooled) != len(source):
        raise RuntimeError("pooled outer manifest coverage is incomplete")
    if (pooled.groupby("River_Name")["outer_fold"].nunique() > 1).any():
        raise RuntimeError("a site was split across outer folds")
    fold_summary = (
        pooled.groupby("outer_fold", as_index=False)
        .agg(rows=("Sample Number", "size"), sites=("River_Name", "nunique"))
        .to_dict("records")
    )
    source_partition_sites = {
        str(key): int(value)
        for key, value in source.groupby("partition")["River_Name"].nunique().items()
    }
    summary: dict[str, object] = {
        "rows": int(len(pooled)),
        "sites": int(pooled["River_Name"].nunique()),
        "n_splits": int(n_splits),
        "seed": int(seed),
        "source_partition_sites": source_partition_sites,
        "folds": fold_summary,
        "targets_used": False,
    }
    return pooled, summary


if __name__ == "__main__":
    main()
