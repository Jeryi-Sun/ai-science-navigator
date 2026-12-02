#!/usr/bin/env python3
"""Frozen strict-OOF isotonic calibration development evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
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


def append_failure(output_dir: Path, stage: str, error: BaseException) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at_utc": utc_now(),
        "stage": stage,
        "error_type": type(error).__name__,
        "error": str(error),
        "traceback": traceback.format_exc(),
        "silent_fallback_used": False,
    }
    with (output_dir / "failure_ledger.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    work = frame.copy()
    values = work[INPUT_COLUMNS + ["qb_Measured_g_s_m"]].to_numpy(float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("model inputs and development targets must be finite and positive")
    logs = np.log10(work[INPUT_COLUMNS].to_numpy(float))
    for index, column in enumerate(LOG_INPUT_COLUMNS):
        work[column] = logs[:, index]
    work["observed_log10"] = np.log10(work["qb_Measured_g_s_m"].to_numpy(float))
    return work


def mean_site_mae(frame: pd.DataFrame, prediction: np.ndarray) -> float:
    error = np.abs(frame["observed_log10"].to_numpy(float) - prediction)
    return float(pd.Series(error).groupby(frame["River_Name"].reset_index(drop=True)).mean().mean())


def ridge_model(alpha: float) -> Pipeline:
    return Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=alpha))])


def select_alpha(train: pd.DataFrame, grid: list[float]) -> tuple[float, list[dict[str, Any]]]:
    folds = sorted(int(value) for value in train["development_fold"].unique())
    if len(folds) < 2:
        raise ValueError("Ridge selection requires at least two site folds")
    trials = []
    for alpha in grid:
        scores = []
        for fold in folds:
            fit = train.loc[train["development_fold"] != fold]
            validation = train.loc[train["development_fold"] == fold]
            model = ridge_model(alpha).fit(fit[LOG_INPUT_COLUMNS], fit["observed_log10"])
            prediction = np.asarray(model.predict(validation[LOG_INPUT_COLUMNS]), dtype=float)
            scores.append(
                {"inner_fold": fold, "mean_site_mae_log10": mean_site_mae(validation, prediction)}
            )
        trials.append(
            {
                "alpha": alpha,
                "scores": scores,
                "mean_inner_score": float(np.mean([item["mean_site_mae_log10"] for item in scores])),
            }
        )
    selected = min(trials, key=lambda item: (item["mean_inner_score"], item["alpha"]))
    return float(selected["alpha"]), trials


def fit_ridge_predict(
    train: pd.DataFrame, test: pd.DataFrame, grid: list[float]
) -> tuple[np.ndarray, float, list[dict[str, Any]]]:
    alpha, trials = select_alpha(train, grid)
    model = ridge_model(alpha).fit(train[LOG_INPUT_COLUMNS], train["observed_log10"])
    return np.asarray(model.predict(test[LOG_INPUT_COLUMNS]), dtype=float), alpha, trials


def strict_oof_ridge(train: pd.DataFrame, grid: list[float]) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    work = train.copy()
    work["strict_oof_ridge"] = np.nan
    records = []
    for fold in sorted(int(value) for value in train["development_fold"].unique()):
        fit = train.loc[train["development_fold"] != fold]
        validation = train.loc[train["development_fold"] == fold]
        prediction, alpha, trials = fit_ridge_predict(fit, validation, grid)
        work.loc[validation.index, "strict_oof_ridge"] = prediction
        records.append({"held_out_fold": fold, "selected_alpha": alpha, "trials": trials})
    if work["strict_oof_ridge"].isna().any():
        raise RuntimeError("strict OOF Ridge coverage is incomplete")
    return work, records


def site_weights(frame: pd.DataFrame) -> np.ndarray:
    counts = frame.groupby("River_Name")["Sample Number"].transform("size").to_numpy(float)
    weights = 1.0 / counts
    return weights / weights.mean()


def curve_project(frame: pd.DataFrame, prediction: np.ndarray) -> np.ndarray:
    output = np.full(len(frame), np.nan)
    for _, indices in frame.groupby("River_Name").groups.items():
        positions = frame.index.get_indexer(indices)
        site = frame.loc[indices].copy()
        site["_position"] = positions
        site = site.sort_values(["log10_Q_m3_s", "Sample Number"])
        ordered = site["_position"].to_numpy(int)
        output[ordered] = IsotonicRegression(
            increasing=True, out_of_bounds="clip"
        ).fit_transform(site["log10_Q_m3_s"].to_numpy(float), prediction[ordered])
    if not np.isfinite(output).all():
        raise RuntimeError("curve projection returned non-finite predictions")
    return output


def aggregate_metrics(frame: pd.DataFrame, column: str) -> tuple[dict[str, Any], pd.DataFrame]:
    work = frame[["Sample Number", "River_Name", "observed_log10", column]].copy()
    work["absolute_error"] = np.abs(work[column] - work["observed_log10"])
    work["signed_error"] = work[column] - work["observed_log10"]
    sites = (
        work.groupby("River_Name", as_index=False)
        .agg(
            rows=("Sample Number", "size"),
            mae_log10=("absolute_error", "mean"),
            median_signed_error_log10=("signed_error", "median"),
        )
    )
    worst_n = max(1, int(np.ceil(len(sites) / 4)))
    return {
        "rows": int(len(work)),
        "sites": int(len(sites)),
        "mean_site_mae_log10": float(sites["mae_log10"].mean()),
        "median_site_mae_log10": float(sites["mae_log10"].median()),
        "row_mae_log10": float(work["absolute_error"].mean()),
        "worst_quartile_site_mae_log10": float(
            sites.nlargest(worst_n, "mae_log10")["mae_log10"].mean()
        ),
    }, sites


def paired_statistics(values: np.ndarray, seed: int, bootstrap_count: int, permutation_count: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    bootstrap = np.empty(bootstrap_count)
    for start in range(0, bootstrap_count, 1000):
        stop = min(start + 1000, bootstrap_count)
        indices = rng.integers(0, len(values), size=(stop - start, len(values)))
        bootstrap[start:stop] = values[indices].mean(axis=1)
    exceed = 0
    for start in range(0, permutation_count, 1000):
        stop = min(start + 1000, permutation_count)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(stop - start, len(values)))
        exceed += int(np.sum(np.abs((signs * values).mean(axis=1)) >= abs(values.mean())))
    return {
        "sites": int(len(values)),
        "mean_improvement": float(values.mean()),
        "median_improvement": float(np.median(values)),
        "improved_site_fraction": float(np.mean(values > 0)),
        "bootstrap_ci95": [float(np.quantile(bootstrap, 0.025)), float(np.quantile(bootstrap, 0.975))],
        "sign_flip_two_sided_p": float((exceed + 1) / (permutation_count + 1)),
        "bootstrap_resamples": bootstrap_count,
        "sign_flip_permutations": permutation_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--development-csv", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--v2-predictions", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stage = "input_integrity"
    try:
        protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
        if protocol["candidate_id"] != "BLT-SITE-OOF-ISOTONIC-CALIBRATION-CURVE-05":
            raise ValueError("unexpected candidate ID")
        if sha256(args.development_csv) != protocol["data"]["development_only_csv_sha256"]:
            raise ValueError("development-only CSV hash mismatch")
        development = add_features(pd.read_csv(args.development_csv))
        development["development_fold"] = development["development_fold"].astype(int)
        if len(development) != 6307 or development["River_Name"].nunique() != 107:
            raise ValueError("development population mismatch")
        if sorted(development["development_fold"].unique()) != [0, 1, 2, 3, 4]:
            raise ValueError("development fold set mismatch")

        stage = "strict_nested_outer_folds"
        grid = [float(value) for value in protocol["strongest_baseline"]["alpha_grid"]]
        prediction_frames = []
        outer_records = []
        for outer_fold in protocol["data"]["development_outer_folds"]:
            train = development.loc[development["development_fold"] != outer_fold].copy()
            test = development.loc[development["development_fold"] == outer_fold].copy()
            if set(train["River_Name"]) & set(test["River_Name"]):
                raise RuntimeError(f"site leakage in outer fold {outer_fold}")
            calibration_train, calibration_oof_records = strict_oof_ridge(train, grid)
            calibrator = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(
                calibration_train["strict_oof_ridge"].to_numpy(float),
                calibration_train["observed_log10"].to_numpy(float),
                sample_weight=site_weights(calibration_train),
            )
            base_prediction, base_alpha, base_trials = fit_ridge_predict(train, test, grid)
            calibrated = np.asarray(calibrator.predict(base_prediction), dtype=float)
            projected = curve_project(test, calibrated)
            output = test[
                ["Sample Number", "River_Name", "development_fold", "observed_log10", "Q_m3_s"]
            ].copy()
            output = output.rename(columns={"development_fold": "outer_fold"})
            output["base_unweighted_ridge"] = base_prediction
            output["strict_oof_isotonic_calibrated"] = calibrated
            output["projected_strict_oof_isotonic"] = projected
            prediction_frames.append(output)
            threshold_payload = np.column_stack(
                [calibrator.X_thresholds_, calibrator.y_thresholds_]
            ).astype(np.float64).tobytes()
            outer_records.append(
                {
                    "outer_fold": int(outer_fold),
                    "train_rows": int(len(train)),
                    "train_sites": int(train["River_Name"].nunique()),
                    "test_rows": int(len(test)),
                    "test_sites": int(test["River_Name"].nunique()),
                    "base_selected_alpha": base_alpha,
                    "base_trials": base_trials,
                    "calibration_oof_records": calibration_oof_records,
                    "calibrator_threshold_count": int(len(calibrator.X_thresholds_)),
                    "calibrator_threshold_sha256": hashlib.sha256(threshold_payload).hexdigest(),
                    "base_mean_site_mae_log10": mean_site_mae(test, base_prediction),
                    "candidate_mean_site_mae_log10": mean_site_mae(test, projected),
                }
            )
            print(
                json.dumps(
                    {
                        "outer_fold_completed": int(outer_fold),
                        "base_mae": outer_records[-1]["base_mean_site_mae_log10"],
                        "candidate_mae": outer_records[-1]["candidate_mean_site_mae_log10"],
                        "calibrator_thresholds": outer_records[-1]["calibrator_threshold_count"],
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

        predictions = pd.concat(prediction_frames, ignore_index=True).sort_values("Sample Number")
        if len(predictions) != 6307 or predictions["River_Name"].nunique() != 107:
            raise RuntimeError("outer prediction coverage mismatch")
        v2 = pd.read_csv(args.v2_predictions)[
            ["Sample Number", "River_Name", "outer_fold", "tabular_unweighted_ridge"]
        ]
        comparison = predictions.merge(
            v2, on=["Sample Number", "River_Name", "outer_fold"], validate="one_to_one"
        )
        baseline_difference = float(
            np.max(
                np.abs(
                    comparison["base_unweighted_ridge"]
                    - comparison["tabular_unweighted_ridge"]
                )
            )
        )
        tolerance = float(protocol["strongest_baseline"]["outer_prediction_reproduction_tolerance"])
        if baseline_difference > tolerance:
            raise RuntimeError(f"Ridge reproduction mismatch: {baseline_difference}")

        base_metrics, base_sites = aggregate_metrics(predictions, "base_unweighted_ridge")
        candidate_metrics, candidate_sites = aggregate_metrics(
            predictions, "projected_strict_oof_isotonic"
        )
        paired = base_sites.merge(candidate_sites, on="River_Name", suffixes=("_base", "_candidate"))
        improvement = (paired["mae_log10_base"] - paired["mae_log10_candidate"]).to_numpy(float)
        statistics = protocol["statistics"]
        paired_stats = paired_statistics(
            improvement,
            int(statistics["random_seed"]),
            int(statistics["bootstrap_resamples"]),
            int(statistics["sign_flip_permutations"]),
        )
        relative_improvement = float(
            (base_metrics["mean_site_mae_log10"] - candidate_metrics["mean_site_mae_log10"])
            / base_metrics["mean_site_mae_log10"]
        )
        worst_quartile_relative_degradation = float(
            (
                candidate_metrics["worst_quartile_site_mae_log10"]
                - base_metrics["worst_quartile_site_mae_log10"]
            )
            / base_metrics["worst_quartile_site_mae_log10"]
        )
        projection_adjustment = np.abs(
            predictions["projected_strict_oof_isotonic"]
            - predictions["strict_oof_isotonic_calibrated"]
        ).to_numpy(float)
        violations = 0
        comparisons_count = 0
        for _, site in predictions.groupby("River_Name"):
            ordered = site.sort_values(["Q_m3_s", "Sample Number"])
            differences = np.diff(ordered["projected_strict_oof_isotonic"].to_numpy(float))
            violations += int(np.sum(differences < -1e-12))
            comparisons_count += len(differences)

        gates = protocol["development_gates"]
        gate_results = {
            "relative_improvement": relative_improvement >= float(gates["relative_improvement_minimum"]),
            "bootstrap_ci": paired_stats["bootstrap_ci95"][0] > 0,
            "sign_flip_p": paired_stats["sign_flip_two_sided_p"] < float(gates["two_sided_sign_flip_p_strictly_below"]),
            "improved_site_fraction": paired_stats["improved_site_fraction"] >= float(gates["improved_site_fraction_minimum"]),
            "projected_monotonicity": violations == int(gates["projected_monotonicity_violations"]),
            "worst_quartile": worst_quartile_relative_degradation <= float(gates["worst_quartile_relative_degradation_maximum"]),
            "mean_projection_adjustment": float(projection_adjustment.mean()) <= float(gates["mean_projection_adjustment_maximum_log10"]),
            "max_projection_adjustment": float(projection_adjustment.max()) <= float(gates["maximum_projection_adjustment_maximum_log10"]),
        }
        all_pass = bool(all(gate_results.values()))
        protocol_hash = sha256(args.protocol)
        metrics = {
            "created_at_utc": utc_now(),
            "candidate_id": protocol["candidate_id"],
            "phase": protocol["phase"],
            "protocol_sha256": protocol_hash,
            "development_evidence_is_confirmatory": False,
            "final_target_values_used_for_v5_development": False,
            "strict_byte_level_final_unopened_claim_allowed": False,
            "base_metrics": base_metrics,
            "candidate_metrics": candidate_metrics,
            "relative_improvement": relative_improvement,
            "paired_site_statistics": paired_stats,
            "worst_quartile_relative_degradation": worst_quartile_relative_degradation,
            "projection": {
                "comparisons": comparisons_count,
                "monotonicity_violations": violations,
                "mean_absolute_adjustment": float(projection_adjustment.mean()),
                "maximum_absolute_adjustment": float(projection_adjustment.max()),
            },
            "ridge_reproduction_max_absolute_difference": baseline_difference,
            "gate_results": gate_results,
            "all_development_gates_pass": all_pass,
            "final_open_allowed": all_pass,
            "claim_status": "v5_development_pass_method_frozen_final_pending" if all_pass else "v5_development_negative_or_inconclusive",
            "outer_records": outer_records,
        }
        predictions.to_csv(args.output_dir / "predictions.csv", index=False)
        paired.to_csv(args.output_dir / "per_group_metrics.csv", index=False)
        (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        comparison_record = {
            "candidate": protocol["candidate_id"],
            "baseline": protocol["strongest_baseline"]["name"],
            "same_protocol": True,
            "development_only": True,
            "final_target_values_used": False,
            "baseline_primary": base_metrics["mean_site_mae_log10"],
            "candidate_primary": candidate_metrics["mean_site_mae_log10"],
            "relative_improvement": relative_improvement,
            "all_gates_pass": all_pass,
            "protocol_sha256": protocol_hash,
        }
        (args.output_dir / "sota_comparison.json").write_text(
            json.dumps(comparison_record, indent=2) + "\n", encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    key: metrics[key]
                    for key in [
                        "candidate_id",
                        "protocol_sha256",
                        "base_metrics",
                        "candidate_metrics",
                        "relative_improvement",
                        "paired_site_statistics",
                        "worst_quartile_relative_degradation",
                        "projection",
                        "ridge_reproduction_max_absolute_difference",
                        "gate_results",
                        "all_development_gates_pass",
                        "final_open_allowed",
                        "claim_status",
                    ]
                },
                indent=2,
            )
        )
    except Exception as error:
        append_failure(args.output_dir, stage, error)
        raise


if __name__ == "__main__":
    main()
