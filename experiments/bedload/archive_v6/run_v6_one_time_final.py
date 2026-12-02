#!/usr/bin/env python3
"""One-time 27-site final evaluation for frozen V6."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression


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
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def append_failure(output_dir: Path, stage: str, error: BaseException, final_opened: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at_utc": utc_now(),
        "stage": stage,
        "error_type": type(error).__name__,
        "error": str(error),
        "traceback": traceback.format_exc(),
        "silent_fallback_used": False,
        "final_opened": final_opened,
        "rerun_allowed": not final_opened,
    }
    with (output_dir / "failure_ledger.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def atomically_open_final_once(ledger_path: Path, payload: dict[str, Any]) -> None:
    if ledger_path.exists():
        existing = json.loads(ledger_path.read_text(encoding="utf-8"))
        raise RuntimeError(
            f"final ledger already exists with count={existing.get('final_open_count')}; rerun prohibited"
        )
    temporary = ledger_path.with_suffix(".tmp")
    if temporary.exists():
        raise RuntimeError("stale temporary final-open ledger exists")
    write_json(temporary, {"final_open_count": 1, **payload})
    os.replace(temporary, ledger_path)


def load_final_rows(workbook: Path, fold_manifest: Path) -> pd.DataFrame:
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
    manifest = pd.read_csv(fold_manifest)
    final_manifest = manifest.loc[manifest["partition"] == "final"].copy()
    final = frame.merge(
        final_manifest,
        on=["Sample Number", "River_Name"],
        validate="one_to_one",
    ).sort_values("Sample Number")
    if len(final) != 1810 or final["River_Name"].nunique() != 27:
        raise ValueError("final population mismatch")
    if final["development_fold"].notna().any():
        raise ValueError("final rows unexpectedly have development fold labels")
    return final


def project_curves(frame: pd.DataFrame, prediction: np.ndarray) -> np.ndarray:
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
        raise RuntimeError("final curve projection produced non-finite values")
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
            rmse_log10=("signed_error", lambda values: float(np.sqrt(np.mean(np.square(values))))),
            median_signed_error_log10=("signed_error", "median"),
        )
    )
    absolute = work["absolute_error"].to_numpy(float)
    worst_n = max(1, int(np.ceil(len(sites) / 4)))
    return {
        "rows": int(len(work)),
        "sites": int(len(sites)),
        "mean_site_mae_log10": float(sites["mae_log10"].mean()),
        "median_site_mae_log10": float(sites["mae_log10"].median()),
        "row_mae_log10": float(absolute.mean()),
        "row_rmse_log10": float(np.sqrt(np.mean(np.square(work["signed_error"])))),
        "within_factor_2_fraction": float(np.mean(absolute <= np.log10(2.0))),
        "within_factor_10_fraction": float(np.mean(absolute <= 1.0)),
        "worst_quartile_site_mae_log10": float(
            sites.nlargest(worst_n, "mae_log10")["mae_log10"].mean()
        ),
    }, sites


def paired_statistics(values: np.ndarray, config: dict[str, Any]) -> dict[str, Any]:
    rng = np.random.default_rng(int(config["random_seed"]))
    bootstrap_count = int(config["bootstrap_resamples"])
    permutation_count = int(config["sign_flip_permutations"])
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
        "improved_site_count": int(np.sum(values > 0)),
        "improved_site_fraction": float(np.mean(values > 0)),
        "bootstrap_ci95": [float(np.quantile(bootstrap, 0.025)), float(np.quantile(bootstrap, 0.975))],
        "sign_flip_two_sided_p": float((exceed + 1) / (permutation_count + 1)),
        "bootstrap_resamples": bootstrap_count,
        "sign_flip_permutations": permutation_count,
    }


def final_gate_metrics(
    final: pd.DataFrame, protocol: dict[str, Any]
) -> tuple[dict[str, Any], pd.DataFrame]:
    base_metrics, base_sites = aggregate_metrics(final, "base_unweighted_ridge")
    candidate_metrics, candidate_sites = aggregate_metrics(final, "projected_shrink80")
    paired = base_sites.merge(candidate_sites, on="River_Name", suffixes=("_base", "_candidate"))
    improvement = (paired["mae_log10_base"] - paired["mae_log10_candidate"]).to_numpy(float)
    paired_stats = paired_statistics(improvement, protocol["statistics"])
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
    adjustment = np.abs(
        final["projected_shrink80"] - final["raw_shrink80"]
    ).to_numpy(float)
    violations = 0
    comparisons = 0
    for _, site in final.groupby("River_Name"):
        ordered = site.sort_values(["Q_m3_s", "Sample Number"])
        difference = np.diff(ordered["projected_shrink80"].to_numpy(float))
        violations += int(np.sum(difference < -1e-12))
        comparisons += len(difference)
    gates = protocol["gates"]
    gate_results = {
        "relative_improvement": relative_improvement >= float(gates["relative_improvement_minimum"]),
        "bootstrap_ci": paired_stats["bootstrap_ci95"][0] > 0,
        "sign_flip_p": paired_stats["sign_flip_two_sided_p"] < float(gates["two_sided_sign_flip_p_strictly_below"]),
        "improved_site_fraction": paired_stats["improved_site_fraction"] >= float(gates["improved_site_fraction_minimum"]),
        "projected_monotonicity": violations == int(gates["projected_monotonicity_violations"]),
        "worst_quartile": worst_quartile_relative_degradation <= float(gates["worst_quartile_relative_degradation_maximum"]),
        "mean_projection_adjustment": float(adjustment.mean()) <= float(gates["mean_projection_adjustment_maximum_log10"]),
        "max_projection_adjustment": float(adjustment.max()) <= float(gates["maximum_projection_adjustment_maximum_log10"]),
    }
    return {
        "base_metrics": base_metrics,
        "candidate_metrics": candidate_metrics,
        "relative_improvement": relative_improvement,
        "paired_site_statistics": paired_stats,
        "worst_quartile_relative_degradation": worst_quartile_relative_degradation,
        "projection": {
            "comparisons": comparisons,
            "monotonicity_violations": violations,
            "mean_absolute_adjustment": float(adjustment.mean()),
            "maximum_absolute_adjustment": float(adjustment.max()),
        },
        "gate_results": gate_results,
        "all_final_gates_pass": bool(all(gate_results.values())),
    }, paired


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--development-csv", required=True, type=Path)
    parser.add_argument("--workbook", required=True, type=Path)
    parser.add_argument("--fold-manifest", required=True, type=Path)
    parser.add_argument("--v5-code-dir", required=True, type=Path)
    parser.add_argument("--v5-protocol", required=True, type=Path)
    parser.add_argument("--v6-protocol", required=True, type=Path)
    parser.add_argument("--run-config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    failure_ledger = args.output_dir / "failure_ledger.jsonl"
    failure_ledger.touch(exist_ok=True)
    stage = "pre_open_integrity"
    final_opened = False
    try:
        config = json.loads(args.run_config.read_text(encoding="utf-8"))
        v5_protocol = json.loads(args.v5_protocol.read_text(encoding="utf-8"))
        v6_protocol = json.loads(args.v6_protocol.read_text(encoding="utf-8"))
        expected_hashes = config["expected_sha256"]
        paths = {
            "development_csv": args.development_csv,
            "workbook": args.workbook,
            "fold_manifest": args.fold_manifest,
            "v5_protocol": args.v5_protocol,
            "v6_protocol": args.v6_protocol,
            "v5_code": args.v5_code_dir / "run_v5_strict_calibration.py",
            "final_code": Path(__file__),
        }
        actual_hashes = {name: sha256(path) for name, path in paths.items()}
        if actual_hashes != expected_hashes:
            raise ValueError(f"pre-open hash mismatch: actual={actual_hashes}")
        if v6_protocol["candidate_id"] != "BLT-SITE-OOF-ISOTONIC-SHRINK80-CURVE-06":
            raise ValueError("unexpected V6 candidate ID")
        if config["final_open_count_before_run"] != 0:
            raise ValueError("run config does not declare zero prior final opens")
        if (args.output_dir / "metrics.json").exists():
            raise RuntimeError("final metrics already exist; rerun prohibited")

        sys.path.insert(0, str(args.v5_code_dir))
        from run_v5_strict_calibration import (
            LOG_INPUT_COLUMNS,
            add_features,
            fit_ridge_predict,
            site_weights,
            strict_oof_ridge,
        )

        development = add_features(pd.read_csv(args.development_csv))
        development["development_fold"] = development["development_fold"].astype(int)
        if len(development) != 6307 or development["River_Name"].nunique() != 107:
            raise ValueError("development population mismatch before final")
        grid = [float(value) for value in v5_protocol["strongest_baseline"]["alpha_grid"]]

        stage = "train_frozen_method_before_final_open"
        calibration_train, calibration_oof_records = strict_oof_ridge(development, grid)
        calibrator = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(
            calibration_train["strict_oof_ridge"].to_numpy(float),
            calibration_train["observed_log10"].to_numpy(float),
            sample_weight=site_weights(calibration_train),
        )
        selected_alpha, alpha_trials = None, None
        # Reuse the exact V5 selector; an empty test frame is not valid, so fit after selection.
        from run_v5_strict_calibration import select_alpha, ridge_model

        selected_alpha, alpha_trials = select_alpha(development, grid)
        base_model = ridge_model(selected_alpha).fit(
            development[LOG_INPUT_COLUMNS], development["observed_log10"]
        )
        models_dir = args.output_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        base_model_path = models_dir / "final_ridge.joblib"
        calibrator_path = models_dir / "final_oof_isotonic_calibrator.joblib"
        joblib.dump(base_model, base_model_path)
        joblib.dump(calibrator, calibrator_path)
        model_hashes = {
            "final_ridge": sha256(base_model_path),
            "final_oof_isotonic_calibrator": sha256(calibrator_path),
        }

        stage = "one_time_final_open"
        ledger_path = args.output_dir / "final_open_ledger.json"
        atomically_open_final_once(
            ledger_path,
            {
                "opened_at_utc": utc_now(),
                "reason": "single frozen 27-site final evaluation after all V6 development gates passed",
                "candidate_id": v6_protocol["candidate_id"],
                "v6_protocol_sha256": actual_hashes["v6_protocol"],
                "final_code_sha256": actual_hashes["final_code"],
                "method_revision_after_open_allowed": False,
                "rerun_allowed": False,
            },
        )
        final_opened = True

        stage = "load_and_score_final_once"
        final = add_features(load_final_rows(args.workbook, args.fold_manifest))
        base_prediction = np.asarray(base_model.predict(final[LOG_INPUT_COLUMNS]), dtype=float)
        calibrated_prediction = np.asarray(calibrator.predict(base_prediction), dtype=float)
        base_weight = float(v6_protocol["method"]["base_weight"])
        calibration_weight = float(
            v6_protocol["method"]["strict_oof_isotonic_calibration_weight"]
        )
        raw_prediction = base_weight * base_prediction + calibration_weight * calibrated_prediction
        final["base_unweighted_ridge"] = base_prediction
        final["strict_oof_isotonic_calibrated"] = calibrated_prediction
        final["raw_shrink80"] = raw_prediction
        final["projected_shrink80"] = project_curves(final, raw_prediction)
        final_metrics, paired = final_gate_metrics(final, v6_protocol)
        all_pass = bool(final_metrics["all_final_gates_pass"])

        stage = "write_final_artifact_contract"
        predictions_columns = [
            "Sample Number",
            "River_Name",
            "Q_m3_s",
            "observed_log10",
            "base_unweighted_ridge",
            "strict_oof_isotonic_calibrated",
            "raw_shrink80",
            "projected_shrink80",
        ]
        final[predictions_columns].to_csv(args.output_dir / "predictions.csv", index=False)
        paired.to_csv(args.output_dir / "per_group_metrics.csv", index=False)
        recommendations = paired[
            ["River_Name", "rows_base", "mae_log10_base", "mae_log10_candidate"]
        ].copy()
        recommendations["absolute_improvement_log10"] = (
            recommendations["mae_log10_base"] - recommendations["mae_log10_candidate"]
        )
        recommendations["preferred_method"] = np.where(
            recommendations["absolute_improvement_log10"] > 0,
            "BLT-SITE-OOF-ISOTONIC-SHRINK80-CURVE-06",
            "unweighted Ridge fallback",
        )
        recommendations.to_csv(args.output_dir / "recommendations.csv", index=False)

        data_manifest = {
            "workbook_sha256": actual_hashes["workbook"],
            "development_csv_sha256": actual_hashes["development_csv"],
            "fold_manifest_sha256": actual_hashes["fold_manifest"],
            "development_rows": 6307,
            "development_sites": 107,
            "final_rows": 1810,
            "final_sites": 27,
            "final_open_count": 1,
            "final_targets_used_only_for_single_scoring": True,
        }
        write_json(args.output_dir / "data_manifest.json", data_manifest)
        write_json(
            args.output_dir / "fold_manifest.json",
            {
                "source_fold_manifest_sha256": actual_hashes["fold_manifest"],
                "development_folds": [0, 1, 2, 3, 4],
                "final_site_count": 27,
                "final_sites": sorted(final["River_Name"].unique().tolist()),
            },
        )
        run_config = {
            **config,
            "actual_sha256": actual_hashes,
            "selected_final_ridge_alpha": selected_alpha,
            "selected_final_ridge_alpha_trials": alpha_trials,
            "calibration_oof_records": calibration_oof_records,
            "calibrator_threshold_count": int(len(calibrator.X_thresholds_)),
            "model_sha256": model_hashes,
            "final_open_count_after_run": 1,
        }
        write_json(args.output_dir / "run_config.json", run_config)

        metrics = {
            "created_at_utc": utc_now(),
            "candidate_id": v6_protocol["candidate_id"],
            "phase": "one-time 27-site final confirmation",
            "v6_protocol_sha256": actual_hashes["v6_protocol"],
            "final_code_sha256": actual_hashes["final_code"],
            "final_open_count": 1,
            "method_revision_after_final": False,
            **final_metrics,
            "claim_status": "final_confirmed_pass" if all_pass else "final_negative_or_inconclusive_terminal",
            "allowed_claim_if_passed": v6_protocol["final_policy"]["claim_if_final_passes"],
            "prohibited_claims": v6_protocol["final_policy"]["prohibited_claims"],
        }
        write_json(args.output_dir / "metrics.json", metrics)
        write_json(
            args.output_dir / "sota_comparison.json",
            {
                "candidate": v6_protocol["candidate_id"],
                "baseline": "unweighted Ridge with nested site-fold alpha selection",
                "same_protocol": True,
                "scope": "single frozen 27-site final partition",
                "baseline_primary": final_metrics["base_metrics"]["mean_site_mae_log10"],
                "candidate_primary": final_metrics["candidate_metrics"]["mean_site_mae_log10"],
                "relative_improvement": final_metrics["relative_improvement"],
                "all_final_gates_pass": all_pass,
                "final_open_count": 1,
            },
        )
        write_json(
            args.output_dir / "baseline_selection_ledger.json",
            {
                "selected_before_final": True,
                "selected_baseline": "unweighted Ridge with nested site-fold alpha selection",
                "selection_evidence": "V2-V4 development audit",
                "final_targets_used_for_baseline_selection": False,
                "post_final_baseline_switch_allowed": False,
            },
        )
        write_json(
            args.output_dir / "negative_inconclusive_evidence.json",
            {
                "retained_runs": [
                    "bedload_candidate_pilot_20260716_v1",
                    "bedload_candidate_v2_development_20260716_v1",
                    "bedload_candidate_v3_mechanism_screen_20260716_v1",
                    "bedload_candidate_v4_robust_shape_screen_20260716_v1",
                    "bedload_candidate_v5_strict_calibration_20260716_v1"
                ],
                "negative_results_hidden": False,
                "V6_selection_from_development_disclosed": True,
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
            "failure_ledger.jsonl",
            "recommendations.csv",
            "baseline_selection_ledger.json",
            "negative_inconclusive_evidence.json",
            "final_open_ledger.json",
            "models/final_ridge.joblib",
            "models/final_oof_isotonic_calibrator.joblib",
        ]
        artifact_hashes = {
            relative: sha256(args.output_dir / relative) for relative in contract_files
        }
        write_json(
            args.output_dir / "artifact_contract.json",
            {
                "status": "complete",
                "final_open_count": 1,
                "all_required_files_present": True,
                "artifact_sha256": artifact_hashes,
            },
        )
        print(json.dumps(metrics, indent=2))
    except Exception as error:
        append_failure(args.output_dir, stage, error, final_opened)
        raise


if __name__ == "__main__":
    main()
