from __future__ import annotations

import hashlib
import json
import platform
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .candidate import fit_predict_candidate, project_nonnegative_monotone
from .data import json_ready, sha256_file
from .local_trust_runner import (
    EPR_NAME,
    GATE_NAME,
    RESIDUAL_NAME,
    _route_curves,
    _training_oof_benefits,
)
from .models import TARGET_COLUMN, epr_moga_predict
from .protocol import curve_metrics, load_protocol_inputs
from .source_holdout_runner import _fit_predict_xgboost, _select


XGB_NAME = "xgboost_projected"
KS_VALUES = (0.513, 0.641, 0.77)
PRIMARY_KS = 0.77


def _source_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _external_frame(field_curve: pd.DataFrame, ks: float) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "curve_id": [f"HAN_YE_2006_KS_{ks:.3f}"] * len(field_curve),
            "source_campaign": ["han_ye_2006_shanghai_field"] * len(field_curve),
            "d_over_b": 0.1,
            "l_over_b": 5.333,
            "n_piles": 4.0,
            "s_over_b": 0.5,
            "ks": ks,
            "t_over_b": 0.3667,
            "se_over_b": field_curve["se_over_b"].to_numpy(dtype=float),
            TARGET_COLUMN: field_curve[TARGET_COLUMN].to_numpy(dtype=float),
        }
    )
    if frame.isna().any().any():
        raise ValueError("External field frame contains missing values")
    return frame


def run_external_field_validation(
    *,
    dataset_path: Path,
    fold_manifest_path: Path,
    data_manifest_path: Path,
    field_curve_path: Path,
    field_manifest_path: Path,
    output_root: Path,
    seeds: list[int],
    thread_count: int,
) -> dict[str, Any]:
    if seeds != [20260716, 20260717, 20260718, 20260719, 20260720]:
        raise ValueError("External validation requires the frozen five seeds")
    if output_root.exists():
        raise FileExistsError(f"Output root already exists: {output_root}")
    output_root.mkdir(parents=True)
    failure_ledger = output_root / "failure_ledger.jsonl"
    failure_ledger.write_text("")
    try:
        train, _ = load_protocol_inputs(dataset_path, fold_manifest_path)
        field_curve = pd.read_csv(field_curve_path)
        required = {"point_index", "se_over_b", TARGET_COLUMN}
        if required - set(field_curve.columns) or len(field_curve) != 16:
            raise ValueError("External field curve schema or point count is invalid")
        field_manifest = json.loads(field_manifest_path.read_text())
        if field_manifest["field_csv_sha256"] != sha256_file(field_curve_path):
            raise ValueError("External field CSV hash does not match manifest")
        if field_manifest["primary_ks"] != PRIMARY_KS:
            raise ValueError("External primary Ks does not match frozen protocol")

        prediction_parts = []
        route_parts = []
        selection_ledger = []
        for seed_index, seed in enumerate(seeds):
            residual_parameters, residual_inner = _select(
                "epr_residual_catboost",
                train,
                seed=seed,
                thread_count=thread_count,
            )
            xgb_parameters, xgb_inner = _select(
                "xgboost",
                train,
                seed=seed + 1_000,
                thread_count=thread_count,
            )
            selection_ledger.append(
                {
                    "seed": seed,
                    "selection_data": "53 development curves only; external targets unread",
                    "residual_selected_parameters": residual_parameters,
                    "residual_inner_search": residual_inner,
                    "xgboost_selected_parameters": xgb_parameters,
                    "xgboost_inner_search": xgb_inner,
                }
            )
            benefits = _training_oof_benefits(
                train,
                residual_parameters,
                seed=seed + 10_000,
                thread_count=thread_count,
            )
            for ks_index, ks in enumerate(KS_VALUES):
                test = _external_frame(field_curve, ks)
                epr = project_nonnegative_monotone(test, epr_moga_predict(test))
                residual = fit_predict_candidate(
                    "epr_residual_catboost",
                    residual_parameters,
                    train,
                    test,
                    seed=seed + ks_index * 100,
                    thread_count=thread_count,
                )
                residual = project_nonnegative_monotone(test, residual)
                xgb = _fit_predict_xgboost(
                    xgb_parameters,
                    train,
                    test,
                    seed=seed + ks_index * 100 + 1,
                    thread_count=thread_count,
                )
                xgb = project_nonnegative_monotone(test, xgb)
                decisions, audit = _route_curves(train, test, benefits)
                use_residual = decisions.iloc[0]["selected_expert"] == RESIDUAL_NAME
                gated = residual if use_residual else epr
                decision = decisions.iloc[0].to_dict()
                decision.update(
                    {
                        "seed": seed,
                        "ks": ks,
                        "gate_audit": json.dumps(audit, sort_keys=True),
                    }
                )
                route_parts.append(decision)
                for model_name, prediction in (
                    (EPR_NAME, epr),
                    (RESIDUAL_NAME, residual),
                    (XGB_NAME, xgb),
                    (GATE_NAME, gated),
                ):
                    part = test[["curve_id", "source_campaign", "se_over_b", TARGET_COLUMN]].copy()
                    part["prediction"] = prediction
                    part["model"] = model_name
                    part["seed"] = seed
                    part["ks"] = ks
                    prediction_parts.append(part)

        predictions = pd.concat(prediction_parts, ignore_index=True)
        averaged = (
            predictions.groupby(
                ["curve_id", "source_campaign", "se_over_b", TARGET_COLUMN, "model", "ks"],
                as_index=False,
                sort=True,
            )["prediction"]
            .mean()
        )
        metric_rows = []
        seed_metric_rows = []
        for (seed, ks, model), local in predictions.groupby(["seed", "ks", "model"]):
            _, summary = curve_metrics(local, local["prediction"].to_numpy(dtype=float))
            seed_metric_rows.append({"seed": seed, "ks": ks, "model": model, **summary})
        for (ks, model), local in averaged.groupby(["ks", "model"]):
            per_curve, summary = curve_metrics(local, local["prediction"].to_numpy(dtype=float))
            metric_rows.append({"ks": ks, "model": model, **summary})
        metrics_frame = pd.DataFrame(metric_rows)
        seed_metrics = pd.DataFrame(seed_metric_rows)
        primary = metrics_frame[np.isclose(metrics_frame["ks"], PRIMARY_KS)]
        candidate_metrics = primary[primary["model"] == GATE_NAME].iloc[0].to_dict()
        baseline_name = primary[primary["model"].isin([EPR_NAME, XGB_NAME])].sort_values(
            "curve_macro_nrmse"
        ).iloc[0]["model"]
        baseline_metrics = primary[primary["model"] == baseline_name].iloc[0].to_dict()
        routes = pd.DataFrame(route_parts)
        primary_routes = routes[np.isclose(routes["ks"], PRIMARY_KS)]
        no_regression = bool(
            candidate_metrics["curve_macro_nrmse"]
            <= 1.05 * baseline_metrics["curve_macro_nrmse"]
            and candidate_metrics["curve_macro_rmse"]
            <= 1.05 * baseline_metrics["curve_macro_rmse"]
        )
        comparison = {
            "protocol": "untouched_han_ye_2006_shanghai_field_curve",
            "primary_ks": PRIMARY_KS,
            "ks_sensitivity": list(KS_VALUES),
            "candidate": GATE_NAME,
            "candidate_primary_metrics": candidate_metrics,
            "strongest_primary_baseline": baseline_name,
            "strongest_primary_baseline_metrics": baseline_metrics,
            "relative_primary_nrmse_improvement": float(
                1
                - candidate_metrics["curve_macro_nrmse"]
                / baseline_metrics["curve_macro_nrmse"]
            ),
            "primary_route_counts": primary_routes["selected_expert"].value_counts().to_dict(),
            "five_seed_route_consistent": primary_routes["selected_expert"].nunique() == 1,
            "external_nonregression_gate": no_regression,
            "external_physical_validity_gate": bool(
                candidate_metrics["curve_macro_negative_prediction_rate"] == 0
                and candidate_metrics["curve_macro_monotonic_violation_rate"] == 0
            ),
            "external_validation_pass": bool(
                no_regression
                and primary_routes["selected_expert"].nunique() == 1
                and candidate_metrics["curve_macro_negative_prediction_rate"] == 0
                and candidate_metrics["curve_macro_monotonic_violation_rate"] == 0
            ),
            "claim_boundary": "External evidence tests safety and field applicability; exact EPR fallback is not an external learned-model improvement.",
            "ranking_by_ks": metrics_frame.sort_values(["ks", "curve_macro_nrmse"]).to_dict("records"),
        }
        run_config = {
            "seeds": seeds,
            "thread_count": thread_count,
            "dataset_path": str(dataset_path),
            "dataset_sha256": sha256_file(dataset_path),
            "fold_manifest_path": str(fold_manifest_path),
            "fold_manifest_sha256": sha256_file(fold_manifest_path),
            "data_manifest_path": str(data_manifest_path),
            "data_manifest_sha256": sha256_file(data_manifest_path),
            "field_curve_path": str(field_curve_path),
            "field_curve_sha256": sha256_file(field_curve_path),
            "field_manifest_path": str(field_manifest_path),
            "field_manifest_sha256": sha256_file(field_manifest_path),
            "source_hash": _source_hash(),
            "python": sys.version,
            "platform": platform.platform(),
            "gpu_isolation": "CPU-only external validation; CUDA not used",
        }
        recommendations = pd.DataFrame(
            [
                {
                    "candidate": GATE_NAME,
                    "claim_status": "mainline_candidate" if comparison["external_validation_pass"] else "promising_but_needs_modeling",
                    "action": "freeze_results_and_prepare_claim_audit" if comparison["external_validation_pass"] else "report_external_failure_without_retuning",
                }
            ]
        )
        predictions.to_csv(output_root / "predictions.csv", index=False)
        averaged.to_csv(output_root / "averaged_predictions.csv", index=False)
        metrics_frame.to_csv(output_root / "metrics_by_ks.csv", index=False)
        seed_metrics.to_csv(output_root / "seed_metrics.csv", index=False)
        routes.to_csv(output_root / "gate_decisions.csv", index=False)
        recommendations.to_csv(output_root / "recommendations.csv", index=False)
        (output_root / "selection_ledger.json").write_text(
            json.dumps(json_ready(selection_ledger), indent=2, sort_keys=True) + "\n"
        )
        (output_root / "metrics.json").write_text(
            json.dumps(json_ready({"by_ks": metric_rows, "by_seed": seed_metric_rows}), indent=2, sort_keys=True) + "\n"
        )
        (output_root / "sota_comparison.json").write_text(
            json.dumps(json_ready(comparison), indent=2, sort_keys=True) + "\n"
        )
        (output_root / "run_config.json").write_text(
            json.dumps(json_ready(run_config), indent=2, sort_keys=True) + "\n"
        )
        return comparison
    except Exception as error:
        with failure_ledger.open("a") as handle:
            handle.write(
                json.dumps(
                    {
                        "status": "failed",
                        "error_type": type(error).__name__,
                        "error": str(error),
                        "traceback": traceback.format_exc(),
                    },
                    sort_keys=True,
                )
                + "\n"
            )
        raise
