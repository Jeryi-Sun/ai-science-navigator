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

from .candidate import nrmse_curve_weights, project_nonnegative_monotone
from .data import json_ready, sha256_file
from .models import FEATURE_COLUMNS, TARGET_COLUMN, epr_moga_predict
from .protocol import curve_metrics, load_protocol_inputs
from .source_holdout_runner import _select


CANDIDATE = "one_curve_adapted_epr_residual_catboost_projected"
MODEL_NAMES = (
    "epr_moga_projected",
    "epr_scale_calibrated_projected",
    "one_curve_adapted_xgboost_projected",
    CANDIDATE,
)


def _source_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _adaptive_features(
    frame: pd.DataFrame, *, include_anchor: bool
) -> np.ndarray:
    values = frame[FEATURE_COLUMNS].to_numpy(dtype=float)
    target_flag = frame["target_campaign"].to_numpy(dtype=float).reshape(-1, 1)
    parts = [values]
    if include_anchor:
        parts.append(epr_moga_predict(frame).reshape(-1, 1))
    parts.append(target_flag)
    return np.column_stack(parts)


def _fit_adaptive_model(
    method: str,
    parameters: dict[str, Any],
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    seed: int,
    thread_count: int,
) -> np.ndarray:
    weights = nrmse_curve_weights(train)
    if method == "xgboost":
        from xgboost import XGBRegressor

        model = XGBRegressor(
            n_estimators=700,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="reg:squarederror",
            random_state=seed,
            n_jobs=thread_count,
            **parameters,
        )
        train_y = train[TARGET_COLUMN].to_numpy(dtype=float)
        include_anchor = False
    elif method == "epr_residual_catboost":
        from catboost import CatBoostRegressor

        model = CatBoostRegressor(
            iterations=700,
            learning_rate=0.03,
            loss_function="RMSE",
            random_seed=seed,
            thread_count=thread_count,
            verbose=False,
            allow_writing_files=False,
            **parameters,
        )
        train_y = train[TARGET_COLUMN].to_numpy(dtype=float) - epr_moga_predict(train)
        include_anchor = True
    else:
        raise ValueError(f"Unknown adaptive method: {method}")
    model.fit(
        _adaptive_features(train, include_anchor=include_anchor),
        train_y,
        sample_weight=weights,
    )
    prediction = np.asarray(
        model.predict(_adaptive_features(test, include_anchor=include_anchor)),
        dtype=float,
    )
    if include_anchor:
        prediction = epr_moga_predict(test) + prediction
    if not np.isfinite(prediction).all():
        raise ValueError(f"{method} produced non-finite adaptive predictions")
    return prediction


def _calibrated_epr(calibration: pd.DataFrame, test: pd.DataFrame) -> tuple[float, np.ndarray]:
    anchor = epr_moga_predict(calibration)
    denominator = float(np.dot(anchor, anchor))
    if denominator <= 0:
        raise ValueError("Calibration curve has zero EPR energy")
    scale = max(
        0.0,
        float(np.dot(anchor, calibration[TARGET_COLUMN].to_numpy(dtype=float)))
        / denominator,
    )
    prediction = scale * epr_moga_predict(test)
    return scale, prediction


def _paired_summary(candidate: np.ndarray, baseline: np.ndarray) -> dict[str, Any]:
    delta = np.asarray(candidate, dtype=float) - np.asarray(baseline, dtype=float)
    rng = np.random.default_rng(20260716)
    bootstrap = delta[
        rng.integers(0, len(delta), size=(200_000, len(delta)))
    ].mean(axis=1)
    observed = float(delta.mean())
    exceedances = 0
    batch = 10_000
    for start in range(0, 200_000, batch):
        signs = rng.integers(0, 2, size=(batch, len(delta)), dtype=np.int8) * 2 - 1
        exceedances += int(
            np.count_nonzero(np.abs((signs * delta).mean(axis=1)) >= abs(observed))
        )
    return {
        "unit": "test_curve_after_averaging_over_legal_calibration_curves",
        "curve_count": int(len(delta)),
        "candidate_minus_baseline_mean": observed,
        "bootstrap_95_ci": [
            float(np.quantile(bootstrap, 0.025)),
            float(np.quantile(bootstrap, 0.975)),
        ],
        "bootstrap_replicates": 200_000,
        "two_sided_sign_flip_p": float((exceedances + 1) / 200_001),
        "sign_flip_replicates": 200_000,
        "candidate_wins": int(np.count_nonzero(delta < 0)),
        "baseline_wins": int(np.count_nonzero(delta > 0)),
        "ties": int(np.count_nonzero(delta == 0)),
    }


def run_few_shot_source_adaptation(
    *,
    dataset_path: Path,
    fold_manifest_path: Path,
    data_manifest_path: Path,
    output_root: Path,
    seed: int,
    thread_count: int,
) -> dict[str, Any]:
    if output_root.exists():
        raise FileExistsError(f"Output root already exists: {output_root}")
    output_root.mkdir(parents=True)
    failure_ledger = output_root / "failure_ledger.jsonl"
    failure_ledger.write_text("")
    try:
        frame, manifest = load_protocol_inputs(dataset_path, fold_manifest_path)
        prediction_parts = []
        episode_rows = []
        selection_ledger = []
        for source_index, fold in enumerate(manifest["source_holdout_folds"]):
            origin = frame[frame["curve_id"].isin(fold["train_curves"])].copy()
            target = frame[frame["curve_id"].isin(fold["test_curves"])].copy()
            target_source = target["source_campaign"].unique()
            if len(target_source) != 1 or origin["source_campaign"].isin(target_source).any():
                raise ValueError(f"Invalid source adaptation split: {fold['fold_id']}")
            selected = {}
            for method_index, method in enumerate(("xgboost", "epr_residual_catboost")):
                parameters, inner = _select(
                    method,
                    origin,
                    seed=seed + source_index * 10_000 + method_index * 1_000,
                    thread_count=thread_count,
                )
                selected[method] = parameters
                selection_ledger.append(
                    {
                        "held_out_source": target_source[0],
                        "method": method,
                        "selection_data": "origin_sources_only",
                        "selected_parameters": parameters,
                        "inner_search": inner,
                    }
                )
            calibration_curves = sorted(target["curve_id"].unique())
            if len(calibration_curves) < 2:
                raise ValueError(f"Source has fewer than two curves: {target_source[0]}")
            for calibration_index, calibration_curve in enumerate(calibration_curves):
                calibration = target[target["curve_id"] == calibration_curve].copy()
                test = target[target["curve_id"] != calibration_curve].copy()
                adaptive_train = pd.concat([origin, calibration], ignore_index=True)
                adaptive_train["target_campaign"] = 0.0
                adaptive_train.loc[
                    adaptive_train["curve_id"] == calibration_curve, "target_campaign"
                ] = 1.0
                test["target_campaign"] = 1.0
                epr = project_nonnegative_monotone(test, epr_moga_predict(test))
                scale, scaled_epr = _calibrated_epr(calibration, test)
                predictions = {
                    "epr_moga_projected": epr,
                    "epr_scale_calibrated_projected": project_nonnegative_monotone(
                        test, scaled_epr
                    ),
                }
                xgb = _fit_adaptive_model(
                    "xgboost",
                    selected["xgboost"],
                    adaptive_train,
                    test,
                    seed=seed + source_index * 100_000 + calibration_index * 10,
                    thread_count=thread_count,
                )
                residual = _fit_adaptive_model(
                    "epr_residual_catboost",
                    selected["epr_residual_catboost"],
                    adaptive_train,
                    test,
                    seed=seed + source_index * 100_000 + calibration_index * 10 + 1,
                    thread_count=thread_count,
                )
                predictions["one_curve_adapted_xgboost_projected"] = (
                    project_nonnegative_monotone(test, xgb)
                )
                predictions[CANDIDATE] = project_nonnegative_monotone(test, residual)
                for model_name, prediction in predictions.items():
                    part = test[
                        ["curve_id", "source_campaign", "se_over_b", TARGET_COLUMN]
                    ].copy()
                    part["prediction"] = prediction
                    part["calibration_curve"] = calibration_curve
                    part["model"] = model_name
                    prediction_parts.append(part)
                    _, summary = curve_metrics(test, prediction)
                    episode_rows.append(
                        {
                            "held_out_source": target_source[0],
                            "calibration_curve": calibration_curve,
                            "calibration_rows": int(len(calibration)),
                            "test_curves": int(test["curve_id"].nunique()),
                            "model": model_name,
                            "epr_scale": scale if model_name == "epr_scale_calibrated_projected" else np.nan,
                            **summary,
                        }
                    )

        predictions = pd.concat(prediction_parts, ignore_index=True)
        averaged = (
            predictions.groupby(
                ["curve_id", "source_campaign", "se_over_b", TARGET_COLUMN, "model"],
                sort=True,
                as_index=False,
            )["prediction"]
            .mean()
        )
        per_curve_parts = []
        metrics: dict[str, Any] = {"seed": seed, "models": {}}
        source_metrics: dict[str, Any] = {}
        for model_name in MODEL_NAMES:
            model_frame = averaged[averaged["model"] == model_name].copy()
            if len(model_frame) != len(frame):
                raise ValueError(f"Incomplete averaged predictions for {model_name}")
            per_curve, summary = curve_metrics(
                model_frame, model_frame["prediction"].to_numpy(dtype=float)
            )
            per_curve["model"] = model_name
            per_curve_parts.append(per_curve)
            source_values = {}
            for source, local in model_frame.groupby("source_campaign"):
                _, local_summary = curve_metrics(
                    local, local["prediction"].to_numpy(dtype=float)
                )
                source_values[source] = local_summary
            summary["source_macro_nrmse"] = float(
                np.mean([value["curve_macro_nrmse"] for value in source_values.values()])
            )
            metrics["models"][model_name] = summary
            source_metrics[model_name] = source_values
        per_curve = pd.concat(per_curve_parts, ignore_index=True)
        strongest_baseline = min(
            [name for name in MODEL_NAMES if name != CANDIDATE],
            key=lambda name: metrics["models"][name]["source_macro_nrmse"],
        )
        candidate_curve = per_curve[per_curve["model"] == CANDIDATE].sort_values("curve_id")
        baseline_curve = per_curve[per_curve["model"] == strongest_baseline].sort_values("curve_id")
        if not np.array_equal(candidate_curve["curve_id"], baseline_curve["curve_id"]):
            raise ValueError("Candidate and baseline curve inventories do not align")
        paired = _paired_summary(
            candidate_curve["nrmse"].to_numpy(), baseline_curve["nrmse"].to_numpy()
        )
        source_deltas = {
            source: float(
                source_metrics[CANDIDATE][source]["curve_macro_nrmse"]
                - source_metrics[strongest_baseline][source]["curve_macro_nrmse"]
            )
            for source in sorted(frame["source_campaign"].unique())
        }
        candidate_metrics = metrics["models"][CANDIDATE]
        baseline_metrics = metrics["models"][strongest_baseline]
        guard = all(
            candidate_metrics[metric] <= 1.05 * baseline_metrics[metric]
            for metric in (
                "curve_macro_rmse",
                "curve_macro_mae",
                "curve_macro_endpoint_abs_error",
            )
        )
        gates = {
            "source_macro_nrmse_improves": candidate_metrics["source_macro_nrmse"]
            < baseline_metrics["source_macro_nrmse"],
            "no_source_reversal": all(delta <= 0 for delta in source_deltas.values()),
            "majority_curves_improve": paired["candidate_wins"] > 53 / 2,
            "bootstrap_ci_upper_below_zero": paired["bootstrap_95_ci"][1] < 0,
            "sign_flip_p_below_0_05": paired["two_sided_sign_flip_p"] < 0.05,
            "absolute_metric_guard": guard,
            "physical_validity": candidate_metrics["curve_macro_negative_prediction_rate"] == 0
            and candidate_metrics["curve_macro_monotonic_violation_rate"] == 0,
        }
        gates["pass"] = bool(all(gates.values()))
        comparison = {
            "protocol": "exhaustive_one_curve_source_adaptation",
            "primary_metric": "source_macro_nrmse_q_over_cu",
            "candidate": CANDIDATE,
            "candidate_metrics": candidate_metrics,
            "strongest_baseline": strongest_baseline,
            "strongest_baseline_metrics": baseline_metrics,
            "relative_source_macro_nrmse_improvement": float(
                1
                - candidate_metrics["source_macro_nrmse"]
                / baseline_metrics["source_macro_nrmse"]
            ),
            "source_nrmse_deltas_candidate_minus_baseline": source_deltas,
            "paired_inference": paired,
            "gates": gates,
            "claim_status": (
                "promising_but_needs_modeling" if gates["pass"] else "negative_control"
            ),
            "nature_claim_gate": False,
            "claim_boundary": "An untouched fourth field source is still required.",
            "ranking": sorted(
                [{"model": name, **value} for name, value in metrics["models"].items()],
                key=lambda row: row["source_macro_nrmse"],
            ),
        }
        run_config = {
            "seed": seed,
            "thread_count": thread_count,
            "dataset_path": str(dataset_path),
            "dataset_sha256": sha256_file(dataset_path),
            "fold_manifest_path": str(fold_manifest_path),
            "fold_manifest_sha256": sha256_file(fold_manifest_path),
            "data_manifest_path": str(data_manifest_path),
            "data_manifest_sha256": sha256_file(data_manifest_path),
            "source_hash": _source_hash(),
            "python": sys.version,
            "platform": platform.platform(),
            "gpu_isolation": "CPU-only one-curve adaptation; CUDA not used",
            "calibration_policy": "exhaustive one complete target-source curve",
        }
        recommendations = pd.DataFrame(
            [
                {
                    "candidate": CANDIDATE,
                    "claim_status": comparison["claim_status"],
                    "action": (
                        "freeze_method_and_run_external_field_validation"
                        if gates["pass"]
                        else "close_one_curve_adaptation_without_threshold_tuning"
                    ),
                }
            ]
        )
        predictions.to_csv(output_root / "predictions.csv", index=False)
        averaged.to_csv(output_root / "averaged_predictions.csv", index=False)
        per_curve.to_csv(output_root / "per_curve_metrics.csv", index=False)
        pd.DataFrame(episode_rows).to_csv(output_root / "episode_metrics.csv", index=False)
        recommendations.to_csv(output_root / "recommendations.csv", index=False)
        (output_root / "selection_ledger.json").write_text(
            json.dumps(json_ready(selection_ledger), indent=2, sort_keys=True) + "\n"
        )
        (output_root / "metrics.json").write_text(
            json.dumps(json_ready({"models": metrics["models"], "source_metrics": source_metrics}), indent=2, sort_keys=True) + "\n"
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
