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
from sklearn.model_selection import GroupKFold

from .candidate import fit_predict_candidate, project_nonnegative_monotone
from .data import json_ready, sha256_file
from .models import FEATURE_COLUMNS, TARGET_COLUMN, epr_moga_predict
from .protocol import curve_equal_weights, curve_metrics, load_protocol_inputs


XGBOOST_GRID = [
    {
        "max_depth": 5,
        "min_child_weight": child_weight,
        "reg_lambda": reg_lambda,
    }
    for child_weight in (1.0, 5.0)
    for reg_lambda in (1.0, 10.0)
]
CATBOOST_RESIDUAL_GRID = [
    {"depth": depth, "l2_leaf_reg": l2}
    for depth in (3, 5)
    for l2 in (1.0, 10.0)
]


def _source_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _fit_predict_xgboost(
    parameters: dict[str, Any],
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    seed: int,
    thread_count: int,
) -> np.ndarray:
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
    model.fit(
        train[FEATURE_COLUMNS].to_numpy(dtype=float),
        train[TARGET_COLUMN].to_numpy(dtype=float),
        sample_weight=curve_equal_weights(train),
    )
    prediction = np.asarray(
        model.predict(test[FEATURE_COLUMNS].to_numpy(dtype=float)), dtype=float
    )
    if not np.isfinite(prediction).all():
        raise ValueError("source-holdout XGBoost produced non-finite predictions")
    return prediction


def _select(
    method: str,
    train: pd.DataFrame,
    *,
    seed: int,
    thread_count: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    grid = XGBOOST_GRID if method == "xgboost" else CATBOOST_RESIDUAL_GRID
    groups = train["curve_id"].to_numpy()
    splitter = GroupKFold(n_splits=4)
    ledger = []
    for parameter_index, parameters in enumerate(grid):
        scores = []
        for inner_fold, (fit_index, validation_index) in enumerate(
            splitter.split(train, groups=groups)
        ):
            fit_frame = train.iloc[fit_index]
            validation_frame = train.iloc[validation_index]
            local_seed = seed + parameter_index * 100 + inner_fold
            if method == "xgboost":
                prediction = _fit_predict_xgboost(
                    parameters,
                    fit_frame,
                    validation_frame,
                    seed=local_seed,
                    thread_count=thread_count,
                )
            else:
                prediction = fit_predict_candidate(
                    "epr_residual_catboost",
                    parameters,
                    fit_frame,
                    validation_frame,
                    seed=local_seed,
                    thread_count=thread_count,
                )
                prediction = project_nonnegative_monotone(
                    validation_frame, prediction
                )
            _, metrics = curve_metrics(validation_frame, prediction)
            scores.append(metrics["curve_macro_nrmse"])
        ledger.append(
            {
                "parameters": parameters,
                "inner_curve_macro_nrmse": float(np.mean(scores)),
                "inner_fold_scores": scores,
            }
        )
    ledger.sort(key=lambda row: row["inner_curve_macro_nrmse"])
    return ledger[0]["parameters"], ledger


def run_source_holdout(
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
        selection_ledger = []
        folds = manifest["source_holdout_folds"]
        if len(folds) != 3:
            raise ValueError(f"Expected three source-holdout folds, found {len(folds)}")
        all_sources = set(frame["source_campaign"].unique())
        for fold_index, fold in enumerate(folds):
            train = frame[frame["curve_id"].isin(fold["train_curves"])].copy()
            test = frame[frame["curve_id"].isin(fold["test_curves"])].copy()
            train_sources = set(train["source_campaign"].unique())
            test_sources = set(test["source_campaign"].unique())
            if train_sources & test_sources:
                raise ValueError(f"Source leakage in {fold['fold_id']}")
            if train_sources | test_sources != all_sources or len(test_sources) != 1:
                raise ValueError(f"Incomplete source split in {fold['fold_id']}")

            epr = epr_moga_predict(test)
            predictions = {
                "epr_moga": epr,
                "epr_moga_projected": project_nonnegative_monotone(test, epr),
            }
            for method in ("xgboost", "epr_residual_catboost"):
                parameters, inner = _select(
                    method,
                    train,
                    seed=seed + fold_index * 1000,
                    thread_count=thread_count,
                )
                selection_ledger.append(
                    {
                        "outer_fold": fold["fold_id"],
                        "method": method,
                        "selected_parameters": parameters,
                        "inner_search": inner,
                    }
                )
                if method == "xgboost":
                    raw = _fit_predict_xgboost(
                        parameters,
                        train,
                        test,
                        seed=seed + fold_index * 1000,
                        thread_count=thread_count,
                    )
                else:
                    raw = fit_predict_candidate(
                        method,
                        parameters,
                        train,
                        test,
                        seed=seed + fold_index * 1000,
                        thread_count=thread_count,
                    )
                predictions[method] = raw
                predictions[f"{method}_projected"] = project_nonnegative_monotone(
                    test, raw
                )

            for model_name, prediction in predictions.items():
                part = test[
                    ["curve_id", "source_campaign", "se_over_b", TARGET_COLUMN]
                ].copy()
                part["prediction"] = prediction
                part["outer_fold"] = fold["fold_id"]
                part["model"] = model_name
                prediction_parts.append(part)

        predictions = pd.concat(prediction_parts, ignore_index=True)
        model_names = sorted(predictions["model"].unique())
        per_curve_parts = []
        metrics: dict[str, Any] = {"seed": seed, "models": {}}
        source_metrics: dict[str, Any] = {}
        for model_name in model_names:
            model_predictions = predictions[predictions["model"] == model_name]
            evaluated = frame.merge(
                model_predictions[["curve_id", "se_over_b", "prediction"]],
                on=["curve_id", "se_over_b"],
                how="inner",
                validate="one_to_one",
            )
            if len(evaluated) != len(frame):
                raise ValueError(
                    f"Incomplete source-holdout predictions for {model_name}: "
                    f"{len(evaluated)}/{len(frame)}"
                )
            per_curve, summary = curve_metrics(
                evaluated, evaluated["prediction"].to_numpy(dtype=float)
            )
            per_curve["model"] = model_name
            per_curve_parts.append(per_curve)
            metrics["models"][model_name] = summary
            source_metrics[model_name] = {}
            for source, source_frame in evaluated.groupby("source_campaign"):
                _, source_summary = curve_metrics(
                    source_frame, source_frame["prediction"].to_numpy(dtype=float)
                )
                source_metrics[model_name][source] = source_summary

        per_curve = pd.concat(per_curve_parts, ignore_index=True)
        candidate = "epr_residual_catboost_projected"
        strongest_baseline = min(
            ["epr_moga", "epr_moga_projected", "xgboost", "xgboost_projected"],
            key=lambda name: metrics["models"][name]["curve_macro_nrmse"],
        )
        source_deltas = {}
        reversals = []
        for source in sorted(all_sources):
            candidate_value = source_metrics[candidate][source]["curve_macro_nrmse"]
            baseline_value = source_metrics[strongest_baseline][source][
                "curve_macro_nrmse"
            ]
            delta = candidate_value - baseline_value
            source_deltas[source] = delta
            if delta > 0:
                reversals.append(source)
        comparison = {
            "protocol": "leave_one_source_campaign_out",
            "seed": seed,
            "primary_metric": "curve_macro_nrmse_q_over_cu",
            "strongest_baseline": strongest_baseline,
            "strongest_baseline_metrics": metrics["models"][strongest_baseline],
            "candidate": candidate,
            "candidate_metrics": metrics["models"][candidate],
            "source_nrmse_deltas_candidate_minus_baseline": source_deltas,
            "source_reversals": reversals,
            "claim_gate_pass": len(reversals) == 0,
            "ranking": sorted(
                [{"model": name, **metrics["models"][name]} for name in model_names],
                key=lambda row: row["curve_macro_nrmse"],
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
            "gpu_isolation": "CPU-only source holdout; CUDA not used",
        }
        recommendations = pd.DataFrame(
            [
                {
                    "candidate": candidate,
                    "claim_status": (
                        "promising_but_needs_modeling"
                        if comparison["claim_gate_pass"]
                        else "audit_required"
                    ),
                    "next_gate": (
                        "repeated seeds and external field validation"
                        if comparison["claim_gate_pass"]
                        else "analyze source reversal without tuning on held-out sources"
                    ),
                }
            ]
        )
        predictions.to_csv(output_root / "predictions.csv", index=False)
        per_curve.to_csv(output_root / "per_curve_metrics.csv", index=False)
        (output_root / "selection_ledger.json").write_text(
            json.dumps(json_ready(selection_ledger), indent=2, sort_keys=True) + "\n"
        )
        (output_root / "metrics.json").write_text(
            json.dumps(json_ready(metrics), indent=2, sort_keys=True) + "\n"
        )
        (output_root / "source_metrics.json").write_text(
            json.dumps(json_ready(source_metrics), indent=2, sort_keys=True) + "\n"
        )
        (output_root / "sota_comparison.json").write_text(
            json.dumps(json_ready(comparison), indent=2, sort_keys=True) + "\n"
        )
        (output_root / "run_config.json").write_text(
            json.dumps(json_ready(run_config), indent=2, sort_keys=True) + "\n"
        )
        recommendations.to_csv(output_root / "recommendations.csv", index=False)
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
