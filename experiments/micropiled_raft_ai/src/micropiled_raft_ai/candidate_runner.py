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
import scipy
import sklearn
from sklearn.model_selection import GroupKFold

from .candidate import (
    CANDIDATE_SPECS,
    fit_predict_candidate,
    project_nonnegative_monotone,
)
from .data import json_ready, sha256_file
from .models import TARGET_COLUMN, epr_moga_predict
from .protocol import curve_metrics, load_protocol_inputs


BASE_METHODS = [
    "nrmse_weighted_xgboost",
    "epr_residual_elastic",
    "epr_residual_catboost",
]


def _source_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _selected_outer_folds(manifest: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    folds = [
        fold
        for fold in manifest["repeated_source_stratified_curve_folds"]
        if int(fold["seed"]) == seed
    ]
    if len(folds) != 5:
        raise ValueError(f"Expected five outer folds for seed {seed}, found {len(folds)}")
    return sorted(folds, key=lambda fold: int(fold["fold"]))


def _select_parameters(
    method: str, train: pd.DataFrame, seed: int, thread_count: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    groups = train["curve_id"].to_numpy()
    splitter = GroupKFold(n_splits=4)
    ledger = []
    for parameter_index, parameters in enumerate(CANDIDATE_SPECS[method].parameter_grid):
        scores = []
        for inner_fold, (fit_index, validation_index) in enumerate(
            splitter.split(train, groups=groups)
        ):
            fit_frame = train.iloc[fit_index]
            validation_frame = train.iloc[validation_index]
            prediction = fit_predict_candidate(
                method,
                parameters,
                fit_frame,
                validation_frame,
                seed=seed + parameter_index * 100 + inner_fold,
                thread_count=thread_count,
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


def _method_predictions(
    method: str,
    parameters: dict[str, Any],
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    seed: int,
    thread_count: int,
) -> dict[str, np.ndarray]:
    raw = fit_predict_candidate(
        method,
        parameters,
        train,
        test,
        seed=seed,
        thread_count=thread_count,
    )
    return {
        method: raw,
        f"{method}_projected": project_nonnegative_monotone(test, raw),
    }


def run_candidate_pilot(
    *,
    dataset_path: Path,
    fold_manifest_path: Path,
    data_manifest_path: Path,
    baseline_root: Path,
    output_root: Path,
    seed: int,
    thread_count: int,
    resume: bool,
) -> dict[str, Any]:
    if output_root.exists() and not resume:
        raise FileExistsError(f"Output root already exists: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    checkpoints = output_root / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    failure_ledger = output_root / "failure_ledger.jsonl"
    completion_ledger = output_root / "completion_ledger.jsonl"
    if not resume:
        failure_ledger.write_text("")
        completion_ledger.write_text("")
    elif not failure_ledger.exists() or not completion_ledger.exists():
        raise FileNotFoundError("Resume root is missing required ledgers")

    try:
        frame, manifest = load_protocol_inputs(dataset_path, fold_manifest_path)
        baseline = json.loads((baseline_root / "sota_comparison.json").read_text())
        baseline_name = baseline["strongest_baseline"]
        baseline_metrics = baseline["strongest_baseline_metrics"]
        prediction_parts = []
        selection_ledger = []
        for fold in _selected_outer_folds(manifest, seed):
            train = frame[frame["curve_id"].isin(fold["train_curves"])].copy()
            test = frame[frame["curve_id"].isin(fold["test_curves"])].copy()

            epr_checkpoint = checkpoints / f"{fold['fold_id']}__epr_moga.csv"
            if epr_checkpoint.exists():
                prediction_parts.append(pd.read_csv(epr_checkpoint))
            else:
                epr = epr_moga_predict(test)
                part = test[
                    ["curve_id", "source_campaign", "se_over_b", TARGET_COLUMN]
                ].copy()
                part["prediction"] = project_nonnegative_monotone(test, epr)
                part["outer_fold"] = fold["fold_id"]
                part["model"] = "epr_moga_projected"
                _atomic_csv(part, epr_checkpoint)
                prediction_parts.append(part)
                with completion_ledger.open("a") as handle:
                    handle.write(
                        json.dumps(
                            {
                                "outer_fold": fold["fold_id"],
                                "base_method": "epr_moga",
                                "status": "complete",
                            },
                            sort_keys=True,
                        )
                        + "\n"
                    )

            for method_index, method in enumerate(BASE_METHODS):
                checkpoint = checkpoints / f"{fold['fold_id']}__{method}.csv"
                selection_path = checkpoints / f"{fold['fold_id']}__{method}.json"
                if checkpoint.exists() and selection_path.exists():
                    prediction_parts.append(pd.read_csv(checkpoint))
                    selection_ledger.append(json.loads(selection_path.read_text()))
                    continue
                parameters, inner_ledger = _select_parameters(
                    method,
                    train,
                    seed + int(fold["fold"]) * 1000,
                    thread_count,
                )
                variants = _method_predictions(
                    method,
                    parameters,
                    train,
                    test,
                    seed=seed + int(fold["fold"]) * 1000 + method_index,
                    thread_count=thread_count,
                )
                parts = []
                for variant, prediction in variants.items():
                    part = test[
                        ["curve_id", "source_campaign", "se_over_b", TARGET_COLUMN]
                    ].copy()
                    part["prediction"] = prediction
                    part["outer_fold"] = fold["fold_id"]
                    part["model"] = variant
                    parts.append(part)
                checkpoint_frame = pd.concat(parts, ignore_index=True)
                _atomic_csv(checkpoint_frame, checkpoint)
                prediction_parts.append(checkpoint_frame)
                selection = {
                    "outer_fold": fold["fold_id"],
                    "method": method,
                    "selected_parameters": parameters,
                    "inner_search": inner_ledger,
                }
                selection_path.write_text(
                    json.dumps(json_ready(selection), indent=2, sort_keys=True) + "\n"
                )
                selection_ledger.append(selection)
                with completion_ledger.open("a") as handle:
                    handle.write(
                        json.dumps(
                            {
                                "outer_fold": fold["fold_id"],
                                "base_method": method,
                                "status": "complete",
                            },
                            sort_keys=True,
                        )
                        + "\n"
                    )

        predictions = pd.concat(prediction_parts, ignore_index=True)
        expected_models = ["epr_moga_projected"] + [
            variant
            for method in BASE_METHODS
            for variant in (method, f"{method}_projected")
        ]
        curve_parts = []
        metrics: dict[str, Any] = {"seed": seed, "models": {}}
        for model_name in expected_models:
            model_predictions = predictions[predictions["model"] == model_name]
            evaluated = frame.merge(
                model_predictions[["curve_id", "se_over_b", "prediction"]],
                on=["curve_id", "se_over_b"],
                how="inner",
                validate="one_to_one",
            )
            if len(evaluated) != len(frame):
                raise ValueError(
                    f"Incomplete candidate predictions for {model_name}: "
                    f"{len(evaluated)}/{len(frame)}"
                )
            per_curve, summary = curve_metrics(
                evaluated, evaluated["prediction"].to_numpy(dtype=float)
            )
            per_curve["model"] = model_name
            curve_parts.append(per_curve)
            metrics["models"][model_name] = summary
        per_curve = pd.concat(curve_parts, ignore_index=True)
        winner = min(
            expected_models,
            key=lambda name: metrics["models"][name]["curve_macro_nrmse"],
        )
        candidate_metrics = metrics["models"][winner]
        baseline_curve = pd.read_csv(baseline_root / "per_curve_metrics.csv")
        baseline_curve = baseline_curve[baseline_curve["model"] == baseline_name][
            ["curve_id", "nrmse"]
        ].rename(columns={"nrmse": "baseline_nrmse"})
        winner_curve = per_curve[per_curve["model"] == winner][
            ["curve_id", "nrmse"]
        ].rename(columns={"nrmse": "candidate_nrmse"})
        paired = baseline_curve.merge(winner_curve, on="curve_id", validate="one_to_one")
        comparison = {
            "protocol": "repeated_source_stratified_curve_grouped",
            "seed": seed,
            "primary_metric": "curve_macro_nrmse_q_over_cu",
            "baseline": baseline_name,
            "baseline_metrics": baseline_metrics,
            "candidate": winner,
            "candidate_metrics": candidate_metrics,
            "absolute_nrmse_improvement": (
                baseline_metrics["curve_macro_nrmse"]
                - candidate_metrics["curve_macro_nrmse"]
            ),
            "relative_nrmse_improvement": (
                baseline_metrics["curve_macro_nrmse"]
                - candidate_metrics["curve_macro_nrmse"]
            )
            / baseline_metrics["curve_macro_nrmse"],
            "candidate_curve_wins": int(
                (paired["candidate_nrmse"] < paired["baseline_nrmse"]).sum()
            ),
            "baseline_curve_wins": int(
                (paired["candidate_nrmse"] > paired["baseline_nrmse"]).sum()
            ),
            "ties": int(
                np.isclose(
                    paired["candidate_nrmse"], paired["baseline_nrmse"], atol=1e-12
                ).sum()
            ),
            "ranking": sorted(
                [{"model": name, **metrics["models"][name]} for name in expected_models],
                key=lambda row: row["curve_macro_nrmse"],
            ),
        }
        run_config = {
            "seed": seed,
            "thread_count": thread_count,
            "base_methods": BASE_METHODS,
            "projection": "nonnegative isotonic per predicted test curve; no targets used",
            "training_weight": "1 / (curve_row_count * training_curve_target_range^2)",
            "dataset_path": str(dataset_path),
            "dataset_sha256": sha256_file(dataset_path),
            "fold_manifest_path": str(fold_manifest_path),
            "fold_manifest_sha256": sha256_file(fold_manifest_path),
            "data_manifest_path": str(data_manifest_path),
            "data_manifest_sha256": sha256_file(data_manifest_path),
            "baseline_root": str(baseline_root),
            "baseline_sota_sha256": sha256_file(baseline_root / "sota_comparison.json"),
            "source_hash": _source_hash(),
            "python": sys.version,
            "platform": platform.platform(),
            "versions": {
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scipy": scipy.__version__,
                "sklearn": sklearn.__version__,
            },
            "gpu_isolation": "CPU-only pilot; CUDA not used",
        }
        recommendations = pd.DataFrame(
            [
                {
                    "candidate": winner,
                    "claim_status": (
                        "promising_but_needs_modeling"
                        if comparison["absolute_nrmse_improvement"] > 0
                        else "negative_control"
                    ),
                    "next_gate": "source holdout and paired inference",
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
