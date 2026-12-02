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

from .data import json_ready, sha256_file
from .models import (
    FEATURE_COLUMNS,
    MODEL_SPECS,
    TARGET_COLUMN,
    epr_moga_predict,
    fit_model,
    make_model,
)
from .protocol import curve_equal_weights, curve_metrics, load_protocol_inputs


def _source_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _optional_version(module_name: str) -> str | None:
    try:
        module = __import__(module_name)
    except ImportError:
        return None
    return str(module.__version__)


def _fit_predict(
    model_name: str,
    parameters: dict[str, Any],
    train: pd.DataFrame,
    test: pd.DataFrame,
    seed: int,
) -> np.ndarray:
    spec = MODEL_SPECS[model_name]
    model = make_model(model_name, parameters, seed)
    fitted = fit_model(
        model,
        spec,
        train[FEATURE_COLUMNS].to_numpy(dtype=float),
        train[TARGET_COLUMN].to_numpy(dtype=float),
        curve_equal_weights(train),
    )
    prediction = fitted.predict(test[FEATURE_COLUMNS].to_numpy(dtype=float))
    if not np.isfinite(prediction).all():
        raise ValueError(f"{model_name} produced non-finite predictions")
    return np.asarray(prediction, dtype=float)


def _select_parameters(
    model_name: str, train: pd.DataFrame, seed: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    spec = MODEL_SPECS[model_name]
    groups = train["curve_id"].to_numpy()
    unique_groups = np.unique(groups)
    if len(unique_groups) < 4:
        raise ValueError("At least four training curves are required for inner CV")
    splitter = GroupKFold(n_splits=4)
    ledger = []
    for parameter_index, parameters in enumerate(spec.parameter_grid):
        fold_scores = []
        for inner_fold, (fit_index, validation_index) in enumerate(
            splitter.split(train, groups=groups)
        ):
            fit_frame = train.iloc[fit_index]
            validation_frame = train.iloc[validation_index]
            prediction = _fit_predict(
                model_name,
                parameters,
                fit_frame,
                validation_frame,
                seed + parameter_index * 100 + inner_fold,
            )
            _, metrics = curve_metrics(validation_frame, prediction)
            fold_scores.append(metrics["curve_macro_nrmse"])
        ledger.append(
            {
                "parameters": parameters,
                "inner_curve_macro_nrmse": float(np.mean(fold_scores)),
                "inner_fold_scores": fold_scores,
            }
        )
    ledger.sort(key=lambda row: row["inner_curve_macro_nrmse"])
    return ledger[0]["parameters"], ledger


def _selected_outer_folds(manifest: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    folds = [
        fold
        for fold in manifest["repeated_source_stratified_curve_folds"]
        if int(fold["seed"]) == seed
    ]
    if len(folds) != 5:
        raise ValueError(f"Expected five outer folds for seed {seed}, found {len(folds)}")
    return sorted(folds, key=lambda fold: int(fold["fold"]))


def run_corrected_baselines(
    *,
    dataset_path: Path,
    fold_manifest_path: Path,
    data_manifest_path: Path,
    output_root: Path,
    seed: int,
    model_names: list[str],
) -> dict[str, Any]:
    if output_root.exists():
        raise FileExistsError(f"Output root already exists: {output_root}")
    output_root.mkdir(parents=True)
    failure_ledger = output_root / "failure_ledger.jsonl"
    failure_ledger.write_text("")
    try:
        frame, fold_manifest = load_protocol_inputs(dataset_path, fold_manifest_path)
        unknown = set(model_names) - (set(MODEL_SPECS) | {"epr_moga"})
        if unknown:
            raise ValueError(f"Unknown registered models: {sorted(unknown)}")

        prediction_frames = []
        curve_metric_frames = []
        selection_ledger = []
        outer_folds = _selected_outer_folds(fold_manifest, seed)
        for fold in outer_folds:
            train = frame[frame["curve_id"].isin(fold["train_curves"])].copy()
            test = frame[frame["curve_id"].isin(fold["test_curves"])].copy()
            if set(train["curve_id"]) & set(test["curve_id"]):
                raise ValueError(f"Curve leakage in {fold['fold_id']}")
            for model_index, model_name in enumerate(model_names):
                if model_name == "epr_moga":
                    parameters: dict[str, Any] = {}
                    inner_ledger: list[dict[str, Any]] = []
                    prediction = epr_moga_predict(test)
                else:
                    parameters, inner_ledger = _select_parameters(
                        model_name, train, seed + int(fold["fold"]) * 1000
                    )
                    prediction = _fit_predict(
                        model_name,
                        parameters,
                        train,
                        test,
                        seed + int(fold["fold"]) * 1000 + model_index,
                    )
                selection_ledger.append(
                    {
                        "outer_fold": fold["fold_id"],
                        "model": model_name,
                        "selected_parameters": parameters,
                        "inner_search": inner_ledger,
                    }
                )
                per_curve, _ = curve_metrics(test, prediction)
                per_curve["outer_fold"] = fold["fold_id"]
                per_curve["model"] = model_name
                curve_metric_frames.append(per_curve)

                predictions = test[
                    ["curve_id", "source_campaign", "se_over_b", TARGET_COLUMN]
                ].copy()
                predictions["prediction"] = prediction
                predictions["outer_fold"] = fold["fold_id"]
                predictions["model"] = model_name
                prediction_frames.append(predictions)

        predictions = pd.concat(prediction_frames, ignore_index=True)
        per_curve = pd.concat(curve_metric_frames, ignore_index=True)
        metrics: dict[str, Any] = {"seed": seed, "models": {}}
        for model_name in model_names:
            model_predictions = predictions[predictions["model"] == model_name]
            model_frame = frame.merge(
                model_predictions[["curve_id", "se_over_b", "prediction"]],
                on=["curve_id", "se_over_b"],
                how="inner",
                validate="one_to_one",
            )
            if len(model_frame) != len(frame):
                raise ValueError(
                    f"Incomplete outer predictions for {model_name}: "
                    f"{len(model_frame)}/{len(frame)}"
                )
            _, summary = curve_metrics(model_frame, model_frame["prediction"].to_numpy())
            metrics["models"][model_name] = summary

        strong_model = min(
            model_names,
            key=lambda name: metrics["models"][name]["curve_macro_nrmse"],
        )
        comparison = {
            "protocol": "repeated_source_stratified_curve_grouped",
            "seed": seed,
            "primary_metric": "curve_macro_nrmse_q_over_cu",
            "strongest_baseline": strong_model,
            "strongest_baseline_metrics": metrics["models"][strong_model],
            "ranking": sorted(
                [
                    {
                        "model": name,
                        **metrics["models"][name],
                    }
                    for name in model_names
                ],
                key=lambda row: row["curve_macro_nrmse"],
            ),
        }
        run_config = {
            "seed": seed,
            "models": model_names,
            "features": FEATURE_COLUMNS,
            "target": TARGET_COLUMN,
            "dataset_path": str(dataset_path),
            "dataset_sha256": sha256_file(dataset_path),
            "fold_manifest_path": str(fold_manifest_path),
            "fold_manifest_sha256": sha256_file(fold_manifest_path),
            "data_manifest_path": str(data_manifest_path),
            "data_manifest_sha256": sha256_file(data_manifest_path),
            "source_hash": _source_hash(),
            "python": sys.version,
            "platform": platform.platform(),
            "versions": {
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scipy": scipy.__version__,
                "sklearn": sklearn.__version__,
                "xgboost": _optional_version("xgboost"),
                "lightgbm": _optional_version("lightgbm"),
                "catboost": _optional_version("catboost"),
            },
            "gpu_isolation": "CPU-only baseline; CUDA not used",
        }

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
