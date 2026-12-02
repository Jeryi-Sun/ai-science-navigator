from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from .models import FEATURE_COLUMNS, TARGET_COLUMN


def load_protocol_inputs(
    dataset_path: Path, fold_manifest_path: Path
) -> tuple[pd.DataFrame, dict[str, Any]]:
    frame = pd.read_csv(dataset_path)
    required = set(FEATURE_COLUMNS + [TARGET_COLUMN, "curve_id", "source_campaign"])
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Canonical dataset is missing columns: {sorted(missing)}")
    if frame.isna().any().any():
        raise ValueError("Canonical dataset contains missing values")
    manifest = json.loads(fold_manifest_path.read_text())
    if "analysis_role" not in frame.columns:
        raise ValueError("Canonical dataset is missing analysis_role")
    primary = frame[frame["analysis_role"] == "primary_micropiled_raft"].copy()
    controls = frame[frame["analysis_role"] == "single_pile_control"]
    if primary["curve_id"].nunique() != int(manifest["primary_curve_count"]):
        raise ValueError("Primary curve count does not match fold manifest")
    if set(controls["curve_id"].unique()) != set(
        manifest["single_pile_control_curves"]
    ):
        raise ValueError("Single-pile control inventory does not match fold manifest")
    all_curves = set(primary["curve_id"].unique())
    for fold in manifest["repeated_source_stratified_curve_folds"]:
        train = set(fold["train_curves"])
        test = set(fold["test_curves"])
        if train & test or train | test != all_curves:
            raise ValueError(f"Fold leakage or incompleteness: {fold['fold_id']}")
    return primary.reset_index(drop=True), manifest


def curve_equal_weights(frame: pd.DataFrame) -> np.ndarray:
    counts = frame.groupby("curve_id")["curve_id"].transform("size").to_numpy()
    weights = 1.0 / counts
    return weights / weights.mean()


def curve_metrics(
    frame: pd.DataFrame, prediction: np.ndarray
) -> tuple[pd.DataFrame, dict[str, float]]:
    if len(frame) != len(prediction):
        raise ValueError("Prediction length does not match evaluation frame")
    if not np.isfinite(prediction).all():
        raise ValueError("Predictions contain non-finite values")
    evaluated = frame.copy()
    evaluated["prediction"] = prediction
    rows = []
    for curve_id, curve in evaluated.groupby("curve_id", sort=True):
        ordered = curve.sort_values("se_over_b")
        truth = ordered[TARGET_COLUMN].to_numpy(dtype=float)
        pred = ordered["prediction"].to_numpy(dtype=float)
        target_range = float(truth.max() - truth.min())
        if target_range <= 0:
            raise ValueError(f"Curve has zero target range: {curve_id}")
        rmse = float(np.sqrt(np.mean((truth - pred) ** 2)))
        mae = float(np.mean(np.abs(truth - pred)))
        rows.append(
            {
                "curve_id": curve_id,
                "source_campaign": ordered["source_campaign"].iloc[0],
                "row_count": len(ordered),
                "rmse": rmse,
                "nrmse": rmse / target_range,
                "mae": mae,
                "endpoint_abs_error": float(abs(truth[-1] - pred[-1])),
                "negative_prediction_rate": float(np.mean(pred < 0)),
                "monotonic_violation_rate": float(
                    np.mean(np.diff(pred) < -1e-12) if len(pred) > 1 else 0.0
                ),
            }
        )
    per_curve = pd.DataFrame(rows)
    truth = evaluated[TARGET_COLUMN].to_numpy(dtype=float)
    summary = {
        "curve_macro_nrmse": float(per_curve["nrmse"].mean()),
        "curve_macro_rmse": float(per_curve["rmse"].mean()),
        "curve_macro_mae": float(per_curve["mae"].mean()),
        "curve_macro_endpoint_abs_error": float(
            per_curve["endpoint_abs_error"].mean()
        ),
        "curve_macro_negative_prediction_rate": float(
            per_curve["negative_prediction_rate"].mean()
        ),
        "curve_macro_monotonic_violation_rate": float(
            per_curve["monotonic_violation_rate"].mean()
        ),
        "pooled_rmse": float(np.sqrt(np.mean((truth - prediction) ** 2))),
        "pooled_mae": float(np.mean(np.abs(truth - prediction))),
        "pooled_r2": float(r2_score(truth, prediction)),
        "curves": int(len(per_curve)),
        "rows": int(len(evaluated)),
    }
    return per_curve, summary
