#!/usr/bin/env python3
"""Cross-fitted 107-site screen of metric-aligned monotone calibrators."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def site_weights(frame: pd.DataFrame) -> np.ndarray:
    counts = frame.groupby("River_Name")["Sample Number"].transform("size").to_numpy(float)
    weights = 1.0 / counts
    return weights / weights.mean()


def mean_site_mae(frame: pd.DataFrame, prediction: np.ndarray) -> float:
    error = np.abs(frame["observed_log10"].to_numpy(float) - prediction)
    return float(pd.Series(error).groupby(frame["River_Name"]).mean().mean())


def project(frame: pd.DataFrame, prediction: np.ndarray) -> np.ndarray:
    work = frame.reset_index(drop=True)
    values = np.asarray(prediction, float)
    output = np.full(len(work), np.nan)
    for _, indices in work.groupby("River_Name").groups.items():
        positions = np.asarray(list(indices), dtype=int)
        site = work.iloc[positions].copy()
        site["_position"] = positions
        ordered = site.sort_values(["Q_m3_s", "Sample Number"])["_position"].to_numpy(int)
        output[ordered] = IsotonicRegression(
            increasing=True, out_of_bounds="clip"
        ).fit_transform(
            np.log10(work.iloc[ordered]["Q_m3_s"].to_numpy(float)), values[ordered]
        )
    if not np.isfinite(output).all():
        raise RuntimeError("projection coverage is incomplete")
    return output


def calibrator_configs(protocol: dict[str, Any]) -> list[dict[str, Any]]:
    records = [{"family": "isotonic_l2"}, {"family": "positive_affine"}]
    hgb = protocol["calibrators"]["monotone_hgb_l1"]
    for leaves, leaf, l2 in itertools.product(
        hgb["max_leaf_nodes"], hgb["min_samples_leaf"], hgb["l2_regularization"]
    ):
        records.append(
            {
                "family": "monotone_hgb_l1",
                "max_leaf_nodes": int(leaves),
                "min_samples_leaf": int(leaf),
                "l2_regularization": float(l2),
            }
        )
    return records


def fit_predict(
    config: dict[str, Any], train: pd.DataFrame, test: pd.DataFrame, protocol: dict[str, Any]
) -> np.ndarray:
    x = train["base_unweighted_ridge"].to_numpy(float)
    y = train["observed_log10"].to_numpy(float)
    x_test = test["base_unweighted_ridge"].to_numpy(float)
    weights = site_weights(train)
    family = config["family"]
    if family == "isotonic_l2":
        model = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(
            x, y, sample_weight=weights
        )
        prediction = model.predict(x_test)
    elif family == "positive_affine":
        model = LinearRegression(positive=True).fit(x[:, None], y, sample_weight=weights)
        prediction = np.clip(model.predict(x_test[:, None]), y.min(), y.max())
    elif family == "monotone_hgb_l1":
        hgb = protocol["calibrators"]["monotone_hgb_l1"]
        model = HistGradientBoostingRegressor(
            loss="absolute_error",
            monotonic_cst=[1],
            learning_rate=float(hgb["learning_rate"]),
            max_iter=int(hgb["max_iter"]),
            random_state=int(hgb["random_state"]),
            max_leaf_nodes=int(config["max_leaf_nodes"]),
            min_samples_leaf=int(config["min_samples_leaf"]),
            l2_regularization=float(config["l2_regularization"]),
        ).fit(x[:, None], y, sample_weight=weights)
        prediction = model.predict(x_test[:, None])
    else:
        raise ValueError(f"unknown calibrator family: {family}")
    prediction = np.asarray(prediction, float)
    if not np.isfinite(prediction).all():
        raise RuntimeError("calibrator produced non-finite prediction")
    return prediction


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stage = "input_integrity"
    try:
        protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
        if sha256(args.predictions) != protocol["development_predictions_sha256"]:
            raise ValueError("development prediction hash mismatch")
        frame = pd.read_csv(args.predictions).sort_values("Sample Number").reset_index(drop=True)
        if len(frame) != 6307 or frame["River_Name"].nunique() != 107:
            raise ValueError("development prediction population mismatch")
        base = frame["base_unweighted_ridge"].to_numpy(float)
        base_score = mean_site_mae(frame, base)
        records = []
        stage = "cross_fitted_calibrator_screen"
        for config_index, config in enumerate(calibrator_configs(protocol)):
            calibrated = np.full(len(frame), np.nan)
            for fold in sorted(int(value) for value in frame["outer_fold"].unique()):
                train = frame.loc[frame["outer_fold"] != fold]
                test = frame.loc[frame["outer_fold"] == fold]
                if set(train["River_Name"]) & set(test["River_Name"]):
                    raise RuntimeError("site leakage in V8 screen")
                calibrated[test.index] = fit_predict(config, train, test, protocol)
            if not np.isfinite(calibrated).all():
                raise RuntimeError("cross-fitted calibrator coverage is incomplete")
            for weight, projection_strength in itertools.product(
                protocol["calibration_weights"], protocol["projection_strengths"]
            ):
                raw = base + float(weight) * (calibrated - base)
                hard_projected = project(frame, raw)
                prediction = raw + float(projection_strength) * (hard_projected - raw)
                score = mean_site_mae(frame, prediction)
                records.append(
                    {
                        "config_index": config_index,
                        **config,
                        "calibration_weight": float(weight),
                        "projection_strength": float(projection_strength),
                        "mean_site_mae_log10": score,
                        "relative_improvement_vs_ridge": float(
                            (base_score - score) / base_score
                        ),
                    }
                )
            print(
                json.dumps(
                    {
                        "calibrator_completed": config_index,
                        **config,
                        "best_score_so_far": min(
                            record["mean_site_mae_log10"] for record in records
                        ),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
        if len(records) != int(protocol["record_count"]):
            raise RuntimeError("V8 screen record count mismatch")
        ranking = sorted(
            records,
            key=lambda record: (
                record["mean_site_mae_log10"],
                record["config_index"],
                record["calibration_weight"],
                record["projection_strength"],
            ),
        )
        output = {
            "created_at_utc": utc_now(),
            "screen_id": protocol["screen_id"],
            "phase": protocol["phase"],
            "protocol_sha256": sha256(args.protocol),
            "code_sha256": sha256(Path(__file__)),
            "development_rows": 6307,
            "development_sites": 107,
            "final_or_validation_partition_accessed": False,
            "baseline_mean_site_mae_log10": base_score,
            "record_count": len(records),
            "best_record": ranking[0],
            "top_twenty": ranking[:20],
            "records": records,
            "status": "development_screen_complete_nested_validation_required",
            "confirmatory_use_prohibited": True,
        }
        (args.output_dir / "metrics.json").write_text(
            json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(json.dumps({key: output[key] for key in ["screen_id", "baseline_mean_site_mae_log10", "best_record", "status"]}, indent=2, sort_keys=True))
    except Exception as error:
        payload = {
            "created_at_utc": utc_now(),
            "stage": stage,
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
            "silent_fallback_used": False,
            "final_or_validation_partition_accessed": False,
        }
        with (args.output_dir / "failure_ledger.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, sort_keys=True) + "\n")
        raise


if __name__ == "__main__":
    main()
