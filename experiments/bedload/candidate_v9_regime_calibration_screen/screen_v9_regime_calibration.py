#!/usr/bin/env python3
"""Cross-fitted 107-site screen of unsupervised regime-specific calibration."""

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
from sklearn.cluster import KMeans
from sklearn.isotonic import IsotonicRegression
from sklearn.preprocessing import StandardScaler


STATIC_COLUMNS = ["Width_m", "Slope", "D16_m", "D50_m", "D84_m", "D90_m"]
DESCRIPTOR_COLUMNS = [
    *[f"log10_{column}_median" for column in STATIC_COLUMNS],
    "log10_Q_min",
    "log10_Q_median",
    "log10_Q_max",
    "log10_Q_span",
    "log10_unit_Q_median",
]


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


def site_descriptors(frame: pd.DataFrame) -> pd.DataFrame:
    records = []
    for site_name, site in frame.groupby("River_Name"):
        q = np.log10(site["Q_m3_s"].to_numpy(float))
        width = np.log10(site["Width_m"].to_numpy(float))
        record: dict[str, Any] = {"River_Name": site_name}
        for column in STATIC_COLUMNS:
            record[f"log10_{column}_median"] = float(np.median(np.log10(site[column])))
        record.update(
            {
                "log10_Q_min": float(q.min()),
                "log10_Q_median": float(np.median(q)),
                "log10_Q_max": float(q.max()),
                "log10_Q_span": float(q.max() - q.min()),
                "log10_unit_Q_median": float(np.median(q - width)),
            }
        )
        records.append(record)
    output = pd.DataFrame(records).sort_values("River_Name").reset_index(drop=True)
    if not np.isfinite(output[DESCRIPTOR_COLUMNS].to_numpy(float)).all():
        raise RuntimeError("site descriptor contains non-finite value")
    return output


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


def fit_regime_calibration(
    train: pd.DataFrame,
    test: pd.DataFrame,
    cluster_count: int,
    protocol: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    train_sites = site_descriptors(train)
    test_sites = site_descriptors(test)
    scaler = StandardScaler().fit(train_sites[DESCRIPTOR_COLUMNS])
    train_z = scaler.transform(train_sites[DESCRIPTOR_COLUMNS])
    test_z = scaler.transform(test_sites[DESCRIPTOR_COLUMNS])
    clusterer = KMeans(
        n_clusters=cluster_count,
        random_state=int(protocol["kmeans_random_state"]),
        n_init=int(protocol["kmeans_n_init"]),
    ).fit(train_z)
    train_sites["regime"] = clusterer.labels_
    test_sites["regime"] = clusterer.predict(test_z)
    counts = train_sites["regime"].value_counts().sort_index()
    if len(counts) != cluster_count or counts.min() < int(
        protocol["minimum_training_sites_per_regime"]
    ):
        raise RuntimeError(
            f"insufficient training sites in regime: K={cluster_count}, counts={counts.to_dict()}"
        )
    train_labeled = train.merge(
        train_sites[["River_Name", "regime"]], on="River_Name", validate="many_to_one"
    )
    test_labeled = test.merge(
        test_sites[["River_Name", "regime"]], on="River_Name", validate="many_to_one"
    )
    x_train = train_labeled["base_unweighted_ridge"].to_numpy(float)
    y_train = train_labeled["observed_log10"].to_numpy(float)
    global_model = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(
        x_train, y_train, sample_weight=site_weights(train_labeled)
    )
    x_test = test_labeled["base_unweighted_ridge"].to_numpy(float)
    global_prediction = np.asarray(global_model.predict(x_test), float)
    regime_prediction = np.full(len(test_labeled), np.nan)
    regime_records = []
    for regime in range(cluster_count):
        regime_train = train_labeled.loc[train_labeled["regime"] == regime]
        regime_test_mask = test_labeled["regime"].to_numpy(int) == regime
        model = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(
            regime_train["base_unweighted_ridge"].to_numpy(float),
            regime_train["observed_log10"].to_numpy(float),
            sample_weight=site_weights(regime_train),
        )
        if regime_test_mask.any():
            regime_prediction[regime_test_mask] = model.predict(x_test[regime_test_mask])
        regime_records.append(
            {
                "regime": regime,
                "train_sites": int(regime_train["River_Name"].nunique()),
                "train_rows": int(len(regime_train)),
                "test_sites": int(test_labeled.loc[regime_test_mask, "River_Name"].nunique()),
                "test_rows": int(regime_test_mask.sum()),
                "threshold_count": int(len(model.X_thresholds_)),
            }
        )
    if not np.isfinite(regime_prediction).all():
        raise RuntimeError("regime calibration coverage is incomplete")
    order = test_labeled["Sample Number"].to_numpy(int)
    expected = test["Sample Number"].to_numpy(int)
    if not np.array_equal(order, expected):
        lookup_global = dict(zip(order, global_prediction, strict=True))
        lookup_regime = dict(zip(order, regime_prediction, strict=True))
        global_prediction = np.array([lookup_global[value] for value in expected], float)
        regime_prediction = np.array([lookup_regime[value] for value in expected], float)
    return global_prediction, regime_prediction, {
        "cluster_count": cluster_count,
        "training_site_counts": {str(k): int(v) for k, v in counts.items()},
        "records": regime_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--development-csv", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stage = "input_integrity"
    try:
        protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
        if sha256(args.development_csv) != protocol["development_csv_sha256"]:
            raise ValueError("development CSV hash mismatch")
        if sha256(args.predictions) != protocol["development_predictions_sha256"]:
            raise ValueError("development prediction hash mismatch")
        development = pd.read_csv(args.development_csv)
        predictions = pd.read_csv(args.predictions)[
            [
                "Sample Number",
                "River_Name",
                "outer_fold",
                "observed_log10",
                "base_unweighted_ridge",
                "Q_m3_s",
            ]
        ]
        frame = development.merge(
            predictions,
            on=["Sample Number", "River_Name", "Q_m3_s"],
            validate="one_to_one",
        ).sort_values("Sample Number").reset_index(drop=True)
        if len(frame) != 6307 or frame["River_Name"].nunique() != 107:
            raise ValueError("development population mismatch")
        base = frame["base_unweighted_ridge"].to_numpy(float)
        base_score = mean_site_mae(frame, base)
        stage = "cross_fitted_regime_screen"
        cached = {}
        cluster_records = []
        for cluster_count in protocol["cluster_counts"]:
            global_prediction = np.full(len(frame), np.nan)
            regime_prediction = np.full(len(frame), np.nan)
            fold_records = []
            for fold in sorted(int(value) for value in frame["outer_fold"].unique()):
                train = frame.loc[frame["outer_fold"] != fold].copy()
                test = frame.loc[frame["outer_fold"] == fold].copy()
                if set(train["River_Name"]) & set(test["River_Name"]):
                    raise RuntimeError("site leakage in regime screen")
                global_fold, regime_fold, record = fit_regime_calibration(
                    train, test, int(cluster_count), protocol
                )
                global_prediction[test.index] = global_fold
                regime_prediction[test.index] = regime_fold
                fold_records.append({"outer_fold": fold, **record})
            if not np.isfinite(global_prediction).all() or not np.isfinite(
                regime_prediction
            ).all():
                raise RuntimeError("cross-fitted regime prediction is incomplete")
            cached[int(cluster_count)] = (global_prediction, regime_prediction)
            cluster_records.append({"cluster_count": int(cluster_count), "folds": fold_records})
            print(
                json.dumps(
                    {"cluster_count_completed": int(cluster_count), "folds": len(fold_records)},
                    sort_keys=True,
                ),
                flush=True,
            )
        records = []
        for cluster_count, regime_blend, calibration_weight, projection_strength in itertools.product(
            protocol["cluster_counts"],
            protocol["regime_calibration_blends"],
            protocol["calibration_weights"],
            protocol["projection_strengths"],
        ):
            global_prediction, regime_prediction = cached[int(cluster_count)]
            calibrated = global_prediction + float(regime_blend) * (
                regime_prediction - global_prediction
            )
            raw = base + float(calibration_weight) * (calibrated - base)
            hard_projected = project(frame, raw)
            prediction = raw + float(projection_strength) * (hard_projected - raw)
            score = mean_site_mae(frame, prediction)
            records.append(
                {
                    "cluster_count": int(cluster_count),
                    "regime_calibration_blend": float(regime_blend),
                    "calibration_weight": float(calibration_weight),
                    "projection_strength": float(projection_strength),
                    "mean_site_mae_log10": score,
                    "relative_improvement_vs_ridge": float((base_score - score) / base_score),
                }
            )
        if len(records) != int(protocol["record_count"]):
            raise RuntimeError("V9 record count mismatch")
        ranking = sorted(
            records,
            key=lambda record: (
                record["mean_site_mae_log10"],
                record["cluster_count"],
                record["regime_calibration_blend"],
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
            "cluster_records": cluster_records,
            "status": "development_screen_complete_nested_validation_required",
            "confirmatory_use_prohibited": True,
        }
        (args.output_dir / "metrics.json").write_text(
            json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    key: output[key]
                    for key in [
                        "screen_id",
                        "baseline_mean_site_mae_log10",
                        "best_record",
                        "status",
                    ]
                },
                indent=2,
                sort_keys=True,
            )
        )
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
