#!/usr/bin/env python3
"""Retrain the exact published 2023 ANN on the frozen V12 site folds."""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
import traceback
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")

import numpy as np
import pandas as pd
import tensorflow as tf

from run_v12_baseline_closure import (
    INPUT_COLUMNS,
    aggregate_seed_predictions,
    append_failure,
    load_observations,
    sha256,
    utc_now,
    write_json,
)


def build_official_model() -> tf.keras.Model:
    model = tf.keras.Sequential(name="official_hosseiny_2023_ann_6x600")
    for layer_index in range(6):
        arguments: dict[str, object] = {
            "units": 600,
            "activation": "relu",
            "kernel_initializer": "glorot_normal" if layer_index == 0 else "glorot_uniform",
        }
        if layer_index == 0:
            arguments["input_shape"] = (7,)
        model.add(tf.keras.layers.Dense(**arguments))
        model.add(tf.keras.layers.BatchNormalization())
        model.add(tf.keras.layers.Dropout(0.1))
    model.add(tf.keras.layers.Dense(1, activation="sigmoid"))
    model.compile(optimizer=tf.keras.optimizers.Adadelta(learning_rate=0.6), loss="mse")
    return model


def train_one(
    train: pd.DataFrame,
    test: pd.DataFrame,
    outer_fold: int,
    seed: int,
    epochs: int,
    batch_size: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    x_train_log10 = np.log10(train[INPUT_COLUMNS].to_numpy(float))
    x_test_log10 = np.log10(test[INPUT_COLUMNS].to_numpy(float))
    x_min = x_train_log10.min(axis=0)
    x_range = x_train_log10.max(axis=0) - x_min
    if (x_range <= 0).any():
        raise ValueError("ANN outer-train input range is zero")
    x_train = (x_train_log10 - x_min) / x_range
    x_test = (x_test_log10 - x_min) / x_range
    y_train_log10 = train["observed_log10"].to_numpy(float)
    y_min = float(y_train_log10.min())
    y_range = float(y_train_log10.max() - y_min)
    if y_range <= 0:
        raise ValueError("ANN outer-train target range is zero")
    y_train = (y_train_log10 - y_min) / y_range
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    permutation = np.random.default_rng(seed).permutation(len(train))
    model = build_official_model()
    started = time.monotonic()
    history = model.fit(
        x_train[permutation],
        y_train[permutation],
        validation_split=0.1,
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        verbose=0,
    )
    prediction_scaled = model.predict(x_test, batch_size=batch_size, verbose=0).reshape(-1)
    prediction = prediction_scaled * y_range + y_min
    if not np.isfinite(prediction).all():
        raise ValueError("ANN emitted non-finite predictions")
    predictions = test[["Sample Number", "River_Name", "outer_fold"]].copy()
    predictions["seed"] = seed
    predictions["official_ann_prediction"] = prediction
    record: dict[str, object] = {
        "created_at_utc": utc_now(),
        "outer_fold": outer_fold,
        "seed": seed,
        "train_rows": int(len(train)),
        "train_sites": int(train["River_Name"].nunique()),
        "test_rows": int(len(test)),
        "test_sites": int(test["River_Name"].nunique()),
        "overlapping_sites": 0,
        "architecture": "six Dense(600)-BatchNorm-Dropout(0.1) blocks plus sigmoid output",
        "optimizer": "Adadelta",
        "learning_rate": 0.6,
        "epochs": epochs,
        "batch_size": batch_size,
        "loss": "MSE on train-only minmax-scaled log10 target",
        "input_scaling_log10_min": x_min.tolist(),
        "input_scaling_log10_range": x_range.tolist(),
        "target_log10_min": y_min,
        "target_log10_range": y_range,
        "training_loss_final": float(history.history["loss"][-1]),
        "validation_loss_final": float(history.history["val_loss"][-1]),
        "validation_loss_min": float(np.min(history.history["val_loss"])),
        "runtime_seconds": time.monotonic() - started,
        "tensorflow_version": tf.__version__,
        "python_version": platform.python_version(),
        "visible_gpus": [device.name for device in tf.config.list_physical_devices("GPU")],
        "candidate_refit": False,
        "outer_test_targets_used_for_selection": False,
    }
    return predictions, record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--fold-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=1200)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "failure_ledger.jsonl").touch(exist_ok=True)
    if sha256(args.workbook) != protocol["data"]["workbook_sha256"]:
        raise RuntimeError("ANN workbook hash mismatch")
    if sha256(args.fold_manifest) != protocol["folds"]["outer_manifest_sha256"]:
        raise RuntimeError("ANN fold-manifest hash mismatch")
    observations = load_observations(args.workbook)
    manifest = pd.read_csv(args.fold_manifest)[["Sample Number", "River_Name", "outer_fold"]]
    frame = observations.merge(
        manifest, on=["Sample Number", "River_Name"], how="inner", validate="one_to_one"
    )
    if len(frame) != protocol["data"]["expected_rows"]:
        raise RuntimeError("ANN input row count mismatch")
    all_predictions: list[pd.DataFrame] = []
    all_records: list[dict[str, object]] = []
    for outer_fold in range(protocol["folds"]["outer_splits"]):
        train = frame.loc[frame["outer_fold"] != outer_fold].copy()
        test = frame.loc[frame["outer_fold"] == outer_fold].copy()
        if set(train["River_Name"]) & set(test["River_Name"]):
            raise RuntimeError(f"ANN site leakage in outer fold {outer_fold}")
        for seed in protocol["model_seeds"]:
            prefix = f"ann_fold_{outer_fold}_seed_{seed}"
            prediction_path = args.output_dir / f"{prefix}_predictions.csv"
            record_path = args.output_dir / f"{prefix}.json"
            if prediction_path.exists() or record_path.exists():
                if not prediction_path.exists() or not record_path.exists():
                    raise RuntimeError(f"incomplete resumable ANN artifact for {prefix}")
                predictions = pd.read_csv(prediction_path)
                record = json.loads(record_path.read_text(encoding="utf-8"))
                if len(predictions) != len(test) or record["outer_fold"] != outer_fold or record["seed"] != seed:
                    raise RuntimeError(f"invalid resumable ANN artifact for {prefix}")
            else:
                for attempt in [1, 2]:
                    try:
                        predictions, record = train_one(
                            train,
                            test,
                            outer_fold,
                            seed,
                            epochs=args.epochs,
                            batch_size=args.batch_size,
                        )
                        break
                    except BaseException as error:
                        append_failure(args.output_dir, prefix, error, attempt)
                        if attempt == 2:
                            raise
                predictions.to_csv(prediction_path, index=False)
                write_json(record_path, record)
            all_predictions.append(predictions)
            all_records.append(record)
            print(
                json.dumps(
                    {
                        "completed": prefix,
                        "runtime_seconds": record["runtime_seconds"],
                        "test_rows": len(predictions),
                    }
                ),
                flush=True,
            )
    seed_predictions = pd.concat(all_predictions, ignore_index=True)
    aggregated = aggregate_seed_predictions(seed_predictions, protocol["model_seeds"])
    if len(aggregated) != protocol["data"]["expected_rows"]:
        raise RuntimeError("ANN aggregate does not cover all rows")
    seed_predictions.to_csv(args.output_dir / "ann_seed_predictions.csv", index=False)
    aggregated.to_csv(args.output_dir / "ann_predictions.csv", index=False)
    write_json(args.output_dir / "ann_run_records.json", all_records)
    print(
        json.dumps(
            {
                "status": "official_ann_complete",
                "rows": len(aggregated),
                "runs": len(all_records),
                "candidate_refit": False,
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
