from __future__ import annotations

import argparse
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")

import numpy as np
import pandas as pd
import tensorflow as tf

from common import INPUT_COLUMNS, load_observations


def build_model() -> tf.keras.Model:
    model = tf.keras.Sequential(name="corrected_site_grouped_bedload_ann_6x600")
    for layer_index in range(6):
        kwargs = {
            "units": 600,
            "activation": "relu",
            "kernel_initializer": "glorot_normal" if layer_index == 0 else "glorot_uniform",
        }
        if layer_index == 0:
            kwargs["input_shape"] = (7,)
        model.add(tf.keras.layers.Dense(**kwargs))
        model.add(tf.keras.layers.BatchNormalization())
        model.add(tf.keras.layers.Dropout(0.1))
    model.add(tf.keras.layers.Dense(1, activation="sigmoid"))
    model.compile(optimizer=tf.keras.optimizers.Adadelta(learning_rate=0.6), loss="mse")
    return model


def site_metrics(frame: pd.DataFrame) -> tuple[dict[str, float | int], pd.DataFrame]:
    work = frame.copy()
    work["absolute_log10_error"] = np.abs(work["observed_log10"] - work["predicted_log10"])
    work["signed_log10_error"] = work["predicted_log10"] - work["observed_log10"]
    per_site = (
        work.groupby("River_Name", as_index=False)
        .agg(
            rows=("Sample Number", "size"),
            mae_log10=("absolute_log10_error", "mean"),
            signed_error_log10=("signed_log10_error", "median"),
        )
    )
    absolute = work["absolute_log10_error"].to_numpy(float)
    worst_count = max(1, int(np.ceil(len(per_site) / 4)))
    return {
        "rows": int(len(work)),
        "sites": int(len(per_site)),
        "mean_site_mae_log10": float(per_site["mae_log10"].mean()),
        "median_site_mae_log10": float(per_site["mae_log10"].median()),
        "row_mae_log10": float(absolute.mean()),
        "within_factor_2_fraction": float(np.mean(absolute <= np.log10(2.0))),
        "within_factor_10_fraction": float(np.mean(absolute <= 1.0)),
        "worst_quartile_site_mae_log10": float(
            per_site.nlargest(worst_count, "mae_log10")["mae_log10"].mean()
        ),
    }, per_site


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--fold-manifest", type=Path, required=True)
    parser.add_argument("--outer-fold", type=int, required=True, choices=[0, 1, 2])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=1200)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)

    observations = load_observations(args.workbook)
    manifest = pd.read_csv(args.fold_manifest)
    frame = observations.merge(manifest, on=["Sample Number", "River_Name"], validate="one_to_one")
    development = frame.loc[frame["partition"] == "development"].copy()
    if len(development) != 6307 or development["River_Name"].nunique() != 107:
        raise ValueError("Development partition differs from the frozen version-2 manifest.")
    development["development_fold"] = development["development_fold"].astype(int)
    train = development.loc[development["development_fold"] != args.outer_fold].copy()
    test = development.loc[development["development_fold"] == args.outer_fold].copy()
    if set(train["River_Name"]) & set(test["River_Name"]):
        raise RuntimeError("Site leakage between ANN train and outer test sites.")

    x_train_log10 = np.log10(train[INPUT_COLUMNS].to_numpy(float))
    x_test_log10 = np.log10(test[INPUT_COLUMNS].to_numpy(float))
    x_min = x_train_log10.min(axis=0)
    x_range = x_train_log10.max(axis=0) - x_min
    if (x_range <= 0).any():
        raise ValueError("At least one input has zero range in outer training data.")
    x_train = (x_train_log10 - x_min) / x_range
    x_test = (x_test_log10 - x_min) / x_range
    y_train_log10 = np.log10(train["qb_Measured_g_s_m"].to_numpy(float))
    y_test_log10 = np.log10(test["qb_Measured_g_s_m"].to_numpy(float))
    y_min = float(y_train_log10.min())
    y_range = float(y_train_log10.max() - y_min)
    y_train = (y_train_log10 - y_min) / y_range

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(args.seed)
    permutation = np.random.default_rng(args.seed).permutation(len(train))
    model = build_model()
    start = time.perf_counter()
    history = model.fit(
        x_train[permutation],
        y_train[permutation],
        validation_split=0.1,
        epochs=args.epochs,
        batch_size=args.batch_size,
        shuffle=True,
        verbose=0,
    )
    prediction_scaled = model.predict(x_test, batch_size=args.batch_size, verbose=0).reshape(-1)
    predicted_log10 = prediction_scaled * y_range + y_min
    runtime = time.perf_counter() - start
    prediction_frame = test[["Sample Number", "River_Name"]].copy()
    prediction_frame["observed_log10"] = y_test_log10
    prediction_frame["predicted_log10"] = predicted_log10
    metrics, per_site = site_metrics(prediction_frame)
    prefix = f"fold_{args.outer_fold}_seed_{args.seed}"
    prediction_frame.to_csv(args.output_dir / f"{prefix}_predictions.csv", index=False)
    per_site.to_csv(args.output_dir / f"{prefix}_per_site.csv", index=False)
    model_path = args.model_dir / f"{prefix}.keras"
    model.save(model_path)
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": "archived-config ANN, six 600-unit Dense-BatchNorm-Dropout blocks",
        "outer_fold": args.outer_fold,
        "seed": args.seed,
        "train_rows": int(len(train)),
        "train_sites": int(train["River_Name"].nunique()),
        "test_rows": int(len(test)),
        "test_sites": int(test["River_Name"].nunique()),
        "overlapping_sites": 0,
        "final_partition_rows_used": 0,
        "train_only_scaling": {
            "input_log10_min": x_min.tolist(),
            "input_log10_range": x_range.tolist(),
            "target_log10_min": y_min,
            "target_log10_range": y_range,
        },
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "optimizer": "Adadelta",
            "learning_rate": 0.6,
            "loss": "MSE on train-fold log10-minmax target",
            "dropout": 0.1,
            "validation_fraction": 0.1,
            "training_loss_final": float(history.history["loss"][-1]),
            "validation_loss_final": float(history.history["val_loss"][-1]),
            "validation_loss_min": float(np.min(history.history["val_loss"])),
        },
        "metrics": metrics,
        "runtime_seconds": runtime,
        "model_path": str(model_path.resolve()),
        "tensorflow_version": tf.__version__,
        "python_version": platform.python_version(),
        "visible_gpus": [device.name for device in tf.config.list_physical_devices("GPU")],
        "candidate_method_started": False,
    }
    (args.output_dir / f"{prefix}.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

