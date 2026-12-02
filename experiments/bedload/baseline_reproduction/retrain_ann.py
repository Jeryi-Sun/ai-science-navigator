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

from common import INPUT_COLUMNS, OUTPUT_LOG10_MIN, OUTPUT_LOG10_RANGE, invert_output, load_observations, regression_metrics, scale_inputs


PUBLISHED_ANN_LN_MAE = 0.704460938706576


def build_model(hidden_layers: int) -> tf.keras.Model:
    model = tf.keras.Sequential(name=f"bedload_ann_{hidden_layers}x600")
    for layer_index in range(hidden_layers):
        kwargs: dict[str, object] = {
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
    model.compile(
        optimizer=tf.keras.optimizers.Adadelta(learning_rate=0.6),
        loss="mse",
    )
    return model


def split_indices(n: int, test_rows: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if test_rows <= 0 or test_rows >= n:
        raise ValueError(f"test_rows must be in (0, {n}), found {test_rows}.")
    permutation = np.random.default_rng(seed).permutation(n)
    test = permutation[:test_rows]
    train = permutation[test_rows:]
    if len(set(train) & set(test)):
        raise RuntimeError("Train/test index overlap detected.")
    return train, test


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--seeds", default="20260716,20260717,20260718")
    parser.add_argument("--hidden-layers", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=1200)
    parser.add_argument("--test-rows", type=int, default=1624)
    args = parser.parse_args()

    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    if not seeds:
        raise ValueError("At least one seed is required.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)

    observations = load_observations(args.workbook)
    x = scale_inputs(observations[INPUT_COLUMNS].to_numpy())
    y_log10 = np.log10(observations["qb_Measured_g_s_m"].to_numpy(float))
    y_scaled = (y_log10 - OUTPUT_LOG10_MIN) / OUTPUT_LOG10_RANGE
    if (y_scaled < -1e-12).any() or (y_scaled > 1 + 1e-12).any():
        raise ValueError("Output scaling falls outside [0, 1].")

    results = []
    prediction_frames = []
    total_start = time.perf_counter()
    for seed in seeds:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)
        train_index, test_index = split_indices(len(observations), args.test_rows, seed)
        train_sites = set(observations.iloc[train_index]["River_Name"])
        test_sites = set(observations.iloc[test_index]["River_Name"])
        model = build_model(args.hidden_layers)
        start = time.perf_counter()
        history = model.fit(
            x[train_index],
            y_scaled[train_index],
            validation_split=0.1,
            epochs=args.epochs,
            batch_size=args.batch_size,
            shuffle=True,
            verbose=0,
        )
        elapsed = time.perf_counter() - start
        prediction_scaled = model.predict(x[test_index], batch_size=args.batch_size, verbose=0)
        prediction = invert_output(prediction_scaled)
        observed = observations.iloc[test_index]["qb_Measured_g_s_m"].to_numpy(float)
        metrics = regression_metrics(observed, prediction)
        model_path = args.model_dir / f"archived_config_seed_{seed}.keras"
        model.save(model_path)

        result = {
            "seed": seed,
            "train_rows": int(len(train_index)),
            "test_rows": int(len(test_index)),
            "train_sites": int(len(train_sites)),
            "test_sites": int(len(test_sites)),
            "overlapping_sites": int(len(train_sites & test_sites)),
            "metrics": metrics,
            "runtime_seconds": elapsed,
            "training_loss_final": float(history.history["loss"][-1]),
            "validation_loss_final": float(history.history["val_loss"][-1]),
            "validation_loss_min": float(np.min(history.history["val_loss"])),
            "validation_loss_min_epoch": int(np.argmin(history.history["val_loss"]) + 1),
            "model_path": str(model_path.resolve()),
        }
        results.append(result)
        frame = observations.iloc[test_index][["Sample Number", "River_Name", "qb_Measured_g_s_m"]].copy()
        frame.insert(0, "seed", seed)
        frame["prediction_g_s_m"] = prediction
        frame["absolute_ln_error"] = np.abs(np.log(observed) - np.log(prediction))
        prediction_frames.append(frame)
        print(json.dumps(result, sort_keys=True), flush=True)

    ln_mae_values = np.array([item["metrics"]["ln_mae_all"] for item in results], dtype=float)
    median_ln_mae = float(np.median(ln_mae_values))
    relative_difference = (median_ln_mae - PUBLISHED_ANN_LN_MAE) / PUBLISHED_ANN_LN_MAE
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "documented random-row 80/20 split reconstructed from the 8117-row table",
        "split_limitation": (
            "The publication and official archive do not provide the original split seed or a valid "
            "unique 1624-row test-index manifest. Each reported seed therefore uses a newly frozen "
            "deterministic 1624-row holdout."
        ),
        "architecture_evidence": {
            "official_savedmodel_hidden_layers": 6,
            "publication_text_hidden_layers": 5,
            "implemented_hidden_layers": args.hidden_layers,
            "units_per_hidden_layer": 600,
            "parameter_count": int(build_model(args.hidden_layers).count_params()),
            "dropout": 0.1,
            "batch_normalization_after_each_hidden_dense": True,
            "output_activation": "sigmoid",
        },
        "training": {
            "optimizer": "Adadelta",
            "learning_rate": 0.6,
            "loss": "MSE on globally log10-minmax-scaled target",
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "validation_fraction_of_training_rows": 0.1,
            "seeds": seeds,
            "cpu_only": True,
        },
        "runs": results,
        "aggregate": {
            "published_ann_ln_mae": PUBLISHED_ANN_LN_MAE,
            "median_retrained_ln_mae": median_ln_mae,
            "min_retrained_ln_mae": float(ln_mae_values.min()),
            "max_retrained_ln_mae": float(ln_mae_values.max()),
            "relative_difference_of_median": float(relative_difference),
            "within_plus_or_minus_5_percent": bool(abs(relative_difference) <= 0.05),
            "not_worse_than_published_by_more_than_5_percent": bool(relative_difference <= 0.05),
        },
        "runtime_seconds_total": time.perf_counter() - total_start,
        "tensorflow_version": tf.__version__,
        "python_version": platform.python_version(),
        "visible_gpus": [device.name for device in tf.config.list_physical_devices("GPU")],
        "candidate_method_started": False,
    }
    (args.output_dir / "published_ann_retraining.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    pd.concat(prediction_frames, ignore_index=True).to_csv(
        args.output_dir / "published_ann_retraining_predictions.csv", index=False
    )
    print(json.dumps(payload["aggregate"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

