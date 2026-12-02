from __future__ import annotations

import argparse
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import tensorflow as tf

from common import INPUT_COLUMNS, invert_output, load_observations, load_test_table, regression_metrics, scale_inputs


NOTEBOOK_EXAMPLES = np.array(
    [
        [6.68, 0.0026, 1.649, 0.00268, 0.01, 0.021, 0.0273],
        [5.55, 0.0095, 0.58, 0.00042, 0.0024, 0.02138, 0.03235],
        [12.76, 0.0091, 9.6, 0.02503, 0.116, 0.247, 0.34],
    ],
    dtype=np.float64,
)
NOTEBOOK_EXPECTED = np.array([31.328346, 23.453436, 1.1850321], dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1200)
    parser.add_argument("--absolute-tolerance", type=float, default=2e-3)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(20260716)
    model = tf.keras.models.load_model(args.model_dir, compile=False)

    example_prediction = invert_output(
        model.predict(scale_inputs(NOTEBOOK_EXAMPLES), batch_size=3, verbose=0)
    )
    example_abs_error = np.abs(example_prediction - NOTEBOOK_EXPECTED)
    if float(example_abs_error.max()) > args.absolute_tolerance:
        raise RuntimeError(
            "Archived model did not reproduce the official notebook examples: "
            f"max abs error={example_abs_error.max()}"
        )

    observations = load_observations(args.workbook)
    test = load_test_table(args.workbook)
    frame = test.merge(observations, on="Sample Number", validate="many_to_one")
    prediction = invert_output(
        model.predict(
            scale_inputs(frame[INPUT_COLUMNS].to_numpy()),
            batch_size=args.batch_size,
            verbose=0,
        )
    )
    absolute_error_to_archive = np.abs(prediction - frame["ANN"].to_numpy(float))
    relative_error_to_archive = absolute_error_to_archive / np.maximum(
        np.abs(frame["ANN"].to_numpy(float)), 1e-12
    )
    if float(absolute_error_to_archive.max()) > args.absolute_tolerance:
        raise RuntimeError(
            "Archived SavedModel predictions differ from the archived test column: "
            f"max abs error={absolute_error_to_archive.max()}"
        )

    out = frame[["Sample Number", "River_Name", "Measured Qs", "ANN"]].copy()
    out["archived_savedmodel_prediction"] = prediction
    out["absolute_difference_from_workbook_ann"] = absolute_error_to_archive
    out.to_csv(args.output_dir / "archived_ann_predictions.csv", index=False)

    result = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "pass",
        "tensorflow_version": tf.__version__,
        "python_version": platform.python_version(),
        "visible_gpus": [device.name for device in tf.config.list_physical_devices("GPU")],
        "model_dir": str(args.model_dir.resolve()),
        "notebook_example": {
            "expected": NOTEBOOK_EXPECTED.tolist(),
            "actual": example_prediction.tolist(),
            "max_absolute_error": float(example_abs_error.max()),
        },
        "workbook_test_table": {
            "rows": int(len(frame)),
            "max_absolute_difference_from_archived_ann": float(absolute_error_to_archive.max()),
            "mean_absolute_difference_from_archived_ann": float(absolute_error_to_archive.mean()),
            "max_relative_difference_from_archived_ann": float(relative_error_to_archive.max()),
            "metrics_from_reloaded_savedmodel": regression_metrics(frame["Measured Qs"], prediction),
            "metrics_from_archived_workbook_ann": regression_metrics(frame["Measured Qs"], frame["ANN"]),
        },
    }
    (args.output_dir / "archived_ann_reproduction.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

