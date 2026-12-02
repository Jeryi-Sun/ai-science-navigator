from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


OBS_COLUMNS = [
    "Sample Number",
    "ID",
    "River_Name",
    "Width_m",
    "Slope",
    "Q_m3_s",
    "D16_m",
    "D50_m",
    "D84_m",
    "D90_m",
    "qb_Measured_g_s_m",
]
INPUT_COLUMNS = ["Width_m", "Slope", "Q_m3_s", "D16_m", "D50_m", "D84_m", "D90_m"]
STATIC_SITE_COLUMNS = ["Slope", "D16_m", "D50_m", "D84_m", "D90_m"]
PREDICTION_COLUMNS = ["Einstein", "Wong and Parker", "Wilock and Crowe", "Recking", "ANN"]

SCALE_MIN = np.array(
    [
        -0.5228787452803376,
        -4.045757490560675,
        -4.301029995663981,
        -3.8728952016351923,
        -3.5228787452803374,
        -3.3979400086720375,
        -2.9244530386074694,
    ],
    dtype=np.float64,
)
SCALE_RANGE = np.array(
    [
        3.008600171761918,
        3.179296398930892,
        6.932047378606766,
        2.864121277327687,
        2.862330186586778,
        3.1327398382608846,
        2.8144938134579296,
    ],
    dtype=np.float64,
)
OUTPUT_LOG10_MIN = -0.9665762445130504
OUTPUT_LOG10_RANGE = 3.5697206171332327


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def md5(path: Path) -> str:
    digest = hashlib.md5()  # noqa: S324 - required to verify the repository checksum
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_observations(workbook: Path) -> pd.DataFrame:
    observations = pd.read_excel(workbook, sheet_name="Observational Data", usecols="A:K")
    observations = observations.rename(columns={observations.columns[0]: "Sample Number"})
    if list(observations.columns) != OBS_COLUMNS:
        raise ValueError(
            "Unexpected observational schema. "
            f"Expected {OBS_COLUMNS!r}, found {list(observations.columns)!r}."
        )
    if observations["Sample Number"].isna().any():
        raise ValueError("Observation IDs contain missing values.")
    observations["Sample Number"] = observations["Sample Number"].astype(int)
    if not observations["Sample Number"].is_unique:
        raise ValueError("Observation IDs are not unique in the observational table.")
    for column in INPUT_COLUMNS + ["qb_Measured_g_s_m"]:
        if (observations[column] <= 0).any():
            raise ValueError(f"{column} contains non-positive values; log scaling is undefined.")
    return observations


def load_test_table(workbook: Path) -> pd.DataFrame:
    test = pd.read_excel(workbook, sheet_name="Bedload Calculations Test Data")
    expected = ["Sample Number", "Measured Qs", *PREDICTION_COLUMNS]
    if list(test.columns) != expected:
        raise ValueError(f"Unexpected test-table schema: {list(test.columns)!r}")
    if test["Sample Number"].isna().any():
        raise ValueError("Archived test rows contain missing sample IDs.")
    test["Sample Number"] = test["Sample Number"].astype(int)
    return test


def scale_inputs(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 7:
        raise ValueError(f"Expected n-by-7 inputs, found shape {values.shape}.")
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("All model inputs must be finite and strictly positive.")
    return (np.log10(values) - SCALE_MIN) / SCALE_RANGE


def invert_output(values: np.ndarray) -> np.ndarray:
    scaled = np.asarray(values, dtype=np.float64).reshape(-1)
    return np.power(10.0, scaled * OUTPUT_LOG10_RANGE + OUTPUT_LOG10_MIN)


def regression_metrics(y_true: Iterable[float], y_pred: Iterable[float]) -> dict[str, float | int | None]:
    y = np.asarray(list(y_true), dtype=np.float64)
    prediction = np.asarray(list(y_pred), dtype=np.float64)
    if y.shape != prediction.shape:
        raise ValueError(f"Metric shapes differ: {y.shape} versus {prediction.shape}.")
    if not np.isfinite(y).all() or not np.isfinite(prediction).all():
        raise ValueError("Metrics received non-finite values.")
    if (y <= 0).any():
        raise ValueError("Observed bed-load values must be positive.")
    positive = prediction > 0
    log_error = np.full_like(prediction, np.nan)
    log_error[positive] = np.abs(np.log(y[positive]) - np.log(prediction[positive]))
    log10_error = np.full_like(prediction, np.nan)
    log10_error[positive] = np.abs(np.log10(y[positive]) - np.log10(prediction[positive]))
    return {
        "n": int(len(y)),
        "mae_g_s_m": float(np.mean(np.abs(y - prediction))),
        "ln_mae_all": float(np.mean(log_error)) if positive.all() else None,
        "ln_mae_positive_predictions": float(np.nanmean(log_error)),
        "within_one_order_fraction_all": float(np.mean(positive & (log10_error <= 1.0))),
        "within_one_order_fraction_positive_predictions": float(
            np.mean(log10_error[positive] <= 1.0) if positive.any() else np.nan
        ),
        "nonpositive_prediction_count": int((~positive).sum()),
    }


def tuple_set(frame: pd.DataFrame, columns: list[str]) -> set[tuple[object, ...]]:
    return set(frame[columns].itertuples(index=False, name=None))
