#!/usr/bin/env python3
"""Synthetic strict-OOF calibration and curve-projection test."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from run_v5_strict_calibration import (
    INPUT_COLUMNS,
    LOG_INPUT_COLUMNS,
    add_features,
    curve_project,
    fit_ridge_predict,
    site_weights,
    strict_oof_ridge,
)


def main() -> None:
    rng = np.random.default_rng(20260716)
    rows = []
    sample = 0
    for site_index in range(15):
        q = np.logspace(-1, 1, 16)
        static = np.exp(rng.normal(size=6))
        for discharge in q:
            latent = 0.7 * np.log10(discharge) + 0.08 * np.log10(static).sum()
            target_log = 1.3 * np.tanh(latent) + 1.5
            values = [
                static[0],
                static[1],
                discharge,
                static[2],
                static[3],
                static[4],
                static[5],
            ]
            rows.append(
                {
                    "Sample Number": sample,
                    "River_Name": f"site_{site_index}",
                    "development_fold": site_index % 5,
                    **dict(zip(INPUT_COLUMNS, values, strict=True)),
                    "qb_Measured_g_s_m": 10 ** (target_log + rng.normal(scale=0.02)),
                }
            )
            sample += 1
    frame = add_features(pd.DataFrame(rows))
    train = frame.loc[frame["development_fold"] != 0].copy()
    test = frame.loc[frame["development_fold"] == 0].copy()
    grid = [0.01, 0.1, 1.0]
    calibration_train, records = strict_oof_ridge(train, grid)
    if calibration_train["strict_oof_ridge"].isna().any() or len(records) != 4:
        raise RuntimeError("strict OOF component coverage failed")
    calibrator = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(
        calibration_train["strict_oof_ridge"],
        calibration_train["observed_log10"],
        sample_weight=site_weights(calibration_train),
    )
    base, _, _ = fit_ridge_predict(train, test, grid)
    calibrated = calibrator.predict(base)
    projected = curve_project(test, calibrated)
    violations = 0
    for _, site in test.assign(prediction=projected).groupby("River_Name"):
        ordered = site.sort_values(["Q_m3_s", "Sample Number"])
        violations += int(np.sum(np.diff(ordered["prediction"]) < -1e-12))
    if not np.isfinite(projected).all() or violations:
        raise RuntimeError("calibration/projection component failed")
    print(
        json.dumps(
            {
                "status": "pass",
                "train_sites": int(train["River_Name"].nunique()),
                "test_sites": int(test["River_Name"].nunique()),
                "strict_oof_records": len(records),
                "calibrator_thresholds": int(len(calibrator.X_thresholds_)),
                "projection_violations": violations,
                "feature_count": len(LOG_INPUT_COLUMNS),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
