#!/usr/bin/env python3
"""Post-hoc coarse sensitivity of V5 calibration strength."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression


WEIGHTS = [0.0, 0.25, 0.5, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]


def project(frame: pd.DataFrame, prediction: np.ndarray) -> np.ndarray:
    output = np.full(len(frame), np.nan)
    for _, indices in frame.groupby("River_Name").groups.items():
        positions = frame.index.get_indexer(indices)
        site = frame.loc[indices].copy()
        site["_position"] = positions
        site = site.sort_values(["Q_m3_s", "Sample Number"])
        ordered = site["_position"].to_numpy(int)
        output[ordered] = IsotonicRegression(increasing=True, out_of_bounds="clip").fit_transform(
            np.log10(site["Q_m3_s"].to_numpy(float)), prediction[ordered]
        )
    return output


def site_errors(frame: pd.DataFrame, prediction: np.ndarray) -> pd.Series:
    error = np.abs(frame["observed_log10"].to_numpy(float) - prediction)
    return pd.Series(error).groupby(frame["River_Name"].reset_index(drop=True)).mean()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    frame = pd.read_csv(args.predictions).reset_index(drop=True)
    base = frame["base_unweighted_ridge"].to_numpy(float)
    calibrated = frame["strict_oof_isotonic_calibrated"].to_numpy(float)
    baseline_errors = site_errors(frame, base)
    records = []
    for weight in WEIGHTS:
        raw = (1.0 - weight) * base + weight * calibrated
        prediction = project(frame, raw)
        candidate_errors = site_errors(frame, prediction)
        improvement = baseline_errors - candidate_errors
        mean_candidate = float(candidate_errors.mean())
        records.append(
            {
                "calibration_weight": weight,
                "mean_site_mae_log10": mean_candidate,
                "relative_improvement_vs_raw_ridge": float(
                    (baseline_errors.mean() - mean_candidate) / baseline_errors.mean()
                ),
                "improved_sites": int((improvement > 0).sum()),
                "improved_site_fraction": float((improvement > 0).mean()),
                "mean_site_improvement": float(improvement.mean()),
            }
        )
    output = {
        "status": "posthoc_coarse_sensitivity_only",
        "confirmatory_use_prohibited": True,
        "final_target_values_used": False,
        "weights_predefined_before_this_diagnostic": WEIGHTS,
        "records": records,
    }
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
