from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from common import load_observations, load_test_table


def recking_2013(frame: pd.DataFrame) -> np.ndarray:
    gravity = 9.81
    submerged_specific_gravity = 1.65
    discharge_per_width = frame["Q_m3_s"].to_numpy(float) / frame["Width_m"].to_numpy(float)
    slope = frame["Slope"].to_numpy(float)
    width = frame["Width_m"].to_numpy(float)
    d50 = frame["D50_m"].to_numpy(float)
    d84 = frame["D84_m"].to_numpy(float)
    p = np.where(
        discharge_per_width / np.sqrt(gravity * slope * d84**3) < 100.0,
        0.23,
        0.30,
    )
    hydraulic_radius = 1.0 / (
        2.0 / width
        + 74.0
        * p**2.6
        * (gravity * slope) ** p
        * discharge_per_width ** (-2.0 * p)
        * d84 ** (3.0 * p - 1.0)
    )
    tau84 = slope * hydraulic_radius / (submerged_specific_gravity * d84)
    tau_m_gravel = (5.0 * slope + 0.06) * (d84 / d50) ** (4.4 * np.sqrt(slope) - 1.5)
    tau_m = np.where(d50 < 0.002, 0.045, tau_m_gravel)
    phi = 14.0 * tau84**2.5 / (1.0 + (tau_m / tau84) ** 4)
    volumetric_flux = phi * np.sqrt(gravity * submerged_specific_gravity * d84**3)
    return volumetric_flux * 2650.0 * 1000.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    observations = load_observations(args.workbook)
    test = load_test_table(args.workbook)
    frame = test.merge(observations, on="Sample Number", validate="many_to_one")
    prediction = recking_2013(frame)
    archived = frame["Recking"].to_numpy(float)
    relative_difference = np.abs(prediction - archived) / np.maximum(np.abs(archived), 1e-30)
    log_ratio = np.log(prediction) - np.log(archived)
    comparison = frame[["Sample Number", "River_Name", "Measured Qs", "Recking"]].copy()
    comparison["supplement_equation_prediction"] = prediction
    comparison["relative_difference_from_archived"] = relative_difference
    comparison["log_ratio_to_archived"] = log_ratio
    comparison.to_csv(args.output_dir / "recking_formula_comparison.csv", index=False)
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "formula_source": "Hosseiny et al. 2023 Supplement Text S2, equations S20-S22",
        "supplement_doi": "10.5194/esurf-11-681-2023-supplement",
        "implementation_status": "not_validated_for_full_dataset",
        "archived_rows": int(len(frame)),
        "unique_observation_ids": int(frame["Sample Number"].nunique()),
        "rows_with_relative_difference_below_1e-4": int(np.sum(relative_difference < 1e-4)),
        "rows_with_relative_difference_at_least_1e-4": int(np.sum(relative_difference >= 1e-4)),
        "median_relative_difference": float(np.median(relative_difference)),
        "mean_absolute_log_ratio": float(np.mean(np.abs(log_ratio))),
        "maximum_absolute_log_ratio": float(np.max(np.abs(log_ratio))),
        "interpretation": (
            "The published equations reproduce a large subset of archived predictions but not all sites. "
            "The archive contains no executable formula implementation or provenance needed to resolve "
            "the site-dependent discrepancies."
        ),
        "candidate_recking_residual_allowed": False,
        "candidate_method_started": False,
    }
    (args.output_dir / "recking_formula_audit.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

