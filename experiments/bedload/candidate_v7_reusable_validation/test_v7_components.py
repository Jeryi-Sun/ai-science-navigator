#!/usr/bin/env python3
"""Synthetic tests for V7 nested calibration and target-free roughness trust."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from run_v7_107_development import (
    INPUT_COLUMNS,
    add_features,
    apply_config,
    build_fold_cache,
    config_grid,
    curve_roughness_gate,
    mean_site_mae,
)


def synthetic_frame() -> pd.DataFrame:
    rng = np.random.default_rng(20260717)
    rows = []
    sample = 0
    for site_index in range(20):
        q = np.logspace(-1, 1, 12)
        static = np.exp(rng.normal(scale=0.4, size=6))
        for discharge_index, discharge in enumerate(q):
            inputs = [
                static[0],
                static[1],
                discharge,
                static[2],
                static[3],
                static[4],
                static[5],
            ]
            latent = 0.75 * np.log10(discharge) + 0.1 * np.log10(static).sum()
            target_log = 1.2 * np.tanh(latent) + 1.3
            rows.append(
                {
                    "Sample Number": sample,
                    "River_Name": f"site_{site_index:02d}",
                    "development_fold": site_index % 5,
                    **dict(zip(INPUT_COLUMNS, inputs, strict=True)),
                    "qb_Measured_g_s_m": 10
                    ** (target_log + rng.normal(scale=0.03 + 0.001 * discharge_index)),
                }
            )
            sample += 1
    return add_features(pd.DataFrame(rows))


def main() -> None:
    protocol = {
        "strong_baseline_search": {"row_weightings": ["unweighted", "site_balanced"]},
        "candidate_search": {
            "calibrator_families": ["positive_affine", "isotonic"],
            "calibration_weights": [0.25, 0.5, 0.75, 1.0],
            "roughness_gate_k": [0.0, 2.0, 5.0],
            "soft_projection_strengths": [0.0, 0.5, 1.0],
            "config_count": 144,
        },
    }
    configs = config_grid(protocol)
    if len(configs) != 144 or len({record["config_index"] for record in configs}) != 144:
        raise RuntimeError("frozen V7 config grid is not unique and complete")

    frame = synthetic_frame()
    train = frame.loc[frame["development_fold"] != 0].copy()
    test = frame.loc[frame["development_fold"] == 0].copy()
    if set(train["River_Name"]) & set(test["River_Name"]):
        raise RuntimeError("synthetic site split leaked")
    cache = build_fold_cache(
        train,
        test,
        [0.01, 0.1, 1.0],
        "site_balanced",
        ["positive_affine", "isotonic"],
    )
    config = {
        "calibrator_family": "isotonic",
        "calibration_weight": 0.75,
        "roughness_gate_k": 2.0,
        "projection_strength": 0.5,
    }
    applied = apply_config(
        cache["frame"],
        cache["base_prediction"],
        cache["calibrated_predictions"]["isotonic"],
        config,
    )
    if not np.isfinite(applied["prediction"]).all():
        raise RuntimeError("V7 configured prediction is non-finite")
    if not ((applied["gate"] > 0).all() and (applied["gate"] <= 1).all()):
        raise RuntimeError("roughness gate is outside (0, 1]")

    altered_targets = cache["frame"].copy()
    altered_targets["observed_log10"] = altered_targets["observed_log10"] + 100.0
    original_gate, original_record = curve_roughness_gate(
        cache["frame"], cache["base_prediction"], 2.0
    )
    altered_gate, altered_record = curve_roughness_gate(
        altered_targets, cache["base_prediction"], 2.0
    )
    if not np.array_equal(original_gate, altered_gate) or original_record != altered_record:
        raise RuntimeError("roughness gate unexpectedly depends on target values")

    base_score = mean_site_mae(cache["frame"], cache["base_prediction"])
    candidate_score = mean_site_mae(cache["frame"], applied["prediction"])
    print(
        json.dumps(
            {
                "status": "pass",
                "rows": len(frame),
                "sites": int(frame["River_Name"].nunique()),
                "config_count": len(configs),
                "train_sites": int(train["River_Name"].nunique()),
                "test_sites": int(test["River_Name"].nunique()),
                "base_score": base_score,
                "candidate_score": candidate_score,
                "roughness_gate_target_invariant": True,
                "gate_record": original_record,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
