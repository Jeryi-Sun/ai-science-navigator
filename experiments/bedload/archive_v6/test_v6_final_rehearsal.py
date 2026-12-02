#!/usr/bin/env python3
"""Synthetic rehearsal of one-time ledger and final metric contract."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from run_v6_one_time_final import (
    atomically_open_final_once,
    final_gate_metrics,
    project_curves,
)


def main() -> None:
    with tempfile.TemporaryDirectory() as directory:
        ledger = Path(directory) / "final_open_ledger.json"
        atomically_open_final_once(
            ledger,
            {
                "opened_at_utc": "synthetic-test",
                "candidate_id": "synthetic",
                "rerun_allowed": False,
            },
        )
        record = json.loads(ledger.read_text(encoding="utf-8"))
        if record["final_open_count"] != 1:
            raise RuntimeError("synthetic final-open ledger count mismatch")
        duplicate_blocked = False
        try:
            atomically_open_final_once(ledger, {"opened_at_utc": "duplicate"})
        except RuntimeError:
            duplicate_blocked = True
        if not duplicate_blocked:
            raise RuntimeError("duplicate synthetic final open was not blocked")

    rows = []
    sample = 0
    for site_index in range(6):
        q = np.logspace(-1, 1, 20)
        observed = 0.8 * np.log10(q) + 1.0 + 0.02 * site_index
        base = observed + 0.10 * np.sin(np.linspace(0, np.pi, len(q)))
        calibrated = observed + 0.03 * np.sin(np.linspace(0, np.pi, len(q)))
        for position, discharge in enumerate(q):
            rows.append(
                {
                    "Sample Number": sample,
                    "River_Name": f"site_{site_index}",
                    "Q_m3_s": discharge,
                    "log10_Q_m3_s": np.log10(discharge),
                    "observed_log10": observed[position],
                    "base_unweighted_ridge": base[position],
                    "strict_oof_isotonic_calibrated": calibrated[position],
                }
            )
            sample += 1
    final = pd.DataFrame(rows)
    final["raw_shrink80"] = (
        0.2 * final["base_unweighted_ridge"]
        + 0.8 * final["strict_oof_isotonic_calibrated"]
    )
    final["projected_shrink80"] = project_curves(
        final, final["raw_shrink80"].to_numpy(float)
    )
    protocol = {
        "statistics": {
            "random_seed": 20260716,
            "bootstrap_resamples": 1000,
            "sign_flip_permutations": 1000,
        },
        "gates": {
            "relative_improvement_minimum": 0.0,
            "two_sided_sign_flip_p_strictly_below": 1.0,
            "improved_site_fraction_minimum": 0.0,
            "projected_monotonicity_violations": 0,
            "worst_quartile_relative_degradation_maximum": 1.0,
            "mean_projection_adjustment_maximum_log10": 1.0,
            "maximum_projection_adjustment_maximum_log10": 1.0,
        },
    }
    metrics, paired = final_gate_metrics(final, protocol)
    if metrics["projection"]["monotonicity_violations"] != 0 or len(paired) != 6:
        raise RuntimeError("synthetic final metric contract failed")
    print(
        json.dumps(
            {
                "status": "pass",
                "duplicate_final_open_blocked": duplicate_blocked,
                "sites": len(paired),
                "projection_violations": metrics["projection"]["monotonicity_violations"],
                "relative_improvement": metrics["relative_improvement"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
