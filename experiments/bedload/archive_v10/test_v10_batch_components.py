#!/usr/bin/env python3
"""Synthetic component tests for the post-V6 batch runner."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import run_v10_post_v6_batch_validation as runner


class BatchComponentTests(unittest.TestCase):
    def test_holm_adjustment(self) -> None:
        adjusted = runner.holm_adjust([0.01, 0.04, 0.20])
        np.testing.assert_allclose(adjusted, [0.03, 0.08, 0.20])

    def test_curve_projection_is_sitewise_monotone(self) -> None:
        frame = pd.DataFrame(
            {
                "Sample Number": [1, 2, 3, 4, 5, 6],
                "River_Name": ["A", "A", "A", "B", "B", "B"],
                "Q_m3_s": [1.0, 2.0, 3.0, 1.0, 2.0, 3.0],
            }
        )
        projected = runner.project_curves(frame, np.array([0.0, -1.0, 2.0, 1.0, 0.5, 0.25]))
        for site in ["A", "B"]:
            positions = frame.index[frame["River_Name"] == site].to_numpy()
            self.assertTrue(np.all(np.diff(projected[positions]) >= -1e-12))

    def test_site_descriptors_are_target_free_and_finite(self) -> None:
        frame = pd.DataFrame(
            {
                "River_Name": ["A", "A", "B", "B"],
                "Width_m": [2.0, 2.0, 4.0, 4.0],
                "Slope": [0.01, 0.01, 0.02, 0.02],
                "D16_m": [0.001, 0.001, 0.002, 0.002],
                "D50_m": [0.003, 0.003, 0.004, 0.004],
                "D84_m": [0.005, 0.005, 0.006, 0.006],
                "D90_m": [0.006, 0.006, 0.007, 0.007],
                "Q_m3_s": [1.0, 2.0, 2.0, 8.0],
            }
        )
        descriptors = runner.site_descriptors(frame)
        self.assertNotIn("qb_Measured_g_s_m", descriptors.columns)
        self.assertEqual(len(descriptors), 2)
        self.assertTrue(np.isfinite(descriptors[runner.DESCRIPTOR_COLUMNS].to_numpy()).all())

    def test_paired_statistics_are_deterministic(self) -> None:
        values = np.array([0.1, -0.02, 0.03, 0.04, 0.08])
        first = runner.paired_statistics(values, 7, 2000, 3000, 0.05, 3)
        second = runner.paired_statistics(values, 7, 2000, 3000, 0.05, 3)
        self.assertEqual(first, second)
        self.assertLessEqual(
            first["bonferroni_simultaneous_bootstrap_ci"][0], first["bootstrap_ci95"][0]
        )
        self.assertGreaterEqual(
            first["bonferroni_simultaneous_bootstrap_ci"][1], first["bootstrap_ci95"][1]
        )

    def test_atomic_batch_open_forbids_second_open(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            ledger = Path(directory) / "ledger.json"
            runner.atomically_open_batch_once(ledger, {"rerun_allowed": False})
            payload = json.loads(ledger.read_text(encoding="utf-8"))
            self.assertEqual(payload["post_v6_batch_open_count"], 1)
            with self.assertRaises(RuntimeError):
                runner.atomically_open_batch_once(ledger, {"rerun_allowed": False})


if __name__ == "__main__":
    unittest.main()

