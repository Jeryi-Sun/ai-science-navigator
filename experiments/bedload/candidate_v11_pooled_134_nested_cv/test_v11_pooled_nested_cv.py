#!/usr/bin/env python3
"""Behavior tests for pooled 134-site nested cross-validation."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest

import numpy as np
import pandas as pd

import run_v11_pooled_nested_cv as runner


class TargetFreeFoldAssignmentTests(unittest.TestCase):
    def test_balanced_group_folds_are_deterministic_and_keep_sites_intact(self) -> None:
        site_counts = pd.DataFrame(
            {
                "River_Name": [f"site-{index:03d}" for index in range(134)],
                "rows": [5 + (index * 17) % 91 for index in range(134)],
            }
        )

        first = runner.assign_balanced_group_folds(site_counts, n_splits=5, seed=20260717)
        second = runner.assign_balanced_group_folds(site_counts, n_splits=5, seed=20260717)

        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(first["River_Name"].nunique(), 134)
        self.assertEqual(set(first["outer_fold"]), {0, 1, 2, 3, 4})
        self.assertEqual(int(first["rows"].sum()), int(site_counts["rows"].sum()))
        sites_per_fold = first.groupby("outer_fold")["River_Name"].nunique()
        self.assertLessEqual(int(sites_per_fold.max() - sites_per_fold.min()), 1)

    def test_pooled_outer_manifest_covers_every_source_row_without_site_leakage(self) -> None:
        source = pd.DataFrame(
            [
                {
                    "Sample Number": site_index * 100 + row_index,
                    "River_Name": f"site-{site_index:02d}",
                    "partition": "development" if site_index < 8 else "final",
                    "development_fold": site_index % 5 if site_index < 8 else None,
                }
                for site_index in range(10)
                for row_index in range(2 + site_index % 3)
            ]
        )

        pooled, summary = runner.build_pooled_outer_manifest(source, n_splits=5, seed=20260717)

        self.assertEqual(len(pooled), len(source))
        self.assertEqual(set(pooled["Sample Number"]), set(source["Sample Number"]))
        self.assertEqual(int((pooled.groupby("River_Name")["outer_fold"].nunique() > 1).sum()), 0)
        self.assertEqual(summary["rows"], len(source))
        self.assertEqual(summary["sites"], 10)
        self.assertEqual(summary["source_partition_sites"], {"development": 8, "final": 2})
        self.assertNotIn("qb_Measured_g_s_m", pooled.columns)

    def test_direct_cli_self_check_can_use_fold_builder(self) -> None:
        completed = subprocess.run(
            [sys.executable, runner.__file__, "--self-check-only"],
            check=False,
            capture_output=True,
            text=True,
        )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout)
        self.assertEqual(payload["status"], "self_check_passed")
        self.assertEqual(payload["site_count"], 10)


class FrozenMethodFamilyTests(unittest.TestCase):
    def test_hgb_capacity_grid_is_deterministic_and_has_eighteen_configs(self) -> None:
        protocol = {
            "candidate": {
                "max_leaf_nodes": [3, 5, 9],
                "min_samples_leaf": [30, 100, 300],
                "l2_regularization": [0.0, 1.0],
            }
        }

        configs = runner.hgb_configs(protocol)

        self.assertEqual(len(configs), 18)
        self.assertEqual(configs[0], {
            "config_index": 0,
            "max_leaf_nodes": 3,
            "min_samples_leaf": 30,
            "l2_regularization": 0.0,
        })
        self.assertEqual(configs[-1]["config_index"], 17)
        self.assertEqual(configs, runner.hgb_configs(protocol))


class NestedOuterFoldIntegrationTests(unittest.TestCase):
    def test_outer_fold_predicts_only_unseen_sites_with_monotone_candidate_curves(self) -> None:
        rows = []
        sample_number = 1
        for site_index in range(18):
            for discharge in [1.0, 2.0, 4.0, 8.0]:
                width = 10.0 + site_index
                slope = 0.004 + 0.0002 * site_index
                log_target = (
                    -1.2
                    + 0.75 * np.log10(discharge)
                    + 0.18 * np.log10(width)
                    + 0.02 * np.sin(site_index)
                )
                rows.append(
                    {
                        "Sample Number": sample_number,
                        "River_Name": f"river-{site_index:02d}",
                        "Width_m": width,
                        "Slope": slope,
                        "Q_m3_s": discharge,
                        "D16_m": 0.001 + site_index * 1e-5,
                        "D50_m": 0.003 + site_index * 2e-5,
                        "D84_m": 0.006 + site_index * 3e-5,
                        "D90_m": 0.008 + site_index * 4e-5,
                        "qb_Measured_g_s_m": 10.0 ** log_target,
                    }
                )
                sample_number += 1
        frame = runner.add_features(pd.DataFrame(rows))
        train = frame.loc[~frame["River_Name"].isin(["river-15", "river-16", "river-17"])]
        test = frame.loc[frame["River_Name"].isin(["river-15", "river-16", "river-17"])]
        protocol = {
            "folds": {"inner_splits": 3, "subinner_splits": 2, "assignment_seed": 20260717},
            "baseline": {"alpha_grid": [0.1, 1.0]},
            "candidate": {
                "max_leaf_nodes": [3],
                "min_samples_leaf": [2],
                "l2_regularization": [0.0],
                "loss": "absolute_error",
                "monotonic_cst": [1],
                "learning_rate": 0.1,
                "max_iter": 30,
                "random_state": 20260717,
                "calibration_weight": 1.0,
                "projection_strength": 1.0,
            },
        }

        predictions, record = runner.run_outer_fold(train, test, protocol, outer_fold=4)

        self.assertEqual(set(predictions["River_Name"]), {"river-15", "river-16", "river-17"})
        self.assertEqual(set(predictions["Sample Number"]), set(test["Sample Number"]))
        self.assertTrue(
            np.isfinite(
                predictions[["base_unweighted_ridge", "candidate_raw", "candidate_prediction"]]
            ).all().all()
        )
        for _, site in predictions.groupby("River_Name"):
            ordered = site.sort_values("Q_m3_s")
            self.assertTrue(np.all(np.diff(ordered["candidate_prediction"]) >= -1e-12))
        self.assertEqual(record["outer_fold"], 4)
        self.assertEqual(record["outer_train_sites"], 15)
        self.assertEqual(record["outer_test_sites"], 3)
        self.assertEqual(record["selected_config"]["config_index"], 0)
        self.assertFalse(record["outer_test_targets_used_for_selection"])


class SiteLevelInferenceTests(unittest.TestCase):
    def test_paired_site_inference_is_deterministic_and_uses_site_count(self) -> None:
        improvements = np.array([0.10, 0.08, 0.04, -0.01, 0.03, 0.06])

        first = runner.paired_site_statistics(
            improvements, seed=17, bootstrap_count=2000, permutation_count=3000
        )
        second = runner.paired_site_statistics(
            improvements, seed=17, bootstrap_count=2000, permutation_count=3000
        )

        self.assertEqual(first, second)
        self.assertEqual(first["sites"], 6)
        self.assertEqual(first["improved_site_count"], 5)
        self.assertAlmostEqual(first["mean_improvement"], float(improvements.mean()))
        self.assertLessEqual(first["bootstrap_ci95"][0], first["bootstrap_ci95"][1])
        self.assertGreater(first["sign_flip_two_sided_p"], 0.0)

    def test_pooled_oof_evaluation_uses_sites_and_reports_fold_stability(self) -> None:
        rows = []
        sample_number = 1
        for site_index in range(10):
            for q_index, discharge in enumerate([1.0, 2.0, 4.0]):
                observed = 0.2 * q_index + 0.01 * site_index
                rows.append(
                    {
                        "Sample Number": sample_number,
                        "River_Name": f"site-{site_index:02d}",
                        "Q_m3_s": discharge,
                        "observed_log10": observed,
                        "outer_fold": site_index % 5,
                        "base_unweighted_ridge": observed + 0.20,
                        "candidate_raw": observed + 0.10,
                        "candidate_prediction": observed + 0.10,
                    }
                )
                sample_number += 1
        frame = pd.DataFrame(rows)
        protocol = {
            "statistics": {
                "random_seed": 7,
                "bootstrap_resamples": 2000,
                "sign_flip_permutations": 3000,
            },
            "gates": {
                "relative_improvement_minimum": 0.05,
                "improved_site_fraction_minimum": 0.60,
                "positive_outer_folds_minimum": 4,
                "worst_quartile_relative_degradation_maximum": 0.02,
                "projected_monotonicity_violations": 0,
                "mean_projection_adjustment_maximum_log10": 0.05,
                "maximum_projection_adjustment_maximum_log10": 0.75,
                "sign_flip_p_strictly_below": 0.05,
            },
        }

        metrics, per_site, per_fold = runner.evaluate_pooled_oof(frame, protocol)

        self.assertEqual(metrics["paired_site_statistics"]["sites"], 10)
        self.assertEqual(len(per_site), 10)
        self.assertEqual(len(per_fold), 5)
        self.assertEqual(metrics["positive_outer_fold_count"], 5)
        self.assertAlmostEqual(metrics["relative_improvement"], 0.5)
        self.assertTrue(metrics["all_pooled_nested_cv_gates_pass"])


if __name__ == "__main__":
    unittest.main()
