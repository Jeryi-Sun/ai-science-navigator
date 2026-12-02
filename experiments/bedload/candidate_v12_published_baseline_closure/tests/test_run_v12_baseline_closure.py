from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import run_v12_baseline_closure as runner


class RegistryTests(unittest.TestCase):
    def test_registry_covers_every_frozen_family_and_published_config(self) -> None:
        registry = runner.build_model_registry()
        self.assertEqual(
            set(registry),
            {
                "ridge",
                "bayesian_ridge",
                "knn",
                "random_forest",
                "extra_trees",
                "gradient_boosting",
                "catboost",
                "hist_gradient_boosting",
                "xgboost",
                "bagged_extra_tree",
                "rbf_svr",
            },
        )
        self.assertIn(
            {"n_estimators": 472, "max_depth": 29, "min_samples_leaf": 4},
            registry["random_forest"]["configs"],
        )
        self.assertIn(
            {"iterations": 461, "depth": 15, "learning_rate": 0.045},
            registry["catboost"]["configs"],
        )
        self.assertEqual(registry["bayesian_ridge"]["origin"], "direct_2024")
        self.assertNotIn("candidate", registry)


class GroupedSelectionTests(unittest.TestCase):
    def test_group_folds_are_deterministic_and_keep_sites_intact(self) -> None:
        frame = pd.DataFrame(
            {
                "River_Name": np.repeat([f"site-{i:02d}" for i in range(12)], 3),
                "observed_log10": np.arange(36, dtype=float),
            }
        )
        first = runner.assign_group_folds(frame, 4, 17)
        second = runner.assign_group_folds(frame, 4, 17)
        pd.testing.assert_series_equal(first, second)
        assigned = frame.assign(fold=first)
        self.assertEqual(int((assigned.groupby("River_Name")["fold"].nunique() > 1).sum()), 0)
        self.assertEqual(set(first), {0, 1, 2, 3})

    def test_site_metric_weights_sites_equally(self) -> None:
        frame = pd.DataFrame(
            {
                "River_Name": ["large"] * 10 + ["small"],
                "observed_log10": [0.0] * 11,
            }
        )
        prediction = np.array([0.1] * 10 + [0.9])
        self.assertAlmostEqual(runner.mean_site_mae(frame, prediction), 0.5)

    def test_nested_family_selection_never_reads_outer_test_targets(self) -> None:
        rows = []
        sample = 0
        for site_index in range(12):
            for q in [1.0, 2.0, 4.0]:
                row = {
                    "Sample Number": sample,
                    "River_Name": f"site-{site_index:02d}",
                    "observed_log10": 0.2 * np.log10(q) + 0.01 * site_index,
                }
                for column_index, column in enumerate(runner.LOG_INPUT_COLUMNS):
                    row[column] = np.log10(q) + 0.001 * column_index + 0.01 * site_index
                rows.append(row)
                sample += 1
        frame = pd.DataFrame(rows)
        train = frame.loc[~frame["River_Name"].isin(["site-10", "site-11"])].copy()
        test = frame.loc[frame["River_Name"].isin(["site-10", "site-11"])].copy()
        altered = test.copy()
        altered["observed_log10"] = altered["observed_log10"] + 1000.0
        registry = {
            "origin": "reference",
            "stochastic": False,
            "configs": [{"alpha": 0.1}, {"alpha": 10.0}],
        }

        first = runner.select_and_predict_family(
            "ridge", train, test, registry, inner_splits=4, inner_seed=17,
            model_seeds=[17, 18, 19], output_dir=None, outer_fold=0,
        )
        second = runner.select_and_predict_family(
            "ridge", train, altered, registry, inner_splits=4, inner_seed=17,
            model_seeds=[17, 18, 19], output_dir=None, outer_fold=0,
        )

        np.testing.assert_allclose(first[0], second[0])
        self.assertEqual(first[2]["selected_config"], second[2]["selected_config"])
        self.assertFalse(first[2]["outer_test_targets_used_for_selection"])


class EnsembleTests(unittest.TestCase):
    def test_train_only_ensemble_uses_inner_predictions(self) -> None:
        inner = pd.DataFrame(
            {
                "River_Name": ["a", "a", "b", "b"],
                "observed_log10": [0.0, 1.0, 0.0, 1.0],
                "random_forest": [0.0, 1.0, 0.1, 0.9],
                "extra_trees": [0.2, 0.8, 0.0, 1.0],
                "gradient_boosting": [0.3, 0.7, 0.2, 0.8],
                "catboost": [0.4, 0.6, 0.4, 0.6],
            }
        )
        outer_base = pd.DataFrame(
            {
                "random_forest": [0.2, 0.8],
                "extra_trees": [0.1, 0.9],
                "gradient_boosting": [0.3, 0.7],
                "catboost": [0.4, 0.6],
            }
        )
        predictions, metadata = runner.build_2024_ensembles(inner, outer_base)
        self.assertEqual(
            set(predictions),
            {"voting_2024", "inverse_inner_mae_2024", "linear_stacking_2024"},
        )
        self.assertAlmostEqual(float(sum(metadata["inverse_inner_mae_weights"].values())), 1.0)
        self.assertTrue(np.isfinite(pd.DataFrame(predictions)).all().all())

    def test_ann_seed_aggregation_requires_exact_seed_coverage(self) -> None:
        runs = pd.DataFrame(
            {
                "Sample Number": [1, 1, 1, 2, 2, 2],
                "River_Name": ["a", "a", "a", "b", "b", "b"],
                "outer_fold": [0, 0, 0, 1, 1, 1],
                "seed": [17, 18, 19, 17, 18, 19],
                "official_ann_prediction": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            }
        )
        aggregated = runner.aggregate_seed_predictions(runs, [17, 18, 19])
        self.assertEqual(list(aggregated["Sample Number"]), [1, 2])
        np.testing.assert_allclose(aggregated["official_ann_2023"], [0.2, 0.5])
        with self.assertRaises(ValueError):
            runner.aggregate_seed_predictions(runs.iloc[:-1], [17, 18, 19])


class FinalGateTests(unittest.TestCase):
    def test_claim_gate_uses_paired_sites_and_all_baselines(self) -> None:
        rows = []
        sample = 0
        for site_index in range(20):
            for observed in [0.0, 0.5]:
                rows.append(
                    {
                        "Sample Number": sample,
                        "River_Name": f"site-{site_index:02d}",
                        "outer_fold": site_index % 5,
                        "observed_log10": observed,
                        "candidate_prediction": observed + 0.10,
                        "nested_best_published_tabular": observed + 0.20,
                        "official_ann_2023": observed + 0.18,
                        "adjacent_strong": observed + 0.15,
                    }
                )
                sample += 1
        frame = pd.DataFrame(rows)
        protocol = {
            "candidate": {"prediction_column": "candidate_prediction"},
            "primary_comparator": "nested_best_published_tabular",
            "statistics": {
                "random_seed": 17,
                "bootstrap_resamples": 3000,
                "sign_flip_permutations": 5000,
            },
            "claim_gate": {
                "primary_relative_improvement_minimum": 0.02,
                "bootstrap_ci_lower_strictly_above": 0.0,
                "sign_flip_p_strictly_below": 0.05,
                "positive_outer_folds_minimum": 4,
                "improved_site_fraction_strictly_above": 0.5,
            },
        }
        metrics, per_site, per_fold = runner.evaluate_predictions(
            frame,
            ["nested_best_published_tabular", "official_ann_2023", "adjacent_strong"],
            protocol,
        )
        self.assertTrue(metrics["claim_gate_passed"])
        self.assertEqual(metrics["primary_comparison"]["paired_site_statistics"]["sites"], 20)
        self.assertEqual(len(per_site), 20 * 4)
        self.assertEqual(len(per_fold), 5 * 4)
        frame["adjacent_strong"] = frame["observed_log10"] + 0.05
        failed = runner.evaluate_predictions(
            frame,
            ["nested_best_published_tabular", "official_ann_2023", "adjacent_strong"],
            protocol,
        )[0]
        self.assertFalse(failed["claim_gate_passed"])
        self.assertFalse(failed["candidate_better_than_every_evaluated_baseline"])


if __name__ == "__main__":
    unittest.main()
