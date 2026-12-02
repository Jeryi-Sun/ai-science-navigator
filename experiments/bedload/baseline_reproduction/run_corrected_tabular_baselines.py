from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from common import INPUT_COLUMNS, load_observations


MODEL_SEEDS = [20260716, 20260717, 20260718]


def site_balanced_metrics(frame: pd.DataFrame) -> tuple[dict[str, float | int], pd.DataFrame]:
    work = frame.copy()
    work["absolute_log10_error"] = np.abs(work["observed_log10"] - work["predicted_log10"])
    work["signed_log10_error"] = work["predicted_log10"] - work["observed_log10"]
    per_site = (
        work.groupby("River_Name", as_index=False)
        .agg(
            rows=("Sample Number", "size"),
            mae_log10=("absolute_log10_error", "mean"),
            signed_error_log10=("signed_log10_error", "median"),
        )
    )
    absolute = work["absolute_log10_error"].to_numpy(float)
    return (
        {
            "rows": int(len(work)),
            "sites": int(len(per_site)),
            "mean_site_mae_log10": float(per_site["mae_log10"].mean()),
            "median_site_mae_log10": float(per_site["mae_log10"].median()),
            "row_mae_log10": float(absolute.mean()),
            "within_factor_2_fraction": float(np.mean(absolute <= np.log10(2.0))),
            "within_factor_10_fraction": float(np.mean(absolute <= 1.0)),
            "worst_quartile_site_mae_log10": float(
                per_site.nlargest(max(1, int(np.ceil(len(per_site) / 4))), "mae_log10")["mae_log10"].mean()
            ),
        },
        per_site,
    )


def configurations(model_name: str) -> list[dict[str, Any]]:
    if model_name == "ridge":
        return [{"alpha": value} for value in [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]]
    if model_name == "xgboost":
        return [
            {"n_estimators": 300, "max_depth": 3, "learning_rate": 0.03},
            {"n_estimators": 600, "max_depth": 3, "learning_rate": 0.03},
            {"n_estimators": 300, "max_depth": 5, "learning_rate": 0.05},
            {"n_estimators": 600, "max_depth": 5, "learning_rate": 0.05},
            {"n_estimators": 300, "max_depth": 7, "learning_rate": 0.08},
            {"n_estimators": 600, "max_depth": 7, "learning_rate": 0.08},
        ]
    if model_name == "catboost":
        return [
            {"iterations": 300, "depth": 4, "learning_rate": 0.03},
            {"iterations": 600, "depth": 4, "learning_rate": 0.03},
            {"iterations": 300, "depth": 6, "learning_rate": 0.05},
            {"iterations": 600, "depth": 6, "learning_rate": 0.05},
            {"iterations": 300, "depth": 8, "learning_rate": 0.08},
            {"iterations": 600, "depth": 8, "learning_rate": 0.08},
        ]
    raise ValueError(model_name)


def build_model(model_name: str, config: dict[str, Any], seed: int):
    if model_name == "ridge":
        return Pipeline([("scale", StandardScaler()), ("model", Ridge(**config))])
    if model_name == "xgboost":
        return XGBRegressor(
            **config,
            objective="reg:squarederror",
            subsample=0.8,
            colsample_bytree=0.9,
            min_child_weight=1.0,
            reg_lambda=1.0,
            tree_method="hist",
            random_state=seed,
            n_jobs=8,
            verbosity=0,
        )
    if model_name == "catboost":
        return CatBoostRegressor(
            **config,
            loss_function="RMSE",
            l2_leaf_reg=3.0,
            random_strength=1.0,
            random_seed=seed,
            thread_count=8,
            verbose=False,
            allow_writing_files=False,
        )
    raise ValueError(model_name)


def score_predictions(frame: pd.DataFrame, prediction: np.ndarray) -> float:
    evaluation = frame[["Sample Number", "River_Name", "observed_log10"]].copy()
    evaluation["predicted_log10"] = np.asarray(prediction).reshape(-1)
    metrics, _ = site_balanced_metrics(evaluation)
    return float(metrics["mean_site_mae_log10"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--fold-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--outer-folds", default="0,1,2")
    args = parser.parse_args()

    outer_folds = [int(value.strip()) for value in args.outer_folds.split(",") if value.strip()]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    observations = load_observations(args.workbook)
    manifest = pd.read_csv(args.fold_manifest)
    expected_manifest_columns = ["Sample Number", "River_Name", "partition", "development_fold"]
    if list(manifest.columns) != expected_manifest_columns:
        raise ValueError(f"Unexpected fold manifest schema: {list(manifest.columns)!r}")
    frame = observations.merge(manifest, on=["Sample Number", "River_Name"], validate="one_to_one")
    if len(frame) != 8117 or frame["River_Name"].nunique() != 134:
        raise ValueError("Fold manifest does not cover the full audited dataset.")
    development = frame.loc[frame["partition"] == "development"].copy()
    if len(development) != 6307 or development["River_Name"].nunique() != 107:
        raise ValueError("Development partition differs from the frozen version-2 manifest.")
    if set(outer_folds) - {0, 1, 2}:
        raise ValueError("The cheap pilot baseline is restricted to preregistered folds 0,1,2.")
    development["development_fold"] = development["development_fold"].astype(int)
    development["observed_log10"] = np.log10(development["qb_Measured_g_s_m"].to_numpy(float))
    feature_values = np.log10(development[INPUT_COLUMNS].to_numpy(float))
    feature_frame = pd.DataFrame(feature_values, columns=[f"log10_{column}" for column in INPUT_COLUMNS], index=development.index)
    development = pd.concat([development, feature_frame], axis=1)
    feature_columns = list(feature_frame.columns)

    all_trials = []
    all_predictions = []
    all_per_site = []
    run_summaries = []
    total_start = time.perf_counter()
    for outer_fold in outer_folds:
        outer_train = development.loc[development["development_fold"] != outer_fold].copy()
        outer_test = development.loc[development["development_fold"] == outer_fold].copy()
        if set(outer_train["River_Name"]) & set(outer_test["River_Name"]):
            raise RuntimeError(f"Site leakage in outer fold {outer_fold}.")
        inner_folds = sorted(set(outer_train["development_fold"]))
        for model_name in ["ridge", "xgboost", "catboost"]:
            config_trials = []
            for config_index, config in enumerate(configurations(model_name)):
                fold_scores = []
                for inner_fold in inner_folds:
                    inner_train = outer_train.loc[outer_train["development_fold"] != inner_fold]
                    inner_validation = outer_train.loc[outer_train["development_fold"] == inner_fold]
                    model = build_model(model_name, config, seed=MODEL_SEEDS[0])
                    model.fit(inner_train[feature_columns], inner_train["observed_log10"])
                    score = score_predictions(inner_validation, model.predict(inner_validation[feature_columns]))
                    fold_scores.append({"inner_fold": int(inner_fold), "mean_site_mae_log10": score})
                trial = {
                    "outer_fold": outer_fold,
                    "model": model_name,
                    "config_index": config_index,
                    "config": config,
                    "inner_fold_scores": fold_scores,
                    "mean_inner_score": float(np.mean([item["mean_site_mae_log10"] for item in fold_scores])),
                }
                config_trials.append(trial)
                all_trials.append(trial)
            selected = min(config_trials, key=lambda item: (item["mean_inner_score"], item["config_index"]))
            seeds = [MODEL_SEEDS[0]] if model_name == "ridge" else MODEL_SEEDS
            for seed in seeds:
                start = time.perf_counter()
                model = build_model(model_name, selected["config"], seed=seed)
                model.fit(outer_train[feature_columns], outer_train["observed_log10"])
                prediction = np.asarray(model.predict(outer_test[feature_columns]), dtype=float).reshape(-1)
                runtime = time.perf_counter() - start
                prediction_frame = outer_test[["Sample Number", "River_Name", "observed_log10"]].copy()
                prediction_frame.insert(0, "seed", seed)
                prediction_frame.insert(0, "outer_fold", outer_fold)
                prediction_frame.insert(0, "model", model_name)
                prediction_frame["predicted_log10"] = prediction
                metrics, per_site = site_balanced_metrics(prediction_frame)
                summary = {
                    "model": model_name,
                    "outer_fold": outer_fold,
                    "seed": seed,
                    "selected_config_index": selected["config_index"],
                    "selected_config": selected["config"],
                    "inner_selection_score": selected["mean_inner_score"],
                    "runtime_seconds": runtime,
                    "metrics": metrics,
                }
                run_summaries.append(summary)
                all_predictions.append(prediction_frame)
                per_site.insert(0, "seed", seed)
                per_site.insert(0, "outer_fold", outer_fold)
                per_site.insert(0, "model", model_name)
                all_per_site.append(per_site)
                print(json.dumps(summary, sort_keys=True), flush=True)

    aggregate = {}
    for model_name in ["ridge", "xgboost", "catboost"]:
        scores = [
            run["metrics"]["mean_site_mae_log10"]
            for run in run_summaries
            if run["model"] == model_name
        ]
        aggregate[model_name] = {
            "runs": len(scores),
            "mean_site_mae_log10_across_fold_seed_runs": float(np.mean(scores)),
            "median_site_mae_log10_across_fold_seed_runs": float(np.median(scores)),
            "min": float(np.min(scores)),
            "max": float(np.max(scores)),
        }
    strongest = min(
        aggregate,
        key=lambda model_name: aggregate[model_name]["mean_site_mae_log10_across_fold_seed_runs"],
    )
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "version-2 untouched-final manifest; nested site-grouped CV on development only",
        "primary_metric": "mean over sites of within-site MAE in log10(q_s)",
        "outer_folds": outer_folds,
        "inner_folds_per_outer": 4,
        "tuning_configurations_per_model": 6,
        "features": INPUT_COLUMNS,
        "feature_transform": "log10; Ridge scaling fit within each training fold",
        "model_seeds": MODEL_SEEDS,
        "final_partition_rows_scored_or_tuned": 0,
        "runs": run_summaries,
        "aggregate": aggregate,
        "strongest_tabular_baseline": strongest,
        "runtime_seconds_total": time.perf_counter() - total_start,
        "python_version": platform.python_version(),
        "candidate_method_started": False,
    }
    (args.output_dir / "corrected_tabular_metrics.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (args.output_dir / "baseline_selection_ledger.json").write_text(
        json.dumps(
            {
                "created_at_utc": payload["created_at_utc"],
                "selection_rule": "lowest mean inner-fold site-balanced log10 MAE; config-index tie break",
                "candidate_results_available_during_selection": False,
                "trials": all_trials,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    pd.concat(all_predictions, ignore_index=True).to_csv(
        args.output_dir / "corrected_tabular_predictions.csv", index=False
    )
    pd.concat(all_per_site, ignore_index=True).to_csv(
        args.output_dir / "corrected_tabular_per_site_metrics.csv", index=False
    )
    print(json.dumps({"aggregate": aggregate, "strongest_tabular_baseline": strongest}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

