#!/usr/bin/env python3
"""Nested 107-site-only V7 calibration and roughness-trust development."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


INPUT_COLUMNS = ["Width_m", "Slope", "Q_m3_s", "D16_m", "D50_m", "D84_m", "D90_m"]
LOG_INPUT_COLUMNS = [f"log10_{column}" for column in INPUT_COLUMNS]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def append_failure(output_dir: Path, stage: str, error: BaseException) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at_utc": utc_now(),
        "stage": stage,
        "error_type": type(error).__name__,
        "error": str(error),
        "traceback": traceback.format_exc(),
        "silent_fallback_used": False,
        "final_or_validation_partition_accessed": False,
    }
    with (output_dir / "failure_ledger.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    work = frame.copy()
    numeric = INPUT_COLUMNS + ["qb_Measured_g_s_m"]
    values = work[numeric].to_numpy(float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("model inputs and development targets must be finite and positive")
    logs = np.log10(work[INPUT_COLUMNS].to_numpy(float))
    for index, column in enumerate(LOG_INPUT_COLUMNS):
        work[column] = logs[:, index]
    work["observed_log10"] = np.log10(work["qb_Measured_g_s_m"].to_numpy(float))
    return work


def site_weights(frame: pd.DataFrame) -> np.ndarray:
    counts = frame.groupby("River_Name")["Sample Number"].transform("size").to_numpy(float)
    weights = 1.0 / counts
    return weights / weights.mean()


def mean_site_mae(frame: pd.DataFrame, prediction: np.ndarray) -> float:
    if len(frame) != len(prediction):
        raise ValueError("prediction length mismatch")
    error = np.abs(frame["observed_log10"].to_numpy(float) - np.asarray(prediction, float))
    return float(pd.Series(error).groupby(frame["River_Name"].reset_index(drop=True)).mean().mean())


def ridge_model(alpha: float) -> Pipeline:
    return Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=alpha))])


def fit_ridge(
    train: pd.DataFrame, alpha: float, weighting: str
) -> Pipeline:
    model = ridge_model(alpha)
    fit_kwargs: dict[str, Any] = {}
    if weighting == "site_balanced":
        fit_kwargs["ridge__sample_weight"] = site_weights(train)
    elif weighting != "unweighted":
        raise ValueError(f"unknown Ridge weighting: {weighting}")
    return model.fit(train[LOG_INPUT_COLUMNS], train["observed_log10"], **fit_kwargs)


def select_alpha(
    train: pd.DataFrame, grid: list[float], weighting: str
) -> tuple[float, list[dict[str, Any]]]:
    folds = sorted(int(value) for value in train["development_fold"].unique())
    if len(folds) < 2:
        raise ValueError("Ridge alpha selection requires at least two grouped folds")
    trials = []
    for alpha in grid:
        scores = []
        for fold in folds:
            fit = train.loc[train["development_fold"] != fold]
            validation = train.loc[train["development_fold"] == fold]
            if set(fit["River_Name"]) & set(validation["River_Name"]):
                raise RuntimeError("site leakage in Ridge alpha selection")
            model = fit_ridge(fit, alpha, weighting)
            prediction = np.asarray(model.predict(validation[LOG_INPUT_COLUMNS]), dtype=float)
            scores.append(
                {"inner_fold": fold, "mean_site_mae_log10": mean_site_mae(validation, prediction)}
            )
        trials.append(
            {
                "alpha": alpha,
                "mean_inner_score": float(
                    np.mean([record["mean_site_mae_log10"] for record in scores])
                ),
                "scores": scores,
            }
        )
    selected = min(trials, key=lambda record: (record["mean_inner_score"], record["alpha"]))
    return float(selected["alpha"]), trials


def fit_ridge_predict(
    train: pd.DataFrame, test: pd.DataFrame, grid: list[float], weighting: str
) -> tuple[np.ndarray, float, list[dict[str, Any]]]:
    alpha, trials = select_alpha(train, grid, weighting)
    model = fit_ridge(train, alpha, weighting)
    prediction = np.asarray(model.predict(test[LOG_INPUT_COLUMNS]), dtype=float)
    if not np.isfinite(prediction).all():
        raise RuntimeError("Ridge produced non-finite predictions")
    return prediction, alpha, trials


def strict_oof_ridge(
    train: pd.DataFrame, grid: list[float], weighting: str
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    work = train.copy()
    work["strict_oof_ridge"] = np.nan
    records = []
    for fold in sorted(int(value) for value in train["development_fold"].unique()):
        fit = train.loc[train["development_fold"] != fold]
        validation = train.loc[train["development_fold"] == fold]
        if set(fit["River_Name"]) & set(validation["River_Name"]):
            raise RuntimeError("site leakage in calibration OOF generation")
        prediction, alpha, trials = fit_ridge_predict(fit, validation, grid, weighting)
        work.loc[validation.index, "strict_oof_ridge"] = prediction
        records.append({"held_out_fold": fold, "selected_alpha": alpha, "trials": trials})
    if work["strict_oof_ridge"].isna().any():
        raise RuntimeError("strict OOF Ridge coverage is incomplete")
    return work, records


def fit_calibrator(family: str, calibration_train: pd.DataFrame) -> dict[str, Any]:
    x = calibration_train["strict_oof_ridge"].to_numpy(float)
    y = calibration_train["observed_log10"].to_numpy(float)
    weights = site_weights(calibration_train)
    if family == "isotonic":
        model = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(
            x, y, sample_weight=weights
        )
    elif family == "positive_affine":
        model = LinearRegression(positive=True).fit(x[:, None], y, sample_weight=weights)
    else:
        raise ValueError(f"unknown calibrator family: {family}")
    return {
        "family": family,
        "model": model,
        "target_min": float(y.min()),
        "target_max": float(y.max()),
    }


def predict_calibrator(calibrator: dict[str, Any], base_prediction: np.ndarray) -> np.ndarray:
    base = np.asarray(base_prediction, float)
    if calibrator["family"] == "isotonic":
        prediction = np.asarray(calibrator["model"].predict(base), dtype=float)
    elif calibrator["family"] == "positive_affine":
        prediction = np.asarray(calibrator["model"].predict(base[:, None]), dtype=float)
        prediction = np.clip(prediction, calibrator["target_min"], calibrator["target_max"])
    else:
        raise ValueError(f"unknown fitted calibrator family: {calibrator['family']}")
    if not np.isfinite(prediction).all():
        raise RuntimeError("calibrator produced non-finite predictions")
    return prediction


def curve_roughness_gate(
    frame: pd.DataFrame, base_prediction: np.ndarray, k: float
) -> tuple[np.ndarray, dict[str, float]]:
    work = frame.reset_index(drop=True).copy()
    base = np.asarray(base_prediction, float)
    if len(work) != len(base):
        raise ValueError("roughness-gate prediction length mismatch")
    output = np.full(len(work), np.nan)
    fractions = []
    for _, indices in work.groupby("River_Name").groups.items():
        positions = np.asarray(list(indices), dtype=int)
        site = work.iloc[positions].copy()
        site["_position"] = positions
        ordered = site.sort_values(["Q_m3_s", "Sample Number"])["_position"].to_numpy(int)
        differences = np.diff(base[ordered])
        fraction = float(np.mean(differences < -1e-12)) if len(differences) else 0.0
        output[positions] = float(np.exp(-k * fraction))
        fractions.append(fraction)
    if not np.isfinite(output).all():
        raise RuntimeError("roughness gate coverage is incomplete")
    return output, {
        "site_mean_violation_fraction": float(np.mean(fractions)),
        "site_max_violation_fraction": float(np.max(fractions)),
        "gate_mean": float(output.mean()),
        "gate_min": float(output.min()),
        "gate_max": float(output.max()),
    }


def curve_project(frame: pd.DataFrame, prediction: np.ndarray) -> np.ndarray:
    work = frame.reset_index(drop=True).copy()
    values = np.asarray(prediction, float)
    output = np.full(len(work), np.nan)
    for _, indices in work.groupby("River_Name").groups.items():
        positions = np.asarray(list(indices), dtype=int)
        site = work.iloc[positions].copy()
        site["_position"] = positions
        ordered = site.sort_values(["Q_m3_s", "Sample Number"])["_position"].to_numpy(int)
        output[ordered] = IsotonicRegression(
            increasing=True, out_of_bounds="clip"
        ).fit_transform(
            np.log10(work.iloc[ordered]["Q_m3_s"].to_numpy(float)), values[ordered]
        )
    if not np.isfinite(output).all():
        raise RuntimeError("curve projection coverage is incomplete")
    return output


def apply_config(
    frame: pd.DataFrame,
    base_prediction: np.ndarray,
    calibrated_prediction: np.ndarray,
    config: dict[str, Any],
) -> dict[str, Any]:
    base = np.asarray(base_prediction, float)
    calibrated = np.asarray(calibrated_prediction, float)
    gate, gate_record = curve_roughness_gate(frame, base, float(config["roughness_gate_k"]))
    raw = base + float(config["calibration_weight"]) * gate * (calibrated - base)
    hard_projected = curve_project(frame, raw)
    strength = float(config["projection_strength"])
    prediction = raw + strength * (hard_projected - raw)
    if not np.isfinite(prediction).all():
        raise RuntimeError("configured V7 prediction is non-finite")
    return {
        "prediction": prediction,
        "raw_prediction": raw,
        "hard_projected_prediction": hard_projected,
        "gate": gate,
        "gate_record": gate_record,
    }


def config_grid(protocol: dict[str, Any]) -> list[dict[str, Any]]:
    baseline = protocol["strong_baseline_search"]
    candidate = protocol["candidate_search"]
    records = []
    for index, values in enumerate(
        itertools.product(
            baseline["row_weightings"],
            candidate["calibrator_families"],
            candidate["calibration_weights"],
            candidate["roughness_gate_k"],
            candidate["soft_projection_strengths"],
        )
    ):
        weighting, family, calibration_weight, roughness_k, projection_strength = values
        records.append(
            {
                "config_index": index,
                "ridge_weighting": weighting,
                "calibrator_family": family,
                "calibration_weight": float(calibration_weight),
                "roughness_gate_k": float(roughness_k),
                "projection_strength": float(projection_strength),
            }
        )
    expected = int(candidate["config_count"])
    if len(records) != expected:
        raise RuntimeError(f"config grid mismatch: {len(records)} != {expected}")
    return records


def build_fold_cache(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    grid: list[float],
    weighting: str,
    calibrator_families: list[str],
) -> dict[str, Any]:
    if set(train["River_Name"]) & set(validation["River_Name"]):
        raise RuntimeError("site leakage in fold cache")
    calibration_train, calibration_records = strict_oof_ridge(train, grid, weighting)
    base_prediction, selected_alpha, alpha_trials = fit_ridge_predict(
        train, validation, grid, weighting
    )
    calibrated = {}
    calibrator_records = {}
    for family in calibrator_families:
        calibrator = fit_calibrator(family, calibration_train)
        calibrated[family] = predict_calibrator(calibrator, base_prediction)
        record: dict[str, Any] = {
            "family": family,
            "target_min": calibrator["target_min"],
            "target_max": calibrator["target_max"],
        }
        if family == "isotonic":
            record["threshold_count"] = int(len(calibrator["model"].X_thresholds_))
        else:
            record["coefficient"] = float(calibrator["model"].coef_[0])
            record["intercept"] = float(calibrator["model"].intercept_)
        calibrator_records[family] = record
    return {
        "frame": validation.reset_index(drop=True),
        "base_prediction": base_prediction,
        "calibrated_predictions": calibrated,
        "selected_alpha": selected_alpha,
        "alpha_trials": alpha_trials,
        "calibration_oof_records": calibration_records,
        "calibrator_records": calibrator_records,
        "train_rows": int(len(train)),
        "train_sites": int(train["River_Name"].nunique()),
        "validation_rows": int(len(validation)),
        "validation_sites": int(validation["River_Name"].nunique()),
    }


def score_baseline_records(records: list[dict[str, Any]]) -> float:
    frames = []
    for record in records:
        frame = record["frame"][["Sample Number", "River_Name", "observed_log10"]].copy()
        frame["prediction"] = record["base_prediction"]
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)
    return mean_site_mae(combined, combined["prediction"].to_numpy(float))


def score_config_records(
    records: list[dict[str, Any]], config: dict[str, Any]
) -> tuple[float, pd.DataFrame]:
    frames = []
    for record in records:
        family = config["calibrator_family"]
        applied = apply_config(
            record["frame"],
            record["base_prediction"],
            record["calibrated_predictions"][family],
            config,
        )
        frame = record["frame"][["Sample Number", "River_Name", "observed_log10"]].copy()
        frame["prediction"] = applied["prediction"]
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)
    return mean_site_mae(combined, combined["prediction"].to_numpy(float)), combined


def aggregate_metrics(frame: pd.DataFrame, column: str) -> tuple[dict[str, Any], pd.DataFrame]:
    work = frame[["Sample Number", "River_Name", "observed_log10", column]].copy()
    work["absolute_error"] = np.abs(work[column] - work["observed_log10"])
    work["signed_error"] = work[column] - work["observed_log10"]
    sites = work.groupby("River_Name", as_index=False).agg(
        rows=("Sample Number", "size"),
        mae_log10=("absolute_error", "mean"),
        rmse_log10=("signed_error", lambda values: float(np.sqrt(np.mean(np.square(values))))),
        median_signed_error_log10=("signed_error", "median"),
    )
    worst_n = max(1, int(np.ceil(len(sites) / 4)))
    return {
        "rows": int(len(work)),
        "sites": int(len(sites)),
        "mean_site_mae_log10": float(sites["mae_log10"].mean()),
        "median_site_mae_log10": float(sites["mae_log10"].median()),
        "row_mae_log10": float(work["absolute_error"].mean()),
        "row_rmse_log10": float(np.sqrt(np.mean(np.square(work["signed_error"])))),
        "worst_quartile_site_mae_log10": float(
            sites.nlargest(worst_n, "mae_log10")["mae_log10"].mean()
        ),
    }, sites


def paired_statistics(
    values: np.ndarray, seed: int, bootstrap_count: int, permutation_count: int
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    bootstrap = np.empty(bootstrap_count)
    for start in range(0, bootstrap_count, 1000):
        stop = min(start + 1000, bootstrap_count)
        indices = rng.integers(0, len(values), size=(stop - start, len(values)))
        bootstrap[start:stop] = values[indices].mean(axis=1)
    exceed = 0
    for start in range(0, permutation_count, 1000):
        stop = min(start + 1000, permutation_count)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(stop - start, len(values)))
        exceed += int(np.sum(np.abs((signs * values).mean(axis=1)) >= abs(values.mean())))
    return {
        "sites": int(len(values)),
        "mean_improvement": float(values.mean()),
        "median_improvement": float(np.median(values)),
        "improved_site_count": int(np.sum(values > 0)),
        "improved_site_fraction": float(np.mean(values > 0)),
        "bootstrap_ci95": [
            float(np.quantile(bootstrap, 0.025)),
            float(np.quantile(bootstrap, 0.975)),
        ],
        "sign_flip_two_sided_p": float((exceed + 1) / (permutation_count + 1)),
        "bootstrap_resamples": bootstrap_count,
        "sign_flip_permutations": permutation_count,
    }


def projection_summary(frame: pd.DataFrame) -> dict[str, Any]:
    adjustment = np.abs(frame["candidate_prediction"] - frame["candidate_raw_prediction"])
    violations = 0
    comparisons = 0
    for _, site in frame.groupby("River_Name"):
        ordered = site.sort_values(["Q_m3_s", "Sample Number"])
        differences = np.diff(ordered["candidate_prediction"].to_numpy(float))
        violations += int(np.sum(differences < -1e-12))
        comparisons += len(differences)
    return {
        "comparisons": comparisons,
        "monotonicity_violations": violations,
        "mean_absolute_adjustment_from_raw": float(adjustment.mean()),
        "maximum_absolute_adjustment_from_raw": float(adjustment.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--development-csv", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--v2-predictions", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stage = "input_integrity"
    try:
        protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
        if protocol["candidate_id"] != "BLT-SITE-NESTED-CALIBRATION-ROUGHNESS-TRUST-07":
            raise ValueError("unexpected V7 candidate ID")
        if sha256(args.development_csv) != protocol["data"]["development_only_csv_sha256"]:
            raise ValueError("development-only CSV hash mismatch")
        if sha256(args.v2_predictions) != protocol["data"]["v2_predictions_sha256"]:
            raise ValueError("V2 prediction hash mismatch")
        development = add_features(pd.read_csv(args.development_csv))
        development["development_fold"] = development["development_fold"].astype(int)
        if len(development) != 6307 or development["River_Name"].nunique() != 107:
            raise ValueError("development population mismatch")
        folds = [int(value) for value in protocol["data"]["development_outer_folds"]]
        if sorted(development["development_fold"].unique()) != folds:
            raise ValueError("development fold set mismatch")
        configs = config_grid(protocol)
        grid = [float(value) for value in protocol["strong_baseline_search"]["ridge_alpha_grid"]]
        weightings = list(protocol["strong_baseline_search"]["row_weightings"])
        families = list(protocol["candidate_search"]["calibrator_families"])

        stage = "nested_outer_development"
        prediction_frames = []
        outer_records = []
        outer_caches_by_weighting: dict[str, list[dict[str, Any]]] = {
            weighting: [] for weighting in weightings
        }
        for outer_fold in folds:
            outer_train = development.loc[development["development_fold"] != outer_fold].copy()
            outer_test = development.loc[development["development_fold"] == outer_fold].copy()
            if set(outer_train["River_Name"]) & set(outer_test["River_Name"]):
                raise RuntimeError("site leakage in outer development split")

            inner_caches: dict[str, list[dict[str, Any]]] = {weighting: [] for weighting in weightings}
            for weighting in weightings:
                for inner_fold in sorted(int(value) for value in outer_train["development_fold"].unique()):
                    inner_train = outer_train.loc[
                        outer_train["development_fold"] != inner_fold
                    ].copy()
                    inner_validation = outer_train.loc[
                        outer_train["development_fold"] == inner_fold
                    ].copy()
                    inner_caches[weighting].append(
                        build_fold_cache(inner_train, inner_validation, grid, weighting, families)
                    )

            baseline_scores = [
                {
                    "ridge_weighting": weighting,
                    "mean_inner_score": score_baseline_records(inner_caches[weighting]),
                }
                for weighting in weightings
            ]
            selected_baseline = min(
                baseline_scores,
                key=lambda record: (
                    record["mean_inner_score"],
                    weightings.index(record["ridge_weighting"]),
                ),
            )

            config_scores = []
            for config in configs:
                score, _ = score_config_records(inner_caches[config["ridge_weighting"]], config)
                config_scores.append({**config, "mean_inner_score": score})
            selected_config = min(
                config_scores,
                key=lambda record: (record["mean_inner_score"], record["config_index"]),
            )

            outer_caches = {}
            for weighting in weightings:
                outer_caches[weighting] = build_fold_cache(
                    outer_train, outer_test, grid, weighting, families
                )
                outer_caches_by_weighting[weighting].append(outer_caches[weighting])

            baseline_cache = outer_caches[selected_baseline["ridge_weighting"]]
            candidate_cache = outer_caches[selected_config["ridge_weighting"]]
            applied = apply_config(
                candidate_cache["frame"],
                candidate_cache["base_prediction"],
                candidate_cache["calibrated_predictions"][selected_config["calibrator_family"]],
                selected_config,
            )
            unweighted_cache = outer_caches["unweighted"]
            output = outer_test[
                ["Sample Number", "River_Name", "development_fold", "observed_log10", "Q_m3_s"]
            ].copy().reset_index(drop=True)
            output = output.rename(columns={"development_fold": "outer_fold"})
            output["base_unweighted_ridge"] = unweighted_cache["base_prediction"]
            output["baseline_nested_selected_ridge"] = baseline_cache["base_prediction"]
            output["candidate_base_prediction"] = candidate_cache["base_prediction"]
            output["candidate_calibrated_prediction"] = candidate_cache["calibrated_predictions"][
                selected_config["calibrator_family"]
            ]
            output["candidate_roughness_gate"] = applied["gate"]
            output["candidate_raw_prediction"] = applied["raw_prediction"]
            output["candidate_hard_projected_prediction"] = applied[
                "hard_projected_prediction"
            ]
            output["candidate_prediction"] = applied["prediction"]
            output["selected_config_index"] = int(selected_config["config_index"])
            prediction_frames.append(output)
            outer_records.append(
                {
                    "outer_fold": outer_fold,
                    "train_rows": int(len(outer_train)),
                    "train_sites": int(outer_train["River_Name"].nunique()),
                    "test_rows": int(len(outer_test)),
                    "test_sites": int(outer_test["River_Name"].nunique()),
                    "baseline_inner_scores": baseline_scores,
                    "selected_baseline": selected_baseline,
                    "selected_config": selected_config,
                    "top_ten_config_scores": sorted(
                        config_scores,
                        key=lambda record: (record["mean_inner_score"], record["config_index"]),
                    )[:10],
                    "baseline_selected_alpha": baseline_cache["selected_alpha"],
                    "candidate_selected_alpha": candidate_cache["selected_alpha"],
                    "candidate_calibrator": candidate_cache["calibrator_records"][
                        selected_config["calibrator_family"]
                    ],
                    "roughness_gate": applied["gate_record"],
                    "outer_baseline_mean_site_mae_log10": mean_site_mae(
                        output, output["baseline_nested_selected_ridge"].to_numpy(float)
                    ),
                    "outer_candidate_mean_site_mae_log10": mean_site_mae(
                        output, output["candidate_prediction"].to_numpy(float)
                    ),
                }
            )
            print(
                json.dumps(
                    {
                        "outer_fold_completed": outer_fold,
                        "selected_baseline": selected_baseline,
                        "selected_config": {
                            key: selected_config[key]
                            for key in [
                                "config_index",
                                "ridge_weighting",
                                "calibrator_family",
                                "calibration_weight",
                                "roughness_gate_k",
                                "projection_strength",
                                "mean_inner_score",
                            ]
                        },
                        "outer_base": outer_records[-1][
                            "outer_baseline_mean_site_mae_log10"
                        ],
                        "outer_candidate": outer_records[-1][
                            "outer_candidate_mean_site_mae_log10"
                        ],
                    },
                    sort_keys=True,
                ),
                flush=True,
            )

        predictions = pd.concat(prediction_frames, ignore_index=True).sort_values("Sample Number")
        if len(predictions) != 6307 or predictions["River_Name"].nunique() != 107:
            raise RuntimeError("nested outer prediction coverage mismatch")

        stage = "ridge_reproduction"
        v2 = pd.read_csv(args.v2_predictions)[
            ["Sample Number", "River_Name", "outer_fold", "tabular_unweighted_ridge"]
        ]
        reproduced = predictions.merge(
            v2, on=["Sample Number", "River_Name", "outer_fold"], validate="one_to_one"
        )
        reproduction_difference = float(
            np.max(
                np.abs(
                    reproduced["base_unweighted_ridge"]
                    - reproduced["tabular_unweighted_ridge"]
                )
            )
        )

        stage = "global_development_selection"
        global_config_scores = []
        for config in configs:
            score, _ = score_config_records(
                outer_caches_by_weighting[config["ridge_weighting"]], config
            )
            global_config_scores.append({**config, "development_oof_score": score})
        global_selected_config = min(
            global_config_scores,
            key=lambda record: (record["development_oof_score"], record["config_index"]),
        )
        global_score, global_prediction = score_config_records(
            outer_caches_by_weighting[global_selected_config["ridge_weighting"]],
            global_selected_config,
        )
        global_prediction = global_prediction.rename(
            columns={"prediction": "global_selected_config_oof_postselection"}
        )
        predictions = predictions.merge(
            global_prediction[
                ["Sample Number", "River_Name", "global_selected_config_oof_postselection"]
            ],
            on=["Sample Number", "River_Name"],
            validate="one_to_one",
        )

        stage = "development_metrics"
        base_metrics, base_sites = aggregate_metrics(
            predictions, "baseline_nested_selected_ridge"
        )
        candidate_metrics, candidate_sites = aggregate_metrics(
            predictions, "candidate_prediction"
        )
        paired = base_sites.merge(candidate_sites, on="River_Name", suffixes=("_base", "_candidate"))
        improvement = (paired["mae_log10_base"] - paired["mae_log10_candidate"]).to_numpy(float)
        statistics = protocol["statistics"]
        paired_stats = paired_statistics(
            improvement,
            int(statistics["random_seed"]),
            int(statistics["bootstrap_resamples"]),
            int(statistics["sign_flip_permutations"]),
        )
        relative_improvement = float(
            (base_metrics["mean_site_mae_log10"] - candidate_metrics["mean_site_mae_log10"])
            / base_metrics["mean_site_mae_log10"]
        )
        worst_quartile_relative_degradation = float(
            (
                candidate_metrics["worst_quartile_site_mae_log10"]
                - base_metrics["worst_quartile_site_mae_log10"]
            )
            / base_metrics["worst_quartile_site_mae_log10"]
        )
        gates = protocol["development_gates_before_single_27_site_evaluation"]
        gate_results = {
            "relative_improvement": relative_improvement
            >= float(gates["relative_improvement_minimum"]),
            "bootstrap_ci": paired_stats["bootstrap_ci95"][0] > 0,
            "sign_flip_p": paired_stats["sign_flip_two_sided_p"]
            < float(gates["two_sided_sign_flip_p_strictly_below"]),
            "improved_site_fraction": paired_stats["improved_site_fraction"]
            >= float(gates["improved_site_fraction_minimum"]),
            "worst_quartile": worst_quartile_relative_degradation
            <= float(gates["worst_quartile_relative_degradation_maximum"]),
            "ridge_reproduction": reproduction_difference
            <= float(
                gates["unweighted_ridge_reproduction_maximum_absolute_difference"]
            ),
        }
        all_pass = bool(all(gate_results.values()))
        protocol_hash = sha256(args.protocol)
        code_hash = sha256(Path(__file__))
        metrics = {
            "created_at_utc": utc_now(),
            "candidate_id": protocol["candidate_id"],
            "phase": protocol["phase"],
            "protocol_sha256": protocol_hash,
            "code_sha256": code_hash,
            "development_evidence_is_confirmatory": False,
            "post_v6_failure_diagnostic_informed_search": True,
            "final_or_validation_targets_used": False,
            "development_rows": 6307,
            "development_sites": 107,
            "config_count": len(configs),
            "base_metrics": base_metrics,
            "candidate_metrics": candidate_metrics,
            "relative_improvement": relative_improvement,
            "paired_site_statistics": paired_stats,
            "worst_quartile_relative_degradation": worst_quartile_relative_degradation,
            "projection": projection_summary(predictions),
            "unweighted_ridge_reproduction_max_absolute_difference": reproduction_difference,
            "gate_results": gate_results,
            "all_development_gates_pass": all_pass,
            "single_27_site_evaluation_allowed": all_pass,
            "global_selected_config": global_selected_config,
            "global_selected_config_oof_postselection_score": global_score,
            "global_selected_config_score_is_unbiased": False,
            "nested_selection_score_is_primary": True,
            "claim_status": (
                "v7_frozen_single_post_v6_27_site_evaluation_pending"
                if all_pass
                else "v7_development_negative_or_inconclusive"
            ),
        }
        search_ledger = {
            "candidate_id": protocol["candidate_id"],
            "protocol_sha256": protocol_hash,
            "code_sha256": code_hash,
            "config_grid": configs,
            "outer_records": outer_records,
            "global_config_scores": global_config_scores,
            "global_selected_config": global_selected_config,
            "selection_used_only_107_development_sites": True,
            "final_or_validation_partition_accessed": False,
        }
        predictions.to_csv(args.output_dir / "predictions.csv", index=False)
        paired.to_csv(args.output_dir / "per_group_metrics.csv", index=False)
        write_json(args.output_dir / "metrics.json", metrics)
        write_json(args.output_dir / "search_ledger.json", search_ledger)
        write_json(
            args.output_dir / "sota_comparison.json",
            {
                "candidate": protocol["candidate_id"],
                "baseline": protocol["strong_baseline_search"]["name"],
                "same_protocol": True,
                "development_only": True,
                "final_or_validation_targets_used": False,
                "baseline_primary": base_metrics["mean_site_mae_log10"],
                "candidate_primary": candidate_metrics["mean_site_mae_log10"],
                "relative_improvement": relative_improvement,
                "all_development_gates_pass": all_pass,
                "protocol_sha256": protocol_hash,
            },
        )
        if all_pass:
            write_json(
                args.output_dir / "frozen_v7_candidate.json",
                {
                    "candidate_id": protocol["candidate_id"],
                    "protocol_sha256": protocol_hash,
                    "development_code_sha256": code_hash,
                    "global_selected_config": global_selected_config,
                    "single_27_site_evaluation_maximum": 1,
                    "method_revision_after_evaluation": False,
                    "evaluation_status": (
                        "single frozen post-V6 evaluation on a previously exposed "
                        "27-site partition"
                    ),
                },
            )
        print(
            json.dumps(
                {
                    key: metrics[key]
                    for key in [
                        "candidate_id",
                        "protocol_sha256",
                        "code_sha256",
                        "base_metrics",
                        "candidate_metrics",
                        "relative_improvement",
                        "paired_site_statistics",
                        "worst_quartile_relative_degradation",
                        "projection",
                        "unweighted_ridge_reproduction_max_absolute_difference",
                        "gate_results",
                        "all_development_gates_pass",
                        "single_27_site_evaluation_allowed",
                        "global_selected_config",
                        "claim_status",
                    ]
                },
                indent=2,
                sort_keys=True,
            )
        )
    except Exception as error:
        append_failure(args.output_dir, stage, error)
        raise


if __name__ == "__main__":
    main()
