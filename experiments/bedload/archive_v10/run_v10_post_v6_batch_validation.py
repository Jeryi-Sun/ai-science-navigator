#!/usr/bin/env python3
"""Score three 107-site-frozen candidates in one post-V6 27-site batch."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


INPUT_COLUMNS = ["Width_m", "Slope", "Q_m3_s", "D16_m", "D50_m", "D84_m", "D90_m"]
LOG_INPUT_COLUMNS = [f"log10_{column}" for column in INPUT_COLUMNS]
STATIC_COLUMNS = ["Width_m", "Slope", "D16_m", "D50_m", "D84_m", "D90_m"]
DESCRIPTOR_COLUMNS = [
    *[f"log10_{column}_median" for column in STATIC_COLUMNS],
    "log10_Q_min",
    "log10_Q_median",
    "log10_Q_max",
    "log10_Q_span",
    "log10_unit_Q_median",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def append_failure(output_dir: Path, stage: str, error: BaseException, batch_opened: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at_utc": utc_now(),
        "stage": stage,
        "error_type": type(error).__name__,
        "error": str(error),
        "traceback": traceback.format_exc(),
        "silent_fallback_used": False,
        "post_v6_batch_opened": batch_opened,
        "rerun_allowed": not batch_opened,
    }
    with (output_dir / "failure_ledger.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def atomically_open_batch_once(ledger_path: Path, payload: dict[str, Any]) -> None:
    if ledger_path.exists():
        existing = json.loads(ledger_path.read_text(encoding="utf-8"))
        raise RuntimeError(
            "batch-open ledger already exists; rerun prohibited: "
            f"count={existing.get('post_v6_batch_open_count')}"
        )
    temporary = ledger_path.with_suffix(".tmp")
    if temporary.exists():
        raise RuntimeError("stale temporary batch-open ledger exists")
    write_json(temporary, {"post_v6_batch_open_count": 1, **payload})
    os.replace(temporary, ledger_path)


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    work = frame.copy()
    numeric = INPUT_COLUMNS + ["qb_Measured_g_s_m"]
    values = work[numeric].to_numpy(float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("model inputs and targets must be finite and positive")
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
    error = np.abs(frame["observed_log10"].to_numpy(float) - np.asarray(prediction, float))
    grouped = pd.Series(error, index=frame.index).groupby(frame["River_Name"]).mean()
    return float(grouped.mean())


def ridge_model(alpha: float) -> Pipeline:
    return Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=alpha))])


def fit_ridge(train: pd.DataFrame, alpha: float) -> Pipeline:
    return ridge_model(alpha).fit(train[LOG_INPUT_COLUMNS], train["observed_log10"])


def select_alpha(train: pd.DataFrame, grid: list[float]) -> tuple[float, list[dict[str, Any]]]:
    folds = sorted(int(value) for value in train["development_fold"].unique())
    if len(folds) < 2:
        raise ValueError("Ridge alpha selection requires at least two site-grouped folds")
    trials = []
    for alpha in grid:
        scores = []
        for fold in folds:
            fit = train.loc[train["development_fold"] != fold]
            validation = train.loc[train["development_fold"] == fold]
            if set(fit["River_Name"]) & set(validation["River_Name"]):
                raise RuntimeError("site leakage in Ridge alpha selection")
            prediction = fit_ridge(fit, alpha).predict(validation[LOG_INPUT_COLUMNS])
            scores.append(
                {"inner_fold": fold, "mean_site_mae_log10": mean_site_mae(validation, prediction)}
            )
        trials.append(
            {
                "alpha": float(alpha),
                "mean_inner_score": float(np.mean([item["mean_site_mae_log10"] for item in scores])),
                "scores": scores,
            }
        )
    selected = min(trials, key=lambda item: (item["mean_inner_score"], item["alpha"]))
    return float(selected["alpha"]), trials


def strict_oof_ridge(
    development: pd.DataFrame, grid: list[float]
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    work = development.copy()
    work["strict_oof_ridge"] = np.nan
    records = []
    for fold in sorted(int(value) for value in development["development_fold"].unique()):
        fit = development.loc[development["development_fold"] != fold]
        validation = development.loc[development["development_fold"] == fold]
        if set(fit["River_Name"]) & set(validation["River_Name"]):
            raise RuntimeError("site leakage in strict OOF Ridge generation")
        alpha, trials = select_alpha(fit, grid)
        prediction = fit_ridge(fit, alpha).predict(validation[LOG_INPUT_COLUMNS])
        work.loc[validation.index, "strict_oof_ridge"] = prediction
        records.append({"held_out_fold": fold, "selected_alpha": alpha, "trials": trials})
    if work["strict_oof_ridge"].isna().any():
        raise RuntimeError("strict OOF Ridge coverage is incomplete")
    return work, records


def project_curves(frame: pd.DataFrame, prediction: np.ndarray) -> np.ndarray:
    work = frame.reset_index(drop=True)
    values = np.asarray(prediction, float)
    output = np.full(len(work), np.nan)
    for _, indices in work.groupby("River_Name").groups.items():
        positions = np.asarray(list(indices), dtype=int)
        site = work.iloc[positions].copy()
        site["_position"] = positions
        ordered = site.sort_values(["Q_m3_s", "Sample Number"])["_position"].to_numpy(int)
        output[ordered] = IsotonicRegression(increasing=True, out_of_bounds="clip").fit_transform(
            np.log10(work.iloc[ordered]["Q_m3_s"].to_numpy(float)), values[ordered]
        )
    if not np.isfinite(output).all():
        raise RuntimeError("curve projection coverage is incomplete")
    return output


def site_descriptors(frame: pd.DataFrame) -> pd.DataFrame:
    records = []
    for site_name, site in frame.groupby("River_Name"):
        q = np.log10(site["Q_m3_s"].to_numpy(float))
        width = np.log10(site["Width_m"].to_numpy(float))
        record: dict[str, Any] = {"River_Name": site_name}
        for column in STATIC_COLUMNS:
            record[f"log10_{column}_median"] = float(np.median(np.log10(site[column])))
        record.update(
            {
                "log10_Q_min": float(q.min()),
                "log10_Q_median": float(np.median(q)),
                "log10_Q_max": float(q.max()),
                "log10_Q_span": float(q.max() - q.min()),
                "log10_unit_Q_median": float(np.median(q - width)),
            }
        )
        records.append(record)
    output = pd.DataFrame(records).sort_values("River_Name").reset_index(drop=True)
    if not np.isfinite(output[DESCRIPTOR_COLUMNS].to_numpy(float)).all():
        raise RuntimeError("site descriptor contains non-finite values")
    return output


def train_models(
    development: pd.DataFrame, protocol: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    grid = [float(value) for value in protocol["baseline"]["alpha_grid"]]
    calibration_train, oof_records = strict_oof_ridge(development, grid)
    x = calibration_train["strict_oof_ridge"].to_numpy(float)
    y = calibration_train["observed_log10"].to_numpy(float)
    weights = site_weights(calibration_train)

    alpha, alpha_trials = select_alpha(development, grid)
    base_model = fit_ridge(development, alpha)
    v7_model = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(
        x, y, sample_weight=weights
    )

    v8_config = protocol["candidates"][1]["config"]
    v8_model = HistGradientBoostingRegressor(
        loss=v8_config["loss"],
        monotonic_cst=v8_config["monotonic_cst"],
        learning_rate=float(v8_config["learning_rate"]),
        max_iter=int(v8_config["max_iter"]),
        random_state=int(v8_config["random_state"]),
        max_leaf_nodes=int(v8_config["max_leaf_nodes"]),
        min_samples_leaf=int(v8_config["min_samples_leaf"]),
        l2_regularization=float(v8_config["l2_regularization"]),
    ).fit(x[:, None], y, sample_weight=weights)

    v9_config = protocol["candidates"][2]["config"]
    descriptors = site_descriptors(development)
    scaler = StandardScaler().fit(descriptors[DESCRIPTOR_COLUMNS])
    clusterer = KMeans(
        n_clusters=int(v9_config["cluster_count"]),
        random_state=int(v9_config["kmeans_random_state"]),
        n_init=int(v9_config["kmeans_n_init"]),
    ).fit(scaler.transform(descriptors[DESCRIPTOR_COLUMNS]))
    descriptors["regime"] = clusterer.labels_
    counts = descriptors["regime"].value_counts().sort_index()
    if len(counts) != int(v9_config["cluster_count"]) or counts.min() < int(
        v9_config["minimum_training_sites_per_regime"]
    ):
        raise RuntimeError(f"invalid all-development V9b regime sizes: {counts.to_dict()}")
    labeled = calibration_train.merge(
        descriptors[["River_Name", "regime"]], on="River_Name", validate="many_to_one"
    )
    global_model = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(
        labeled["strict_oof_ridge"], labeled["observed_log10"], sample_weight=site_weights(labeled)
    )
    regime_models = {}
    regime_records = []
    for regime in range(int(v9_config["cluster_count"])):
        subset = labeled.loc[labeled["regime"] == regime]
        model = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(
            subset["strict_oof_ridge"],
            subset["observed_log10"],
            sample_weight=site_weights(subset),
        )
        regime_models[regime] = model
        regime_records.append(
            {
                "regime": regime,
                "training_sites": int(subset["River_Name"].nunique()),
                "training_rows": int(len(subset)),
                "threshold_count": int(len(model.X_thresholds_)),
            }
        )
    models = {
        "base": base_model,
        "v7": v7_model,
        "v8": v8_model,
        "v9": {
            "scaler": scaler,
            "clusterer": clusterer,
            "global_model": global_model,
            "regime_models": regime_models,
        },
    }
    records = {
        "selected_final_ridge_alpha": alpha,
        "selected_final_ridge_alpha_trials": alpha_trials,
        "calibration_oof_records": oof_records,
        "v7_threshold_count": int(len(v7_model.X_thresholds_)),
        "v9_training_site_counts": {str(key): int(value) for key, value in counts.items()},
        "v9_regime_records": regime_records,
    }
    return models, records


def load_evaluation_rows(workbook: Path, fold_manifest: Path) -> pd.DataFrame:
    frame = pd.read_excel(workbook, sheet_name="Observational Data", usecols="A:K")
    frame = frame.rename(columns={frame.columns[0]: "Sample Number"})
    expected = [
        "Sample Number",
        "ID",
        "River_Name",
        "Width_m",
        "Slope",
        "Q_m3_s",
        "D16_m",
        "D50_m",
        "D84_m",
        "D90_m",
        "qb_Measured_g_s_m",
    ]
    if list(frame.columns) != expected:
        raise ValueError(f"unexpected workbook schema: {list(frame.columns)}")
    frame["Sample Number"] = frame["Sample Number"].astype(int)
    manifest = pd.read_csv(fold_manifest)
    evaluation_manifest = manifest.loc[manifest["partition"] == "final"].copy()
    evaluation = frame.merge(
        evaluation_manifest, on=["Sample Number", "River_Name"], validate="one_to_one"
    ).sort_values("Sample Number").reset_index(drop=True)
    if len(evaluation) != 1810 or evaluation["River_Name"].nunique() != 27:
        raise ValueError("27-site evaluation population mismatch")
    if evaluation["development_fold"].notna().any():
        raise ValueError("evaluation rows unexpectedly contain development fold labels")
    return evaluation


def apply_candidates(
    evaluation: pd.DataFrame, models: dict[str, Any], protocol: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    frame = evaluation.copy()
    base = np.asarray(models["base"].predict(frame[LOG_INPUT_COLUMNS]), float)
    frame["base_unweighted_ridge"] = base

    v7_config = protocol["candidates"][0]["config"]
    v7_calibrated = np.asarray(models["v7"].predict(base), float)
    v7_raw = base + float(v7_config["calibration_weight"]) * (v7_calibrated - base)
    v7_hard = project_curves(frame, v7_raw)
    frame["v7_raw_prediction"] = v7_raw
    frame["v7_prediction"] = v7_raw + float(v7_config["projection_strength"]) * (v7_hard - v7_raw)

    v8_config = protocol["candidates"][1]["config"]
    v8_calibrated = np.asarray(models["v8"].predict(base[:, None]), float)
    v8_raw = base + float(v8_config["calibration_weight"]) * (v8_calibrated - base)
    v8_hard = project_curves(frame, v8_raw)
    frame["v8_raw_prediction"] = v8_raw
    frame["v8_prediction"] = v8_raw + float(v8_config["projection_strength"]) * (v8_hard - v8_raw)

    v9_config = protocol["candidates"][2]["config"]
    descriptors = site_descriptors(frame)
    v9_bundle = models["v9"]
    descriptors["regime"] = v9_bundle["clusterer"].predict(
        v9_bundle["scaler"].transform(descriptors[DESCRIPTOR_COLUMNS])
    )
    regime_by_site = descriptors.set_index("River_Name")["regime"].to_dict()
    row_regimes = frame["River_Name"].map(regime_by_site).to_numpy(int)
    v9_global = np.asarray(v9_bundle["global_model"].predict(base), float)
    v9_regime = np.full(len(frame), np.nan)
    for regime, model in v9_bundle["regime_models"].items():
        mask = row_regimes == regime
        if mask.any():
            v9_regime[mask] = model.predict(base[mask])
    if not np.isfinite(v9_regime).all():
        raise RuntimeError("V9b regime prediction coverage is incomplete")
    blend = float(v9_config["regime_calibration_blend"])
    v9_calibrated = v9_global + blend * (v9_regime - v9_global)
    v9_raw = base + float(v9_config["calibration_weight"]) * (v9_calibrated - base)
    v9_hard = project_curves(frame, v9_raw)
    frame["v9b_regime"] = row_regimes
    frame["v9b_raw_prediction"] = v9_raw
    frame["v9b_prediction"] = v9_raw + float(v9_config["projection_strength"]) * (v9_hard - v9_raw)

    prediction_columns = ["base_unweighted_ridge", "v7_prediction", "v8_prediction", "v9b_prediction"]
    if not np.isfinite(frame[prediction_columns].to_numpy(float)).all():
        raise RuntimeError("batch candidate prediction contains non-finite values")
    application_records = {
        "v9_evaluation_site_counts": {
            str(key): int(value) for key, value in descriptors["regime"].value_counts().sort_index().items()
        }
    }
    return frame, application_records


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
    absolute = work["absolute_error"].to_numpy(float)
    return {
        "rows": int(len(work)),
        "sites": int(len(sites)),
        "mean_site_mae_log10": float(sites["mae_log10"].mean()),
        "median_site_mae_log10": float(sites["mae_log10"].median()),
        "row_mae_log10": float(absolute.mean()),
        "row_rmse_log10": float(np.sqrt(np.mean(np.square(work["signed_error"])))),
        "within_factor_2_fraction": float(np.mean(absolute <= np.log10(2.0))),
        "within_factor_10_fraction": float(np.mean(absolute <= 1.0)),
        "worst_quartile_site_mae_log10": float(
            sites.nlargest(worst_n, "mae_log10")["mae_log10"].mean()
        ),
    }, sites


def paired_statistics(
    values: np.ndarray,
    seed: int,
    bootstrap_count: int,
    permutation_count: int,
    familywise_alpha: float,
    comparison_count: int,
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
    simultaneous_tail = familywise_alpha / (2.0 * comparison_count)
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
        "bonferroni_simultaneous_bootstrap_ci": [
            float(np.quantile(bootstrap, simultaneous_tail)),
            float(np.quantile(bootstrap, 1.0 - simultaneous_tail)),
        ],
        "sign_flip_two_sided_p_raw": float((exceed + 1) / (permutation_count + 1)),
        "bootstrap_resamples": bootstrap_count,
        "sign_flip_permutations": permutation_count,
        "familywise_alpha": familywise_alpha,
        "comparison_count": comparison_count,
    }


def holm_adjust(p_values: list[float]) -> list[float]:
    count = len(p_values)
    order = np.argsort(np.asarray(p_values, float))
    adjusted = np.empty(count, float)
    running = 0.0
    for rank, original_index in enumerate(order):
        value = min(1.0, (count - rank) * float(p_values[int(original_index)]))
        running = max(running, value)
        adjusted[int(original_index)] = running
    return adjusted.tolist()


def projection_summary(frame: pd.DataFrame, raw_column: str, prediction_column: str) -> dict[str, Any]:
    adjustment = np.abs(frame[prediction_column] - frame[raw_column]).to_numpy(float)
    violations = 0
    comparisons = 0
    for _, site in frame.groupby("River_Name"):
        ordered = site.sort_values(["Q_m3_s", "Sample Number"])
        differences = np.diff(ordered[prediction_column].to_numpy(float))
        violations += int(np.sum(differences < -1e-12))
        comparisons += len(differences)
    return {
        "comparisons": comparisons,
        "monotonicity_violations": violations,
        "mean_absolute_adjustment": float(adjustment.mean()),
        "maximum_absolute_adjustment": float(adjustment.max()),
    }


def validate_upstream_selection(protocol: dict[str, Any], metrics: list[dict[str, Any]]) -> None:
    v7_expected = protocol["candidates"][0]["config"]
    v7_actual = metrics[0]["global_selected_config"]
    for key, value in v7_expected.items():
        if v7_actual[key] != value:
            raise ValueError(f"V7 frozen selection mismatch for {key}: {v7_actual[key]} != {value}")
    if metrics[0].get("final_or_validation_targets_used") is not False:
        raise ValueError("V7 provenance does not prove 107-site-only selection")

    for index, label in [(1, "V8"), (2, "V9b")]:
        expected = protocol["candidates"][index]["config"]
        actual = metrics[index]["best_record"]
        comparable = {
            key: value
            for key, value in expected.items()
            if key in actual and key not in {"loss", "monotonic_cst", "learning_rate", "max_iter", "random_state", "kmeans_random_state", "kmeans_n_init", "minimum_training_sites_per_regime"}
        }
        for key, value in comparable.items():
            if actual[key] != value:
                raise ValueError(f"{label} frozen selection mismatch for {key}: {actual[key]} != {value}")
        if metrics[index].get("final_or_validation_partition_accessed") is not False:
            raise ValueError(f"{label} provenance does not prove 107-site-only selection")


def score_batch(frame: pd.DataFrame, protocol: dict[str, Any]) -> tuple[dict[str, Any], pd.DataFrame]:
    statistics = protocol["statistics"]
    base_metrics, base_sites = aggregate_metrics(frame, "base_unweighted_ridge")
    definitions = [
        (protocol["candidates"][0]["candidate_id"], "v7_raw_prediction", "v7_prediction"),
        (protocol["candidates"][1]["candidate_id"], "v8_raw_prediction", "v8_prediction"),
        (protocol["candidates"][2]["candidate_id"], "v9b_raw_prediction", "v9b_prediction"),
    ]
    candidate_results: dict[str, Any] = {}
    paired_frames = []
    raw_p_values = []
    for index, (candidate_id, raw_column, prediction_column) in enumerate(definitions):
        candidate_metrics, candidate_sites = aggregate_metrics(frame, prediction_column)
        paired = base_sites.merge(candidate_sites, on="River_Name", suffixes=("_base", "_candidate"))
        improvement = (paired["mae_log10_base"] - paired["mae_log10_candidate"]).to_numpy(float)
        paired_stats = paired_statistics(
            improvement,
            int(statistics["random_seed"]) + index,
            int(statistics["bootstrap_resamples"]),
            int(statistics["sign_flip_permutations"]),
            float(statistics["familywise_alpha"]),
            int(statistics["comparison_count"]),
        )
        raw_p_values.append(paired_stats["sign_flip_two_sided_p_raw"])
        relative_improvement = float(
            (base_metrics["mean_site_mae_log10"] - candidate_metrics["mean_site_mae_log10"])
            / base_metrics["mean_site_mae_log10"]
        )
        worst_quartile_relative_degradation = float(
            (candidate_metrics["worst_quartile_site_mae_log10"] - base_metrics["worst_quartile_site_mae_log10"])
            / base_metrics["worst_quartile_site_mae_log10"]
        )
        candidate_results[candidate_id] = {
            "candidate_id": candidate_id,
            "prediction_column": prediction_column,
            "candidate_metrics": candidate_metrics,
            "relative_improvement": relative_improvement,
            "paired_site_statistics": paired_stats,
            "worst_quartile_relative_degradation": worst_quartile_relative_degradation,
            "projection": projection_summary(frame, raw_column, prediction_column),
        }
        paired["candidate_id"] = candidate_id
        paired["absolute_improvement_log10"] = improvement
        paired_frames.append(paired)

    adjusted_p_values = holm_adjust(raw_p_values)
    gates = protocol["exploratory_gates"]
    for candidate_id, adjusted_p in zip(candidate_results, adjusted_p_values, strict=True):
        result = candidate_results[candidate_id]
        stats = result["paired_site_statistics"]
        stats["sign_flip_two_sided_p_holm"] = float(adjusted_p)
        projection = result["projection"]
        gate_results = {
            "relative_improvement": result["relative_improvement"] >= float(gates["relative_improvement_minimum"]),
            "bootstrap_ci95": stats["bootstrap_ci95"][0] > 0,
            "bonferroni_simultaneous_bootstrap_ci": stats["bonferroni_simultaneous_bootstrap_ci"][0] > 0,
            "holm_sign_flip_p": adjusted_p < float(gates["holm_adjusted_two_sided_sign_flip_p_strictly_below"]),
            "improved_site_fraction": stats["improved_site_fraction"] >= float(gates["improved_site_fraction_minimum"]),
            "projected_monotonicity": projection["monotonicity_violations"] == int(gates["projected_monotonicity_violations"]),
            "worst_quartile": result["worst_quartile_relative_degradation"] <= float(gates["worst_quartile_relative_degradation_maximum"]),
            "mean_projection_adjustment": projection["mean_absolute_adjustment"] <= float(gates["mean_projection_adjustment_maximum_log10"]),
            "max_projection_adjustment": projection["maximum_absolute_adjustment"] <= float(gates["maximum_projection_adjustment_maximum_log10"]),
        }
        all_pass = bool(all(gate_results.values()))
        result["gate_results"] = gate_results
        result["all_exploratory_gates_pass"] = all_pass
        result["claim_status"] = (
            protocol["claim_policy"]["positive_status"]
            if all_pass
            else protocol["claim_policy"]["negative_status"]
        )
    overall_positive = any(
        result["all_exploratory_gates_pass"] for result in candidate_results.values()
    )
    return {
        "base_metrics": base_metrics,
        "candidates": candidate_results,
        "raw_sign_flip_p_values": raw_p_values,
        "holm_adjusted_sign_flip_p_values": adjusted_p_values,
        "any_candidate_passed_all_exploratory_gates": overall_positive,
        "claim_status": (
            protocol["claim_policy"]["positive_status"]
            if overall_positive
            else protocol["claim_policy"]["negative_status"]
        ),
    }, pd.concat(paired_frames, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--development-csv", required=True, type=Path)
    parser.add_argument("--workbook", required=True, type=Path)
    parser.add_argument("--fold-manifest", required=True, type=Path)
    parser.add_argument("--v5-protocol", required=True, type=Path)
    parser.add_argument("--v7-protocol", required=True, type=Path)
    parser.add_argument("--v8-protocol", required=True, type=Path)
    parser.add_argument("--v9-protocol", required=True, type=Path)
    parser.add_argument("--v7-metrics", required=True, type=Path)
    parser.add_argument("--v8-metrics", required=True, type=Path)
    parser.add_argument("--v9-metrics", required=True, type=Path)
    parser.add_argument("--v7-code", required=True, type=Path)
    parser.add_argument("--v8-code", required=True, type=Path)
    parser.add_argument("--v9-code", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--run-config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--pre-open-only", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "failure_ledger.jsonl").touch(exist_ok=True)
    stage = "pre_open_integrity"
    batch_opened = False
    try:
        protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
        run_config = json.loads(args.run_config.read_text(encoding="utf-8"))
        paths = {
            "development_csv": args.development_csv,
            "workbook": args.workbook,
            "fold_manifest": args.fold_manifest,
            "v5_protocol": args.v5_protocol,
            "v7_protocol": args.v7_protocol,
            "v8_protocol": args.v8_protocol,
            "v9_protocol": args.v9_protocol,
            "v7_metrics": args.v7_metrics,
            "v8_metrics": args.v8_metrics,
            "v9_metrics": args.v9_metrics,
            "v7_code": args.v7_code,
            "v8_code": args.v8_code,
            "v9_code": args.v9_code,
            "batch_protocol": args.protocol,
            "batch_code": Path(__file__),
        }
        actual_hashes = {name: sha256(path) for name, path in paths.items()}
        if actual_hashes != run_config["expected_sha256"]:
            raise ValueError(f"pre-open hash mismatch: actual={actual_hashes}")
        if protocol["batch_id"] != "BLT-POST-V6-FROZEN-BATCH-VALIDATION-10":
            raise ValueError("unexpected batch protocol ID")
        if int(protocol["candidate_count"]) != 3:
            raise ValueError("batch must contain exactly three candidates")
        if protocol["open_policy"]["confirmatory_claim_allowed"] is not False:
            raise ValueError("reused-partition batch cannot permit confirmatory claims")
        if (args.output_dir / "metrics.json").exists() or (
            args.output_dir / "post_v6_batch_open_ledger.json"
        ).exists():
            raise RuntimeError("batch output or ledger already exists; rerun prohibited")

        upstream_metrics = [
            json.loads(args.v7_metrics.read_text(encoding="utf-8")),
            json.loads(args.v8_metrics.read_text(encoding="utf-8")),
            json.loads(args.v9_metrics.read_text(encoding="utf-8")),
        ]
        validate_upstream_selection(protocol, upstream_metrics)
        v5_protocol = json.loads(args.v5_protocol.read_text(encoding="utf-8"))
        if v5_protocol["strongest_baseline"]["name"] != protocol["baseline"]["name"]:
            raise ValueError("frozen baseline name differs from V5 baseline")
        if v5_protocol["strongest_baseline"]["alpha_grid"] != protocol["baseline"]["alpha_grid"]:
            raise ValueError("frozen alpha grid differs from V5 baseline")

        development = add_features(pd.read_csv(args.development_csv))
        development["development_fold"] = development["development_fold"].astype(int)
        if len(development) != int(protocol["development_rows"]) or development[
            "River_Name"
        ].nunique() != int(protocol["development_sites"]):
            raise ValueError("development population mismatch")

        stage = "train_all_frozen_models_before_batch_open"
        models, training_records = train_models(development, protocol)
        models_dir = args.output_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        model_paths = {}
        for name, model in models.items():
            path = models_dir / f"{name}.joblib"
            joblib.dump(model, path)
            model_paths[name] = path
        model_hashes = {name: sha256(path) for name, path in model_paths.items()}

        if args.pre_open_only:
            write_json(
                args.output_dir / "pre_open_report.json",
                {
                    "created_at_utc": utc_now(),
                    "status": "pre_open_integrity_and_training_passed",
                    "evaluation_targets_materialized": False,
                    "post_v6_batch_open_count": 0,
                    "rerun_allowed": True,
                    "actual_sha256": actual_hashes,
                    "model_sha256": model_hashes,
                    "training_records": training_records,
                },
            )
            print(json.dumps({"status": "pre_open_integrity_and_training_passed"}, indent=2))
            return

        stage = "atomic_post_v6_batch_open"
        ledger_path = args.output_dir / "post_v6_batch_open_ledger.json"
        atomically_open_batch_once(
            ledger_path,
            {
                "opened_at_utc": utc_now(),
                "reason": "user-authorized single batch scoring of three 107-site-frozen candidates",
                "batch_id": protocol["batch_id"],
                "candidate_ids": [item["candidate_id"] for item in protocol["candidates"]],
                "candidate_count": int(protocol["candidate_count"]),
                "known_partition_target_scoring_events_before_batch": int(
                    protocol["known_partition_target_scoring_events_before_batch"]
                ),
                "known_partition_target_scoring_events_after_batch": int(
                    protocol["known_partition_target_scoring_events_after_batch"]
                ),
                "method_revision_after_open_allowed": False,
                "rerun_allowed": False,
                "confirmatory_claim_allowed": False,
                "batch_protocol_sha256": actual_hashes["batch_protocol"],
                "batch_code_sha256": actual_hashes["batch_code"],
            },
        )
        batch_opened = True

        stage = "single_load_and_three_candidate_score"
        evaluation = add_features(load_evaluation_rows(args.workbook, args.fold_manifest))
        scored, application_records = apply_candidates(evaluation, models, protocol)
        batch_metrics, paired = score_batch(scored, protocol)

        stage = "write_batch_artifact_contract"
        prediction_columns = [
            "Sample Number",
            "River_Name",
            "Q_m3_s",
            "observed_log10",
            "base_unweighted_ridge",
            "v7_raw_prediction",
            "v7_prediction",
            "v8_raw_prediction",
            "v8_prediction",
            "v9b_regime",
            "v9b_raw_prediction",
            "v9b_prediction",
        ]
        scored[prediction_columns].to_csv(args.output_dir / "predictions.csv", index=False)
        paired.to_csv(args.output_dir / "per_group_metrics.csv", index=False)

        base_sites = aggregate_metrics(scored, "base_unweighted_ridge")[1][
            ["River_Name", "mae_log10"]
        ].rename(columns={"mae_log10": "baseline_mae_log10"})
        recommendations = base_sites.copy()
        method_columns = {"baseline_mae_log10": protocol["baseline"]["name"]}
        for candidate, column in zip(
            protocol["candidates"], ["v7_prediction", "v8_prediction", "v9b_prediction"], strict=True
        ):
            site_metrics = aggregate_metrics(scored, column)[1][["River_Name", "mae_log10"]]
            result_column = f"{candidate['candidate_id']}_mae_log10"
            site_metrics = site_metrics.rename(columns={"mae_log10": result_column})
            recommendations = recommendations.merge(site_metrics, on="River_Name", validate="one_to_one")
            method_columns[result_column] = candidate["candidate_id"]
        score_columns = list(method_columns)
        recommendations["best_observed_column"] = recommendations[score_columns].idxmin(axis=1)
        recommendations["best_observed_method"] = recommendations["best_observed_column"].map(method_columns)
        recommendations["interpretation"] = "post-hoc descriptive only; not a frozen deployment router"
        recommendations.to_csv(args.output_dir / "recommendations.csv", index=False)

        write_json(
            args.output_dir / "data_manifest.json",
            {
                "workbook_sha256": actual_hashes["workbook"],
                "development_csv_sha256": actual_hashes["development_csv"],
                "fold_manifest_sha256": actual_hashes["fold_manifest"],
                "development_rows": int(protocol["development_rows"]),
                "development_sites": int(protocol["development_sites"]),
                "evaluation_rows": int(protocol["evaluation_rows"]),
                "evaluation_sites": int(protocol["evaluation_sites"]),
                "post_v6_batch_open_count": 1,
                "known_partition_target_scoring_events_after_batch": 2,
                "candidate_count_in_single_batch": 3,
                "evaluation_partition_reused_after_v6": True,
            },
        )
        write_json(
            args.output_dir / "fold_manifest.json",
            {
                "source_fold_manifest_sha256": actual_hashes["fold_manifest"],
                "development_folds": [0, 1, 2, 3, 4],
                "evaluation_site_count": int(scored["River_Name"].nunique()),
                "evaluation_sites": sorted(scored["River_Name"].unique().tolist()),
                "evaluation_partition_is_reused_exploratory": True,
            },
        )
        write_json(
            args.output_dir / "run_config.json",
            {
                **run_config,
                "actual_sha256": actual_hashes,
                "model_sha256": model_hashes,
                "training_records": training_records,
                "application_records": application_records,
                "post_v6_batch_open_count_after_run": 1,
                "known_partition_target_scoring_events_after_batch": 2,
            },
        )
        write_json(
            args.output_dir / "metrics.json",
            {
                "created_at_utc": utc_now(),
                "batch_id": protocol["batch_id"],
                "phase": protocol["phase"],
                "batch_protocol_sha256": actual_hashes["batch_protocol"],
                "batch_code_sha256": actual_hashes["batch_code"],
                "post_v6_batch_open_count": 1,
                "known_partition_target_scoring_events_after_batch": 2,
                "evaluation_partition_reused_after_v6": True,
                "confirmatory_claim_allowed": False,
                **batch_metrics,
                "allowed_claim_if_positive": protocol["claim_policy"]["allowed_claim_if_positive"],
                "prohibited_claims": protocol["claim_policy"]["prohibited_claims"],
            },
        )
        write_json(
            args.output_dir / "sota_comparison.json",
            {
                "baseline": protocol["baseline"]["name"],
                "same_protocol": True,
                "scope": "reused 27-site exploratory partition",
                "baseline_primary": batch_metrics["base_metrics"]["mean_site_mae_log10"],
                "comparisons": [
                    {
                        "candidate_id": candidate_id,
                        "candidate_primary": result["candidate_metrics"]["mean_site_mae_log10"],
                        "relative_improvement": result["relative_improvement"],
                        "holm_adjusted_sign_flip_p": result["paired_site_statistics"]["sign_flip_two_sided_p_holm"],
                        "all_exploratory_gates_pass": result["all_exploratory_gates_pass"],
                        "claim_status": result["claim_status"],
                    }
                    for candidate_id, result in batch_metrics["candidates"].items()
                ],
                "independent_final_confirmation": False,
                "sota_claim_allowed": False,
                "reason": "the 27-site partition was observed in V6 and reused for this three-candidate batch",
            },
        )
        write_json(
            args.output_dir / "baseline_selection_ledger.json",
            {
                "selected_before_batch": True,
                "selected_baseline": protocol["baseline"]["name"],
                "selection_evidence": "V2-V5 107-site development audit",
                "evaluation_targets_used_for_baseline_selection": False,
                "post_batch_baseline_switch_allowed": False,
            },
        )
        write_json(
            args.output_dir / "negative_inconclusive_evidence.json",
            {
                "retained_runs": [
                    "bedload_candidate_v6_final_20260716_v1",
                    "bedload_candidate_v7_107_development_20260717_v1",
                    "bedload_candidate_v8_metric_aligned_screen_20260717_v1",
                    "bedload_candidate_v9_regime_calibration_screen_20260717_v1",
                    "bedload_candidate_v9b_regime_calibration_screen_20260717_v1"
                ],
                "v6_terminal_status_unchanged": True,
                "v6_method_or_weights_modified": False,
                "negative_results_hidden": False,
                "batch_result_status": batch_metrics["claim_status"],
                "evaluation_reuse_disclosed": True,
                "confirmatory_interpretation_prohibited": True,
            },
        )

        contract_files = [
            "data_manifest.json",
            "fold_manifest.json",
            "run_config.json",
            "metrics.json",
            "sota_comparison.json",
            "predictions.csv",
            "per_group_metrics.csv",
            "failure_ledger.jsonl",
            "recommendations.csv",
            "baseline_selection_ledger.json",
            "negative_inconclusive_evidence.json",
            "post_v6_batch_open_ledger.json",
            "models/base.joblib",
            "models/v7.joblib",
            "models/v8.joblib",
            "models/v9.joblib",
        ]
        artifact_hashes = {relative: sha256(args.output_dir / relative) for relative in contract_files}
        write_json(
            args.output_dir / "artifact_contract.json",
            {
                "status": "complete",
                "post_v6_batch_open_count": 1,
                "candidate_count": 3,
                "all_required_files_present": True,
                "confirmatory_claim_allowed": False,
                "artifact_sha256": artifact_hashes,
            },
        )
        print(json.dumps(batch_metrics, indent=2, sort_keys=True))
    except Exception as error:
        append_failure(args.output_dir, stage, error, batch_opened)
        raise


if __name__ == "__main__":
    main()

