"""Evaluate a physics-descriptor ExtraTrees candidate on the grouped 419-case benchmark."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import math
import platform
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

from .scalar_419_benchmark import FEATURE_NAMES, TARGET_NAMES, assign_neighbor_component_groups


MODEL_ORDER = ["raw_extra_trees", "physics_random_forest", "physics_extra_trees"]
PHYSICS_FEATURE_NAMES = [
    "pressure_swing",
    "mean_pressure",
    "lithostatic_proxy",
    "low_pressure_to_lithostatic",
    "high_pressure_to_lithostatic",
    "shear_modulus",
    "bulk_modulus",
    "mohr_coulomb_strength_proxy",
    "log10_creep_parameter_a",
    "log1p_operating_time",
    "log_creep_exposure_proxy",
    "cavern_length_scale",
]


def run_scalar_419_candidate(
    *,
    train_csv: Path,
    test_csv: Path,
    baseline_predictions_csv: Path,
    baseline_metrics_json: Path,
    out_dir: Path,
    seeds: list[int],
    outer_splits: int = 5,
    bootstrap_replicates: int = 5000,
    permutation_replicates: int = 20000,
) -> dict[str, Any]:
    """Run two ablations and the full candidate against frozen RF predictions."""

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = _read_rows(train_csv) + _read_rows(test_csv)
    groups = np.asarray(assign_neighbor_component_groups(rows), dtype=int)
    if len(set(groups.tolist())) != 85:
        raise ValueError(f"Expected 85 frozen groups, observed {len(set(groups.tolist()))}")
    baseline_metrics = json.loads(baseline_metrics_json.read_text(encoding="utf-8"))
    if baseline_metrics["strong_baseline"] != "random_forest":
        raise ValueError("Frozen formal baseline is not random_forest")
    baseline = _read_frozen_baseline(baseline_predictions_csv, seeds)

    raw_x, targets = _matrix(rows)
    physics_x = physics_features(raw_x)
    predictions: list[dict[str, Any]] = []
    run_metrics: list[dict[str, Any]] = []
    fold_audit: list[dict[str, Any]] = []

    for seed in seeds:
        print(f"[scalar-419-candidate] seed={seed} status=started", flush=True)
        model_predictions = {
            model: {target: np.full(len(rows), np.nan, dtype=float) for target in TARGET_NAMES}
            for model in MODEL_ORDER
        }
        splitter = GroupKFold(n_splits=outer_splits)
        for fold, (train_index, test_index) in enumerate(splitter.split(raw_x, groups=groups)):
            overlap = set(groups[train_index].tolist()) & set(groups[test_index].tolist())
            if overlap:
                raise RuntimeError(f"Group leakage in fold {fold}: {sorted(overlap)}")
            fold_audit.append(
                {
                    "seed": seed,
                    "outer_fold": fold,
                    "train_rows": len(train_index),
                    "test_rows": len(test_index),
                    "train_groups": len(set(groups[train_index].tolist())),
                    "test_groups": len(set(groups[test_index].tolist())),
                    "group_overlap_count": 0,
                }
            )
            for target in TARGET_NAMES:
                y = targets[target]
                specifications = {
                    "raw_extra_trees": (raw_x, _extra_trees(seed)),
                    "physics_random_forest": (physics_x, _random_forest(seed)),
                    "physics_extra_trees": (physics_x, _extra_trees(seed)),
                }
                for model_name, (x, model) in specifications.items():
                    model.fit(x[train_index], y[train_index])
                    model_predictions[model_name][target][test_index] = model.predict(x[test_index])

        for model_name in MODEL_ORDER:
            _collect_predictions_and_metrics(
                rows=rows,
                truth=targets,
                predicted=model_predictions[model_name],
                model_name=model_name,
                seed=seed,
                predictions=predictions,
                run_metrics=run_metrics,
            )
        print(f"[scalar-419-candidate] seed={seed} status=completed", flush=True)

    summary = _summarize(run_metrics)
    primary = next(row for row in summary if row["model"] == "physics_extra_trees")
    statistics = _paired_group_statistics(
        rows=rows,
        groups=groups,
        targets=targets,
        candidate_predictions=predictions,
        baseline_predictions=baseline,
        seeds=seeds,
        bootstrap_replicates=bootstrap_replicates,
        permutation_replicates=permutation_replicates,
    )
    passes = bool(
        statistics["relative_improvement_percent"] >= 2.0
        and statistics["bootstrap_95_ci_absolute_improvement"][0] > 0.0
        and statistics["permutation_p_one_sided"] < 0.05
    )
    claim_status = (
        "mainline_candidate_grouped_benchmark_win_pending_external_validation"
        if passes
        else "negative_or_inconclusive_candidate"
    )
    data_hashes = {
        "train_csv_sha256": _sha256(train_csv),
        "test_csv_sha256": _sha256(test_csv),
        "baseline_predictions_sha256": _sha256(baseline_predictions_csv),
        "baseline_metrics_sha256": _sha256(baseline_metrics_json),
    }
    metrics = {
        "status": "salt_cavern_scalar_419_candidate_completed",
        "claim_status": claim_status,
        "paper_claim_status": "not_field_sota_claim",
        "valid_sota_exceedance": False,
        "valid_field_sota_exceedance": False,
        "grouped_benchmark_candidate_exceedance": passes,
        "sota_claim_allowed": False,
        "protocol_name": "leakage_safe_grouped_14_of_15_components_5fold",
        "same_protocol_compatible": True,
        "benchmark_name": "public_salt_cavern_scalar_stability_419_v1",
        "strong_baseline": "random_forest",
        "candidate": "physics_extra_trees",
        "primary_metric": "macro target-range-normalized MAE",
        "candidate_summary": primary,
        "paired_statistics": statistics,
        "data_hashes": data_hashes,
        "source_license_status": "official_repository_missing_explicit_license",
        "test_result": "candidate_exceeds_frozen_grouped_baseline" if passes else "candidate_does_not_clear_gate",
        "next_action": (
            "run descriptor and tree-randomization ablation interpretation plus external-validation gate"
            if passes
            else "test next motivated grouped multi-task or uncertainty-aware candidate"
        ),
    }
    _write_csv(out_dir / "predictions.csv", predictions)
    _write_csv(out_dir / "per_seed_metrics.csv", run_metrics)
    _write_json(out_dir / "repeated_seed_summary.json", summary)
    _write_json(
        out_dir / "leakage_audit.json",
        {
            "group_count": 85,
            "grouping_rule": "14-of-15 connected components frozen before fitting",
            "outer_fold_audit": fold_audit,
            "group_overlap_violations": sum(row["group_overlap_count"] for row in fold_audit),
        },
    )
    _write_json(
        out_dir / "run_config.json",
        {
            "seeds": seeds,
            "outer_splits": outer_splits,
            "models": MODEL_ORDER,
            "physics_feature_names": PHYSICS_FEATURE_NAMES,
            "candidate_hyperparameters": {
                "n_estimators": 600,
                "max_features": 1.0,
                "min_samples_leaf": 1,
                "selection": "fixed_before_candidate_test",
            },
            "bootstrap_replicates": bootstrap_replicates,
            "permutation_replicates": permutation_replicates,
            "software_versions": _versions(),
            "data_hashes": data_hashes,
        },
    )
    _write_json(
        out_dir / "sota_comparison.json",
        {
            "claim_status": claim_status,
            "paper_claim_status": "not_field_sota_claim",
            "valid_sota_exceedance": False,
            "valid_field_sota_exceedance": False,
            "grouped_benchmark_candidate_exceedance": passes,
            "sota_claim_allowed": False,
            "same_protocol_compatible": True,
            "strong_baseline": "random_forest",
            "candidate": "physics_extra_trees",
            "baseline_macro_nmae": baseline_metrics["strongest_grouped_baseline"]["macro_nmae_mean"],
            "candidate_macro_nmae": primary["macro_nmae_mean"],
            "paired_statistics": statistics,
            "scope": "best_observed_on_new_grouped_protocol_not_external_field_sota",
        },
    )
    _write_csv(
        out_dir / "recommendations.csv",
        [{"rank": 1, "action": metrics["next_action"], "reason": metrics["test_result"], "claim_status": claim_status}],
    )
    metrics["figure_status"] = _write_figure(out_dir, baseline_metrics, summary)
    _write_json(out_dir / "metrics.json", metrics)
    return metrics


def physics_features(x: np.ndarray) -> np.ndarray:
    """Append deterministic mechanics-inspired interaction descriptors."""

    values = {name: x[:, index] for index, name in enumerate(FEATURE_NAMES)}
    eps = 1e-12
    low = values["low_operational_pressure"]
    high = values["high_operational_pressure"]
    depth = values["cavern_depth"]
    gradient = values["in_situ_stress_gradient"]
    elastic = values["elastic_modulus"]
    poisson = values["poisson_ratio"]
    cohesion = values["cohesion"]
    phi = np.deg2rad(values["friction_angle"])
    creep_a = values["creep_parameter_a"]
    creep_n = values["creep_exponent_n"]
    time = values["operating_time"]
    lithostatic = np.maximum(depth * gradient / 100.0, eps)
    deviatoric = np.maximum(lithostatic - (low + high) / 2.0, eps)
    engineered = np.column_stack(
        [
            high - low,
            (high + low) / 2.0,
            lithostatic,
            low / lithostatic,
            high / lithostatic,
            elastic / (2.0 * (1.0 + poisson)),
            elastic / (3.0 * (1.0 - 2.0 * poisson)),
            2.0 * cohesion * np.cos(phi) / np.maximum(1.0 - np.sin(phi), eps),
            np.log10(np.maximum(creep_a, eps)),
            np.log1p(time),
            np.log(np.maximum(creep_a, eps)) + creep_n * np.log(deviatoric) + np.log(np.maximum(time, eps)),
            np.cbrt(values["cavern_volume"]),
        ]
    )
    if not np.isfinite(engineered).all():
        raise ValueError("Physics descriptor construction produced non-finite values")
    return np.column_stack([x, engineered])


def _extra_trees(seed: int) -> ExtraTreesRegressor:
    return ExtraTreesRegressor(n_estimators=600, max_features=1.0, min_samples_leaf=1, random_state=seed, n_jobs=4)


def _random_forest(seed: int) -> RandomForestRegressor:
    return RandomForestRegressor(n_estimators=600, max_features=1.0, min_samples_leaf=1, random_state=seed, n_jobs=4)


def _collect_predictions_and_metrics(*, rows, truth, predicted, model_name, seed, predictions, run_metrics) -> None:
    scales = {target: float(np.ptp(truth[target])) for target in TARGET_NAMES}
    target_metrics = {}
    for target in TARGET_NAMES:
        actual = truth[target]
        estimate = predicted[target]
        if not np.isfinite(estimate).all():
            raise RuntimeError(f"Non-finite predictions for {model_name}/{target}")
        target_metrics[target] = _metrics(actual, estimate, scales[target])
        for row, observed, value in zip(rows, actual, estimate):
            predictions.append(
                {"protocol": "leakage_safe_grouped", "seed": seed, "model": model_name, "source_split": row["split"], "row_id": row["row_id"], "target": target, "actual": observed, "prediction": value, "absolute_error": abs(observed - value)}
            )
    run_metrics.append(
        {
            "protocol": "leakage_safe_grouped",
            "seed": seed,
            "model": model_name,
            "macro_nmae": float(np.mean([target_metrics[t]["nmae"] for t in TARGET_NAMES])),
            "md_r2": target_metrics["maximum_displacement"]["r2"],
            "md_rmse": target_metrics["maximum_displacement"]["rmse"],
            "md_mae": target_metrics["maximum_displacement"]["mae"],
            "rv_r2": target_metrics["volume_reduction"]["r2"],
            "rv_rmse": target_metrics["volume_reduction"]["rmse"],
            "rv_mae": target_metrics["volume_reduction"]["mae"],
        }
    )


def _paired_group_statistics(
    *,
    rows,
    groups,
    targets,
    candidate_predictions,
    baseline_predictions,
    seeds,
    bootstrap_replicates,
    permutation_replicates,
    bootstrap_unit="frozen_14_of_15_component",
    permutation_unit="frozen_14_of_15_component_sign_flip",
) -> dict[str, Any]:
    candidate_map = {(int(r["seed"]), r["source_split"], int(r["row_id"]), r["target"]): float(r["prediction"]) for r in candidate_predictions if r["model"] == "physics_extra_trees"}
    scales = {target: float(np.ptp(targets[target])) for target in TARGET_NAMES}
    row_deltas = np.zeros(len(rows), dtype=float)
    baseline_losses = np.zeros(len(rows), dtype=float)
    candidate_losses = np.zeros(len(rows), dtype=float)
    for index, row in enumerate(rows):
        per_seed_baseline = []
        per_seed_candidate = []
        for seed in seeds:
            target_baseline = []
            target_candidate = []
            for target in TARGET_NAMES:
                key = (seed, row["split"], int(row["row_id"]), target)
                actual = float(row[target])
                target_baseline.append(abs(actual - baseline_predictions[key]) / scales[target])
                target_candidate.append(abs(actual - candidate_map[key]) / scales[target])
            per_seed_baseline.append(float(np.mean(target_baseline)))
            per_seed_candidate.append(float(np.mean(target_candidate)))
        baseline_losses[index] = float(np.mean(per_seed_baseline))
        candidate_losses[index] = float(np.mean(per_seed_candidate))
        row_deltas[index] = baseline_losses[index] - candidate_losses[index]
    unique_groups = np.asarray(sorted(set(groups.tolist())), dtype=int)
    group_indices = {group: np.flatnonzero(groups == group) for group in unique_groups}
    rng = np.random.default_rng(20260750)
    bootstrap = np.empty(bootstrap_replicates, dtype=float)
    for replicate in range(bootstrap_replicates):
        sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
        indices = np.concatenate([group_indices[int(group)] for group in sampled])
        bootstrap[replicate] = float(row_deltas[indices].mean())
    group_sums = np.asarray([row_deltas[group_indices[int(group)]].sum() for group in unique_groups])
    observed = float(row_deltas.mean())
    null = np.empty(permutation_replicates, dtype=float)
    denominator = len(rows)
    for replicate in range(permutation_replicates):
        signs = rng.choice(np.asarray([-1.0, 1.0]), size=len(unique_groups))
        null[replicate] = float(np.sum(signs * group_sums) / denominator)
    p_value = float((1 + np.count_nonzero(null >= observed)) / (permutation_replicates + 1))
    baseline_mean = float(baseline_losses.mean())
    candidate_mean = float(candidate_losses.mean())
    return {
        "baseline_macro_nmae_from_paired_rows": baseline_mean,
        "candidate_macro_nmae_from_paired_rows": candidate_mean,
        "absolute_improvement": observed,
        "relative_improvement_percent": float(100.0 * observed / baseline_mean),
        "bootstrap_unit": bootstrap_unit,
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_95_ci_absolute_improvement": [float(np.quantile(bootstrap, 0.025)), float(np.quantile(bootstrap, 0.975))],
        "permutation_unit": permutation_unit,
        "permutation_replicates": permutation_replicates,
        "permutation_p_one_sided": p_value,
    }


def _read_frozen_baseline(path: Path, seeds: list[int]) -> dict[tuple[int, str, int, str], float]:
    result = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["protocol"] != "leakage_safe_grouped" or row["model"] != "random_forest":
                continue
            seed = int(row["seed"])
            if seed in seeds:
                result[(seed, row["source_split"], int(row["row_id"]), row["target"])] = float(row["prediction"])
    expected = len(seeds) * 419 * len(TARGET_NAMES)
    if len(result) != expected:
        raise ValueError(f"Expected {expected} frozen baseline predictions, observed {len(result)}")
    return result


def _read_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["row_id"] = int(row["row_id"])
        for name in FEATURE_NAMES + TARGET_NAMES:
            row[name] = float(row[name])
    return rows


def _matrix(rows: list[dict[str, Any]]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    x = np.asarray([[float(row[name]) for name in FEATURE_NAMES] for row in rows], dtype=float)
    return x, {target: np.asarray([float(row[target]) for row in rows]) for target in TARGET_NAMES}


def _metrics(actual: np.ndarray, predicted: np.ndarray, scale: float) -> dict[str, float]:
    return {"r2": float(r2_score(actual, predicted)), "rmse": float(math.sqrt(mean_squared_error(actual, predicted))), "mae": float(mean_absolute_error(actual, predicted)), "nmae": float(mean_absolute_error(actual, predicted) / scale)}


def _summarize(run_metrics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    buckets = defaultdict(list)
    for row in run_metrics:
        buckets[row["model"]].append(row)
    summary = []
    for model in MODEL_ORDER:
        rows = buckets[model]
        values = np.asarray([row["macro_nmae"] for row in rows])
        summary.append({"protocol": "leakage_safe_grouped", "model": model, "seeds": len(rows), "macro_nmae_mean": float(values.mean()), "macro_nmae_std": float(values.std(ddof=1)), "macro_nmae_values": values.tolist(), "md_r2_mean": float(np.mean([r["md_r2"] for r in rows])), "rv_r2_mean": float(np.mean([r["rv_r2"] for r in rows]))})
    return summary


def _write_figure(out_dir: Path, baseline_metrics: dict[str, Any], summary: list[dict[str, Any]]) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = ["Frozen RF", "Raw ExtraTrees", "Physics RF", "Physics ExtraTrees"]
    means = [baseline_metrics["strongest_grouped_baseline"]["macro_nmae_mean"]] + [r["macro_nmae_mean"] for r in summary]
    errors = [baseline_metrics["strongest_grouped_baseline"]["macro_nmae_std"]] + [r["macro_nmae_std"] for r in summary]
    colors = ["#B4DDF4", "#FAE6D7", "#F7DC7C", "#579FCA"]
    plt.rcParams.update({"font.family": "Arial", "font.size": 7, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(4.2, 2.8), dpi=450)
    ax.bar(range(4), means, yerr=errors, capsize=2.5, color=colors, edgecolor="#333333", linewidth=0.5)
    ax.set_ylabel("Macro normalized MAE")
    ax.set_xlabel("Leakage-safe grouped model")
    ax.set_xticks(range(4)); ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout(pad=0.6)
    figure_dir = out_dir / "figures"; figure_dir.mkdir(parents=True, exist_ok=True)
    path = figure_dir / "salt_cavern_scalar_419_candidate_ablation.pdf"
    fig.savefig(path); plt.close(fig)
    return f"written:{path}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _versions() -> dict[str, str]:
    return {"python": platform.python_version(), "numpy": importlib.metadata.version("numpy"), "scikit-learn": importlib.metadata.version("scikit-learn"), "matplotlib": importlib.metadata.version("matplotlib")}


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
