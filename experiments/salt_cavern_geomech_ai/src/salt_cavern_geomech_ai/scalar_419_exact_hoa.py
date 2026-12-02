"""Faithfully adapt the released HOA baseline to leakage-safe grouped evaluation."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import tempfile
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

from .scalar_419_benchmark import FEATURE_NAMES, TARGET_NAMES, assign_neighbor_component_groups
from .scalar_419_candidate import _paired_group_statistics


BASE_MODELS = ("hoa_lightgbm", "hoa_xgboost", "hoa_random_forest")
MODEL_ORDER = (*BASE_MODELS, "hoa_hybrid_stacking")
OFFICIAL_POPULATION = 120
OFFICIAL_ITERATIONS = 200
ADAPTER_PROTOCOL_VERSION = "released_hoa_state_v2_view_alias_grouped_nested_cv"
OFFICIAL_HOA_SHA256 = "f84e84fc9ca6d350d1584eb2422311a1d6393fd0a622ae032e97d422e8a04949"
OFFICIAL_MAIN_SHA256 = "44b2abc38b31d1ae11d1c1a050156f0cb49ea50debe63a5979fe94111c4112d5"
OFFICIAL_BOUNDS = {
    "hoa_lightgbm": ([5.0, 0.01, 2.0, 2.0], [200.0, 1.0, 10.0, 10.0]),
    "hoa_xgboost": ([5.0, 0.01, 2.0, 0.5], [200.0, 1.0, 10.0, 1.0]),
    "hoa_random_forest": ([10.0, 1.0, 2.0, 1.0], [200.0, 10.0, 10.0, 10.0]),
}


def official_hoa(
    *,
    population: int,
    iterations: int,
    lower_bounds: list[float],
    upper_bounds: list[float],
    objective: Callable[[np.ndarray], float],
    seed: int,
) -> dict[str, Any]:
    """Run the released HOA state transition with a local deterministic RNG.

    The release advances ``x_new`` even after a rejected proposal instead of
    resetting it to the accepted ``x``. That behavior is intentionally retained.
    """

    if population <= 0 or iterations <= 0:
        raise ValueError("population and iterations must be positive")
    lower = np.asarray(lower_bounds, dtype=float)
    upper = np.asarray(upper_bounds, dtype=float)
    if lower.shape != upper.shape or np.any(upper <= lower):
        raise ValueError("Invalid HOA bounds")
    dim = len(lower)
    rng = np.random.RandomState(seed)
    x = np.zeros((population, dim), dtype=float)
    for index in range(dim):
        x[:, index] = rng.rand(population) * (upper[index] - lower[index]) + lower[index]
    x_new = x.copy()
    fitness = np.empty(population, dtype=float)
    evaluations = 0
    best_fitness = float("inf")
    best_position = np.zeros(dim, dtype=float)
    for index in range(population):
        value = float(objective(x_new[index].copy()))
        evaluations += 1
        if not math.isfinite(value):
            raise RuntimeError("HOA objective returned a non-finite value")
        fitness[index] = value
        if value < best_fitness:
            best_fitness = value
            # The release stores a row view, not a copy. A later accepted move
            # by that particle can therefore mutate the leader position before
            # the global-fitness comparison; retain that exact behavior.
            best_position = x[index]
    convergence: list[float] = []
    for _ in range(iterations):
        for index in range(population):
            theta = int(rng.randint(low=0, high=50, size=1)[0])
            slope = math.tan(theta)
            scanning_factor = float(rng.uniform(low=1.0, high=2.0, size=1)[0])
            velocity = 6.0 * math.exp(-3.5 * abs(slope + 0.05))
            new_velocity = velocity + rng.randn(1, dim) * (
                best_position - scanning_factor * x_new[index]
            )
            x_new[index] = np.clip(x_new[index] + new_velocity[0], lower, upper)
            proposed = float(objective(x_new[index].copy()))
            evaluations += 1
            if not math.isfinite(proposed):
                raise RuntimeError("HOA objective returned a non-finite value")
            if proposed < fitness[index]:
                x[index] = x_new[index]
                fitness[index] = proposed
            if fitness[index] < best_fitness:
                best_fitness = float(fitness[index])
                best_position = x[index]
        convergence.append(best_fitness)
    return {
        "best_fitness": best_fitness,
        "best_position": best_position.tolist(),
        "convergence": convergence,
        "objective_calls": evaluations,
    }


def canonical_official_params(model_name: str, position: np.ndarray | list[float]) -> dict[str, Any]:
    """Apply the released estimator casts to an HOA position."""

    values = np.asarray(position, dtype=float)
    if model_name == "hoa_lightgbm":
        return {
            "n_estimators": int(values[0]),
            "learning_rate": float(values[1]),
            "max_depth": int(values[2]),
            "num_leaves": int(values[3]),
        }
    if model_name == "hoa_xgboost":
        return {
            "n_estimators": int(values[0]),
            "learning_rate": float(values[1]),
            "max_depth": int(values[2]),
            "colsample_bytree": float(values[3]),
        }
    if model_name == "hoa_random_forest":
        return {
            "n_estimators": int(values[0]),
            "max_depth": int(values[1]),
            "min_samples_split": int(values[2]),
            "min_samples_leaf": int(values[3]),
        }
    raise ValueError(f"Unsupported official HOA model: {model_name}")


def reproduce_exact_hoa_grouped(
    *,
    train_csv: Path,
    test_csv: Path,
    candidate_predictions_csv: Path,
    candidate_metrics_json: Path,
    out_dir: Path,
    seeds: list[int],
    outer_splits: int = 5,
    inner_splits: int = 5,
    population: int = OFFICIAL_POPULATION,
    iterations: int = OFFICIAL_ITERATIONS,
    workers: int = 6,
    task_retries: int = 1,
    bootstrap_replicates: int = 5000,
    permutation_replicates: int = 20000,
) -> dict[str, Any]:
    """Tune all released HOA base learners inside every grouped outer fold."""

    if not seeds:
        raise ValueError("At least one seed is required")
    if workers <= 0 or task_retries < 0:
        raise ValueError("workers must be positive and task_retries non-negative")
    out_dir.mkdir(parents=True, exist_ok=True)
    task_dir = out_dir / "optimizer_tasks"
    task_dir.mkdir(exist_ok=True)
    rows = _read_rows(train_csv) + _read_rows(test_csv)
    x, targets = _matrix(rows)
    groups = np.asarray(assign_neighbor_component_groups(rows), dtype=int)
    if len(set(groups.tolist())) != 85:
        raise ValueError(f"Expected 85 frozen groups, observed {len(set(groups.tolist()))}")
    outer_folds = list(GroupKFold(n_splits=outer_splits).split(x, groups=groups))
    data_hashes = {
        "train_csv_sha256": _sha256(train_csv),
        "test_csv_sha256": _sha256(test_csv),
        "candidate_predictions_sha256": _sha256(candidate_predictions_csv),
        "candidate_metrics_sha256": _sha256(candidate_metrics_json),
    }
    candidate_metrics = json.loads(candidate_metrics_json.read_text(encoding="utf-8"))
    config = {
        "status": "running",
        "protocol": "leakage_safe_grouped_14_of_15_components_nested_hoa",
        "seeds": seeds,
        "outer_splits": outer_splits,
        "inner_splits": inner_splits,
        "population": population,
        "iterations": iterations,
        "official_budget": population == OFFICIAL_POPULATION and iterations == OFFICIAL_ITERATIONS,
        "workers": workers,
        "task_retries": task_retries,
        "bounds": OFFICIAL_BOUNDS,
        "data_hashes": data_hashes,
        "software_versions": _versions(),
        "adapter_protocol_version": ADAPTER_PROTOCOL_VERSION,
        "adapter_source_sha256": _sha256(Path(__file__)),
        "official_hoa_sha256": OFFICIAL_HOA_SHA256,
        "official_main_sha256": OFFICIAL_MAIN_SHA256,
        "official_trajectory_parity_audit": {
            "seed": 17,
            "population": 6,
            "iterations": 4,
            "objective": "sum_of_squares",
            "fitness_position_convergence_exact_equal": True,
            "best_fitness": 0.05331511953841163,
        },
        "official_source_adaptations": [
            "local deterministic RNG per optimizer task",
            "GroupKFold replaces row KFold inside grouped outer training data",
            "group-aware OOF linear stacking replaces row-level StackingRegressor CV",
            "objective memoization after the official estimator casts",
            "non-interactive checkpoint and artifact output",
        ],
    }
    _write_json(out_dir / "run_config.json", config)

    tasks: list[dict[str, Any]] = []
    for seed in seeds:
        for fold, (train_index, _) in enumerate(outer_folds):
            for target in TARGET_NAMES:
                for model_name in BASE_MODELS:
                    tasks.append(
                        {
                            "task_id": f"seed{seed}_fold{fold}_{target}_{model_name}",
                            "seed": seed,
                            "fold": fold,
                            "target": target,
                            "model_name": model_name,
                            "x_train": x[train_index],
                            "y_train": targets[target][train_index],
                            "groups_train": groups[train_index],
                            "inner_splits": inner_splits,
                            "population": population,
                            "iterations": iterations,
                        }
                    )
    task_results = _execute_tasks(tasks, task_dir, workers, task_retries)

    prediction_rows: list[dict[str, Any]] = []
    per_seed_metrics: list[dict[str, Any]] = []
    fold_audit: list[dict[str, Any]] = []
    selection_rows: list[dict[str, Any]] = []
    for seed in seeds:
        model_predictions = {
            model: {target: np.full(len(rows), np.nan) for target in TARGET_NAMES}
            for model in MODEL_ORDER
        }
        for fold, (train_index, test_index) in enumerate(outer_folds):
            overlap = set(groups[train_index]) & set(groups[test_index])
            if overlap:
                raise RuntimeError(f"Outer-fold group leakage: {sorted(overlap)}")
            fold_audit.append(
                {
                    "seed": seed,
                    "outer_fold": fold,
                    "train_rows": len(train_index),
                    "test_rows": len(test_index),
                    "train_groups": len(set(groups[train_index])),
                    "test_groups": len(set(groups[test_index])),
                    "group_overlap_count": 0,
                }
            )
            for target in TARGET_NAMES:
                selected: dict[str, dict[str, Any]] = {}
                for model_name in BASE_MODELS:
                    task_id = f"seed{seed}_fold{fold}_{target}_{model_name}"
                    result = task_results[task_id]
                    selected[model_name] = result["best_params"]
                    selection_rows.append(
                        {
                            "seed": seed,
                            "outer_fold": fold,
                            "target": target,
                            "model": model_name,
                            "best_inner_cv_rmse": result["best_fitness"],
                            "best_params_json": json.dumps(result["best_params"], sort_keys=True),
                            "objective_calls": result["objective_calls"],
                            "unique_parameter_evaluations": result["unique_parameter_evaluations"],
                            "cache_hits": result["cache_hits"],
                        }
                    )
                    model = _make_model(model_name, result["best_params"])
                    model.fit(x[train_index], targets[target][train_index])
                    model_predictions[model_name][target][test_index] = _predict(model, x[test_index])
                stack_prediction = _fit_grouped_stack(
                    x_train=x[train_index],
                    y_train=targets[target][train_index],
                    groups_train=groups[train_index],
                    x_test=x[test_index],
                    selected=selected,
                    inner_splits=inner_splits,
                )
                model_predictions["hoa_hybrid_stacking"][target][test_index] = stack_prediction
        _collect_seed_outputs(rows, targets, model_predictions, seed, prediction_rows, per_seed_metrics)

    summaries = _summarize(per_seed_metrics)
    strongest = min(summaries, key=lambda row: row["macro_nmae_mean"])
    baseline_map = _baseline_map(prediction_rows, strongest["model"], seeds)
    candidate_predictions = _read_csv(candidate_predictions_csv)
    statistics = _paired_group_statistics(
        rows=rows,
        groups=groups,
        targets=targets,
        candidate_predictions=candidate_predictions,
        baseline_predictions=baseline_map,
        seeds=seeds,
        bootstrap_replicates=bootstrap_replicates,
        permutation_replicates=permutation_replicates,
    )
    official_budget = population == OFFICIAL_POPULATION and iterations == OFFICIAL_ITERATIONS
    passes = bool(
        official_budget
        and statistics["relative_improvement_percent"] >= 2.0
        and statistics["bootstrap_95_ci_absolute_improvement"][0] > 0.0
        and statistics["permutation_p_one_sided"] < 0.05
    )
    claim_status = (
        "mainline_candidate_exact_hoa_grouped_win_pending_external_validation"
        if passes
        else "exact_hoa_grouped_not_exceeded" if official_budget else "smoke_only_nonclaim_budget"
    )
    metrics = {
        "status": "completed",
        "direction": "salt-cavern scalar long-term stability prediction",
        "claim_status": claim_status,
        "paper_claim_status": "not_field_sota_claim",
        "valid_sota_exceedance": False,
        "valid_field_sota_exceedance": False,
        "grouped_benchmark_exact_hoa_exceedance": passes,
        "sota_claim_allowed": False,
        "protocol_name": config["protocol"],
        "same_protocol_compatible": True,
        "strong_baseline": strongest["model"],
        "strongest_exact_hoa_grouped_baseline": strongest,
        "candidate": "physics_extra_trees",
        "primary_metric": "macro target-range-normalized MAE",
        "paired_statistics": statistics,
        "official_budget_executed": official_budget,
        "data_hashes": data_hashes,
        "source_license_status": "official_repository_missing_explicit_license",
        "next_action": (
            "source-study grouped or independent external validation"
            if passes
            else "do not claim; inspect exact-HOA error modes before any structural candidate upgrade"
        ),
    }
    _write_csv(out_dir / "predictions.csv", prediction_rows)
    _write_csv(out_dir / "per_seed_metrics.csv", per_seed_metrics)
    _write_csv(out_dir / "model_selection.csv", selection_rows)
    _write_json(out_dir / "repeated_seed_summary.json", summaries)
    _write_json(
        out_dir / "leakage_audit.json",
        {
            "group_count": 85,
            "grouping_rule": "14-of-15 connected components frozen before fitting",
            "outer_fold_audit": fold_audit,
            "group_overlap_violations": sum(row["group_overlap_count"] for row in fold_audit),
        },
    )
    _write_json(out_dir / "metrics.json", metrics)
    _write_json(
        out_dir / "sota_comparison.json",
        {
            "claim_status": claim_status,
            "paper_claim_status": "not_field_sota_claim",
            "valid_sota_exceedance": False,
            "valid_field_sota_exceedance": False,
            "grouped_benchmark_exact_hoa_exceedance": passes,
            "sota_claim_allowed": False,
            "protocol_name": config["protocol"],
            "same_protocol_compatible": True,
            "strongest_exact_hoa_grouped_baseline": strongest,
            "candidate": "physics_extra_trees",
            "paired_statistics": statistics,
            "data_hashes": data_hashes,
            "source_license_status": "official_repository_missing_explicit_license",
            "remaining_gates": ["source-study or external validation", "repository license clarification"],
        },
    )
    _write_csv(
        out_dir / "recommendations.csv",
        [{"rank": 1, "action": metrics["next_action"], "claim_status": claim_status}],
    )
    metrics["figure_status"] = _write_figure(
        out_dir,
        summaries,
        statistics,
        candidate_std=float(candidate_metrics["candidate_summary"]["macro_nmae_std"]),
    )
    _write_json(out_dir / "metrics.json", metrics)
    config["status"] = "completed"
    _write_json(out_dir / "run_config.json", config)
    return metrics


def _execute_tasks(tasks: list[dict[str, Any]], task_dir: Path, workers: int, retries: int) -> dict[str, Any]:
    results: dict[str, Any] = {}
    pending: list[dict[str, Any]] = []
    for task in tasks:
        path = task_dir / f"{task['task_id']}.json"
        if path.exists():
            result = json.loads(path.read_text(encoding="utf-8"))
            if result.get("task_signature") != _task_signature(task):
                raise RuntimeError(f"Task signature mismatch for {task['task_id']}")
            results[task["task_id"]] = result
        else:
            pending.append(task)
    attempts = {task["task_id"]: 0 for task in pending}
    while pending:
        failed: list[dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_run_optimizer_task, task): task for task in pending}
            for future in as_completed(futures):
                task = futures[future]
                task_id = task["task_id"]
                try:
                    result = future.result()
                    _atomic_json(task_dir / f"{task_id}.json", result)
                    results[task_id] = result
                    print(f"[exact-hoa] task={task_id} status=completed", flush=True)
                except Exception as exc:
                    attempts[task_id] += 1
                    if attempts[task_id] > retries:
                        raise RuntimeError(f"HOA task failed after retry: {task_id}") from exc
                    print(f"[exact-hoa] task={task_id} status=retry error={type(exc).__name__}:{exc}", flush=True)
                    failed.append(task)
        pending = failed
    return results


def _run_optimizer_task(task: dict[str, Any]) -> dict[str, Any]:
    model_name = task["model_name"]
    x = np.asarray(task["x_train"], dtype=float)
    y = np.asarray(task["y_train"], dtype=float)
    groups = np.asarray(task["groups_train"], dtype=int)
    folds = list(GroupKFold(n_splits=task["inner_splits"]).split(x, groups=groups))
    cache: dict[tuple[Any, ...], float] = {}

    def objective(position: np.ndarray) -> float:
        params = canonical_official_params(model_name, position)
        key = tuple(params[name] for name in params)
        if key not in cache:
            errors = []
            for train_index, validation_index in folds:
                model = _make_model(model_name, params)
                model.fit(x[train_index], y[train_index])
                prediction = _predict(model, x[validation_index])
                errors.append(math.sqrt(mean_squared_error(y[validation_index], prediction)))
            cache[key] = float(np.mean(errors))
        return cache[key]

    lower, upper = OFFICIAL_BOUNDS[model_name]
    hoa_seed = _derived_seed(task["seed"], task["fold"], task["target"], model_name)
    result = official_hoa(
        population=task["population"],
        iterations=task["iterations"],
        lower_bounds=lower,
        upper_bounds=upper,
        objective=objective,
        seed=hoa_seed,
    )
    result.update(
        {
            "task_id": task["task_id"],
            "task_signature": _task_signature(task),
            "hoa_seed": hoa_seed,
            "best_params": canonical_official_params(model_name, result["best_position"]),
            "unique_parameter_evaluations": len(cache),
            "cache_hits": result["objective_calls"] - len(cache),
        }
    )
    return result


def _fit_grouped_stack(*, x_train, y_train, groups_train, x_test, selected, inner_splits) -> np.ndarray:
    oof = np.full((len(x_train), len(BASE_MODELS)), np.nan)
    folds = list(GroupKFold(n_splits=inner_splits).split(x_train, groups=groups_train))
    for train_index, validation_index in folds:
        for column, model_name in enumerate(BASE_MODELS):
            model = _make_model(model_name, selected[model_name])
            model.fit(x_train[train_index], y_train[train_index])
            oof[validation_index, column] = _predict(model, x_train[validation_index])
    if not np.isfinite(oof).all():
        raise RuntimeError("Grouped stacking OOF matrix is incomplete")
    meta = LinearRegression().fit(oof, y_train)
    test_features = []
    for model_name in BASE_MODELS:
        model = _make_model(model_name, selected[model_name])
        model.fit(x_train, y_train)
        test_features.append(_predict(model, x_test))
    return meta.predict(np.column_stack(test_features))


def _make_model(model_name: str, params: dict[str, Any]):
    if model_name == "hoa_random_forest":
        return RandomForestRegressor(**params, random_state=42, n_jobs=1)
    if model_name == "hoa_xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(
            **params,
            gamma=0.0,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=1,
            verbosity=0,
        )
    if model_name == "hoa_lightgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(**params, random_state=42, n_jobs=1, verbosity=-1)
    raise ValueError(model_name)


def _predict(model, x: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="X does not have valid feature names, but LGBMRegressor was fitted with feature names",
            category=UserWarning,
            module="sklearn.utils.validation",
        )
        return np.asarray(model.predict(x), dtype=float)


def _collect_seed_outputs(rows, targets, predictions, seed, output_rows, metric_rows) -> None:
    scales = {target: float(np.ptp(targets[target])) for target in TARGET_NAMES}
    for model_name in MODEL_ORDER:
        target_metrics = {}
        for target in TARGET_NAMES:
            estimate = np.asarray(predictions[model_name][target], dtype=float)
            if not np.isfinite(estimate).all():
                raise RuntimeError(f"Non-finite predictions for {model_name}/{target}")
            truth = targets[target]
            target_metrics[target] = _metrics(truth, estimate, scales[target])
            for row, actual, predicted in zip(rows, truth, estimate):
                output_rows.append(
                    {
                        "protocol": "leakage_safe_grouped",
                        "seed": seed,
                        "model": model_name,
                        "source_split": row["split"],
                        "row_id": row["row_id"],
                        "target": target,
                        "actual": actual,
                        "prediction": predicted,
                        "absolute_error": abs(actual - predicted),
                    }
                )
        metric_rows.append(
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


def _summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[row["model"]].append(row)
    output = []
    for model in MODEL_ORDER:
        values = np.asarray([row["macro_nmae"] for row in buckets[model]], dtype=float)
        output.append(
            {
                "protocol": "leakage_safe_grouped",
                "model": model,
                "seeds": len(values),
                "macro_nmae_mean": float(values.mean()),
                "macro_nmae_std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "macro_nmae_values": values.tolist(),
                "md_r2_mean": float(np.mean([row["md_r2"] for row in buckets[model]])),
                "rv_r2_mean": float(np.mean([row["rv_r2"] for row in buckets[model]])),
            }
        )
    return output


def _baseline_map(rows, model_name, seeds):
    result = {
        (int(row["seed"]), row["source_split"], int(row["row_id"]), row["target"]): float(row["prediction"])
        for row in rows
        if row["model"] == model_name and int(row["seed"]) in seeds
    }
    expected = len(seeds) * 419 * len(TARGET_NAMES)
    if len(result) != expected:
        raise RuntimeError(f"Expected {expected} exact-HOA predictions, observed {len(result)}")
    return result


def _metrics(actual, predicted, scale):
    return {
        "r2": float(r2_score(actual, predicted)),
        "rmse": float(math.sqrt(mean_squared_error(actual, predicted))),
        "mae": float(mean_absolute_error(actual, predicted)),
        "nmae": float(mean_absolute_error(actual, predicted) / scale),
    }


def _read_rows(path: Path) -> list[dict[str, Any]]:
    rows = _read_csv(path)
    if not rows:
        raise ValueError(f"No rows in {path}")
    for row in rows:
        row["row_id"] = int(row["row_id"])
        for name in FEATURE_NAMES + TARGET_NAMES:
            row[name] = float(row[name])
    return rows


def _matrix(rows):
    x = np.asarray([[row[name] for name in FEATURE_NAMES] for row in rows], dtype=float)
    return x, {target: np.asarray([row[target] for row in rows], dtype=float) for target in TARGET_NAMES}


def _derived_seed(seed: int, fold: int, target: str, model_name: str) -> int:
    token = f"{seed}|{fold}|{target}|{model_name}".encode()
    return int.from_bytes(hashlib.sha256(token).digest()[:4], "big")


def _task_signature(task: dict[str, Any]) -> str:
    digest = hashlib.sha256()
    digest.update(ADAPTER_PROTOCOL_VERSION.encode())
    for key in ("seed", "fold", "target", "model_name", "inner_splits", "population", "iterations"):
        digest.update(f"{key}={task[key]}|".encode())
    for key in ("x_train", "y_train", "groups_train"):
        value = np.ascontiguousarray(task[key])
        digest.update(str(value.dtype).encode())
        digest.update(str(value.shape).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _versions() -> dict[str, str]:
    import importlib.metadata

    return {
        "python": platform.python_version(),
        **{name: importlib.metadata.version(name) for name in ("numpy", "scikit-learn", "xgboost", "lightgbm")},
    }


def _read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _write_figure(
    out_dir: Path,
    summaries: list[dict[str, Any]],
    statistics: dict[str, Any],
    *,
    candidate_std: float,
) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["HOA-LGBM", "HOA-XGB", "HOA-RF", "HOA stack", "Physics ExtraTrees"]
    means = [row["macro_nmae_mean"] for row in summaries] + [statistics["candidate_macro_nmae_from_paired_rows"]]
    errors = [row["macro_nmae_std"] for row in summaries] + [candidate_std]
    colors = ["#FAE6D7", "#F3C7BF", "#F7DC7C", "#B4DDF4", "#579FCA"]
    plt.rcParams.update({"font.family": "Arial", "font.size": 7, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(4.6, 2.9), dpi=450)
    ax.bar(range(len(means)), means, yerr=errors, capsize=2.5, color=colors, edgecolor="#333333", linewidth=0.5)
    ax.set_ylabel("Macro normalized MAE")
    ax.set_xlabel("Leakage-safe grouped model")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout(pad=0.6)
    figure_dir = out_dir / "figures"
    figure_dir.mkdir(exist_ok=True)
    path = figure_dir / "salt_cavern_scalar_419_exact_hoa_comparison.pdf"
    fig.savefig(path)
    plt.close(fig)
    return f"written:{path}"
