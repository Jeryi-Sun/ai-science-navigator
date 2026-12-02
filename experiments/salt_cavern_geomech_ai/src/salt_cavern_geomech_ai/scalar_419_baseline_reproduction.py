"""Reproduce strong external scalar architectures on the public 419-case benchmark."""

from __future__ import annotations

import csv
import importlib.metadata
import json
import math
import platform
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .scalar_419_benchmark import FEATURE_NAMES, TARGET_NAMES, assign_neighbor_component_groups


MODEL_ORDER = ["ann_mlp", "xgboost", "lightgbm", "random_forest", "hybrid_stacking"]
BASE_MODEL_NAMES = ["xgboost", "lightgbm", "random_forest"]

PARAMETER_GRIDS: dict[str, list[dict[str, Any]]] = {
    "ann_mlp": [
        {"hidden_layer_sizes": (32, 16), "alpha": 1e-3, "learning_rate_init": 1e-3},
        {"hidden_layer_sizes": (64, 32), "alpha": 1e-3, "learning_rate_init": 5e-4},
        {"hidden_layer_sizes": (64, 32, 16), "alpha": 1e-2, "learning_rate_init": 5e-4},
    ],
    "xgboost": [
        {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 3, "colsample_bytree": 0.9},
        {"n_estimators": 300, "learning_rate": 0.03, "max_depth": 5, "colsample_bytree": 0.9},
        {"n_estimators": 150, "learning_rate": 0.10, "max_depth": 2, "colsample_bytree": 1.0},
    ],
    "lightgbm": [
        {"n_estimators": 200, "learning_rate": 0.03, "max_depth": 4, "num_leaves": 15},
        {"n_estimators": 300, "learning_rate": 0.03, "max_depth": 6, "num_leaves": 31},
        {"n_estimators": 150, "learning_rate": 0.05, "max_depth": 3, "num_leaves": 15},
    ],
    "random_forest": [
        {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1},
        {"n_estimators": 300, "max_depth": 10, "min_samples_leaf": 1},
        {"n_estimators": 300, "max_depth": 10, "min_samples_leaf": 2},
    ],
}


def reproduce_scalar_419_baselines(
    *,
    train_csv: Path,
    test_csv: Path,
    leakage_audit_json: Path,
    out_dir: Path,
    seeds: list[int],
    outer_splits: int = 5,
    inner_splits: int = 3,
) -> dict[str, Any]:
    """Run five strong external architectures under published and grouped protocols."""

    _require_external_dependencies()
    out_dir.mkdir(parents=True, exist_ok=True)
    train_rows = _read_rows(train_csv)
    test_rows = _read_rows(test_csv)
    all_rows = train_rows + test_rows
    leakage_audit = json.loads(leakage_audit_json.read_text(encoding="utf-8"))

    grouped_ids = np.asarray(assign_neighbor_component_groups(all_rows), dtype=int)
    if len(set(grouped_ids.tolist())) != 85:
        raise ValueError(f"Expected 85 frozen groups, observed {len(set(grouped_ids.tolist()))}")

    predictions: list[dict[str, Any]] = []
    run_metrics: list[dict[str, Any]] = []
    selection_records: list[dict[str, Any]] = []
    group_fold_audit: list[dict[str, Any]] = []

    for seed in seeds:
        print(f"[scalar-419] seed={seed} protocol=published_row_split status=started", flush=True)
        published = _run_published_protocol(
            train_rows=train_rows,
            test_rows=test_rows,
            seed=seed,
            inner_splits=inner_splits,
        )
        _collect_protocol_outputs(
            protocol="published_row_split",
            seed=seed,
            rows=test_rows,
            outputs=published,
            predictions=predictions,
            run_metrics=run_metrics,
            selection_records=selection_records,
        )
        print(f"[scalar-419] seed={seed} protocol=published_row_split status=completed", flush=True)

        print(f"[scalar-419] seed={seed} protocol=leakage_safe_grouped status=started", flush=True)
        grouped = _run_grouped_protocol(
            rows=all_rows,
            groups=grouped_ids,
            seed=seed,
            outer_splits=outer_splits,
            inner_splits=inner_splits,
        )
        _collect_protocol_outputs(
            protocol="leakage_safe_grouped",
            seed=seed,
            rows=all_rows,
            outputs=grouped,
            predictions=predictions,
            run_metrics=run_metrics,
            selection_records=selection_records,
        )
        group_fold_audit.extend(grouped["group_fold_audit"])
        print(f"[scalar-419] seed={seed} protocol=leakage_safe_grouped status=completed", flush=True)

    summary = _summarize_runs(run_metrics)
    strongest_grouped = min(
        (row for row in summary if row["protocol"] == "leakage_safe_grouped"),
        key=lambda row: row["macro_nmae_mean"],
    )
    strongest_published = min(
        (row for row in summary if row["protocol"] == "published_row_split"),
        key=lambda row: row["macro_nmae_mean"],
    )

    _write_csv(out_dir / "predictions.csv", predictions)
    _write_csv(out_dir / "per_seed_metrics.csv", run_metrics)
    _write_csv(out_dir / "model_selection.csv", selection_records)
    _write_json(out_dir / "repeated_seed_summary.json", summary)
    _write_json(
        out_dir / "leakage_audit.json",
        {
            "source_materialization_audit": leakage_audit,
            "group_count": 85,
            "grouping_rule": "14-of-15 connected components frozen before model fitting",
            "outer_fold_audit": group_fold_audit,
            "group_overlap_violations": sum(row["group_overlap_count"] for row in group_fold_audit),
        },
    )

    metrics = {
        "status": "salt_cavern_scalar_419_external_architecture_reproduction_completed",
        "claim_status": "external_strong_baselines_reproduced_grouped_candidate_not_started",
        "paper_claim_status": "not_sota_claim",
        "valid_sota_exceedance": False,
        "sota_claim_allowed": False,
        "benchmark_name": "public_salt_cavern_scalar_stability_419_v1",
        "direction": "salt-cavern scalar long-term stability prediction",
        "protocols": ["published_row_split", "leakage_safe_grouped"],
        "seeds": seeds,
        "model_families": MODEL_ORDER,
        "strongest_published_architecture": strongest_published,
        "strongest_grouped_baseline": strongest_grouped,
        "primary_metric": "macro target-range-normalized MAE across MD and RV",
        "strong_baseline": strongest_grouped["model"],
        "test_result": "five_external_architectures_reproduced_grouped_baseline_selected_no_candidate_claim",
        "exact_official_hoa_reproduction_status": "pending_exact_official_optimizer_reproduction",
        "next_action": "perform_error_analysis_then_train_only_motivated_candidate_against_strongest_grouped_baseline",
    }
    run_config = {
        "train_csv": str(train_csv),
        "test_csv": str(test_csv),
        "leakage_audit_json": str(leakage_audit_json),
        "seeds": seeds,
        "outer_splits": outer_splits,
        "inner_splits": inner_splits,
        "parameter_grids": PARAMETER_GRIDS,
        "official_architecture_components": BASE_MODEL_NAMES,
        "bounded_model_selection": True,
        "full_official_hoa_population": 120,
        "full_official_hoa_iterations": 200,
        "full_official_hoa_executed": False,
        "software_versions": _software_versions(),
        "this_artifact_trains_ai_models": True,
    }
    sota_comparison = {
        "claim_status": metrics["claim_status"],
        "paper_claim_status": "not_sota_claim",
        "valid_sota_exceedance": False,
        "sota_claim_allowed": False,
        "published_predictions_verified_in_prior_gate": True,
        "external_architectures_reproduced": MODEL_ORDER,
        "exact_official_hoa_reproduced": False,
        "strongest_grouped_baseline": strongest_grouped,
        "reason": "No candidate was trained; bounded train-only model selection is not the exact stochastic HOA run.",
    }
    _write_json(out_dir / "metrics.json", metrics)
    _write_json(out_dir / "run_config.json", run_config)
    _write_json(out_dir / "sota_comparison.json", sota_comparison)
    _write_recommendations(out_dir / "recommendations.csv", metrics)
    metrics["figure_status"] = _write_summary_figure(out_dir, summary)
    _write_json(out_dir / "metrics.json", metrics)
    return metrics


def _run_published_protocol(
    *, train_rows: list[dict[str, Any]], test_rows: list[dict[str, Any]], seed: int, inner_splits: int
) -> dict[str, Any]:
    x_train, targets_train = _matrix(train_rows)
    x_test, targets_test = _matrix(test_rows)
    predictions: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
    selections: list[dict[str, Any]] = []
    for target_name in TARGET_NAMES:
        y_train = targets_train[target_name]
        for model_name in MODEL_ORDER[:-1]:
            params, cv_rmse = _select_params(
                model_name=model_name,
                x=x_train,
                y=y_train,
                groups=None,
                seed=seed,
                inner_splits=inner_splits,
            )
            model = _make_model(model_name, params, seed)
            model.fit(x_train, y_train)
            predictions[model_name][target_name] = _predict(model, x_test)
            selections.append(
                {
                    "target": target_name,
                    "model": model_name,
                    "fold": "published_train",
                    "parameters": params,
                    "inner_cv_rmse": cv_rmse,
                }
            )
        stack_prediction, stack_record = _fit_group_aware_stack(
            x_train=x_train,
            y_train=y_train,
            x_test=x_test,
            groups=None,
            seed=seed,
            inner_splits=inner_splits,
        )
        predictions["hybrid_stacking"][target_name] = stack_prediction
        selections.append({"target": target_name, "model": "hybrid_stacking", "fold": "published_train", **stack_record})
    return {"predictions": predictions, "truth": targets_test, "selections": selections, "group_fold_audit": []}


def _run_grouped_protocol(
    *, rows: list[dict[str, Any]], groups: np.ndarray, seed: int, outer_splits: int, inner_splits: int
) -> dict[str, Any]:
    x, targets = _matrix(rows)
    predictions: dict[str, dict[str, np.ndarray]] = {
        model: {target: np.full(len(rows), np.nan, dtype=float) for target in TARGET_NAMES}
        for model in MODEL_ORDER
    }
    selections: list[dict[str, Any]] = []
    fold_audit: list[dict[str, Any]] = []
    splitter = GroupKFold(n_splits=outer_splits)
    for outer_fold, (train_index, test_index) in enumerate(splitter.split(x, groups=groups)):
        train_groups = groups[train_index]
        test_groups = groups[test_index]
        overlap = set(train_groups.tolist()) & set(test_groups.tolist())
        if overlap:
            raise RuntimeError(f"Group leakage in outer fold {outer_fold}: {sorted(overlap)}")
        fold_audit.append(
            {
                "seed": seed,
                "outer_fold": outer_fold,
                "train_rows": len(train_index),
                "test_rows": len(test_index),
                "train_groups": len(set(train_groups.tolist())),
                "test_groups": len(set(test_groups.tolist())),
                "group_overlap_count": 0,
            }
        )
        for target_name in TARGET_NAMES:
            y = targets[target_name]
            for model_name in MODEL_ORDER[:-1]:
                params, cv_rmse = _select_params(
                    model_name=model_name,
                    x=x[train_index],
                    y=y[train_index],
                    groups=train_groups,
                    seed=seed,
                    inner_splits=inner_splits,
                )
                model = _make_model(model_name, params, seed)
                model.fit(x[train_index], y[train_index])
                predictions[model_name][target_name][test_index] = _predict(model, x[test_index])
                selections.append(
                    {
                        "target": target_name,
                        "model": model_name,
                        "fold": outer_fold,
                        "parameters": params,
                        "inner_cv_rmse": cv_rmse,
                    }
                )
            stack_prediction, stack_record = _fit_group_aware_stack(
                x_train=x[train_index],
                y_train=y[train_index],
                x_test=x[test_index],
                groups=train_groups,
                seed=seed,
                inner_splits=inner_splits,
            )
            predictions["hybrid_stacking"][target_name][test_index] = stack_prediction
            selections.append(
                {"target": target_name, "model": "hybrid_stacking", "fold": outer_fold, **stack_record}
            )
    for model_predictions in predictions.values():
        for values in model_predictions.values():
            if not np.isfinite(values).all():
                raise RuntimeError("Grouped protocol produced missing or non-finite predictions")
    return {"predictions": predictions, "truth": targets, "selections": selections, "group_fold_audit": fold_audit}


def _select_params(
    *, model_name: str, x: np.ndarray, y: np.ndarray, groups: np.ndarray | None, seed: int, inner_splits: int
) -> tuple[dict[str, Any], float]:
    best_params: dict[str, Any] | None = None
    best_rmse = float("inf")
    for params in PARAMETER_GRIDS[model_name]:
        fold_errors = []
        for train_index, validation_index in _split_indices(x, groups, inner_splits):
            model = _make_model(model_name, params, seed)
            model.fit(x[train_index], y[train_index])
            prediction = _predict(model, x[validation_index])
            fold_errors.append(math.sqrt(mean_squared_error(y[validation_index], prediction)))
        mean_rmse = float(np.mean(fold_errors))
        if mean_rmse < best_rmse:
            best_rmse = mean_rmse
            best_params = dict(params)
    if best_params is None:
        raise RuntimeError(f"No valid parameters selected for {model_name}")
    return best_params, best_rmse


def _fit_group_aware_stack(
    *,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    groups: np.ndarray | None,
    seed: int,
    inner_splits: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    selected: dict[str, dict[str, Any]] = {}
    cv_scores: dict[str, float] = {}
    for model_name in BASE_MODEL_NAMES:
        params, score = _select_params(
            model_name=model_name,
            x=x_train,
            y=y_train,
            groups=groups,
            seed=seed,
            inner_splits=inner_splits,
        )
        selected[model_name] = params
        cv_scores[model_name] = score

    oof = np.full((len(x_train), len(BASE_MODEL_NAMES)), np.nan, dtype=float)
    for train_index, validation_index in _split_indices(x_train, groups, inner_splits):
        for model_index, model_name in enumerate(BASE_MODEL_NAMES):
            model = _make_model(model_name, selected[model_name], seed)
            model.fit(x_train[train_index], y_train[train_index])
            oof[validation_index, model_index] = _predict(model, x_train[validation_index])
    if not np.isfinite(oof).all():
        raise RuntimeError("Stacking OOF predictions are incomplete")
    meta = LinearRegression()
    meta.fit(oof, y_train)
    test_meta = np.column_stack(
        [
            _fit_predict(_make_model(model_name, selected[model_name], seed), x_train, y_train, x_test)
            for model_name in BASE_MODEL_NAMES
        ]
    )
    return meta.predict(test_meta), {
        "parameters": selected,
        "inner_cv_rmse": cv_scores,
        "meta_coefficients": meta.coef_.tolist(),
        "meta_intercept": float(meta.intercept_),
    }


def _split_indices(x: np.ndarray, groups: np.ndarray | None, n_splits: int) -> Iterable[tuple[np.ndarray, np.ndarray]]:
    if groups is None:
        return KFold(n_splits=n_splits, shuffle=False).split(x)
    unique_groups = len(set(groups.tolist()))
    if unique_groups < n_splits:
        raise ValueError(f"Need {n_splits} inner groups, observed {unique_groups}")
    return GroupKFold(n_splits=n_splits).split(x, groups=groups)


def _make_model(model_name: str, params: dict[str, Any], seed: int):
    if model_name == "ann_mlp":
        return make_pipeline(
            StandardScaler(),
            MLPRegressor(
                **params,
                random_state=seed,
                max_iter=3000,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=80,
            ),
        )
    if model_name == "random_forest":
        return RandomForestRegressor(**params, random_state=seed, n_jobs=4)
    if model_name == "xgboost":
        from xgboost import XGBRegressor

        return XGBRegressor(
            **params,
            objective="reg:squarederror",
            random_state=seed,
            n_jobs=4,
            subsample=1.0,
            gamma=0.0,
        )
    if model_name == "lightgbm":
        from lightgbm import LGBMRegressor

        return LGBMRegressor(**params, random_state=seed, n_jobs=4, verbosity=-1)
    raise ValueError(f"Unsupported model: {model_name}")


def _fit_predict(model, x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    model.fit(x_train, y_train)
    return _predict(model, x_test)


def _predict(model, x: np.ndarray) -> np.ndarray:
    """Predict while suppressing one known LightGBM/sklearn interoperability warning."""

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="X does not have valid feature names, but LGBMRegressor was fitted with feature names",
            category=UserWarning,
            module="sklearn.utils.validation",
        )
        return np.asarray(model.predict(x), dtype=float)


def _collect_protocol_outputs(
    *,
    protocol: str,
    seed: int,
    rows: list[dict[str, Any]],
    outputs: dict[str, Any],
    predictions: list[dict[str, Any]],
    run_metrics: list[dict[str, Any]],
    selection_records: list[dict[str, Any]],
) -> None:
    target_scales = {
        target: float(np.ptp(outputs["truth"][target])) for target in TARGET_NAMES
    }
    model_target_metrics: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for model_name in MODEL_ORDER:
        for target_name in TARGET_NAMES:
            truth = outputs["truth"][target_name]
            predicted = np.asarray(outputs["predictions"][model_name][target_name], dtype=float)
            target_metrics = _metrics(truth, predicted, target_scales[target_name])
            model_target_metrics[model_name][target_name] = target_metrics
            for row, actual, prediction in zip(rows, truth, predicted):
                predictions.append(
                    {
                        "protocol": protocol,
                        "seed": seed,
                        "model": model_name,
                        "source_split": row["split"],
                        "row_id": row["row_id"],
                        "target": target_name,
                        "actual": actual,
                        "prediction": prediction,
                        "absolute_error": abs(actual - prediction),
                    }
                )
        run_metrics.append(
            {
                "protocol": protocol,
                "seed": seed,
                "model": model_name,
                "macro_nmae": float(
                    np.mean([model_target_metrics[model_name][target]["nmae"] for target in TARGET_NAMES])
                ),
                "md_r2": model_target_metrics[model_name]["maximum_displacement"]["r2"],
                "md_rmse": model_target_metrics[model_name]["maximum_displacement"]["rmse"],
                "md_mae": model_target_metrics[model_name]["maximum_displacement"]["mae"],
                "rv_r2": model_target_metrics[model_name]["volume_reduction"]["r2"],
                "rv_rmse": model_target_metrics[model_name]["volume_reduction"]["rmse"],
                "rv_mae": model_target_metrics[model_name]["volume_reduction"]["mae"],
            }
        )
    for record in outputs["selections"]:
        selection_records.append(
            {
                "protocol": protocol,
                "seed": seed,
                "target": record["target"],
                "model": record["model"],
                "fold": record["fold"],
                "parameters_json": json.dumps(record["parameters"], sort_keys=True),
                "inner_cv_rmse_json": json.dumps(record["inner_cv_rmse"], sort_keys=True),
                "meta_coefficients_json": json.dumps(record.get("meta_coefficients")),
                "meta_intercept": record.get("meta_intercept", ""),
            }
        )


def _metrics(actual: np.ndarray, predicted: np.ndarray, target_scale: float) -> dict[str, float]:
    if target_scale <= 0:
        raise ValueError("Target range must be positive")
    return {
        "r2": float(r2_score(actual, predicted)),
        "rmse": float(math.sqrt(mean_squared_error(actual, predicted))),
        "mae": float(mean_absolute_error(actual, predicted)),
        "nmae": float(mean_absolute_error(actual, predicted) / target_scale),
    }


def _matrix(rows: list[dict[str, Any]]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    x = np.asarray([[float(row[name]) for name in FEATURE_NAMES] for row in rows], dtype=float)
    targets = {
        target: np.asarray([float(row[target]) for row in rows], dtype=float) for target in TARGET_NAMES
    }
    return x, targets


def _read_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No rows in {path}")
    for row in rows:
        row["row_id"] = int(row["row_id"])
        for name in FEATURE_NAMES + [
            "maximum_displacement",
            "predicted_maximum_displacement",
            "volume_reduction",
            "predicted_volume_reduction",
        ]:
            row[name] = float(row[name])
    return rows


def _summarize_runs(run_metrics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in run_metrics:
        buckets[(row["protocol"], row["model"])].append(row)
    summary = []
    for (protocol, model), rows in sorted(buckets.items()):
        values = np.asarray([row["macro_nmae"] for row in rows], dtype=float)
        summary.append(
            {
                "protocol": protocol,
                "model": model,
                "seeds": len(rows),
                "macro_nmae_mean": float(values.mean()),
                "macro_nmae_std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "macro_nmae_values": values.tolist(),
                "md_r2_mean": float(np.mean([row["md_r2"] for row in rows])),
                "rv_r2_mean": float(np.mean([row["rv_r2"] for row in rows])),
            }
        )
    return summary


def _software_versions() -> dict[str, str]:
    packages = ["numpy", "scikit-learn", "xgboost", "lightgbm", "opfunu", "matplotlib"]
    versions = {name: importlib.metadata.version(name) for name in packages}
    versions["python"] = platform.python_version()
    return versions


def _require_external_dependencies() -> None:
    missing = []
    for package, module in [("xgboost", "xgboost"), ("lightgbm", "lightgbm"), ("opfunu", "opfunu")]:
        try:
            importlib.metadata.version(package)
            __import__(module)
        except Exception as exc:
            missing.append(f"{package}:{type(exc).__name__}:{exc}")
    if missing:
        raise RuntimeError(f"Required official-baseline dependencies unavailable: {missing}")


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_recommendations(path: Path, metrics: dict[str, Any]) -> None:
    _write_csv(
        path,
        [
            {
                "rank": 1,
                "action": metrics["next_action"],
                "reason": metrics["test_result"],
                "claim_status": metrics["claim_status"],
            }
        ],
    )


def _write_summary_figure(out_dir: Path, summary: list[dict[str, Any]]) -> str:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        return f"skipped_missing_matplotlib:{type(exc).__name__}"
    grouped = {row["model"]: row for row in summary if row["protocol"] == "leakage_safe_grouped"}
    means = [grouped[name]["macro_nmae_mean"] for name in MODEL_ORDER]
    errors = [grouped[name]["macro_nmae_std"] for name in MODEL_ORDER]
    labels = ["ANN", "XGBoost", "LightGBM", "Random forest", "Hybrid stacking"]
    colors = ["#FAE6D7", "#F3C7BF", "#F7DC7C", "#B4DDF4", "#579FCA"]
    plt.rcParams.update({"font.family": "Arial", "font.size": 7, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(4.4, 2.8), dpi=450)
    ax.bar(range(len(means)), means, yerr=errors, capsize=2.5, color=colors, edgecolor="#333333", linewidth=0.5)
    ax.set_ylabel("Macro normalized MAE")
    ax.set_xlabel("External architecture baseline")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout(pad=0.6)
    figure_dir = out_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    path = figure_dir / "salt_cavern_scalar_419_grouped_baselines.pdf"
    fig.savefig(path)
    plt.close(fig)
    return f"written:{path}"
