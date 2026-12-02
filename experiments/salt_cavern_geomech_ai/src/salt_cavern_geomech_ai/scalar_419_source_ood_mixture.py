"""Source-cross-fitted OOD mixture for salt-cavern stability prediction."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .scalar_419_baseline_reproduction import _read_rows
from .scalar_419_benchmark import FEATURE_NAMES, TARGET_NAMES
from .scalar_419_candidate import _extra_trees, physics_features
from .scalar_419_source_studies import reconstruct_source_studies


MODEL_ORDER = (
    "equal_raw_physics_blend",
    "positive_linear_raw_physics_stack",
    "source_oof_ood_ridge_mixture",
)
FULL_CANDIDATE = "source_oof_ood_ridge_mixture"
PROTOCOL = "source_study_grouped_5fold_ood_mixture_v1"


def run_source_ood_mixture(
    *,
    train_csv: Path,
    test_csv: Path,
    incumbent_predictions_csv: Path,
    out_dir: Path,
    seeds: list[int],
    outer_splits: int = 5,
    inner_splits: int = 3,
    bootstrap_replicates: int = 5000,
    permutation_replicates: int = 20000,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = _read_rows(train_csv) + _read_rows(test_csv)
    groups = np.asarray(reconstruct_source_studies(rows), dtype=int)
    raw_x = np.asarray([[float(row[name]) for name in FEATURE_NAMES] for row in rows], dtype=float)
    physics_x = physics_features(raw_x)
    targets = {
        target: np.asarray([float(row[target]) for row in rows], dtype=float)
        for target in TARGET_NAMES
    }
    predictions: list[dict[str, Any]] = []
    metrics_rows: list[dict[str, Any]] = []
    fold_audit = []
    meta_records = []
    outer_folds = list(GroupKFold(n_splits=outer_splits).split(raw_x, groups=groups))
    for seed in seeds:
        model_values = {
            model: {target: np.full(len(rows), np.nan) for target in TARGET_NAMES}
            for model in MODEL_ORDER
        }
        for fold, (train_index, test_index) in enumerate(outer_folds):
            overlap = set(groups[train_index]) & set(groups[test_index])
            if overlap:
                raise RuntimeError(f"Source leakage in fold {fold}: {sorted(overlap)}")
            fold_audit.append(
                {
                    "seed": seed,
                    "outer_fold": fold,
                    "train_rows": len(train_index),
                    "test_rows": len(test_index),
                    "train_sources": len(set(groups[train_index])),
                    "test_sources": len(set(groups[test_index])),
                    "group_overlap_count": 0,
                }
            )
            for target in TARGET_NAMES:
                output, meta = _fit_fold_target(
                    raw_train=raw_x[train_index],
                    physics_train=physics_x[train_index],
                    y_train=targets[target][train_index],
                    groups_train=groups[train_index],
                    raw_test=raw_x[test_index],
                    physics_test=physics_x[test_index],
                    seed=seed,
                    inner_splits=inner_splits,
                )
                for model in MODEL_ORDER:
                    model_values[model][target][test_index] = output[model]
                meta_records.append({"seed": seed, "outer_fold": fold, "target": target, **meta})
        _collect_outputs(rows, targets, model_values, seed, predictions, metrics_rows)
        print(f"[source-ood-mixture] seed={seed} status=completed", flush=True)

    summary = _summarize(metrics_rows)
    incumbent_rows = _read_csv(incumbent_predictions_csv)
    comparisons = {
        "bounded_random_forest": _paired_statistics(
            rows, groups, targets, predictions, FULL_CANDIDATE,
            incumbent_rows, "random_forest", seeds, bootstrap_replicates, permutation_replicates, 20260761,
        ),
        "incumbent_physics_extra_trees": _paired_statistics(
            rows, groups, targets, predictions, FULL_CANDIDATE,
            incumbent_rows, "physics_extra_trees", seeds, bootstrap_replicates, permutation_replicates, 20260762,
        ),
    }
    incumbent = comparisons["incumbent_physics_extra_trees"]
    passes_upgrade = bool(
        incumbent["relative_improvement_percent"] >= 2.0
        and incumbent["bootstrap_95_ci_absolute_improvement"][0] > 0.0
        and incumbent["permutation_p_one_sided"] < 0.05
    )
    claim_status = (
        "promising_source_holdout_model_upgrade_pending_exact_hoa"
        if passes_upgrade
        else (
            "promising_but_needs_modeling"
            if incumbent["absolute_improvement"] > 0.0
            else "source_holdout_ood_mixture_negative_control"
        )
    )
    data_hashes = {
        "train_csv_sha256": _sha256(train_csv),
        "test_csv_sha256": _sha256(test_csv),
        "incumbent_predictions_sha256": _sha256(incumbent_predictions_csv),
        "candidate_source_sha256": _sha256(Path(__file__)),
    }
    metrics = {
        "status": "completed",
        "direction": "salt-cavern scalar long-term stability prediction",
        "claim_status": claim_status,
        "paper_claim_status": "not_field_sota_claim",
        "valid_field_sota_exceedance": False,
        "source_holdout_model_upgrade": passes_upgrade,
        "sota_claim_allowed": False,
        "protocol_name": PROTOCOL,
        "candidate": FULL_CANDIDATE,
        "candidate_summary": next(row for row in summary if row["model"] == FULL_CANDIDATE),
        "paired_comparisons": comparisons,
        "primary_metric": "macro target-range-normalized MAE",
        "exact_official_hoa_status": "pending_under_source_study_protocol",
        "next_action": (
            "run exact HOA source-study comparator and ablate OOD interactions"
            if passes_upgrade
            else (
                "inspect target-specific physical extrapolation and design a training-only extrapolation-aware model"
                if incumbent["absolute_improvement"] > 0.0
                else "pause this gate family after documenting target-specific failure modes"
            )
        ),
    }
    _write_csv(out_dir / "predictions.csv", predictions)
    _write_csv(out_dir / "per_seed_metrics.csv", metrics_rows)
    _write_csv(out_dir / "meta_model_records.csv", meta_records)
    _write_json(out_dir / "repeated_seed_summary.json", summary)
    _write_json(
        out_dir / "leakage_audit.json",
        {
            "outer_fold_audit": fold_audit,
            "group_overlap_violations": sum(row["group_overlap_count"] for row in fold_audit),
            "meta_training": "inner source-GroupKFold OOF only",
            "test_source_id_used_as_feature": False,
        },
    )
    _write_json(
        out_dir / "run_config.json",
        {
            "seeds": seeds,
            "outer_splits": outer_splits,
            "inner_splits": inner_splits,
            "models": MODEL_ORDER,
            "base_models": "600-tree ExtraTrees on raw and physics features",
            "full_meta_model": "StandardScaler + Ridge(alpha=10.0)",
            "meta_features": [
                "raw_prediction", "physics_prediction", "prediction_mean", "prediction_difference",
                "absolute_disagreement", "raw_nearest_distance", "physics_nearest_distance",
                "raw_range_violation_fraction", "physics_range_violation_fraction",
                "difference_x_raw_range_violation", "difference_x_physics_range_violation",
                "difference_x_log_raw_distance", "difference_x_log_physics_distance",
                "twelve_mechanics_descriptors",
            ],
            "candidate_selection": "preregistered before outer-test execution; no test-selected variant",
            "data_hashes": data_hashes,
        },
    )
    _write_json(
        out_dir / "sota_comparison.json",
        {
            "claim_status": claim_status,
            "valid_field_sota_exceedance": False,
            "source_holdout_model_upgrade": passes_upgrade,
            "sota_claim_allowed": False,
            "paired_comparisons": comparisons,
            "blocking_gate": "exact HOA and independent/latest-data validation pending",
        },
    )
    _write_csv(
        out_dir / "recommendations.csv",
        [{"rank": 1, "action": metrics["next_action"], "claim_status": claim_status}],
    )
    metrics["figure_status"] = _write_figure(out_dir, summary, comparisons)
    _write_json(out_dir / "metrics.json", metrics)
    return metrics


def _fit_fold_target(*, raw_train, physics_train, y_train, groups_train, raw_test, physics_test, seed, inner_splits):
    raw_oof = np.full(len(raw_train), np.nan)
    physics_oof = np.full(len(raw_train), np.nan)
    meta_oof = np.full((len(raw_train), 13 + 12), np.nan)
    for inner_train, inner_valid in GroupKFold(n_splits=inner_splits).split(raw_train, groups=groups_train):
        raw_model = _extra_trees(seed)
        physics_model = _extra_trees(seed)
        raw_model.fit(raw_train[inner_train], y_train[inner_train])
        physics_model.fit(physics_train[inner_train], y_train[inner_train])
        raw_pred = raw_model.predict(raw_train[inner_valid])
        physics_pred = physics_model.predict(physics_train[inner_valid])
        raw_oof[inner_valid] = raw_pred
        physics_oof[inner_valid] = physics_pred
        meta_oof[inner_valid] = _meta_features(
            raw_train[inner_train], physics_train[inner_train],
            raw_train[inner_valid], physics_train[inner_valid], raw_pred, physics_pred,
        )
    if not np.isfinite(meta_oof).all():
        raise RuntimeError("Source-OOF meta features are incomplete")
    positive = LinearRegression(positive=True).fit(np.column_stack([raw_oof, physics_oof]), y_train)
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(meta_oof, y_train)
    raw_model = _extra_trees(seed)
    physics_model = _extra_trees(seed)
    raw_model.fit(raw_train, y_train)
    physics_model.fit(physics_train, y_train)
    raw_test_pred = raw_model.predict(raw_test)
    physics_test_pred = physics_model.predict(physics_test)
    test_meta = _meta_features(
        raw_train, physics_train, raw_test, physics_test, raw_test_pred, physics_test_pred
    )
    return (
        {
            "equal_raw_physics_blend": 0.5 * (raw_test_pred + physics_test_pred),
            "positive_linear_raw_physics_stack": positive.predict(np.column_stack([raw_test_pred, physics_test_pred])),
            "source_oof_ood_ridge_mixture": ridge.predict(test_meta),
        },
        {
            "positive_coefficients_json": json.dumps(positive.coef_.tolist()),
            "positive_intercept": float(positive.intercept_),
            "ridge_alpha": 10.0,
            "oof_rows": len(raw_train),
        },
    )


def _meta_features(train_raw, train_physics, query_raw, query_physics, raw_pred, physics_pred):
    raw_nearest, raw_outside = _shift_features(train_raw, query_raw)
    physics_nearest, physics_outside = _shift_features(train_physics, query_physics)
    difference = physics_pred - raw_pred
    core = np.column_stack(
        [
            raw_pred,
            physics_pred,
            0.5 * (raw_pred + physics_pred),
            difference,
            np.abs(difference),
            np.log1p(raw_nearest),
            np.log1p(physics_nearest),
            raw_outside,
            physics_outside,
            difference * raw_outside,
            difference * physics_outside,
            difference * np.log1p(raw_nearest),
            difference * np.log1p(physics_nearest),
        ]
    )
    return np.column_stack([core, query_physics[:, len(FEATURE_NAMES):]])


def _shift_features(train, query):
    median = np.median(train, axis=0)
    q1, q3 = np.quantile(train, [0.25, 0.75], axis=0)
    scale = np.where(q3 > q1, q3 - q1, np.std(train, axis=0))
    scale = np.where(scale > 0, scale, 1.0)
    train_scaled = (train - median) / scale
    query_scaled = (query - median) / scale
    nearest = np.asarray([
        np.sqrt(np.square(train_scaled - row).sum(axis=1)).min() for row in query_scaled
    ])
    outside = np.mean((query < train.min(axis=0)) | (query > train.max(axis=0)), axis=1)
    return nearest, outside


def _collect_outputs(rows, targets, values, seed, predictions, metric_rows):
    scales = {target: float(np.ptp(targets[target])) for target in TARGET_NAMES}
    for model in MODEL_ORDER:
        per_target = {}
        for target in TARGET_NAMES:
            truth = targets[target]
            estimate = np.asarray(values[model][target])
            if not np.isfinite(estimate).all():
                raise RuntimeError(f"Non-finite mixture prediction: {model}/{target}")
            error = np.abs(truth - estimate)
            per_target[target] = {
                "mae": float(error.mean()),
                "rmse": float(np.sqrt(np.square(truth - estimate).mean())),
                "r2": float(1 - np.square(truth - estimate).sum() / np.square(truth - truth.mean()).sum()),
                "nmae": float(error.mean() / scales[target]),
            }
            for row, actual, predicted in zip(rows, truth, estimate):
                predictions.append(
                    {"protocol": PROTOCOL, "seed": seed, "model": model, "source_split": row["split"],
                     "row_id": row["row_id"], "target": target, "actual": actual,
                     "prediction": predicted, "absolute_error": abs(actual - predicted)}
                )
        metric_rows.append(
            {"protocol": PROTOCOL, "seed": seed, "model": model,
             "macro_nmae": float(np.mean([per_target[t]["nmae"] for t in TARGET_NAMES])),
             "md_r2": per_target["maximum_displacement"]["r2"],
             "rv_r2": per_target["volume_reduction"]["r2"]}
        )


def _summarize(rows):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["model"]].append(row)
    result = []
    for model in MODEL_ORDER:
        values = np.asarray([row["macro_nmae"] for row in buckets[model]])
        result.append(
            {"protocol": PROTOCOL, "model": model, "seeds": len(values),
             "macro_nmae_mean": float(values.mean()),
             "macro_nmae_std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
             "macro_nmae_values": values.tolist(),
             "md_r2_mean": float(np.mean([row["md_r2"] for row in buckets[model]])),
             "rv_r2_mean": float(np.mean([row["rv_r2"] for row in buckets[model]]))}
        )
    return result


def _paired_statistics(rows, groups, targets, candidate_rows, candidate_model, baseline_rows, baseline_model, seeds, bootstrap_replicates, permutation_replicates, rng_seed):
    candidate = _map_predictions(candidate_rows, candidate_model, seeds)
    baseline = _map_predictions(baseline_rows, baseline_model, seeds)
    scales = {target: float(np.ptp(targets[target])) for target in TARGET_NAMES}
    delta = np.empty(len(rows))
    baseline_loss = np.empty(len(rows))
    candidate_loss = np.empty(len(rows))
    for index, row in enumerate(rows):
        b, c = [], []
        for seed in seeds:
            for target in TARGET_NAMES:
                key = (seed, row["split"], int(row["row_id"]), target)
                actual = float(row[target])
                b.append(abs(actual - baseline[key]) / scales[target])
                c.append(abs(actual - candidate[key]) / scales[target])
        baseline_loss[index] = np.mean(b)
        candidate_loss[index] = np.mean(c)
        delta[index] = baseline_loss[index] - candidate_loss[index]
    unique = np.asarray(sorted(set(groups.tolist())))
    indices = {group: np.flatnonzero(groups == group) for group in unique}
    rng = np.random.default_rng(rng_seed)
    bootstrap = np.empty(bootstrap_replicates)
    for replicate in range(bootstrap_replicates):
        sampled = rng.choice(unique, len(unique), replace=True)
        selected = np.concatenate([indices[int(group)] for group in sampled])
        bootstrap[replicate] = delta[selected].mean()
    group_sums = np.asarray([delta[indices[int(group)]].sum() for group in unique])
    observed = float(delta.mean())
    null = np.empty(permutation_replicates)
    for replicate in range(permutation_replicates):
        signs = rng.choice([-1.0, 1.0], len(unique))
        null[replicate] = np.sum(signs * group_sums) / len(rows)
    return {
        "baseline_model": baseline_model,
        "candidate_model": candidate_model,
        "baseline_macro_nmae": float(baseline_loss.mean()),
        "candidate_macro_nmae": float(candidate_loss.mean()),
        "absolute_improvement": observed,
        "relative_improvement_percent": float(100 * observed / baseline_loss.mean()),
        "bootstrap_unit": "reconstructed_source_study",
        "bootstrap_replicates": bootstrap_replicates,
        "bootstrap_95_ci_absolute_improvement": [float(np.quantile(bootstrap, 0.025)), float(np.quantile(bootstrap, 0.975))],
        "permutation_unit": "reconstructed_source_study_sign_flip",
        "permutation_replicates": permutation_replicates,
        "permutation_p_one_sided": float((1 + np.count_nonzero(null >= observed)) / (permutation_replicates + 1)),
    }


def _map_predictions(rows, model, seeds):
    result = {
        (int(row["seed"]), row["source_split"], int(row["row_id"]), row["target"]): float(row["prediction"])
        for row in rows if row["model"] == model and int(row["seed"]) in seeds
    }
    expected = len(seeds) * 419 * len(TARGET_NAMES)
    if len(result) != expected:
        raise RuntimeError(f"Expected {expected} predictions for {model}, observed {len(result)}")
    return result


def _read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def _write_figure(out_dir, summary, comparisons):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = ["RF baseline", "Physics ET"] + [row["model"].replace("_", " ") for row in summary]
    values = [
        comparisons["bounded_random_forest"]["baseline_macro_nmae"],
        comparisons["incumbent_physics_extra_trees"]["baseline_macro_nmae"],
    ] + [row["macro_nmae_mean"] for row in summary]
    errors = [0.0, 0.0] + [row["macro_nmae_std"] for row in summary]
    plt.rcParams.update({"font.family": "Arial", "font.size": 7, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(5.6, 3.0), dpi=450)
    ax.bar(
        range(len(values)), values, yerr=errors,
        color=["#B4DDF4", "#579FCA", "#FAE6D7", "#F7DC7C", "#DE7D82"],
        edgecolor="#333333", linewidth=0.4, capsize=2,
    )
    ax.set_ylabel("Macro normalized MAE")
    ax.set_xlabel("Source-study grouped model")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=22, ha="right")
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout(pad=0.6)
    figure_dir = out_dir / "figures"; figure_dir.mkdir(exist_ok=True)
    path = figure_dir / "salt_cavern_source_ood_mixture.pdf"
    fig.savefig(path); plt.close(fig)
    return f"written:{path}"
