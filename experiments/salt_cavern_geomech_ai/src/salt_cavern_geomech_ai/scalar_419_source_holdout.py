"""Evaluate frozen baselines and candidate under reconstructed source holdout."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import GroupKFold

from .scalar_419_baseline_reproduction import (
    MODEL_ORDER as BASELINE_MODELS,
    _collect_protocol_outputs,
    _read_rows,
    _run_grouped_protocol,
    _summarize_runs,
)
from .scalar_419_benchmark import TARGET_NAMES
from .scalar_419_candidate import (
    MODEL_ORDER as CANDIDATE_MODELS,
    _extra_trees,
    _paired_group_statistics,
    _random_forest,
    physics_features,
)
from .scalar_419_source_studies import reconstruct_source_studies


PROTOCOL = "source_study_grouped_5fold_probe"


def run_source_holdout_probe(
    *,
    train_csv: Path,
    test_csv: Path,
    source_assignments_csv: Path,
    out_dir: Path,
    seeds: list[int],
    outer_splits: int = 5,
    inner_splits: int = 3,
    bootstrap_replicates: int = 5000,
    permutation_replicates: int = 20000,
) -> dict[str, Any]:
    """Run bounded strong-architecture baselines and the frozen candidate."""

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = _read_rows(train_csv) + _read_rows(test_csv)
    source_ids = np.asarray(reconstruct_source_studies(rows), dtype=int)
    _verify_assignment_artifact(rows, source_ids, source_assignments_csv)
    x = np.asarray([[float(row[name]) for name in _feature_names()] for row in rows], dtype=float)
    physics_x = physics_features(x)
    targets = {
        target: np.asarray([float(row[target]) for row in rows], dtype=float)
        for target in TARGET_NAMES
    }
    predictions: list[dict[str, Any]] = []
    run_metrics: list[dict[str, Any]] = []
    selections: list[dict[str, Any]] = []
    fold_audit: list[dict[str, Any]] = []

    for seed in seeds:
        print(f"[source-holdout] seed={seed} bounded_baselines=started", flush=True)
        baseline_outputs = _run_grouped_protocol(
            rows=rows,
            groups=source_ids,
            seed=seed,
            outer_splits=outer_splits,
            inner_splits=inner_splits,
        )
        _collect_protocol_outputs(
            protocol=PROTOCOL,
            seed=seed,
            rows=rows,
            outputs=baseline_outputs,
            predictions=predictions,
            run_metrics=run_metrics,
            selection_records=selections,
        )
        fold_audit.extend(baseline_outputs["group_fold_audit"])
        print(f"[source-holdout] seed={seed} frozen_candidate=started", flush=True)
        candidate = _run_candidate_fold_predictions(
            x=x,
            physics_x=physics_x,
            targets=targets,
            groups=source_ids,
            seed=seed,
            outer_splits=outer_splits,
        )
        _collect_candidate_outputs(rows, targets, candidate, seed, predictions, run_metrics)
        fold_audit.extend(candidate["fold_audit"])
        print(f"[source-holdout] seed={seed} status=completed", flush=True)

    summary = _summarize_all(run_metrics)
    baseline_summary = [row for row in summary if row["model"] in BASELINE_MODELS]
    strongest = min(baseline_summary, key=lambda row: row["macro_nmae_mean"])
    baseline_map = _prediction_map(predictions, strongest["model"], seeds)
    statistics = _paired_group_statistics(
        rows=rows,
        groups=source_ids,
        targets=targets,
        candidate_predictions=predictions,
        baseline_predictions=baseline_map,
        seeds=seeds,
        bootstrap_replicates=bootstrap_replicates,
        permutation_replicates=permutation_replicates,
        bootstrap_unit="reconstructed_source_study",
        permutation_unit="reconstructed_source_study_sign_flip",
    )
    passes_probe = bool(
        statistics["relative_improvement_percent"] >= 2.0
        and statistics["bootstrap_95_ci_absolute_improvement"][0] > 0.0
        and statistics["permutation_p_one_sided"] < 0.05
    )
    claim_status = (
        "source_study_grouped_probe_win_pending_exact_hoa"
        if passes_probe
        else (
            "promising_but_needs_modeling"
            if statistics["absolute_improvement"] > 0.0
            else "source_study_grouped_probe_negative_control"
        )
    )
    data_hashes = {
        "train_csv_sha256": _sha256(train_csv),
        "test_csv_sha256": _sha256(test_csv),
        "source_assignments_sha256": _sha256(source_assignments_csv),
    }
    metrics = {
        "status": "completed",
        "direction": "salt-cavern scalar long-term stability prediction",
        "claim_status": claim_status,
        "paper_claim_status": "not_field_sota_claim",
        "valid_field_sota_exceedance": False,
        "source_holdout_probe_exceedance": passes_probe,
        "sota_claim_allowed": False,
        "protocol_name": PROTOCOL,
        "source_studies": 25,
        "strong_baseline": strongest["model"],
        "strongest_bounded_source_grouped_baseline": strongest,
        "candidate": "physics_extra_trees",
        "primary_metric": "macro target-range-normalized MAE",
        "paired_statistics": statistics,
        "exact_official_hoa_status": "not_executed_under_source_holdout",
        "data_hashes": data_hashes,
        "next_action": (
            "run exact official HOA under source-study nested CV before any claim"
            if passes_probe
            else "retain component result as non-generalizing internal evidence and inspect source-level errors"
        ),
    }
    _write_csv(out_dir / "predictions.csv", predictions)
    _write_csv(out_dir / "per_seed_metrics.csv", run_metrics)
    _write_csv(out_dir / "model_selection.csv", selections)
    _write_json(out_dir / "repeated_seed_summary.json", summary)
    _write_json(
        out_dir / "leakage_audit.json",
        {
            "grouping_unit": "reconstructed source study",
            "source_studies": 25,
            "outer_fold_audit": fold_audit,
            "group_overlap_violations": sum(row["group_overlap_count"] for row in fold_audit),
        },
    )
    _write_json(
        out_dir / "run_config.json",
        {
            "seeds": seeds,
            "outer_splits": outer_splits,
            "inner_splits": inner_splits,
            "baseline_models": BASELINE_MODELS,
            "candidate_models": CANDIDATE_MODELS,
            "baseline_selection": "bounded training-only grids; exact HOA explicitly pending",
            "candidate_selection": "fixed before source-holdout test",
            "bootstrap_replicates": bootstrap_replicates,
            "permutation_replicates": permutation_replicates,
            "data_hashes": data_hashes,
        },
    )
    _write_json(
        out_dir / "sota_comparison.json",
        {
            "claim_status": claim_status,
            "valid_field_sota_exceedance": False,
            "source_holdout_probe_exceedance": passes_probe,
            "sota_claim_allowed": False,
            "strongest_bounded_source_grouped_baseline": strongest,
            "candidate": "physics_extra_trees",
            "paired_statistics": statistics,
            "blocking_gate": "exact official HOA not yet run under source-study nested CV",
        },
    )
    _write_csv(
        out_dir / "recommendations.csv",
        [{"rank": 1, "action": metrics["next_action"], "claim_status": claim_status}],
    )
    metrics["figure_status"] = _write_figure(out_dir, summary)
    _write_json(out_dir / "metrics.json", metrics)
    return metrics


def _run_candidate_fold_predictions(*, x, physics_x, targets, groups, seed, outer_splits):
    values = {
        model: {target: np.full(len(x), np.nan) for target in TARGET_NAMES}
        for model in CANDIDATE_MODELS
    }
    audit = []
    for fold, (train_index, test_index) in enumerate(
        GroupKFold(n_splits=outer_splits).split(x, groups=groups)
    ):
        overlap = set(groups[train_index]) & set(groups[test_index])
        if overlap:
            raise RuntimeError(f"Source-study leakage in fold {fold}: {sorted(overlap)}")
        audit.append(
            {
                "seed": seed,
                "outer_fold": fold,
                "train_rows": len(train_index),
                "test_rows": len(test_index),
                "train_groups": len(set(groups[train_index])),
                "test_groups": len(set(groups[test_index])),
                "group_overlap_count": 0,
                "audit_scope": "candidate",
            }
        )
        for target in TARGET_NAMES:
            y = targets[target]
            specs = {
                "raw_extra_trees": (x, _extra_trees(seed)),
                "physics_random_forest": (physics_x, _random_forest(seed)),
                "physics_extra_trees": (physics_x, _extra_trees(seed)),
            }
            for model_name, (features, model) in specs.items():
                model.fit(features[train_index], y[train_index])
                values[model_name][target][test_index] = model.predict(features[test_index])
    return {"predictions": values, "fold_audit": audit}


def _collect_candidate_outputs(rows, targets, outputs, seed, predictions, run_metrics):
    scales = {target: float(np.ptp(targets[target])) for target in TARGET_NAMES}
    for model_name in CANDIDATE_MODELS:
        target_metrics = {}
        for target in TARGET_NAMES:
            truth = targets[target]
            estimate = np.asarray(outputs["predictions"][model_name][target], dtype=float)
            if not np.isfinite(estimate).all():
                raise RuntimeError(f"Non-finite source-holdout prediction: {model_name}/{target}")
            errors = np.abs(truth - estimate)
            target_metrics[target] = {
                "mae": float(errors.mean()),
                "rmse": float(np.sqrt(np.mean(np.square(truth - estimate)))),
                "r2": float(1.0 - np.sum(np.square(truth - estimate)) / np.sum(np.square(truth - truth.mean()))),
                "nmae": float(errors.mean() / scales[target]),
            }
            for row, actual, predicted in zip(rows, truth, estimate):
                predictions.append(
                    {
                        "protocol": PROTOCOL,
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
        run_metrics.append(
            {
                "protocol": PROTOCOL,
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


def _summarize_all(rows):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["model"]].append(row)
    summary = []
    for model in (*BASELINE_MODELS, *CANDIDATE_MODELS):
        model_rows = buckets[model]
        values = np.asarray([row["macro_nmae"] for row in model_rows])
        summary.append(
            {
                "protocol": PROTOCOL,
                "model": model,
                "seeds": len(values),
                "macro_nmae_mean": float(values.mean()),
                "macro_nmae_std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "macro_nmae_values": values.tolist(),
                "md_r2_mean": float(np.mean([row["md_r2"] for row in model_rows])),
                "rv_r2_mean": float(np.mean([row["rv_r2"] for row in model_rows])),
            }
        )
    return summary


def _prediction_map(rows, model_name, seeds):
    result = {
        (int(row["seed"]), row["source_split"], int(row["row_id"]), row["target"]): float(row["prediction"])
        for row in rows
        if row["model"] == model_name and int(row["seed"]) in seeds
    }
    expected = len(seeds) * 419 * len(TARGET_NAMES)
    if len(result) != expected:
        raise RuntimeError(f"Expected {expected} source-holdout baseline values, observed {len(result)}")
    return result


def _verify_assignment_artifact(rows, source_ids, path):
    with path.open(encoding="utf-8", newline="") as handle:
        records = list(csv.DictReader(handle))
    expected = {
        (row["split"], int(row["row_id"])): int(source)
        for row, source in zip(rows, source_ids)
    }
    observed = {
        (row["source_split"], int(row["row_id"])): int(row["source_study_id"])
        for row in records
    }
    if observed != expected:
        raise RuntimeError("Source assignment artifact does not match deterministic reconstruction")


def _feature_names():
    from .scalar_419_benchmark import FEATURE_NAMES

    return FEATURE_NAMES


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path, rows):
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_figure(out_dir, summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [row["model"].replace("_", " ") for row in summary]
    values = [row["macro_nmae_mean"] for row in summary]
    errors = [row["macro_nmae_std"] for row in summary]
    colors = ["#B4DDF4"] * len(BASELINE_MODELS) + ["#FAE6D7", "#F7DC7C", "#579FCA"]
    plt.rcParams.update({"font.family": "Arial", "font.size": 7, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6.2, 3.0), dpi=450)
    ax.bar(range(len(values)), values, yerr=errors, capsize=2, color=colors, edgecolor="#333333", linewidth=0.4)
    ax.set_ylabel("Macro normalized MAE")
    ax.set_xlabel("Source-study grouped model")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout(pad=0.6)
    figure_dir = out_dir / "figures"
    figure_dir.mkdir(exist_ok=True)
    path = figure_dir / "salt_cavern_scalar_419_source_holdout_probe.pdf"
    fig.savefig(path)
    plt.close(fig)
    return f"written:{path}"
