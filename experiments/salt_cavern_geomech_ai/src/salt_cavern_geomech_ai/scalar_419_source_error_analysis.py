"""Diagnose source-level failures of the frozen salt-cavern candidate."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import GroupKFold

from .scalar_419_baseline_reproduction import _read_rows
from .scalar_419_benchmark import FEATURE_NAMES, TARGET_NAMES
from .scalar_419_candidate import physics_features
from .scalar_419_source_studies import SOURCE_EVIDENCE, reconstruct_source_studies


MODELS = ("random_forest", "raw_extra_trees", "physics_random_forest", "physics_extra_trees")


def analyze_source_errors(
    *, train_csv: Path, test_csv: Path, predictions_csv: Path, out_dir: Path, seeds: list[int]
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = _read_rows(train_csv) + _read_rows(test_csv)
    sources = np.asarray(reconstruct_source_studies(rows), dtype=int)
    raw_x = np.asarray([[float(row[name]) for name in FEATURE_NAMES] for row in rows], dtype=float)
    physics_x = physics_features(raw_x)
    predictions = _prediction_map(predictions_csv)
    scales = {target: float(np.ptp([float(row[target]) for row in rows])) for target in TARGET_NAMES}
    domain = _domain_shift_rows(raw_x, physics_x, sources)
    detailed = []
    for source_id in range(1, 26):
        indices = np.flatnonzero(sources == source_id)
        for target in TARGET_NAMES:
            record: dict[str, Any] = {
                "source_study_id": source_id,
                "case_count": len(indices),
                "target": target,
                "target_min": min(float(rows[index][target]) for index in indices),
                "target_max": max(float(rows[index][target]) for index in indices),
                "evidence": SOURCE_EVIDENCE[source_id],
            }
            for model in MODELS:
                losses = []
                for index in indices:
                    row = rows[index]
                    actual = float(row[target])
                    for seed in seeds:
                        key = (seed, row["split"], int(row["row_id"]), target, model)
                        losses.append(abs(actual - predictions[key]) / scales[target])
                record[f"{model}_nmae"] = float(np.mean(losses))
            disagreements = []
            for index in indices:
                row = rows[index]
                for seed in seeds:
                    rf_key = (seed, row["split"], int(row["row_id"]), target, "random_forest")
                    et_key = (seed, row["split"], int(row["row_id"]), target, "physics_extra_trees")
                    disagreements.append(abs(predictions[rf_key] - predictions[et_key]) / scales[target])
            record["normalized_rf_physics_et_disagreement_mean"] = float(np.mean(disagreements))
            record["rf_minus_physics_et_delta"] = (
                record["random_forest_nmae"] - record["physics_extra_trees_nmae"]
            )
            record.update(domain[source_id])
            detailed.append(record)
    source_summary = []
    for source_id in range(1, 26):
        target_rows = [row for row in detailed if row["source_study_id"] == source_id]
        source_summary.append(
            {
                "source_study_id": source_id,
                "case_count": target_rows[0]["case_count"],
                "rf_macro_nmae": float(np.mean([row["random_forest_nmae"] for row in target_rows])),
                "physics_et_macro_nmae": float(np.mean([row["physics_extra_trees_nmae"] for row in target_rows])),
                "rf_minus_physics_et_delta": float(np.mean([row["rf_minus_physics_et_delta"] for row in target_rows])),
                "normalized_rf_physics_et_disagreement_mean": float(
                    np.mean([row["normalized_rf_physics_et_disagreement_mean"] for row in target_rows])
                ),
                **domain[source_id],
                "evidence": SOURCE_EVIDENCE[source_id],
            }
        )
    ordered = sorted(source_summary, key=lambda row: row["rf_minus_physics_et_delta"])
    worst = ordered[:5]
    best = list(reversed(ordered[-5:]))
    delta = np.asarray([row["rf_minus_physics_et_delta"] for row in source_summary])
    diagnostics = {
        "raw_nearest_distance_correlation": _correlation(delta, source_summary, "raw_nearest_train_distance_mean"),
        "physics_nearest_distance_correlation": _correlation(delta, source_summary, "physics_nearest_train_distance_mean"),
        "range_violation_correlation": _correlation(delta, source_summary, "raw_range_violation_fraction_mean"),
        "disagreement_correlation": _correlation(delta, source_summary, "normalized_rf_physics_et_disagreement_mean"),
    }
    metrics = {
        "status": "source_study_error_analysis_completed",
        "direction": "salt-cavern scalar long-term stability prediction",
        "claim_status": "promising_but_needs_modeling",
        "valid_field_sota_exceedance": False,
        "sota_claim_allowed": False,
        "worst_sources": worst,
        "best_sources": best,
        "domain_shift_correlations_with_candidate_delta": diagnostics,
        "interpretation": (
            "The physics descriptors improve mean source-holdout error but fail on a minority of domains; "
            "a training-only source-OOF raw/physics OOD gate is justified, while direct test-source tuning is forbidden."
        ),
        "next_action": "train a source-OOF OOD-gated raw/physics mixture and compare on unchanged outer source folds",
    }
    _write_csv(out_dir / "source_target_errors.csv", detailed)
    _write_csv(out_dir / "source_error_summary.csv", source_summary)
    _write_json(out_dir / "metrics.json", metrics)
    _write_json(
        out_dir / "sota_comparison.json",
        {"claim_status": metrics["claim_status"], "valid_field_sota_exceedance": False, "sota_claim_allowed": False},
    )
    _write_json(
        out_dir / "run_config.json",
        {
            "seeds": seeds,
            "models": MODELS,
            "distance_scaling": "outer-training median/IQR only",
            "outer_split": "same reconstructed-source GroupKFold(5)",
            "predictions_sha256": _sha256(predictions_csv),
            "this_artifact_trains_ai_models": False,
        },
    )
    _write_csv(
        out_dir / "recommendations.csv",
        [{"rank": 1, "action": metrics["next_action"], "claim_status": metrics["claim_status"]}],
    )
    metrics["figure_status"] = _write_figure(out_dir, source_summary)
    _write_json(out_dir / "metrics.json", metrics)
    return metrics


def _domain_shift_rows(raw_x, physics_x, sources):
    accum = defaultdict(lambda: defaultdict(list))
    for train_index, test_index in GroupKFold(n_splits=5).split(raw_x, groups=sources):
        raw_metrics = _shift_metrics(raw_x[train_index], raw_x[test_index])
        physics_metrics = _shift_metrics(physics_x[train_index], physics_x[test_index])
        for local, index in enumerate(test_index):
            source = int(sources[index])
            accum[source]["raw_nearest_train_distance_mean"].append(raw_metrics["nearest"][local])
            accum[source]["physics_nearest_train_distance_mean"].append(physics_metrics["nearest"][local])
            accum[source]["raw_range_violation_fraction_mean"].append(raw_metrics["outside"][local])
            accum[source]["physics_range_violation_fraction_mean"].append(physics_metrics["outside"][local])
    return {
        source: {name: float(np.mean(values)) for name, values in fields.items()}
        for source, fields in accum.items()
    }


def _shift_metrics(train, test):
    median = np.median(train, axis=0)
    q1, q3 = np.quantile(train, [0.25, 0.75], axis=0)
    scale = np.where(q3 > q1, q3 - q1, np.std(train, axis=0))
    scale = np.where(scale > 0, scale, 1.0)
    train_scaled = (train - median) / scale
    test_scaled = (test - median) / scale
    nearest = np.empty(len(test))
    for index, row in enumerate(test_scaled):
        nearest[index] = float(np.sqrt(np.square(train_scaled - row).sum(axis=1)).min())
    outside = np.mean((test < train.min(axis=0)) | (test > train.max(axis=0)), axis=1)
    return {"nearest": nearest, "outside": outside}


def _prediction_map(path):
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {
        (int(row["seed"]), row["source_split"], int(row["row_id"]), row["target"], row["model"]): float(row["prediction"])
        for row in rows
        if row["model"] in MODELS
    }


def _correlation(delta, rows, field):
    values = np.asarray([row[field] for row in rows], dtype=float)
    if np.std(values) == 0 or np.std(delta) == 0:
        return float("nan")
    return float(np.corrcoef(values, delta)[0, 1])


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
        writer.writeheader()
        writer.writerows(rows)


def _write_figure(out_dir, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = [row["raw_nearest_train_distance_mean"] for row in rows]
    y = [row["rf_minus_physics_et_delta"] for row in rows]
    sizes = [12 + row["case_count"] for row in rows]
    colors = ["#579FCA" if value >= 0 else "#DE7D82" for value in y]
    plt.rcParams.update({"font.family": "Arial", "font.size": 7, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(4.2, 3.0), dpi=450)
    ax.scatter(x, y, s=sizes, c=colors, edgecolor="#333333", linewidth=0.4)
    ax.axhline(0, color="#555555", linewidth=0.6)
    for row, xv, yv in zip(rows, x, y):
        if row["source_study_id"] in {3, 6, 20, 21}:
            ax.annotate(str(row["source_study_id"]), (xv, yv), xytext=(3, 3), textcoords="offset points", fontsize=6.5)
    ax.set_xlabel("Nearest training distance (robust-scaled)")
    ax.set_ylabel("RF - physics ExtraTrees nMAE")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout(pad=0.6)
    figure_dir = out_dir / "figures"
    figure_dir.mkdir(exist_ok=True)
    path = figure_dir / "salt_cavern_source_ood_error_delta.pdf"
    fig.savefig(path)
    plt.close(fig)
    return f"written:{path}"
