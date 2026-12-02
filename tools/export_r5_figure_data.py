#!/usr/bin/env python3
"""Build the portable, panel-indexed manuscript RQ3 / Fig. 4 package."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402


VERSION = "rq3-fig4-panel-indexed-figure-data-v1"
CONDITIONS = ("E0", "E1", "E2", "E3")
DIAGNOSTIC_CONDITIONS = ("E0", "E2", "E3")
MODELS = (
    "M03",
    "M05",
    "M02",
    "M06",
    "M01",
    "M04",
)
MODEL_LABELS = {
    "M03": "M03",
    "M05": "M05",
    "M02": "M02",
    "M06": "M06",
    "M01": "M01",
    "M04": "M04",
}
INTERVENTIONS = (
    "ai_method",
    "data_building",
    "simulator_building",
    "benchmark_design",
    "problem_reformulation",
    "evidence_audit",
)
INTERVENTION_LABELS = {
    "ai_method": "AI method",
    "data_building": "Build data",
    "simulator_building": "Build simulator",
    "benchmark_design": "Design benchmark",
    "problem_reformulation": "Reformulate",
    "evidence_audit": "Audit evidence",
}
STAGE_LABELS = {
    "method_ready": "Method ready",
    "infrastructure_first": "Infrastructure first",
    "insufficient_evidence": "Insufficient evidence",
}
CONDITION_LABELS = {
    "E0": "Question only",
    "E1": "Evidence prose",
    "E2": "Matched evidence",
    "E3": "Wrong-family evidence",
}
CONDITION_COLORS = {
    "E0": "#FAE6D7",
    "E1": "#F4E4B0",
    "E2": "#579FCA",
    "E3": "#DE7D82",
}
COMPARISON_COLORS = {
    "E2_minus_E0": "#579FCA",
    "E2_minus_E1": "#F7DC7C",
    "E2_minus_E3": "#DE7D82",
    "E4_minus_E2": "#F7DC7C",
}
EXPECTED_SOURCE_HASHES = {
    "complete_scores": "36391627f473952e71dbcac378b286065442e3876fb772ba5ca3865903802524",
    "dataset_b_summary": "da01eda8a96ffeb701cbba54fc32c34bf0e1dd501d6c517f98e6337e4ac8b72e",
    "legacy_fig5b_source": "99e0cea6f65e092c0d7dde5a395f33c876d18b8b03e22e3c1ce46837a553a583",
    "readiness_11_summary": "74dcfe3cc86d9ce2a767bf456718354d0e96d5afc2d5fd1cbaa594ec415fa9be",
    "bottleneck_summary": "6cd91264e5f234551739123de2db86b5303df4f79b61d2b16fcc10e44d210399",
    "bottleneck_heatmap": "2d6bf35a97ac9b0927a1f9fbfaa860131fb901bbc8739718dd9b02422382283a",
    "pairwise_figure_source": "89d2ecaebd85fe15e7297f60caf6a1e40d876122c147bcab1f7c9b901862c6f6",
    "stage_inference": "e49d0c26d6152fabff3cf6bf1b92128fde026b6548733a234f95ad8b8b023cb1",
    "stage_transitions": "5191bb25b703a23a9bfe25d4f4df97ede39ec9dbb212f0d5f67c7901889b5f1c",
    "all_content_pairs": "ba99eb8f6150242c658e901c366cbe0c871c9d28ffc61195e04947c73edf1057",
    "generalization": "1dc13a287a3fdee6f7b9cfc26bcd0e91e23a17f1d0827db911d970edc70c16d8",
    "retrospective_figure_source": "7e95912c169f38e1ae17302e0dcb08f40a51a53b8bde6d8149d82f53693932d1",
    "benchmark_manifest": "c688ae6ec112d01c92425798ed68d26ae1bc3b3ad720d4c5810ee91947094bbe",
}


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_source(path: Path, key: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = _sha256(path)
    expected = EXPECTED_SOURCE_HASHES[key]
    if actual != expected:
        raise ValueError(f"source hash mismatch for {key}: {actual} != {expected}")


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"expected JSON object row: {path}")
                rows.append(value)
    return rows


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    return path


def _write_json(path: Path, value: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


def _save_pdf(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        path,
        format="pdf",
        bbox_inches="tight",
        metadata={
            "Title": path.stem,
            "Author": "AI Problem Observatory",
            "Creator": "Python/Matplotlib",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    plt.close(fig)
    return path


def _quantile(values: list[float], q: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=float), q))


def _effect_rows(
    inference_rows: Iterable[dict[str, Any]],
    *,
    metric_order: tuple[str, ...] | None = None,
    comparison_order: tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    rows = []
    for inference in inference_rows:
        metric = str(inference["metric"])
        comparison = str(inference["comparison"])
        if metric_order is not None and metric not in metric_order:
            continue
        if comparison_order is not None and comparison not in comparison_order:
            continue
        for model, effect in sorted(inference["per_model_effects"].items()):
            rows.append(
                {
                    "metric": metric,
                    "comparison": comparison,
                    "estimate_type": "model",
                    "model": model,
                    "n": "",
                    "effect": effect,
                    "ci95_low": "",
                    "ci95_high": "",
                }
            )
        rows.append(
            {
                "metric": metric,
                "comparison": comparison,
                "estimate_type": "pooled",
                "model": "Pooled",
                "n": inference.get("pair_count", ""),
                "effect": inference["mean"],
                "ci95_low": inference["ci95_low"],
                "ci95_high": inference["ci95_high"],
            }
        )
    order_metric = {value: index for index, value in enumerate(metric_order or ())}
    order_comparison = {
        value: index for index, value in enumerate(comparison_order or ())
    }
    return sorted(
        rows,
        key=lambda row: (
            order_metric.get(row["metric"], 999),
            order_comparison.get(row["comparison"], 999),
            row["estimate_type"] != "model",
            row["model"],
        ),
    )


def _plot_compact_effects(
    rows: list[dict[str, Any]],
    *,
    groups: list[tuple[str, str, str]],
    xlabel: str,
    output_path: Path,
    xlim: tuple[float, float] | None = None,
) -> Path:
    fig, ax = plt.subplots(figsize=(5.2, max(2.25, 0.55 * len(groups) + 0.9)))
    rng = np.random.default_rng(20260716)
    for y, (metric, comparison, label) in enumerate(reversed(groups)):
        group = [
            row
            for row in rows
            if row.get("metric") == metric and row["comparison"] == comparison
        ]
        model_rows = [row for row in group if row["estimate_type"] == "model"]
        pooled = next(row for row in group if row["estimate_type"] == "pooled")
        jitter = rng.uniform(-0.105, 0.105, len(model_rows))
        color = COMPARISON_COLORS[comparison]
        ax.scatter(
            [float(row["effect"]) for row in model_rows],
            y + jitter,
            s=15,
            facecolor="white",
            edgecolor=color,
            linewidth=0.75,
            zorder=3,
        )
        effect = float(pooled["effect"])
        low = float(pooled["ci95_low"])
        high = float(pooled["ci95_high"])
        ax.errorbar(
            effect,
            y,
            xerr=[[effect - low], [high - effect]],
            fmt="D",
            color="#222222",
            markerfacecolor=color,
            markeredgecolor="#222222",
            markeredgewidth=0.45,
            markersize=4.4,
            elinewidth=1.0,
            capsize=2.0,
            zorder=4,
        )
    ax.axvline(0, color="#777777", linewidth=0.75, linestyle="--", zorder=1)
    ax.set_yticks(range(len(groups)), [label for _, _, label in reversed(groups)])
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Outcome and comparison")
    if xlim:
        ax.set_xlim(*xlim)
    ax.grid(axis="x", color="#E0E0E0", linewidth=0.45, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="none", markerfacecolor="white", markeredgecolor="#579FCA", markersize=4, label="Model/version effect"),
            Line2D([], [], marker="D", linestyle="-", color="#222222", markerfacecolor="#F7DC7C", markersize=4, label="Pooled effect (95% CI)"),
        ],
        frameon=False,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        handletextpad=0.45,
        columnspacing=1.1,
    )
    fig.tight_layout(pad=0.8, rect=(0, 0, 1, 0.92))
    return _save_pdf(fig, output_path)


def _export_fig4a(repo: Path, output: Path) -> tuple[list[Path], dict[str, Any]]:
    source = repo / "runs/benchmark/r5_20260716_v1/multimodel_e0_e3_v1/analysis/complete_generation_scores.jsonl"
    _validate_source(source, "complete_scores")
    raw = _read_jsonl(source)
    if len(raw) != 1728:
        raise ValueError(f"Fig. 4a expected 1,728 rows, found {len(raw)}")
    item_ids = sorted({str(row["item_id"]) for row in raw})
    if len(item_ids) != 72:
        raise ValueError("Fig. 4a expected 72 unique families")
    anonymous = {item_id: f"family_{index:03d}" for index, item_id in enumerate(item_ids, 1)}
    rows = sorted(
        (
            {
                "anonymous_family_index": anonymous[str(row["item_id"])],
                "model": row["model"],
                "condition": row["condition"],
                "normalized_executability": float(row["executability_score"]),
            }
            for row in raw
        ),
        key=lambda row: (
            row["anonymous_family_index"],
            row["model"],
            row["condition"],
        ),
    )
    observations = _write_csv(
        output / "fig4/fig4a_executability_observations.csv",
        rows,
        [
            "anonymous_family_index",
            "model",
            "condition",
            "normalized_executability",
        ],
    )
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    condition_values: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        value = float(row["normalized_executability"])
        grouped[(row["condition"], row["model"])].append(value)
        condition_values[row["condition"]].append(value)
    summary_rows = []
    for condition in CONDITIONS:
        for model in MODELS:
            values = grouped[(condition, model)]
            summary_rows.append(
                {
                    "condition": condition,
                    "model": model,
                    "n": len(values),
                    "mean": mean(values),
                    "median": median(values),
                    "q1": _quantile(values, 0.25),
                    "q3": _quantile(values, 0.75),
                }
            )
    summary_path = _write_csv(
        output / "fig4/fig4a_executability_summary.csv",
        summary_rows,
        ["condition", "model", "n", "mean", "median", "q1", "q3"],
    )
    fig, ax = plt.subplots(figsize=(3.45, 2.6))
    boxes = ax.boxplot(
        [condition_values[condition] for condition in CONDITIONS],
        positions=np.arange(len(CONDITIONS)),
        widths=0.58,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "black", "linewidth": 1.0},
        whiskerprops={"color": "#555555", "linewidth": 0.8},
        capprops={"color": "#555555", "linewidth": 0.8},
        boxprops={"edgecolor": "#555555", "linewidth": 0.8},
    )
    for patch, condition in zip(boxes["boxes"], CONDITIONS, strict=True):
        patch.set_facecolor(CONDITION_COLORS[condition])
        patch.set_alpha(0.82)
    offsets = np.linspace(-0.17, 0.17, len(MODELS))
    for x, condition in enumerate(CONDITIONS):
        for offset, model in zip(offsets, MODELS, strict=True):
            ax.scatter(
                x + offset,
                mean(grouped[(condition, model)]),
                s=14,
                facecolor="white",
                edgecolor="black",
                linewidth=0.5,
                zorder=3,
            )
    ax.set_xticks(range(4), [CONDITION_LABELS[value] for value in CONDITIONS], rotation=18, ha="right")
    ax.set_xlabel("Input condition")
    ax.set_ylabel("Normalized executability score")
    ax.set_ylim(0, 1.02)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.45)
    ax.set_axisbelow(True)
    ax.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="none", markerfacecolor="white", markeredgecolor="black", markersize=4, label="Model mean")
        ],
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
    )
    fig.tight_layout(pad=0.75, rect=(0, 0, 1, 0.92))
    pdf = _save_pdf(fig, output / "fig4/fig4a_executability_distribution.pdf")
    return [observations, summary_path, pdf], {
        "panel": "Fig. 4a",
        "claim": "Task-relevant maturity evidence increases executability relative to question-only input, while wrong-family evidence degrades it.",
        "sources": [source],
        "disclosure": "public_anonymized_derived",
    }


def _export_fig4b(repo: Path, output: Path) -> tuple[list[Path], dict[str, Any]]:
    source = repo / "runs/benchmark/r5_20260716_v1/multimodel_e0_e3_v1/figures_readiness_corrected_v1/fig5b_source_data.csv"
    _validate_source(source, "legacy_fig5b_source")
    rows = _read_csv(source)
    if len(rows) != 21:
        raise ValueError("Fig. 4b expected 21 source rows")
    data = _write_csv(
        output / "fig4/fig4b_cross_model_effects.csv",
        rows,
        list(rows[0]),
    )
    fig, ax = plt.subplots(figsize=(4.7, 2.55))
    contrasts = ("E2 - E0", "E2 - E1", "E2 - E3")
    for y, contrast in enumerate(reversed(contrasts)):
        group = [row for row in rows if row["contrast"] == contrast]
        model_rows = [row for row in group if row["row_type"] == "model"]
        pooled = next(row for row in group if row["row_type"] == "pooled")
        key = contrast.replace(" - ", "_minus_")
        color = COMPARISON_COLORS[key]
        ax.scatter(
            [float(row["dual_judge_effect"]) for row in model_rows],
            np.linspace(y - 0.10, y + 0.10, len(model_rows)),
            s=16,
            facecolor="white",
            edgecolor=color,
            linewidth=0.75,
            zorder=3,
        )
        effect = float(pooled["dual_judge_effect"])
        low = float(pooled["dual_judge_ci95_low"])
        high = float(pooled["dual_judge_ci95_high"])
        ax.errorbar(
            effect,
            y,
            xerr=[[effect - low], [high - effect]],
            fmt="D",
            color="#222222",
            markerfacecolor=color,
            markeredgewidth=0.45,
            markersize=4.5,
            elinewidth=1.0,
            capsize=2.0,
            zorder=4,
        )
        ax.scatter(
            float(pooled["third_proxy_resolved_effect"]),
            y - 0.19,
            marker="x",
            color="black",
            s=18,
            linewidth=0.75,
            zorder=5,
        )
    ax.axvline(0, color="#777777", linewidth=0.75, linestyle="--")
    ax.set_yticks(range(3), list(reversed(contrasts)))
    ax.set_xlabel("Paired executability difference")
    ax.set_ylabel("Comparison")
    ax.set_xlim(-0.11, 0.69)
    ax.grid(axis="x", color="#E0E0E0", linewidth=0.45)
    ax.set_axisbelow(True)
    ax.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="none", markerfacecolor="white", markeredgecolor="#579FCA", markersize=4, label="Dual-judge model effect"),
            Line2D([], [], marker="D", linestyle="-", color="#222222", markerfacecolor="#F7DC7C", markersize=4, label="Pooled effect (95% CI)"),
            Line2D([], [], marker="x", linestyle="none", color="black", markersize=4, label="Third-proxy sensitivity"),
        ],
        frameon=False,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        handletextpad=0.4,
        columnspacing=0.9,
    )
    fig.tight_layout(pad=0.8, rect=(0, 0, 1, 0.90))
    pdf = _save_pdf(fig, output / "fig4/fig4b_cross_model_effects.pdf")
    return [data, pdf], {
        "panel": "Fig. 4b",
        "claim": "The E2-E0 and E2-E3 effects are positive in all six evaluated models; E2 does not improve over information-equivalent E1.",
        "sources": [source],
        "disclosure": "public_aggregate",
    }


def _export_fig4c(repo: Path, output: Path) -> tuple[list[Path], dict[str, Any]]:
    source = repo / "runs/benchmark/r5_20260716_v1/multimodel_e0_e3_v1/rq52_version_extension_v1/analysis_all11/summary.json"
    _validate_source(source, "readiness_11_summary")
    summary = _read_json(source)
    inference = [
        row
        for row in summary["readiness_paired_inference"]
        if row["reference"] == "reviewer_a_resolved"
        and row["metric"] in {"readiness_balanced_accuracy", "top_label_confidence_brier"}
        and row["comparison"] in {"E2_minus_E0", "E2_minus_E3"}
    ]
    rows = _effect_rows(
        inference,
        metric_order=("readiness_balanced_accuracy", "top_label_confidence_brier"),
        comparison_order=("E2_minus_E0", "E2_minus_E3"),
    )
    if len(rows) != 48:
        raise ValueError("Fig. 4c expected 48 source rows")
    data = _write_csv(
        output / "fig4/fig4c_readiness_calibration.csv",
        rows,
        ["metric", "comparison", "estimate_type", "model", "n", "effect", "ci95_low", "ci95_high"],
    )
    groups = [
        ("readiness_balanced_accuracy", "E2_minus_E0", "Balanced accuracy: E2 - E0"),
        ("readiness_balanced_accuracy", "E2_minus_E3", "Balanced accuracy: E2 - E3"),
        ("top_label_confidence_brier", "E2_minus_E0", "Brier loss reduction: E2 - E0"),
        ("top_label_confidence_brier", "E2_minus_E3", "Brier loss reduction: E2 - E3"),
    ]
    pdf = _plot_compact_effects(
        rows,
        groups=groups,
        xlabel="Improvement against independent Reviewer A reference",
        output_path=output / "fig4/fig4c_readiness_calibration.pdf",
        xlim=(-0.10, 0.40),
    )
    return [data, pdf], {
        "panel": "Fig. 4c",
        "claim": "Matched maturity evidence improves readiness discrimination and top-label confidence calibration across 11 evaluated model versions.",
        "sources": [source],
        "disclosure": "public_aggregate",
        "boundary": "Seven versions belong to the same lineage. This comparison measures sensitivity across model versions.",
    }


def _export_fig4d(repo: Path, output: Path) -> tuple[list[Path], dict[str, Any]]:
    source = repo / "runs/benchmark/r5_20260716_v1/multimodel_e0_e3_v1/rq53_diagnostic_replication_formal_v3/analysis/summary.json"
    _validate_source(source, "bottleneck_summary")
    summary = _read_json(source)
    rows = _effect_rows(
        summary["cross_model_paired_comparisons"],
        metric_order=("status_set_instance_f1", "prioritized_instance_f1"),
        comparison_order=("E2_minus_E0", "E2_minus_E3"),
    )
    if len(rows) != 28:
        raise ValueError("Fig. 4d expected 28 source rows")
    data = _write_csv(
        output / "fig4/fig4d_bottleneck_diagnosis.csv",
        rows,
        ["metric", "comparison", "estimate_type", "model", "n", "effect", "ci95_low", "ci95_high"],
    )
    groups = [
        ("status_set_instance_f1", "E2_minus_E0", "Missing-condition F1: E2 - E0"),
        ("status_set_instance_f1", "E2_minus_E3", "Missing-condition F1: E2 - E3"),
        ("prioritized_instance_f1", "E2_minus_E0", "Prioritized-bottleneck F1: E2 - E0"),
        ("prioritized_instance_f1", "E2_minus_E3", "Prioritized-bottleneck F1: E2 - E3"),
    ]
    pdf = _plot_compact_effects(
        rows,
        groups=groups,
        xlabel="Change in human-reference instance-F1",
        output_path=output / "fig4/fig4d_bottleneck_diagnosis.pdf",
        xlim=(-0.03, 0.48),
    )
    return [data, pdf], {
        "panel": "Fig. 4d",
        "claim": "A focused replication shows that matched evidence improves missing-condition and prioritized-bottleneck diagnosis.",
        "sources": [source],
        "disclosure": "public_aggregate",
        "boundary": "The E2-E3 status-set effect is small and the two-comparison Holm-adjusted model-sign P value is 0.0625.",
    }


def _pairwise_rows(source: dict[str, Any], track: str) -> list[dict[str, Any]]:
    effect = source[track]
    rows = []
    for model in MODELS:
        ci = effect["per_model_bootstrap_ci"][model]
        rows.append(
            {
                "estimate_type": "model",
                "model": model,
                "n": ci["n"],
                "paired_preference_score": ci["mean"],
                "ci95_low": ci["ci95_low"],
                "ci95_high": ci["ci95_high"],
            }
        )
    rows.append(
        {
            "estimate_type": "pooled",
            "model": "Pooled",
            "n": effect["pair_count"],
            "paired_preference_score": effect["paired_preference_score"],
            "ci95_low": effect["ci95_low"],
            "ci95_high": effect["ci95_high"],
        }
    )
    return rows


def _plot_pairwise(rows: list[dict[str, Any]], output_path: Path, color: str) -> Path:
    fig, ax = plt.subplots(figsize=(3.55, 2.75))
    models = list(MODELS)
    y_positions = list(range(len(models), 0, -1))
    for y, model in zip(y_positions, models, strict=True):
        row = next(value for value in rows if value["model"] == model)
        center = float(row["paired_preference_score"])
        low = float(row["ci95_low"])
        high = float(row["ci95_high"])
        ax.errorbar(
            center,
            y,
            xerr=[[center - low], [high - center]],
            fmt="o",
            color=color,
            ecolor=color,
            markeredgecolor="black",
            markeredgewidth=0.45,
            markersize=4.1,
            elinewidth=0.9,
            capsize=2.0,
        )
    pooled = next(value for value in rows if value["estimate_type"] == "pooled")
    center = float(pooled["paired_preference_score"])
    low = float(pooled["ci95_low"])
    high = float(pooled["ci95_high"])
    ax.errorbar(
        center,
        0,
        xerr=[[center - low], [high - center]],
        fmt="D",
        color="#222222",
        markerfacecolor="#F7DC7C",
        markersize=4.7,
        elinewidth=1.1,
        capsize=2.2,
    )
    ax.axvline(0, color="#777777", linewidth=0.75, linestyle="--")
    ax.set_yticks([*y_positions, 0], [*(MODEL_LABELS[m] for m in models), "Pooled"])
    ax.set_xlabel("Paired preference score (higher favors E2)")
    ax.set_ylabel("Evaluated model")
    ax.set_xlim(-0.65, 0.40)
    ax.grid(axis="x", color="#E0E0E0", linewidth=0.45)
    fig.tight_layout(pad=0.8)
    return _save_pdf(fig, output_path)


def _export_fig4e(repo: Path, output: Path) -> tuple[list[Path], dict[str, Any]]:
    source = repo / "runs/benchmark/r5_20260716_v1/pairwise_quality_combined_v1/analysis_human_override_v1/figures_v1/figure_source_data.json"
    _validate_source(source, "pairwise_figure_source")
    value = _read_json(source)
    rows = _pairwise_rows(value, "evidence_aware")
    data = _write_csv(
        output / "fig4/fig4e_pairwise_proposal_quality.csv",
        rows,
        ["estimate_type", "model", "n", "paired_preference_score", "ci95_low", "ci95_high"],
    )
    pdf = _plot_pairwise(rows, output / "fig4/fig4e_pairwise_proposal_quality.pdf", "#DE7D82")
    return [data, pdf], {
        "panel": "Fig. 4e",
        "claim": "The retrospective human-overridden comparison does not support a general E2 proposal-quality preference over E0.",
        "sources": [source],
        "disclosure": "public_aggregate",
        "boundary": "The pooled 95% CI crosses zero; model-proxy versus human validity also failed its prespecified gate.",
    }


def _export_edfig1(repo: Path, output: Path) -> tuple[list[Path], dict[str, Any]]:
    source = repo / "runs/benchmark/r5_20260716_v1/multimodel_e0_e3_v1/stage_aware_planning_v1/stage_linked_inference.jsonl"
    _validate_source(source, "stage_inference")
    inference = _read_jsonl(source)
    selected = []
    for row in inference:
        if row["comparison"] != "E2_minus_E0":
            continue
        if row["reference_stage"] == "all_resolved" and row["metric"] in {
            "readiness_correct_delta",
            "direct_ai_policy_alignment_delta",
        }:
            selected.append(row)
        elif row["reference_stage"] in STAGE_LABELS and row["metric"] == "executability_delta":
            selected.append(row)
    rows = []
    for inference_row in selected:
        stage = inference_row["reference_stage"]
        metric = inference_row["metric"]
        for model, effect in sorted(inference_row["per_model_effects"].items()):
            rows.append(
                {
                    "metric": metric,
                    "reference_stage": stage,
                    "comparison": "E2_minus_E0",
                    "estimate_type": "model",
                    "model": model,
                    "n": "",
                    "effect": effect,
                    "ci95_low": "",
                    "ci95_high": "",
                }
            )
        rows.append(
            {
                "metric": metric,
                "reference_stage": stage,
                "comparison": "E2_minus_E0",
                "estimate_type": "pooled",
                "model": "Pooled",
                "n": inference_row["pair_count"],
                "effect": inference_row["mean"],
                "ci95_low": inference_row["ci95_low"],
                "ci95_high": inference_row["ci95_high"],
            }
        )
    if len(rows) != 35:
        raise ValueError("Extended Data Fig. 1 expected 35 rows")
    fields = ["metric", "reference_stage", "comparison", "estimate_type", "model", "n", "effect", "ci95_low", "ci95_high"]
    data = _write_csv(output / "extended_data/edfig_r5_1_stage_specific_effects.csv", rows, fields)
    order = [
        ("readiness_correct_delta", "all_resolved", "Readiness correctness"),
        ("direct_ai_policy_alignment_delta", "all_resolved", "Direct-AI policy alignment"),
        ("executability_delta", "method_ready", "Executability: method ready"),
        ("executability_delta", "infrastructure_first", "Executability: infrastructure first"),
        ("executability_delta", "insufficient_evidence", "Executability: insufficient evidence"),
    ]
    normalized = [
        {**row, "group_metric": f"{row['metric']}|{row['reference_stage']}"}
        for row in rows
    ]
    groups = [(f"{metric}|{stage}", "E2_minus_E0", label) for metric, stage, label in order]
    for row in normalized:
        row["metric"] = row.pop("group_metric")
    pdf = _plot_compact_effects(
        normalized,
        groups=groups,
        xlabel="E2 - E0 change",
        output_path=output / "extended_data/edfig_r5_1_stage_specific_effects.pdf",
        xlim=(-0.04, 0.30),
    )
    return [data, pdf], {
        "panel": "Extended Data Fig. R5-1",
        "claim": "Evidence improves maturity-stage selection and is most consistently executable in actionable stages.",
        "sources": [source],
        "disclosure": "public_aggregate",
    }


def _export_edfig2(repo: Path, output: Path) -> tuple[list[Path], dict[str, Any]]:
    source = repo / "runs/benchmark/r5_20260716_v1/multimodel_e0_e3_v1/stage_aware_planning_v1/stage_and_intervention_transitions.jsonl"
    _validate_source(source, "stage_transitions")
    raw = [
        row
        for row in _read_jsonl(source)
        if row["comparison"] == "E2_minus_E0"
        and row["reference_stage"] == "all_resolved"
        and row["transition_field"] == "intervention"
    ]
    counts = {(row["from"], row["to"]): int(row["count"]) for row in raw}
    rows = []
    matrix = np.zeros((len(INTERVENTIONS), len(INTERVENTIONS)))
    for i, from_value in enumerate(INTERVENTIONS):
        row_total = sum(counts.get((from_value, to_value), 0) for to_value in INTERVENTIONS)
        for j, to_value in enumerate(INTERVENTIONS):
            count = counts.get((from_value, to_value), 0)
            rate = count / row_total if row_total else 0.0
            matrix[i, j] = rate
            rows.append(
                {
                    "comparison": "E2_minus_E0",
                    "from_e0_intervention": from_value,
                    "to_e2_intervention": to_value,
                    "count": count,
                    "from_intervention_denominator": row_total,
                    "within_from_rate": rate,
                }
            )
    data = _write_csv(
        output / "extended_data/edfig_r5_2_intervention_transitions.csv",
        rows,
        ["comparison", "from_e0_intervention", "to_e2_intervention", "count", "from_intervention_denominator", "within_from_rate"],
    )
    cmap = LinearSegmentedColormap.from_list("transition", ["#FAE6D7", "#B4DDF4", "#579FCA"])
    fig, ax = plt.subplots(figsize=(4.4, 3.55))
    image = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=max(0.5, float(matrix.max())), aspect="auto")
    labels = [INTERVENTION_LABELS[value] for value in INTERVENTIONS]
    ax.set_xticks(range(6), labels, rotation=32, ha="right")
    ax.set_yticks(range(6), labels)
    ax.set_xlabel("E2 intervention")
    ax.set_ylabel("E0 intervention")
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color="black")
    colorbar = fig.colorbar(image, ax=ax, fraction=0.045, pad=0.04)
    colorbar.set_label("Within-E0 transition proportion")
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout(pad=0.8)
    pdf = _save_pdf(fig, output / "extended_data/edfig_r5_2_intervention_transitions.pdf")
    return [data, pdf], {
        "panel": "Extended Data Fig. R5-2",
        "claim": "Matched evidence changes the selected intervention rather than merely rephrasing the same plan.",
        "sources": [source],
        "disclosure": "public_aggregate",
    }


def _load_generalization(repo: Path) -> tuple[Path, list[dict[str, Any]]]:
    source = repo / "runs/benchmark/r5_20260716_v1/multimodel_e0_e3_v1/stage_aware_planning_v1/generalization_robustness.jsonl"
    _validate_source(source, "generalization")
    rows = _read_jsonl(source)
    if {row["comparison"] for row in rows} != {"E2_minus_E0", "E2_minus_E3"}:
        raise ValueError("generalization source lacks both content comparisons")
    return source, rows


def _export_edfig3(repo: Path, output: Path) -> tuple[list[Path], dict[str, Any]]:
    source, values = _load_generalization(repo)
    rows = []
    for value in values:
        comparison = value["comparison"]
        for domain, effect in sorted(value["domain_balanced"]["per_domain_effects"].items()):
            rows.append({"comparison": comparison, "estimate_type": "domain", "domain": domain, "effect": effect, "ci95_low": "", "ci95_high": ""})
        pooled = value["domain_balanced"]
        rows.append({"comparison": comparison, "estimate_type": "domain_balanced", "domain": "Domain-balanced mean", "effect": pooled["mean"], "ci95_low": pooled["ci95_low"], "ci95_high": pooled["ci95_high"]})
    data = _write_csv(output / "extended_data/edfig_r5_3_domain_robustness.csv", rows, ["comparison", "estimate_type", "domain", "effect", "ci95_low", "ci95_high"])
    domains = sorted({row["domain"] for row in rows if row["estimate_type"] == "domain"})
    y = np.arange(len(domains), 0, -1)
    fig, ax = plt.subplots(figsize=(6.9, 4.25))
    for offset, comparison in zip((0.12, -0.12), ("E2_minus_E0", "E2_minus_E3"), strict=True):
        color = COMPARISON_COLORS[comparison]
        effects = [next(float(row["effect"]) for row in rows if row["comparison"] == comparison and row["domain"] == domain) for domain in domains]
        ax.scatter(effects, y + offset, s=20, facecolor=color, edgecolor="black", linewidth=0.4, label=comparison.replace("_minus_", " - "))
        pooled = next(row for row in rows if row["comparison"] == comparison and row["estimate_type"] == "domain_balanced")
        center, low, high = map(float, (pooled["effect"], pooled["ci95_low"], pooled["ci95_high"]))
        ax.errorbar(center, 0.5 + offset, xerr=[[center-low], [high-center]], fmt="D", color="#222222", markerfacecolor=color, markersize=4.5, elinewidth=1.0, capsize=2.0)
    ax.axvline(0, color="#777777", linewidth=0.75, linestyle="--")
    ax.set_yticks([*y, 0.5], [*domains, "Domain-balanced mean"])
    ax.set_xlabel("Paired executability difference")
    ax.set_ylabel("Scientific domain")
    ax.grid(axis="x", color="#E0E0E0", linewidth=0.45)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    fig.subplots_adjust(left=0.43, right=0.98, bottom=0.12, top=0.88)
    pdf = _save_pdf(fig, output / "extended_data/edfig_r5_3_domain_robustness.pdf")
    return [data, pdf], {"panel": "Extended Data Fig. R5-3", "claim": "Content effects persist after equal weighting across 11 scientific domains.", "sources": [source], "disclosure": "public_aggregate"}


def _export_edfig4(repo: Path, output: Path) -> tuple[list[Path], dict[str, Any]]:
    source = repo / "runs/benchmark/r5_20260716_v1/multimodel_e0_e3_v1/stage_aware_planning_v1/all_content_pairs.jsonl"
    _validate_source(source, "all_content_pairs")
    grouped: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for row in _read_jsonl(source):
        grouped[(row["comparison"], row["model"], row["broad_domain"])].append(
            float(row["executability_delta"])
        )
    rows = [
        {
            "comparison": comparison,
            "model": model,
            "domain": domain,
            "effect": mean(effects),
        }
        for (comparison, model, domain), effects in sorted(grouped.items())
    ]
    if len(rows) != 132:
        raise ValueError("Extended Data Fig. 4 expected 132 model-domain cells")
    data = _write_csv(output / "extended_data/edfig_r5_4_model_domain_robustness.csv", rows, ["comparison", "model", "domain", "effect"])
    domains = sorted({row["domain"] for row in rows})
    cmap = LinearSegmentedColormap.from_list("diverging", ["#DE7D82", "#FAE6D7", "#B4DDF4", "#579FCA"])
    pdfs = []
    for panel, comparison in (("4a", "E2_minus_E0"), ("4b", "E2_minus_E3")):
        matrix = np.array([[next(float(row["effect"]) for row in rows if row["comparison"] == comparison and row["model"] == model and row["domain"] == domain) for domain in domains] for model in MODELS])
        fig, ax = plt.subplots(figsize=(7.2, 3.25))
        norm = TwoSlopeNorm(vmin=-0.12, vcenter=0.0, vmax=0.66)
        image = ax.imshow(matrix, cmap=cmap, norm=norm, aspect="auto")
        ax.set_xticks(range(len(domains)), domains, rotation=38, ha="right")
        ax.set_yticks(range(len(MODELS)), [MODEL_LABELS[value] for value in MODELS])
        ax.set_xlabel("Scientific domain")
        ax.set_ylabel("Evaluated model")
        for i in range(len(MODELS)):
            for j in range(len(domains)):
                ax.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center", fontsize=5.0, color="black")
        colorbar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02)
        colorbar.set_label(f"{comparison.replace('_minus_', ' - ')} executability")
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.subplots_adjust(left=0.15, right=0.93, bottom=0.42, top=0.98)
        pdfs.append(_save_pdf(fig, output / f"extended_data/edfig_r5_{panel}_model_domain_{comparison.lower()}.pdf"))
    return [data, *pdfs], {"panel": "Extended Data Fig. R5-4a,b", "claim": "The wrong-family control is uniformly positive across model-domain cells; E2-E0 is positive in aggregate but locally heterogeneous.", "sources": [source], "disclosure": "public_aggregate"}


def _export_edfig5(repo: Path, output: Path) -> tuple[list[Path], dict[str, Any]]:
    source, values = _load_generalization(repo)
    rows = []
    for value in values:
        for omitted, inference in sorted(value["leave_one_model_out"].items()):
            rows.append({"comparison": value["comparison"], "omission_type": "model", "omitted_group": omitted, "effect": inference["mean"], "ci95_low": inference["ci95_low"], "ci95_high": inference["ci95_high"]})
        for omitted, inference in sorted(value["leave_one_domain_out"].items()):
            rows.append({"comparison": value["comparison"], "omission_type": "domain", "omitted_group": omitted, "effect": inference["mean"], "ci95_low": inference["ci95_low"], "ci95_high": inference["ci95_high"]})
    if len(rows) != 34:
        raise ValueError("Extended Data Fig. 5 expected 34 leave-one-out rows")
    data = _write_csv(output / "extended_data/edfig_r5_5_leave_one_out.csv", rows, ["comparison", "omission_type", "omitted_group", "effect", "ci95_low", "ci95_high"])
    pdfs = []
    for panel, kind in (("5a", "model"), ("5b", "domain")):
        labels = sorted({row["omitted_group"] for row in rows if row["omission_type"] == kind})
        y = np.arange(len(labels), 0, -1)
        fig, ax = plt.subplots(figsize=(6.5 if kind == "domain" else 4.7, max(2.8, 0.32 * len(labels) + 1.2)))
        for offset, comparison in zip((0.11, -0.11), ("E2_minus_E0", "E2_minus_E3"), strict=True):
            color = COMPARISON_COLORS[comparison]
            for ypos, label in zip(y, labels, strict=True):
                row = next(value for value in rows if value["omission_type"] == kind and value["comparison"] == comparison and value["omitted_group"] == label)
                center, low, high = map(float, (row["effect"], row["ci95_low"], row["ci95_high"]))
                ax.errorbar(center, ypos + offset, xerr=[[center-low], [high-center]], fmt="o", color=color, markeredgecolor="black", markeredgewidth=0.35, markersize=3.7, elinewidth=0.8, capsize=1.6)
        ax.axvline(0, color="#777777", linewidth=0.75, linestyle="--")
        ax.set_yticks(y, labels)
        ax.set_xlabel("Paired executability difference after omission")
        ax.set_ylabel(f"Omitted {kind}")
        ax.grid(axis="x", color="#E0E0E0", linewidth=0.45)
        ax.legend(
            handles=[
                Line2D([], [], marker="o", linestyle="-", color=COMPARISON_COLORS[comparison], markersize=3.5, label=comparison.replace("_minus_", " - "))
                for comparison in ("E2_minus_E0", "E2_minus_E3")
            ],
            frameon=False,
            ncol=2,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
        )
        fig.tight_layout(pad=0.8, rect=(0, 0, 1, 0.91))
        pdfs.append(_save_pdf(fig, output / f"extended_data/edfig_r5_{panel}_leave_one_{kind}_out.pdf"))
    return [data, *pdfs], {"panel": "Extended Data Fig. R5-5a,b", "claim": "No single model or domain drives the aggregate E2-E0 or E2-E3 effect.", "sources": [source], "disclosure": "public_aggregate"}


def _export_edfig6(repo: Path, output: Path) -> tuple[list[Path], dict[str, Any]]:
    source = repo / "runs/benchmark/r5_20260716_v1/multimodel_e0_e3_v1/rq53_diagnostic_replication_formal_v3/figures/fig5d_rq53_human_status_heatmap_source.csv"
    _validate_source(source, "bottleneck_heatmap")
    rows = _read_csv(source)
    data = _write_csv(output / "extended_data/edfig_r5_6_bottleneck_status_heatmap.csv", rows, list(rows[0]))
    bottlenecks = list(dict.fromkeys(row["bottleneck"] for row in rows))
    matrix = np.array([[next(float(row["six_model_mean_status_macro_f1"]) for row in rows if row["bottleneck"] == bottleneck and row["condition"] == condition) for condition in DIAGNOSTIC_CONDITIONS] for bottleneck in bottlenecks])
    cmap = LinearSegmentedColormap.from_list("bottleneck", ["#FAE6D7", "#F4E4B0", "#B4DDF4", "#579FCA"])
    fig, ax = plt.subplots(figsize=(3.65, 2.75))
    image = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(3), [CONDITION_LABELS[value] for value in DIAGNOSTIC_CONDITIONS], rotation=20, ha="right")
    ax.set_yticks(range(6), [value.replace("_", " ") for value in bottlenecks])
    ax.set_xlabel("Evidence condition")
    ax.set_ylabel("Enabling-condition dimension")
    for i in range(6):
        for j in range(3):
            ax.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center", fontsize=6.5)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.045, pad=0.04)
    colorbar.set_label("Six-model mean status macro-F1")
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout(pad=0.8)
    pdf = _save_pdf(fig, output / "extended_data/edfig_r5_6_bottleneck_status_heatmap.pdf")
    return [data, pdf], {"panel": "Extended Data Fig. R5-6", "claim": "Diagnostic gains occur across all six enabling-condition dimensions.", "sources": [source], "disclosure": "public_aggregate"}


def _export_edfig7(repo: Path, output: Path) -> tuple[list[Path], dict[str, Any]]:
    source = repo / "runs/benchmark/r5_20260716_v1/pairwise_quality_combined_v1/analysis_human_override_v1/figures_v1/figure_source_data.json"
    _validate_source(source, "pairwise_figure_source")
    rows = _pairwise_rows(_read_json(source), "question_only")
    data = _write_csv(output / "extended_data/edfig_r5_7_question_only_preference.csv", rows, ["estimate_type", "model", "n", "paired_preference_score", "ci95_low", "ci95_high"])
    pdf = _plot_pairwise(rows, output / "extended_data/edfig_r5_7_question_only_preference.pdf", "#579FCA")
    return [data, pdf], {"panel": "Extended Data Fig. R5-7", "claim": "Question-only judges do not prefer E2 proposals, reinforcing the boundary on general proposal quality.", "sources": [source], "disclosure": "public_aggregate", "boundary": "This track uses dual model-proxy judges, not human override."}


def _export_edfig8(repo: Path, output: Path) -> tuple[list[Path], dict[str, Any]]:
    source = repo / "runs/benchmark/r5_20260716_v1/retrospective_rq55_final_v1/analysis_model_proxy_common60_v1/figures_v1/figure_data.json"
    _validate_source(source, "retrospective_figure_source")
    value = _read_json(source)
    rows = []
    for comparison in ("E2_minus_E0", "E4_minus_E2"):
        for row in value["comparisons"][comparison]:
            rows.append({"comparison": comparison, "model": row["model"], "n": row["pair_n"], "required_contribution_recall_delta": row["mean_delta"], "ci95_low": row["ci_low"], "ci95_high": row["ci_high"]})
    data = _write_csv(output / "extended_data/edfig_r5_8_retrospective_recovery.csv", rows, ["comparison", "model", "n", "required_contribution_recall_delta", "ci95_low", "ci95_high"])
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    y = np.arange(len(MODELS), 0, -1)
    for offset, comparison in zip((0.11, -0.11), ("E2_minus_E0", "E4_minus_E2"), strict=True):
        color = COMPARISON_COLORS[comparison]
        for ypos, model in zip(y, MODELS, strict=True):
            row = next(value for value in rows if value["comparison"] == comparison and value["model"] == model)
            center, low, high = map(float, (row["required_contribution_recall_delta"], row["ci95_low"], row["ci95_high"]))
            ax.errorbar(center, ypos + offset, xerr=[[center-low], [high-center]], fmt="o", color=color, markeredgecolor="black", markeredgewidth=0.35, markersize=3.8, elinewidth=0.85, capsize=1.8, label=comparison.replace("_minus_", " - ") if ypos == y[0] else None)
    ax.axvline(0, color="#777777", linewidth=0.75, linestyle="--")
    ax.set_yticks(y, [MODEL_LABELS[value] for value in MODELS])
    ax.set_xlabel("Required-contribution recall difference")
    ax.set_ylabel("Evaluated model")
    ax.grid(axis="x", color="#E0E0E0", linewidth=0.45)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(pad=0.8)
    pdf = _save_pdf(fig, output / "extended_data/edfig_r5_8_retrospective_recovery.pdf")
    return [data, pdf], {"panel": "Extended Data Fig. R5-8", "claim": "Maturity evidence does not recover the specific contributions of later successful papers more often.", "sources": [source], "disclosure": "public_aggregate", "boundary": "Model-assisted historical-alignment endpoint; not a human-ground-truth confirmatory result."}


def _export_tables(repo: Path, output: Path) -> tuple[list[Path], list[dict[str, Any]]]:
    benchmark_manifest_path = repo / "runs/benchmark/r5_20260716_v1/dataset_rebuild/dual_solvedness_sufficiency_v3/final_model_proxy_dataset_v1/frozen_benchmark_v1/manifest.json"
    dataset_b_summary_path = repo / "runs/benchmark/r5_20260716_v1/multimodel_e0_e3_v1/analysis/summary.json"
    _validate_source(dataset_b_summary_path, "dataset_b_summary")
    manifest = _read_json(benchmark_manifest_path)
    if manifest["artifacts"]["public_input"]["sha256"] != EXPECTED_SOURCE_HASHES["benchmark_manifest"]:
        raise ValueError("benchmark manifest does not bind the canonical public input")
    summary = _read_json(dataset_b_summary_path)
    composition = [
        {"quantity": "reviewed_families", "value": manifest["screening_count"], "role": "screening", "note": "independent model-proxy review pool"},
        {"quantity": "probability_sample_rows", "value": manifest["prevalence_sample_count"], "role": "prevalence", "note": "enrichment excluded"},
        {"quantity": "enrichment_candidates", "value": manifest["screening_count"] - manifest["prevalence_sample_count"], "role": "candidate enrichment", "note": "not used for prevalence"},
        {"quantity": "balanced_candidates", "value": manifest["balanced_candidate_count"], "role": "benchmark selection", "note": "after disclosure and eligibility gates"},
        {"quantity": "final_unique_families", "value": manifest["balanced_count"], "role": "Dataset B", "note": "18 per maturity class"},
        *({"quantity": f"maturity_class_{key}", "value": value, "role": "Dataset B", "note": "balanced class quota"} for key, value in sorted(manifest["balanced_class_counts"].items())),
    ]
    table1 = _write_csv(output / "tables/table_r5_1_benchmark_composition.csv", composition, ["quantity", "value", "role", "note"])
    conditions = [
        {"condition": "E0", "input": "Research question only", "causal_role": "No-evidence baseline"},
        {"condition": "E1", "input": "Information-equivalent unstructured evidence prose", "causal_role": "Format control"},
        {"condition": "E2", "input": "Matched task-relevant maturity evidence", "causal_role": "Primary evidence condition"},
        {"condition": "E3", "input": "Matched-domain, matched-class wrong-family evidence", "causal_role": "Task-relevance control"},
    ]
    table2 = _write_csv(output / "tables/table_r5_2_experimental_conditions.csv", conditions, ["condition", "input", "causal_role"])
    model_rows = [{"model": model, "role": "evaluated_generator", "provider_family_note": "evaluated model"} for model in MODELS]
    model_rows += [
        {"model": "J02", "role": "Dataset B judge", "provider_family_note": "not in evaluated generator set"},
        {"model": "J01", "role": "Dataset B judge", "provider_family_note": "not in evaluated generator set"},
    ]
    table3 = _write_csv(output / "tables/table_r5_3_evaluated_models.csv", model_rows, ["model", "role", "provider_family_note"])
    contrasts = []
    for row in summary["cross_model_paired_comparisons"]:
        contrasts.append({"comparison": row["comparison"], "pair_count": row["pair_count"], "mean_delta": row["mean"], "ci95_low": row["ci95_low"], "ci95_high": row["ci95_high"], "positive_models": row["positive_model_n"], "model_count": row["model_count"], "exact_sign_p": row["two_sided_model_sign_test_p"], "holm_adjusted_p": row["holm_adjusted_model_p"]})
    table4 = _write_csv(output / "tables/table_r5_4_primary_contrasts.csv", contrasts, ["comparison", "pair_count", "mean_delta", "ci95_low", "ci95_high", "positive_models", "model_count", "exact_sign_p", "holm_adjusted_p"])
    claims = [
        {"analysis": "Evidence content: E2 vs E0 executability", "status": "SUPPORTED_WITH_INFERENCE_LIMIT", "claim_boundary": "No empirical efficacy or SOTA claim"},
        {"analysis": "Structured format: E2 vs E1 executability", "status": "NOT_SUPPORTED", "claim_boundary": "Content, not structure, is the supported factor"},
        {"analysis": "Readiness discrimination and calibration", "status": "SUPPORTED", "claim_boundary": "11 model versions, including seven from one lineage"},
        {"analysis": "Focused bottleneck diagnosis", "status": "SUPPORTED_WITH_INFERENCE_LIMIT", "claim_boundary": "E2-E3 effect small; Holm P=0.0625"},
        {"analysis": "Cross-model and cross-domain generalization", "status": "SUPPORTED", "claim_boundary": "Aggregate robustness; E2-E0 not uniform in every cell"},
        {"analysis": "Retrospective pairwise proposal quality", "status": "NOT_SUPPORTED", "claim_boundary": "Human-overridden CI crosses zero"},
        {"analysis": "Retrospective contribution recovery", "status": "NOT_SUPPORTED", "claim_boundary": "Secondary model-assisted alignment endpoint"},
    ]
    table5 = _write_csv(output / "tables/table_r5_5_claim_support_matrix.csv", claims, ["analysis", "status", "claim_boundary"])
    paths = [table1, table2, table3, table4, table5]
    metadata = [
        {"panel": "Table R5-1", "claim": "Benchmark construction and role separation", "sources": [benchmark_manifest_path], "disclosure": "public_aggregate"},
        {"panel": "Table R5-2", "claim": "Experimental conditions and causal roles", "sources": [], "disclosure": "public_protocol"},
        {"panel": "Table R5-3", "claim": "Evaluated models and independent judge roles", "sources": [], "disclosure": "public_protocol"},
        {"panel": "Table R5-4", "claim": "Primary paired executability contrasts", "sources": [dataset_b_summary_path], "disclosure": "public_aggregate"},
        {"panel": "Table R5-5", "claim": "Claim-support status and boundaries", "sources": [dataset_b_summary_path], "disclosure": "public_aggregate"},
    ]
    return paths, metadata


def _write_documentation(output: Path) -> list[Path]:
    readme = output / "README.md"
    readme.write_text(
        """# Manuscript RQ3 / Figure 4 Data

This directory is organized strictly by figure panel or manuscript table. Files that do
not support a displayed figure or table are intentionally excluded.

## Main Figure

- `fig4/fig4a_*`: complete 1,728-observation executability distribution and summary.
- `fig4/fig4b_*`: six-model paired executability effects and proxy sensitivity.
- `fig4/fig4c_*`: independent-human readiness and calibration effects across 11 model versions.
- `fig4/fig4d_*`: focused independent-human bottleneck-diagnosis replication.
- `fig4/fig4e_*`: retrospective evidence-aware proposal preference with human override.

## Extended Data

- `edfig_r5_1`: stage-specific effects.
- `edfig_r5_2`: intervention transitions.
- `edfig_r5_3`: domain-balanced robustness.
- `edfig_r5_4a,b`: model-by-domain effects.
- `edfig_r5_5a,b`: leave-one-model/domain-out sensitivity.
- `edfig_r5_6`: six-dimensional bottleneck heatmap.
- `edfig_r5_7`: question-only proposal preference.
- `edfig_r5_8`: retrospective contribution recovery.

## Rules

- CSV files are the source data for the adjacent PDF panel or named table.
- Proposal text, DOI, title, reviewer text, hidden labels and original item IDs are excluded.
- Fig. 4a uses stable anonymous family indices only.
- `ab_extension_002`, legacy readiness calibration and superseded model-proxy bottleneck
  results are not used.
- Main-figure numbering follows the canonical manuscript mapping: this artifact-stage
  R5 experiment is manuscript RQ3 and therefore Fig. 4. Frozen source paths under
  `runs/` may retain historical `fig5*` filenames for provenance.
""",
        encoding="utf-8",
    )
    dictionary = output / "DATA_DICTIONARY.md"
    dictionary.write_text(
        """# Data Dictionary

## Common estimate fields

- `estimate_type`: `model`, `pooled`, `domain`, or another panel-specific aggregation.
- `effect`: signed paired change; positive values favor correctly matched E2 evidence.
- `ci95_low`, `ci95_high`: hierarchical or panel-specific bootstrap 95% confidence interval.
- `n`: contributing paired observations when defined.
- `comparison`: numerator minus denominator, for example `E2_minus_E0`.

## Panel-specific fields

- `normalized_executability`: dual-judge normalized executability score in `[0,1]`.
- `paired_preference_score`: E2 win `+1`, tie `0`, E0 win `-1`, averaged within pair.
- `within_from_rate`: transition proportion conditional on the E0 intervention row.
- `required_contribution_recall_delta`: change in recovery of required held-out contributions.
- `anonymous_family_index`: package-local pseudonym; no reverse mapping is distributed.

All units and effect directions are also stated on the corresponding PDF axis.
""",
        encoding="utf-8",
    )
    return [readme, dictionary]


def export_package(repo_root: Path, output_dir: Path) -> dict[str, Any]:
    _configure_matplotlib()
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts: list[dict[str, Any]] = []
    exporters = (
        _export_fig4a,
        _export_fig4b,
        _export_fig4c,
        _export_fig4d,
        _export_fig4e,
        _export_edfig1,
        _export_edfig2,
        _export_edfig3,
        _export_edfig4,
        _export_edfig5,
        _export_edfig6,
        _export_edfig7,
        _export_edfig8,
    )
    for exporter in exporters:
        paths, metadata = exporter(repo_root, output_dir)
        source_records = [
            {"path": str(path.relative_to(repo_root)), "sha256": _sha256(path)}
            for path in metadata.pop("sources")
        ]
        for path in paths:
            artifacts.append(
                {
                    **metadata,
                    "path": str(path.relative_to(output_dir)),
                    "bytes": path.stat().st_size,
                    "sha256": _sha256(path),
                    "row_count": sum(1 for _ in path.open(encoding="utf-8")) - 1 if path.suffix == ".csv" else None,
                    "source_inputs": source_records,
                }
            )
    table_paths, table_metadata = _export_tables(repo_root, output_dir)
    for path, metadata in zip(table_paths, table_metadata, strict=True):
        source_records = [{"path": str(value.relative_to(repo_root)), "sha256": _sha256(value)} for value in metadata.pop("sources")]
        artifacts.append({**metadata, "path": str(path.relative_to(output_dir)), "bytes": path.stat().st_size, "sha256": _sha256(path), "row_count": sum(1 for _ in path.open(encoding="utf-8")) - 1, "source_inputs": source_records})
    docs = _write_documentation(output_dir)
    manifest = {
        "version": VERSION,
        "complete": True,
        "backend": "python_matplotlib",
        "font": "Arial",
        "separate_pdf_panels": True,
        "manuscript_figure_id": "Fig. 4",
        "canonical_manuscript_rq": "RQ3",
        "artifacts": sorted(artifacts, key=lambda value: value["path"]),
        "documentation": [str(path.relative_to(output_dir)) for path in docs],
        "excluded": [
            "superseded ab_extension_002 benchmark",
            "legacy binary-converted readiness calibration",
            "old model-proxy bottleneck panel",
            "proposal text and hidden identifiers",
            "analyses without an assigned figure panel or table",
        ],
    }
    manifest_path = _write_json(output_dir / "FIGURE_DATA_MANIFEST.json", manifest)
    checksum_paths = sorted(
        path for path in output_dir.rglob("*") if path.is_file() and path.name != "checksums.sha256"
    )
    checksum_path = output_dir / "checksums.sha256"
    checksum_path.write_text(
        "".join(f"{_sha256(path)}  {path.relative_to(output_dir)}\n" for path in checksum_paths),
        encoding="utf-8",
    )
    return {
        **manifest,
        "manifest_sha256": _sha256(manifest_path),
        "checksums_sha256": _sha256(checksum_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    repo = args.repo_root.resolve()
    output = args.output_dir or repo / "papers/Result/R5-method-proposal/figure_data"
    result = export_package(repo, output.resolve())
    print(json.dumps({"complete": result["complete"], "artifact_count": len(result["artifacts"]), "output_dir": str(output.resolve()), "manifest_sha256": result["manifest_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
