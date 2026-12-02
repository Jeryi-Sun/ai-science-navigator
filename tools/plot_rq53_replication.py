#!/usr/bin/env python3
"""Render publication panels for the RQ5.3 diagnostic-only replication."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap


VERSION = "r5-rq53-diagnostic-replication-v6"
MODELS = (
    "M03",
    "M05",
    "M02",
    "M06",
    "M01",
    "M04",
)
CONDITIONS = ("E0", "E2", "E3")
CONDITION_LABELS = {
    "E0": "Question\nonly",
    "E2": "Correct\nevidence",
    "E3": "Wrong\nfamily",
}
BOTTLENECKS = (
    "data_or_simulator",
    "objective_or_benchmark",
    "search_space",
    "incumbent_bottleneck",
    "validation_path",
    "evidence_quality",
)
BOTTLENECK_LABELS = {
    "data_or_simulator": "Data or simulator",
    "objective_or_benchmark": "Objective or benchmark",
    "search_space": "Search space",
    "incumbent_bottleneck": "Incumbent bottleneck",
    "validation_path": "Validation path",
    "evidence_quality": "Evidence quality",
}
COMPARISONS = ("E2_minus_E0", "E2_minus_E3")
COMPARISON_LABELS = {
    "E2_minus_E0": "Correct evidence vs question only",
    "E2_minus_E3": "Correct evidence vs wrong family",
}
COMPARISON_COLORS = {
    "E2_minus_E0": "#579FCA",
    "E2_minus_E3": "#DE7D82",
}


def _configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.sans-serif": ["Arial"],
            "font.size": 7,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "pdf.fonttype": 42,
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


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty source data: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _validate_summary(summary: dict[str, Any]) -> None:
    if summary.get("version") != VERSION:
        raise ValueError("RQ5.3 figure input has an unexpected analysis version")
    if (
        int(summary.get("generation_cells") or 0) != 1278
        or int(summary.get("item_count") or 0) != 71
        or int(summary.get("model_count") or 0) != 6
        or summary.get("coverage_complete") is not True
    ):
        raise ValueError("RQ5.3 figure input does not pass frozen coverage gates")
    condition_rows = summary.get("condition_metrics") or []
    if {
        (row.get("model"), row.get("condition")) for row in condition_rows
    } != {(model, condition) for model in MODELS for condition in CONDITIONS}:
        raise ValueError("RQ5.3 condition metrics do not cover the frozen matrix")
    comparison_rows = summary.get("cross_model_paired_comparisons") or []
    primary = {
        row.get("comparison")
        for row in comparison_rows
        if row.get("metric") == "status_set_instance_f1"
    }
    if primary != set(COMPARISONS):
        raise ValueError("RQ5.3 primary paired comparisons are incomplete")


def _paired_effect_panel(
    summary: dict[str, Any], output_dir: Path
) -> tuple[Path, Path]:
    comparisons = {
        row["comparison"]: row
        for row in summary["cross_model_paired_comparisons"]
        if row["metric"] == "status_set_instance_f1"
    }
    source_rows: list[dict[str, Any]] = []
    fig, ax = plt.subplots(figsize=(4.55, 2.75))
    y_positions = np.arange(len(MODELS))
    offsets = {"E2_minus_E0": -0.11, "E2_minus_E3": 0.11}
    for comparison in COMPARISONS:
        row = comparisons[comparison]
        model_effects = row["per_model_effects"]
        effects = [float(model_effects[model]) for model in MODELS]
        ax.scatter(
            effects,
            y_positions + offsets[comparison],
            s=24,
            color=COMPARISON_COLORS[comparison],
            edgecolor="black",
            linewidth=0.45,
            label=COMPARISON_LABELS[comparison],
            zorder=3,
        )
        for model, effect in zip(MODELS, effects, strict=True):
            source_rows.append(
                {
                    "comparison": comparison,
                    "estimate_type": "model",
                    "model": model,
                    "effect": effect,
                    "ci95_low": "",
                    "ci95_high": "",
                }
            )
        aggregate_y = len(MODELS) + offsets[comparison]
        aggregate = float(row["mean"])
        ci_low = float(row["ci95_low"])
        ci_high = float(row["ci95_high"])
        ax.errorbar(
            aggregate,
            aggregate_y,
            xerr=[[aggregate - ci_low], [ci_high - aggregate]],
            fmt="D",
            markersize=4.5,
            color=COMPARISON_COLORS[comparison],
            markeredgecolor="black",
            markeredgewidth=0.45,
            capsize=2.5,
            linewidth=1.0,
            zorder=4,
        )
        source_rows.append(
            {
                "comparison": comparison,
                "estimate_type": "cross_model",
                "model": "Cross-model mean",
                "effect": aggregate,
                "ci95_low": ci_low,
                "ci95_high": ci_high,
            }
        )
    ax.axvline(0, color="#666666", linewidth=0.8, linestyle="--", zorder=1)
    ax.set_yticks(
        np.arange(len(MODELS) + 1),
        [*MODELS, "Cross-model mean"],
    )
    ax.set_xlabel("Change in human-reference instance-F1")
    ax.set_ylabel("Evaluated model")
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.5, alpha=0.8)
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        columnspacing=1.2,
        handletextpad=0.5,
    )
    ax.set_ylim(len(MODELS) + 0.45, -0.55)
    fig.tight_layout()

    pdf_path = output_dir / "fig5d_rq53_human_paired_effects.pdf"
    source_path = output_dir / "fig5d_rq53_human_paired_effects_source.csv"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    _write_csv(source_path, source_rows)
    return pdf_path, source_path


def _status_heatmap_panel(
    summary: dict[str, Any], output_dir: Path
) -> tuple[Path, Path]:
    grouped: dict[tuple[str, str], list[float]] = {
        (label, condition): []
        for label in BOTTLENECKS
        for condition in CONDITIONS
    }
    for row in summary["condition_metrics"]:
        for label in BOTTLENECKS:
            grouped[(label, row["condition"])].append(
                float(row["per_dimension"][label]["macro_f1"])
            )
    matrix = np.array(
        [
            [mean(grouped[(label, condition)]) for condition in CONDITIONS]
            for label in BOTTLENECKS
        ]
    )
    source_rows = [
        {
            "bottleneck": label,
            "condition": condition,
            "six_model_mean_status_macro_f1": matrix[row_index, column_index],
        }
        for row_index, label in enumerate(BOTTLENECKS)
        for column_index, condition in enumerate(CONDITIONS)
    ]
    cmap = LinearSegmentedColormap.from_list(
        "rq53_accessible",
        ["#FAE6D7", "#F4E4B0", "#B4DDF4", "#579FCA"],
    )
    fig, ax = plt.subplots(figsize=(3.65, 2.75))
    image = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(
        np.arange(len(CONDITIONS)),
        [CONDITION_LABELS[condition] for condition in CONDITIONS],
    )
    ax.set_yticks(
        np.arange(len(BOTTLENECKS)),
        [BOTTLENECK_LABELS[label] for label in BOTTLENECKS],
    )
    ax.set_xlabel("Evidence condition")
    ax.set_ylabel("Enabling-condition dimension")
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            ax.text(
                column_index,
                row_index,
                f"{matrix[row_index, column_index]:.2f}",
                ha="center",
                va="center",
                color="black",
                fontsize=6.5,
            )
    colorbar = fig.colorbar(image, ax=ax, fraction=0.045, pad=0.04)
    colorbar.set_label("Six-model mean status macro-F1")
    colorbar.ax.tick_params(labelsize=7, width=0.7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()

    pdf_path = output_dir / "fig5d_rq53_human_status_heatmap.pdf"
    source_path = output_dir / "fig5d_rq53_human_status_heatmap_source.csv"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    plt.close(fig)
    _write_csv(source_path, source_rows)
    return pdf_path, source_path


def render(summary_path: Path, output_dir: Path) -> dict[str, Any]:
    _configure_matplotlib()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(summary, dict):
        raise ValueError("RQ5.3 summary must be a JSON object")
    _validate_summary(summary)
    output_dir.mkdir(parents=True, exist_ok=True)
    paired_pdf, paired_source = _paired_effect_panel(summary, output_dir)
    heatmap_pdf, heatmap_source = _status_heatmap_panel(summary, output_dir)
    paths = {
        "analysis_summary": summary_path,
        "paired_effect_pdf": paired_pdf,
        "paired_effect_source": paired_source,
        "status_heatmap_pdf": heatmap_pdf,
        "status_heatmap_source": heatmap_source,
    }
    manifest = {
        "version": "r5-rq53-figures-v1",
        "analysis_version": VERSION,
        "claim_status": (summary.get("claim_gate") or {}).get("status"),
        "artifacts": {
            name: {
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
            for name, path in paths.items()
        },
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(render(args.summary, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
