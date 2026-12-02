#!/usr/bin/env python3
"""Render the publication panels for the R5 Dataset B experiment."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap


CONDITIONS = ("E0", "E1", "E2", "E3")
CONDITION_DISPLAY_LABELS = (
    "Question\nonly",
    "Same\ncontent",
    "Correct\nevidence",
    "Wrong\nfamily",
)
MODELS = (
    "M03",
    "M05",
    "M02",
    "M06",
    "M01",
    "M04",
)
CONTRASTS = ("E2_minus_E0", "E2_minus_E1", "E2_minus_E3")
CONTRAST_LABELS = {
    "E2_minus_E0": "E2 - E0",
    "E2_minus_E1": "E2 - E1",
    "E2_minus_E3": "E2 - E3",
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
CONDITION_COLORS = {
    "E0": "#B4DDF4",
    "E1": "#F4E4B0",
    "E2": "#579FCA",
    "E3": "#DE7D82",
}
CONTRAST_COLORS = {
    "E2_minus_E0": "#579FCA",
    "E2_minus_E1": "#F7DC7C",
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
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _save_pdf(fig: mpl.figure.Figure, path: Path) -> None:
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def _validate_inputs(
    summary: dict[str, Any],
    generation_rows: list[dict[str, str]],
    sensitivity: dict[str, Any],
) -> None:
    if len(generation_rows) != 1728:
        raise ValueError("Dataset B figure input must contain exactly 1,728 generations")
    if {row.get("condition") for row in generation_rows} != set(CONDITIONS):
        raise ValueError("Dataset B figure input has an unexpected condition set")
    if {row.get("model") for row in generation_rows} != set(MODELS):
        raise ValueError("Dataset B figure input has an unexpected evaluated-model set")
    if int(summary.get("judge_score_rows") or 0) != 3456:
        raise ValueError("Dataset B summary must bind exactly 3,456 judge scores")
    original = sensitivity.get("original_dual_judge") or {}
    proxy = sensitivity.get("third_model_proxy_resolved") or {}
    for contrast in ("E2-E0", "E2-E1", "E2-E3"):
        if contrast not in original or contrast not in proxy:
            raise ValueError(f"third-proxy sensitivity is missing {contrast}")


def _plot_executability(
    rows: list[dict[str, str]], output_dir: Path
) -> tuple[Path, Path]:
    values: dict[str, list[float]] = defaultdict(list)
    model_values: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        condition = row["condition"]
        model = row["model"]
        value = float(row["executability_score"])
        values[condition].append(value)
        model_values[(condition, model)].append(value)

    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    data = [values[condition] for condition in CONDITIONS]
    boxes = ax.boxplot(
        data,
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
        patch.set_alpha(0.78)

    jitter = np.linspace(-0.17, 0.17, len(MODELS))
    source_rows: list[dict[str, Any]] = []
    for x, condition in enumerate(CONDITIONS):
        for offset, model in zip(jitter, MODELS, strict=True):
            model_mean = mean(model_values[(condition, model)])
            ax.scatter(
                x + offset,
                model_mean,
                s=14,
                facecolor="white",
                edgecolor="black",
                linewidth=0.55,
                zorder=3,
            )
            source_rows.append(
                {
                    "condition": condition,
                    "model": model,
                    "n": len(model_values[(condition, model)]),
                    "mean_executability": model_mean,
                }
            )
    ax.set_xticks(np.arange(len(CONDITIONS)), CONDITION_DISPLAY_LABELS)
    ax.set_ylabel("Normalized executability score")
    ax.set_ylim(0, 1.02)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.45, alpha=0.8)
    ax.set_axisbelow(True)

    pdf_path = output_dir / "fig5a_executability_distribution.pdf"
    source_path = output_dir / "fig5a_source_data.csv"
    _save_pdf(fig, pdf_path)
    _write_csv(
        source_path,
        source_rows,
        ["condition", "model", "n", "mean_executability"],
    )
    return pdf_path, source_path


def _plot_cross_model_effects(
    summary: dict[str, Any],
    sensitivity: dict[str, Any],
    output_dir: Path,
) -> tuple[Path, Path]:
    per_model_rows = {
        (row["comparison"], row["model"]): row
        for row in summary["paired_comparisons"]
    }
    pooled_rows = {
        row["comparison"]: row for row in summary["cross_model_paired_comparisons"]
    }
    proxy = sensitivity["third_model_proxy_resolved"]
    source_rows: list[dict[str, Any]] = []
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(7.15, 3.0),
        sharex=True,
        sharey=True,
        gridspec_kw={"wspace": 0.08},
    )
    y_positions = np.arange(len(MODELS), 0, -1)
    for ax, contrast in zip(axes, CONTRASTS, strict=True):
        color = CONTRAST_COLORS[contrast]
        for y, model in zip(y_positions, MODELS, strict=True):
            row = per_model_rows[(contrast, model)]
            effect = float(row["mean"])
            low = float(row["ci95_low"])
            high = float(row["ci95_high"])
            proxy_effect = float(
                proxy[CONTRAST_LABELS[contrast].replace(" ", "")]["per_model_effect"][
                    model
                ]
            )
            ax.errorbar(
                effect,
                y,
                xerr=[[effect - low], [high - effect]],
                fmt="o",
                color=color,
                ecolor="#666666",
                markersize=3.8,
                elinewidth=0.75,
                capsize=1.7,
                markeredgecolor="#333333",
                markeredgewidth=0.4,
                zorder=3,
            )
            ax.scatter(
                proxy_effect,
                y - 0.19,
                marker="x",
                color="black",
                s=15,
                linewidth=0.7,
                zorder=4,
            )
            source_rows.append(
                {
                    "contrast": CONTRAST_LABELS[contrast],
                    "model": model,
                    "dual_judge_effect": effect,
                    "dual_judge_ci95_low": low,
                    "dual_judge_ci95_high": high,
                    "third_proxy_resolved_effect": proxy_effect,
                    "row_type": "model",
                }
            )
        pooled = pooled_rows[contrast]
        pooled_effect = float(pooled["mean"])
        pooled_low = float(pooled["ci95_low"])
        pooled_high = float(pooled["ci95_high"])
        proxy_effect = float(
            proxy[CONTRAST_LABELS[contrast].replace(" ", "")]["mean_model_effect"]
        )
        ax.errorbar(
            pooled_effect,
            0,
            xerr=[[pooled_effect - pooled_low], [pooled_high - pooled_effect]],
            fmt="D",
            color=color,
            ecolor="#333333",
            markersize=4.6,
            elinewidth=1.0,
            capsize=2.0,
            markeredgecolor="#222222",
            markeredgewidth=0.45,
            zorder=3,
        )
        ax.scatter(
            proxy_effect,
            -0.19,
            marker="x",
            color="black",
            s=18,
            linewidth=0.8,
            zorder=4,
        )
        source_rows.append(
            {
                "contrast": CONTRAST_LABELS[contrast],
                "model": "Cross-model mean",
                "dual_judge_effect": pooled_effect,
                "dual_judge_ci95_low": pooled_low,
                "dual_judge_ci95_high": pooled_high,
                "third_proxy_resolved_effect": proxy_effect,
                "row_type": "pooled",
            }
        )
        ax.axvline(0, color="#777777", linewidth=0.7, linestyle="--", zorder=1)
        ax.set_title(CONTRAST_LABELS[contrast], pad=5)
        ax.set_xlim(-0.11, 0.69)
        ax.set_xticks([-0.1, 0.1, 0.3, 0.5, 0.7])
        ax.grid(axis="x", color="#E2E2E2", linewidth=0.45)
        ax.set_axisbelow(True)
    axes[0].set_yticks(
        list(y_positions) + [0],
        [*MODELS, "Cross-model mean"],
    )
    axes[1].set_xlabel("Paired executability difference")
    dual_handle = axes[-1].plot(
        [],
        [],
        marker="o",
        linestyle="none",
        markerfacecolor="#888888",
        markeredgecolor="#333333",
        markersize=3.8,
        label="Dual-judge estimate (95% CI)",
    )[0]
    proxy_handle = axes[-1].plot(
        [],
        [],
        marker="x",
        linestyle="none",
        color="black",
        markersize=4.2,
        label="Third-proxy sensitivity",
    )[0]
    fig.legend(
        handles=[dual_handle, proxy_handle],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
    )
    fig.subplots_adjust(top=0.79)

    pdf_path = output_dir / "fig5b_cross_model_effects.pdf"
    source_path = output_dir / "fig5b_source_data.csv"
    _save_pdf(fig, pdf_path)
    _write_csv(
        source_path,
        source_rows,
        [
            "contrast",
            "model",
            "dual_judge_effect",
            "dual_judge_ci95_low",
            "dual_judge_ci95_high",
            "third_proxy_resolved_effect",
            "row_type",
        ],
    )
    return pdf_path, source_path


def _metric_matrix(
    readiness_rows: list[dict[str, Any]],
) -> dict[str, dict[str, dict[str, float]]]:
    result: dict[str, dict[str, dict[str, float]]] = {
        "Readiness macro-F1": defaultdict(dict),
        "Top-label Brier": defaultdict(dict),
        "Top-label ECE": defaultdict(dict),
    }
    for row in readiness_rows:
        condition = row["condition"]
        model = row["model"]
        result["Readiness macro-F1"][condition][model] = float(
            row["readiness_macro_f1"]
        )
        result["Top-label Brier"][condition][model] = float(
            row["top_label_confidence_brier"]
        )
        result["Top-label ECE"][condition][model] = float(
            row["top_label_confidence_ece_5bin"]
        )
    return result


def _plot_calibration(
    summary: dict[str, Any], output_dir: Path
) -> tuple[Path, Path]:
    metrics = _metric_matrix(summary["readiness_calibration"])
    source_rows: list[dict[str, Any]] = []
    title_labels = {
        "Readiness macro-F1": "Readiness macro-F1",
        "Top-label Brier": "Top-label Brier\n(lower is better)",
        "Top-label ECE": (
            "Top-label ECE (5 bins)\n(lower is better)"
        ),
    }
    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.45), sharey=True)
    for ax, (metric, condition_values) in zip(axes, metrics.items(), strict=True):
        for x, condition in enumerate(CONDITIONS):
            model_values = condition_values[condition]
            if set(model_values) != set(MODELS):
                raise ValueError(f"{metric}/{condition} lacks six model units")
            values = [model_values[model] for model in MODELS]
            offsets = np.linspace(-0.12, 0.12, len(values))
            ax.scatter(
                x + offsets,
                values,
                s=11,
                facecolor="white",
                edgecolor=CONDITION_COLORS[condition],
                linewidth=0.8,
                zorder=3,
            )
            value_mean = mean(values)
            ax.hlines(
                value_mean,
                x - 0.23,
                x + 0.23,
                color=CONDITION_COLORS[condition],
                linewidth=2.1,
                zorder=4,
            )
            for model, value in zip(MODELS, values, strict=True):
                source_rows.append(
                    {
                        "metric": metric,
                        "condition": condition,
                        "model": model,
                        "value": value,
                    }
                )
        ax.set_title(title_labels[metric], pad=5)
        ax.set_xticks(
            np.arange(len(CONDITIONS)),
            CONDITION_DISPLAY_LABELS,
        )
        ax.set_ylim(0, 0.65)
        ax.set_yticks(np.arange(0, 0.7, 0.1))
        ax.grid(axis="y", color="#E2E2E2", linewidth=0.45)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Metric value")

    pdf_path = output_dir / "fig5c_readiness_calibration.pdf"
    source_path = output_dir / "fig5c_source_data.csv"
    _save_pdf(fig, pdf_path)
    _write_csv(
        source_path,
        source_rows,
        ["metric", "condition", "model", "value"],
    )
    return pdf_path, source_path


def _bottleneck_matrix(
    readiness_rows: list[dict[str, Any]],
) -> dict[tuple[str, str], list[float]]:
    values: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in readiness_rows:
        condition = row["condition"]
        per_label = (row.get("bottleneck_diagnosis") or {}).get("per_label") or {}
        for label in BOTTLENECKS:
            entry = per_label.get(label)
            if not isinstance(entry, dict):
                raise ValueError(f"missing bottleneck label {label} for {condition}")
            values[(label, condition)].append(float(entry["f1"]))
    return values


def _plot_bottleneck_heatmap(
    summary: dict[str, Any], output_dir: Path
) -> tuple[Path, Path]:
    values = _bottleneck_matrix(summary["readiness_calibration"])
    matrix = np.array(
        [
            [mean(values[(label, condition)]) for condition in CONDITIONS]
            for label in BOTTLENECKS
        ]
    )
    source_rows = [
        {
            "bottleneck": label,
            "condition": condition,
            "model_mean_f1": matrix[row_index, column_index],
        }
        for row_index, label in enumerate(BOTTLENECKS)
        for column_index, condition in enumerate(CONDITIONS)
    ]
    cmap = LinearSegmentedColormap.from_list(
        "r5_accessible_blue",
        ["#FAE6D7", "#F4E4B0", "#B4DDF4", "#579FCA"],
    )
    fig, ax = plt.subplots(figsize=(3.95, 2.75))
    image = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(len(CONDITIONS)), CONDITION_DISPLAY_LABELS)
    ax.set_yticks(
        np.arange(len(BOTTLENECKS)),
        [BOTTLENECK_LABELS[label] for label in BOTTLENECKS],
    )
    ax.set_xlabel("Evidence condition")
    ax.set_ylabel("Missing-enabling-condition label")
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
    colorbar.set_label("Model-mean F1")
    colorbar.ax.tick_params(labelsize=7, width=0.7)
    for spine in ax.spines.values():
        spine.set_visible(False)

    pdf_path = output_dir / "fig5d_bottleneck_f1_heatmap.pdf"
    source_path = output_dir / "fig5d_source_data.csv"
    _save_pdf(fig, pdf_path)
    _write_csv(
        source_path,
        source_rows,
        ["bottleneck", "condition", "model_mean_f1"],
    )
    return pdf_path, source_path


def render(
    *,
    summary_path: Path,
    generation_scores_path: Path,
    sensitivity_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    _configure_matplotlib()
    summary = _read_json(summary_path)
    generation_rows = _read_csv(generation_scores_path)
    sensitivity = _read_json(sensitivity_path)
    _validate_inputs(summary, generation_rows, sensitivity)
    output_dir.mkdir(parents=True, exist_ok=True)

    artifacts = {}
    for name, pair in (
        ("fig5a", _plot_executability(generation_rows, output_dir)),
        ("fig5b", _plot_cross_model_effects(summary, sensitivity, output_dir)),
        ("fig5c", _plot_calibration(summary, output_dir)),
        ("fig5d", _plot_bottleneck_heatmap(summary, output_dir)),
    ):
        pdf_path, source_path = pair
        artifacts[f"{name}_pdf"] = {
            "path": str(pdf_path),
            "bytes": pdf_path.stat().st_size,
            "sha256": _sha256(pdf_path),
        }
        artifacts[f"{name}_source_data"] = {
            "path": str(source_path),
            "bytes": source_path.stat().st_size,
            "sha256": _sha256(source_path),
        }
    manifest = {
        "version": "r5-dataset-b-figures-v2-readiness-corrected",
        "complete": True,
        "backend": "python_matplotlib",
        "font": "Arial",
        "input_sha256": {
            "analysis_summary": _sha256(summary_path),
            "complete_generation_scores": _sha256(generation_scores_path),
            "third_proxy_sensitivity": _sha256(sensitivity_path),
        },
        "artifacts": artifacts,
        "claim_boundary": (
            "Fig. 5c uses corrected top-label confidence calibration against the "
            "model-proxy reference. Independent Reviewer A sensitivity is reported "
            "in the separate RQ5.2 human-readiness analysis. No panel establishes "
            "empirical efficacy, novelty, or SOTA."
        ),
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--generation-scores", type=Path, required=True)
    parser.add_argument("--third-proxy-sensitivity", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            render(
                summary_path=args.summary,
                generation_scores_path=args.generation_scores,
                sensitivity_path=args.third_proxy_sensitivity,
                output_dir=args.output_dir,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
