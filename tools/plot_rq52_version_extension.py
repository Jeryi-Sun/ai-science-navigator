#!/usr/bin/env python3
"""Render RQ5.2 model-version sensitivity forest plots."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


REFERENCE = "reviewer_a_resolved"
MODEL_ORDER = (
    "M03",
    "M05",
    "M01",
    "M04",
    "X01",
    "X02",
    "M02",
    "J02",
    "M06",
    "X03",
    "X04",
)
COMPARISONS = (
    ("E2_minus_E0", "Correct evidence vs question only", "#579FCA", "o"),
    ("E2_minus_E3", "Correct evidence vs wrong family", "#DE7D82", "s"),
)
METRICS = {
    "readiness_balanced_accuracy": "Balanced-accuracy improvement",
    "top_label_confidence_brier": "Top-label Brier improvement (loss reduction)",
}


def _configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.sans-serif": ["Arial"],
            "font.size": 7,
            "axes.labelsize": 8,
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


def _load_rows(summary_path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = {
        (row["metric"], row["comparison"]): row
        for row in summary["readiness_paired_inference"]
        if row["reference"] == REFERENCE
        and row["metric"] in METRICS
        and row["comparison"] in {value[0] for value in COMPARISONS}
    }
    expected = {
        (metric, comparison)
        for metric in METRICS
        for comparison, _, _, _ in COMPARISONS
    }
    if set(rows) != expected:
        raise ValueError("summary lacks the exact RQ5.2 metric-comparison matrix")
    for row in rows.values():
        if int(row["model_count"]) != len(MODEL_ORDER):
            raise ValueError("summary is not the complete eleven-model panel")
        if set(row["per_model_effects"]) != set(MODEL_ORDER):
            raise ValueError("summary has an unexpected evaluated-model set")
    return rows


def render(*, summary_path: Path, output_dir: Path) -> dict[str, Any]:
    _configure_matplotlib()
    rows = _load_rows(summary_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    source_rows: list[dict[str, Any]] = []
    artifacts: dict[str, dict[str, Any]] = {}

    y = np.arange(len(MODEL_ORDER), 0, -1)
    offsets = (0.13, -0.13)
    for metric, x_label in METRICS.items():
        fig, ax = plt.subplots(figsize=(5.2, 4.0))
        for offset, (comparison, label, color, marker) in zip(
            offsets, COMPARISONS, strict=True
        ):
            row = rows[(metric, comparison)]
            values = [float(row["per_model_effects"][model]) for model in MODEL_ORDER]
            ax.scatter(
                values,
                y + offset,
                s=24,
                marker=marker,
                facecolor=color,
                edgecolor="black",
                linewidth=0.45,
                label=label,
                zorder=3,
            )
            pooled_y = 0.45 + offset
            mean = float(row["mean"])
            ci_low = float(row["ci95_low"])
            ci_high = float(row["ci95_high"])
            ax.errorbar(
                mean,
                pooled_y,
                xerr=[[mean - ci_low], [ci_high - mean]],
                fmt=marker,
                markersize=4.8,
                markerfacecolor=color,
                markeredgecolor="black",
                markeredgewidth=0.45,
                ecolor=color,
                elinewidth=1.2,
                capsize=2.2,
                zorder=4,
            )
            for model, value in zip(MODEL_ORDER, values, strict=True):
                source_rows.append(
                    {
                        "metric": metric,
                        "comparison": comparison,
                        "row_type": "model_version",
                        "model": model,
                        "effect": value,
                        "ci95_low": "",
                        "ci95_high": "",
                    }
                )
            source_rows.append(
                {
                    "metric": metric,
                    "comparison": comparison,
                    "row_type": "pooled_hierarchical",
                    "model": "Eleven-version mean",
                    "effect": mean,
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                }
            )

        ax.axvline(0, color="#555555", linewidth=0.75, linestyle="--", zorder=1)
        ax.axhline(7.5, color="#D9D9D9", linewidth=0.6)
        ax.set_yticks([*y, 0.45], [*MODEL_ORDER, "Eleven-version mean"])
        ax.set_ylim(0, len(MODEL_ORDER) + 1)
        ax.set_xlabel(x_label)
        ax.grid(axis="x", color="#E2E2E2", linewidth=0.45)
        ax.set_axisbelow(True)
        ax.legend(
            frameon=False,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=1,
            handletextpad=0.5,
        )
        fig.subplots_adjust(left=0.31, bottom=0.14, right=0.98, top=0.79)
        stem = (
            "fig5c_rq52_version_extension_balanced_accuracy"
            if metric == "readiness_balanced_accuracy"
            else "fig5c_rq52_version_extension_brier"
        )
        path = output_dir / f"{stem}.pdf"
        fig.savefig(path, format="pdf", bbox_inches="tight")
        plt.close(fig)
        artifacts[stem] = {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }

    source_path = output_dir / "fig5c_rq52_version_extension_source_data.csv"
    with source_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "metric",
                "comparison",
                "row_type",
                "model",
                "effect",
                "ci95_low",
                "ci95_high",
            ],
        )
        writer.writeheader()
        writer.writerows(source_rows)
    artifacts["source_data"] = {
        "path": str(source_path),
        "bytes": source_path.stat().st_size,
        "sha256": _sha256(source_path),
    }
    manifest = {
        "version": "r5-rq52-version-extension-figure-v1",
        "complete": True,
        "font": "Arial",
        "model_count": len(MODEL_ORDER),
        "input_summary_sha256": _sha256(summary_path),
        "artifacts": artifacts,
        "claim_boundary": (
            "The eleven-version panel is a model-version sensitivity analysis. "
            "Seven model versions share one provider lineage and are not seven "
            "independent provider or architecture families."
        ),
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            render(summary_path=args.summary, output_dir=args.output_dir),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
