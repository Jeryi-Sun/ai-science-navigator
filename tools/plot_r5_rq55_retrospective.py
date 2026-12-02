#!/usr/bin/env python3
"""Render publication-grade RQ5.5 paired-effect panels from frozen deltas."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


COMPARISONS = {
    "E2_minus_E0": ("fig5e_primary_e2_minus_e0_required_recall.pdf", "#579FCA"),
    "E4_minus_E2": ("fig5e_secondary_e4_minus_e2_required_recall.pdf", "#DE7D82"),
}
MODEL_LABELS = {
    "M03": "M03",
    "M05": "M05",
    "M02": "M02",
    "M06": "M06",
    "M01": "M01",
    "M04": "M04",
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _model_effects(
    rows: list[dict[str, Any]],
    *,
    comparison: str,
    stratum: str,
    seed: int,
    iterations: int,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if (
            row.get("comparison") == comparison
            and row.get("stratum") == stratum
            and row.get("metric") == "required_contribution_recall"
        ):
            grouped[str(row["model"])].append(float(row["delta"]))
    if set(grouped) != set(MODEL_LABELS):
        raise ValueError(
            f"{comparison}/{stratum} lacks the frozen six-model panel: "
            f"{sorted(grouped)}"
        )
    output = []
    for index, model in enumerate(sorted(grouped)):
        values = np.asarray(grouped[model], dtype=float)
        if values.size < 2:
            raise ValueError(f"{model} has fewer than two paired observations")
        rng = np.random.default_rng(seed + index)
        samples = rng.choice(values, size=(iterations, values.size), replace=True)
        means = samples.mean(axis=1)
        output.append(
            {
                "model": model,
                "model_label": MODEL_LABELS[model],
                "pair_n": int(values.size),
                "mean_delta": float(values.mean()),
                "ci_low": float(np.quantile(means, 0.025)),
                "ci_high": float(np.quantile(means, 0.975)),
            }
        )
    return output


def _render_panel(
    effects: list[dict[str, Any]],
    *,
    output_path: Path,
    color: str,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 7,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.7,
        }
    )
    ordered = sorted(effects, key=lambda row: row["mean_delta"])
    y = np.arange(len(ordered))
    means = np.asarray([row["mean_delta"] for row in ordered])
    low = np.asarray([row["ci_low"] for row in ordered])
    high = np.asarray([row["ci_high"] for row in ordered])

    fig, ax = plt.subplots(figsize=(3.45, 2.35))
    ax.errorbar(
        means,
        y,
        xerr=np.vstack((means - low, high - means)),
        fmt="o",
        color=color,
        ecolor=color,
        markeredgecolor="black",
        markeredgewidth=0.45,
        markersize=4.2,
        elinewidth=1.0,
        capsize=2.2,
        capthick=0.8,
    )
    ax.axvline(0, color="#555555", linewidth=0.7, linestyle="--", zorder=0)
    ax.set_yticks(y, [row["model_label"] for row in ordered])
    ax.set_xlabel("Paired change in required-contribution recall")
    ax.set_ylabel("Evaluated model")
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.5, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3, width=0.7)
    ax.margins(y=0.13)
    fig.tight_layout(pad=0.6)
    fig.savefig(output_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def render(
    *,
    paired_deltas_path: Path,
    output_dir: Path,
    stratum: str = "recall_clean",
    seed: int = 20260719,
    iterations: int = 5000,
) -> dict[str, Any]:
    if iterations < 1000:
        raise ValueError("bootstrap iterations must be at least 1000")
    rows = _read_jsonl(paired_deltas_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_data: dict[str, Any] = {
        "stratum": stratum,
        "metric": "required_contribution_recall",
        "bootstrap_iterations": iterations,
        "seed": seed,
        "comparisons": {},
    }
    artifacts: dict[str, dict[str, Any]] = {
        "paired_deltas": {
            "path": str(paired_deltas_path),
            "sha256": _sha256(paired_deltas_path),
        }
    }
    for comparison, (filename, color) in COMPARISONS.items():
        effects = _model_effects(
            rows,
            comparison=comparison,
            stratum=stratum,
            seed=seed,
            iterations=iterations,
        )
        output_path = output_dir / filename
        _render_panel(effects, output_path=output_path, color=color)
        figure_data["comparisons"][comparison] = effects
        artifacts[comparison] = {
            "path": str(output_path),
            "sha256": _sha256(output_path),
        }
    figure_data_path = output_dir / "figure_data.json"
    figure_data_path.write_text(
        json.dumps(figure_data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    artifacts["figure_data"] = {
        "path": str(figure_data_path),
        "sha256": _sha256(figure_data_path),
    }
    manifest = {
        "version": "r5-rq55-figure-panels-v1",
        "complete": True,
        "font_family": "Arial",
        "separate_pdf_panels": True,
        "stratum": stratum,
        "artifacts": artifacts,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired-deltas", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stratum", default="recall_clean")
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--iterations", type=int, default=5000)
    args = parser.parse_args()
    manifest = render(
        paired_deltas_path=args.paired_deltas,
        output_dir=args.output_dir,
        stratum=args.stratum,
        seed=args.seed,
        iterations=args.iterations,
    )
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
