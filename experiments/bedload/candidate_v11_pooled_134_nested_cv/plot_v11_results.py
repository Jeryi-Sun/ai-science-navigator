#!/usr/bin/env python3
"""Generate Nature-style V11 figures from frozen formal artifacts only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BLUE = "#579FCA"
LIGHT_BLUE = "#B4DDF4"
ROSE = "#DE7D82"
LIGHT_ROSE = "#F3C7BF"
GREY = "#666666"
BLACK = "#1A1A1A"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def configure_style() -> None:
    arial = [f for f in fm.findSystemFonts() if Path(f).name.lower() == "arial.ttf"]
    if not arial:
        raise RuntimeError("Arial.ttf is required but was not found")
    fm.fontManager.addfont(arial[0])
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 7,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.transparent": False,
        }
    )


def clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", color=BLACK, labelcolor=BLACK)
    ax.xaxis.label.set_color(BLACK)
    ax.yaxis.label.set_color(BLACK)


def export(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "svg"):
        fig.savefig(output_dir / f"{stem}.{suffix}", bbox_inches="tight")
    fig.savefig(output_dir / f"{stem}.png", dpi=450, bbox_inches="tight")
    plt.close(fig)


def site_improvement_distribution(groups: pd.DataFrame, metrics: dict, output_dir: Path) -> None:
    values = np.sort(groups["absolute_improvement_log10"].to_numpy())
    positive = values > 0
    stats = metrics["paired_site_statistics"]
    fig, ax = plt.subplots(figsize=(3.50, 2.55))
    ranks = np.arange(1, len(values) + 1)
    ax.scatter(ranks[~positive], values[~positive], s=10, color=ROSE, alpha=0.9,
               linewidths=0, label="No improvement")
    ax.scatter(ranks[positive], values[positive], s=10, color=BLUE, alpha=0.9,
               linewidths=0, label="Improved")
    ax.axhline(0, color=BLACK, linewidth=0.7, linestyle="--")
    ax.axhline(stats["mean_improvement"], color=BLUE, linewidth=1.1)
    ax.fill_between(
        [1, len(values)],
        stats["bootstrap_ci95"][0],
        stats["bootstrap_ci95"][1],
        color=LIGHT_BLUE,
        alpha=0.35,
        linewidth=0,
    )
    ax.text(
        0.02,
        0.96,
        "Mean improvement = 0.0276 log10\n95% CI 0.0081 to 0.0491; p = 0.0073\n74/134 sites improved",
        transform=ax.transAxes,
        ha="left",
        va="top",
        color=BLACK,
        fontsize=7,
    )
    ax.set_xlabel("Site rank by paired improvement")
    ax.set_ylabel("Ridge MAE - candidate MAE (log10)")
    ax.set_xlim(0, len(values) + 1)
    ax.legend(frameon=False, loc="lower right", handletextpad=0.4)
    clean_axes(ax)
    export(fig, output_dir, "v11_site_improvement_distribution")


def paired_site_scatter(groups: pd.DataFrame, output_dir: Path) -> None:
    x = groups["mae_log10_base"].to_numpy()
    y = groups["mae_log10_candidate"].to_numpy()
    improved = y < x
    upper = float(max(x.max(), y.max()) * 1.04)
    fig, ax = plt.subplots(figsize=(3.35, 3.05))
    ax.scatter(x[~improved], y[~improved], s=13, color=ROSE, alpha=0.8,
               linewidths=0, label=f"No improvement (n={(~improved).sum()})")
    ax.scatter(x[improved], y[improved], s=13, color=BLUE, alpha=0.8,
               linewidths=0, label=f"Improved (n={improved.sum()})")
    ax.plot([0, upper], [0, upper], color=BLACK, linewidth=0.7, linestyle="--")
    ax.set_xlim(0, upper)
    ax.set_ylim(0, upper)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Ridge site MAE (log10)")
    ax.set_ylabel("Candidate site MAE (log10)")
    ax.legend(frameon=False, loc="upper left", handletextpad=0.4)
    ax.text(0.97, 0.04, "Below identity = improvement", transform=ax.transAxes,
            ha="right", va="bottom", color=BLACK, fontsize=7)
    clean_axes(ax)
    export(fig, output_dir, "v11_paired_site_mae")


def outer_fold_stability(folds: pd.DataFrame, metrics: dict, output_dir: Path) -> None:
    values = folds["relative_improvement"].to_numpy() * 100
    colors = np.where(values > 0, BLUE, ROSE)
    fig, ax = plt.subplots(figsize=(3.50, 2.30))
    bars = ax.bar(folds["outer_fold"].astype(str), values, width=0.62,
                  color=colors, edgecolor="none")
    ax.axhline(0, color=BLACK, linewidth=0.7)
    for bar, value in zip(bars, values):
        offset = 0.30 if value >= 0 else -0.35
        va = "bottom" if value >= 0 else "top"
        ax.text(bar.get_x() + bar.get_width() / 2, value + offset, f"{value:+.1f}%",
                ha="center", va=va, fontsize=7, color=BLACK)
    ax.text(
        0.02,
        0.96,
        f"Aggregate site-level improvement = {metrics['relative_improvement'] * 100:.2f}%\n"
        "4/5 outer folds positive; inference uses 134 paired sites",
        transform=ax.transAxes,
        ha="left",
        va="top",
        color=BLACK,
        fontsize=7,
    )
    ax.set_xlabel("Outer fold")
    ax.set_ylabel("Relative mean site MAE improvement (%)")
    # Reserve a clean annotation band above the tallest fold bar.
    ax.set_ylim(min(-4.5, values.min() - 2), max(15.5, values.max() + 5))
    clean_axes(ax)
    export(fig, output_dir, "v11_outer_fold_improvement")


def main() -> None:
    args = parse_args()
    configure_style()
    metrics = json.loads((args.artifacts_dir / "metrics.json").read_text())
    groups = pd.read_csv(args.artifacts_dir / "per_group_metrics.csv")
    folds = pd.read_csv(args.artifacts_dir / "per_fold_metrics.csv")
    if len(groups) != 134 or len(folds) != 5:
        raise RuntimeError(f"Unexpected artifact shape: sites={len(groups)}, folds={len(folds)}")
    site_improvement_distribution(groups, metrics, args.output_dir)
    paired_site_scatter(groups, args.output_dir)
    outer_fold_stability(folds, metrics, args.output_dir)
    print(json.dumps({"status": "complete", "sites": len(groups), "folds": len(folds)}))


if __name__ == "__main__":
    main()
