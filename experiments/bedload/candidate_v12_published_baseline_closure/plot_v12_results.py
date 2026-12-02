#!/usr/bin/env python3
"""Generate separate Nature-style V12 result panels from finalized artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BLUE = "#579FCA"
LIGHT_BLUE = "#B4DDF4"
ROSE = "#DE7D82"
SOFT_ROSE = "#F3C7BF"
DARK = "#2F3437"
GREY = "#8B9298"
LIGHT_GREY = "#D9DDE0"

DISPLAY_NAMES = {
    "candidate_prediction": "Frozen V11 candidate",
    "bayesian_ridge": "Bayesian ridge",
    "nested_best_published_tabular": "Nested-best family (Bayesian ridge)",
    "ridge": "Ridge",
    "xgboost": "XGBoost",
    "inverse_inner_mae_2024": "Inverse-error ensemble",
    "voting_2024": "Voting ensemble",
    "hist_gradient_boosting": "HistGradientBoosting",
    "catboost": "CatBoost",
    "linear_stacking_2024": "Linear stacking",
    "official_ann_2023": "Official 2023 ANN",
    "gradient_boosting": "Gradient boosting",
    "bagged_extra_tree": "Bagged ExtraTree",
    "extra_trees": "ExtraTrees",
    "rbf_svr": "RBF-SVR",
    "random_forest": "Random forest",
    "knn": "KNN",
}


def configure() -> None:
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.sans-serif": ["Arial"],
            "font.size": 7,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.5,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def save_panel(fig: plt.Figure, output_dir: Path, stem: str) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for extension, kwargs in [
        ("pdf", {}),
        ("svg", {}),
        ("png", {"dpi": 450}),
    ]:
        path = output_dir / f"{stem}.{extension}"
        fig.savefig(path, bbox_inches="tight", facecolor="white", **kwargs)
        paths[extension] = {"path": str(path), "bytes": path.stat().st_size}
    plt.close(fig)
    return paths


def plot_ranking(sota: dict[str, object], output_dir: Path) -> dict[str, object]:
    ranking = pd.DataFrame(sota["ranking"]).sort_values("mean_site_mae_log10", ascending=False)
    values = ranking["mean_site_mae_log10"].to_numpy(float)
    labels = [DISPLAY_NAMES[name] for name in ranking["method"]]
    y = np.arange(len(ranking))
    colors = []
    for method in ranking["method"]:
        if method == "candidate_prediction":
            colors.append(BLUE)
        elif method == "bayesian_ridge":
            colors.append(ROSE)
        else:
            colors.append(GREY)
    fig, ax = plt.subplots(figsize=(6.45, 4.4), constrained_layout=True)
    xmin = min(values) - 0.012
    ax.hlines(y, xmin, values, color=LIGHT_GREY, linewidth=1.2, zorder=1)
    ax.scatter(values, y, c=colors, s=28, edgecolor="white", linewidth=0.5, zorder=3)
    candidate_value = float(
        ranking.loc[ranking["method"] == "candidate_prediction", "mean_site_mae_log10"].iloc[0]
    )
    ax.axvline(candidate_value, color=BLUE, linestyle=(0, (2, 2)), linewidth=0.8, zorder=0)
    for yi, value in zip(y, values):
        ax.text(value + 0.0025, yi, f"{value:.3f}", va="center", fontsize=6.2, color=DARK)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Mean of within-site MAE in log10(qb)  (lower is better)")
    ax.set_xlim(xmin, max(values) + 0.035)
    ax.grid(axis="x", color=LIGHT_GREY, linewidth=0.45, alpha=0.7)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Frozen candidate ranks first under site-grouped OOF evaluation", loc="left")
    return save_panel(fig, output_dir, "v12_baseline_ranking")


def plot_paired_sites(
    metrics: dict[str, object], per_site: pd.DataFrame, output_dir: Path
) -> dict[str, object]:
    candidate = per_site.loc[
        per_site["method"] == "candidate_prediction", ["River_Name", "mae_log10"]
    ].rename(columns={"mae_log10": "candidate"})
    strongest_name = metrics["strongest_evaluated_baseline"]
    primary_name = metrics["primary_comparator"]
    baseline = per_site.loc[
        per_site["method"] == primary_name, ["River_Name", "mae_log10"]
    ].rename(columns={"mae_log10": "baseline"})
    strongest = per_site.loc[
        per_site["method"] == strongest_name, ["River_Name", "mae_log10"]
    ].rename(columns={"mae_log10": "strongest"})
    paired = baseline.merge(candidate, on="River_Name", validate="one_to_one")
    paired = paired.merge(strongest, on="River_Name", validate="one_to_one")
    if not np.allclose(paired["baseline"], paired["strongest"], rtol=0.0, atol=1e-12):
        raise RuntimeError(
            "The confirmatory comparator is not prediction-identical to the strongest baseline"
        )
    improved = paired["candidate"] < paired["baseline"]
    limit = float(max(paired["baseline"].max(), paired["candidate"].max()) * 1.04)
    stats = metrics["primary_comparison"]
    paired_stats = stats["paired_site_statistics"]
    fig, ax = plt.subplots(figsize=(3.5, 3.25), constrained_layout=True)
    ax.plot([0, limit], [0, limit], color=DARK, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
    ax.scatter(
        paired.loc[~improved, "baseline"],
        paired.loc[~improved, "candidate"],
        s=15,
        facecolor=SOFT_ROSE,
        edgecolor=ROSE,
        linewidth=0.45,
        alpha=0.85,
        label="Candidate worse",
        zorder=2,
    )
    ax.scatter(
        paired.loc[improved, "baseline"],
        paired.loc[improved, "candidate"],
        s=15,
        facecolor=LIGHT_BLUE,
        edgecolor=BLUE,
        linewidth=0.45,
        alpha=0.9,
        label="Candidate better",
        zorder=3,
    )
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"{DISPLAY_NAMES[primary_name]} site MAE")
    ax.set_ylabel("Frozen V11 candidate site MAE")
    ax.legend(loc="upper left")
    ci = paired_stats["bootstrap_ci95"]
    text = (
        f"n = {paired_stats['sites']} sites\n"
        f"mean Δ = {paired_stats['mean_improvement']:.3f}\n"
        f"95% CI [{ci[0]:.3f}, {ci[1]:.3f}]\n"
        f"sign-flip p = {paired_stats['sign_flip_two_sided_p']:.3f}"
    )
    ax.text(
        0.98,
        0.03,
        text,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.2,
        color=DARK,
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": LIGHT_GREY},
    )
    ax.set_title("Paired error across independent river sites", loc="left")
    return save_panel(fig, output_dir, "v12_paired_site_mae")


def plot_outer_folds(
    metrics: dict[str, object], per_fold: pd.DataFrame, output_dir: Path
) -> dict[str, object]:
    primary_name = metrics["primary_comparator"]
    subset = per_fold.loc[
        per_fold["method"].isin(["candidate_prediction", primary_name])
    ].pivot(index="outer_fold", columns="method", values="mean_site_mae_log10")
    x = subset.index.to_numpy(int)
    baseline = subset[primary_name].to_numpy(float)
    candidate = subset["candidate_prediction"].to_numpy(float)
    fig, ax = plt.subplots(figsize=(3.5, 2.75), constrained_layout=True)
    for index, fold in enumerate(x):
        color = BLUE if candidate[index] < baseline[index] else ROSE
        ax.plot([fold, fold], [baseline[index], candidate[index]], color=color, linewidth=1.3, zorder=1)
    ax.scatter(x, baseline, s=28, color=ROSE, edgecolor="white", linewidth=0.5, label=DISPLAY_NAMES[primary_name], zorder=2)
    ax.scatter(x, candidate, s=28, color=BLUE, edgecolor="white", linewidth=0.5, label="Frozen V11 candidate", zorder=3)
    ax.set_xticks(x, [str(value + 1) for value in x])
    ax.set_xlabel("Outer site-grouped fold")
    ax.set_ylabel("Mean site MAE in log10(qb)")
    ax.grid(axis="y", color=LIGHT_GREY, linewidth=0.45)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=2)
    ax.set_title(
        f"Candidate improves {metrics['positive_outer_fold_count_vs_primary']}/5 outer folds",
        loc="left",
    )
    return save_panel(fig, output_dir, "v12_outer_fold_stability")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    configure()
    metrics = json.loads((args.artifact_dir / "metrics.json").read_text(encoding="utf-8"))
    sota = json.loads((args.artifact_dir / "sota_comparison.json").read_text(encoding="utf-8"))
    per_site = pd.read_csv(args.artifact_dir / "per_group_metrics.csv")
    per_fold = pd.read_csv(args.artifact_dir / "per_fold_metrics.csv")
    manifest = {
        "created_from_finalized_metrics_only": True,
        "candidate_refit": False,
        "backend": "Python/matplotlib",
        "font": "Arial",
        "statistics": {
            "independent_unit": "River_Name",
            "sites": 134,
            "outer_folds": 5,
            "bootstrap_resamples": 100000,
            "sign_flip_permutations": 100000,
        },
        "figures": {
            "baseline_ranking": plot_ranking(sota, args.output_dir),
            "paired_site_mae": plot_paired_sites(metrics, per_site, args.output_dir),
            "outer_fold_stability": plot_outer_folds(metrics, per_fold, args.output_dir),
        },
    }
    path = args.output_dir / "figure_manifest_v12.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
