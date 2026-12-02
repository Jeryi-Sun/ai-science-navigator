#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COLORS = {
    "gate": "#579FCA",
    "residual": "#B4DDF4",
    "xgb": "#DE7D82",
    "epr": "#6B6B6B",
    "neutral": "#B8B8B8",
}
LABELS = {
    "crossfitted_local_trust_epr_residual": "Local trust",
    "epr_residual_catboost_projected": "Residual",
    "xgboost": "XGBoost",
    "xgboost_projected": "XGBoost",
    "epr_moga_projected": "EPR-MOGA",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def configure() -> None:
    mpl.rcParams.update(
        {
            "font.family": "Arial",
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
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
        }
    )


def save_figure(fig: plt.Figure, output_root: Path, stem: str) -> dict[str, str]:
    outputs = {}
    for suffix, kwargs in (
        ("pdf", {}),
        ("svg", {}),
        ("tiff", {"dpi": 600}),
        ("png", {"dpi": 300}),
    ):
        path = output_root / f"{stem}.{suffix}"
        fig.savefig(path, bbox_inches="tight", pad_inches=0.03, **kwargs)
        outputs[suffix] = sha256_file(path)
    plt.close(fig)
    return outputs


def main_benchmark(seed_metrics: pd.DataFrame, output_root: Path) -> dict[str, str]:
    order = [
        "crossfitted_local_trust_epr_residual",
        "epr_residual_catboost_projected",
        "xgboost",
        "epr_moga_projected",
    ]
    color_order = [COLORS["gate"], COLORS["residual"], COLORS["xgb"], COLORS["epr"]]
    fig, ax = plt.subplots(figsize=(89 / 25.4, 65 / 25.4))
    rng = np.random.default_rng(20260716)
    for index, (model, color) in enumerate(zip(order, color_order)):
        values = seed_metrics.loc[
            seed_metrics["model"] == model, "curve_macro_nrmse"
        ].to_numpy(dtype=float)
        ax.bar(index, values.mean(), width=0.62, color=color, edgecolor="black", linewidth=0.5)
        jitter = rng.uniform(-0.13, 0.13, size=len(values))
        ax.scatter(
            index + jitter,
            values,
            s=12,
            facecolor="white",
            edgecolor="black",
            linewidth=0.55,
            zorder=3,
        )
    ax.set_ylabel("Curve-macro NRMSE")
    ax.set_xticks(range(len(order)), [LABELS[name] for name in order], rotation=20, ha="right")
    ax.set_ylim(0, 0.215)
    ax.text(0, 0.207, "n = 5 seeds", ha="center", va="top", fontsize=6.5)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.45, alpha=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return save_figure(fig, output_root, "figure_main_benchmark")


def paired_delta(curve_aggregate: pd.DataFrame, output_root: Path) -> dict[str, str]:
    gate = curve_aggregate[
        curve_aggregate["model"] == "crossfitted_local_trust_epr_residual"
    ][["curve_id", "nrmse"]]
    xgb = curve_aggregate[curve_aggregate["model"] == "xgboost"][["curve_id", "nrmse"]]
    paired = gate.merge(xgb, on="curve_id", suffixes=("_gate", "_xgb"), validate="one_to_one")
    paired["delta"] = paired["nrmse_gate"] - paired["nrmse_xgb"]
    paired = paired.sort_values("delta").reset_index(drop=True)
    colors = np.where(paired["delta"] < 0, COLORS["gate"], COLORS["xgb"])
    fig, ax = plt.subplots(figsize=(89 / 25.4, 62 / 25.4))
    x = np.arange(len(paired)) + 1
    ax.vlines(x, 0, paired["delta"], color=colors, linewidth=0.8)
    ax.scatter(x, paired["delta"], c=colors, s=9, edgecolor="none")
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_xlabel("Held-out curve (sorted)")
    ax.set_ylabel("NRMSE difference\nLocal trust - XGBoost")
    ax.text(2, ax.get_ylim()[0] * 0.84, "37 improved", color=COLORS["gate"], va="bottom")
    ax.text(52, ax.get_ylim()[1] * 0.88, "16 worse", color=COLORS["xgb"], ha="right", va="top")
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.45, alpha=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return save_figure(fig, output_root, "figure_paired_curve_delta")


def source_safety(source_metrics: dict, output_root: Path) -> dict[str, str]:
    sources = sorted(source_metrics["epr_moga_projected"])
    display = ["Alnuaim", "Borthakur-Dey", "El Sawwaf"]
    models = [
        "crossfitted_local_trust_epr_residual",
        "epr_residual_catboost_projected",
        "epr_moga_projected",
        "xgboost_projected",
    ]
    colors = [COLORS["gate"], COLORS["residual"], COLORS["epr"], COLORS["xgb"]]
    width = 0.19
    x = np.arange(len(sources))
    fig, ax = plt.subplots(figsize=(89 / 25.4, 66 / 25.4))
    for offset, (model, color) in enumerate(zip(models, colors)):
        values = [source_metrics[model][source]["curve_macro_nrmse"] for source in sources]
        ax.bar(
            x + (offset - 1.5) * width,
            values,
            width=width,
            color=color,
            edgecolor="black",
            linewidth=0.4,
            label=LABELS[model],
        )
    ax.set_yscale("log")
    ax.set_ylabel("Leave-one-source-out NRMSE")
    ax.set_xticks(x, display, rotation=15, ha="right")
    ax.legend(ncol=2, loc="upper right", handlelength=1.2, columnspacing=0.8)
    ax.grid(axis="y", which="major", color="#D9D9D9", linewidth=0.45)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return save_figure(fig, output_root, "figure_source_holdout_safety")


def external_field(averaged: pd.DataFrame, output_root: Path) -> dict[str, str]:
    local = averaged[np.isclose(averaged["ks"], 0.77)].copy()
    truth = local.drop_duplicates("se_over_b").sort_values("se_over_b")
    fig, ax = plt.subplots(figsize=(89 / 25.4, 65 / 25.4))
    ax.scatter(
        truth["se_over_b"],
        truth["q_over_cu"],
        s=18,
        facecolor="black",
        edgecolor="black",
        linewidth=0.4,
        label="Field data",
        zorder=4,
    )
    line_specs = [
        ("crossfitted_local_trust_epr_residual", COLORS["gate"], "-", "Local trust / EPR"),
        ("epr_residual_catboost_projected", COLORS["residual"], "--", "Ungated residual"),
        ("xgboost_projected", COLORS["xgb"], ":", "XGBoost"),
    ]
    for model, color, style, label in line_specs:
        model_frame = local[local["model"] == model].sort_values("se_over_b")
        ax.plot(
            model_frame["se_over_b"],
            model_frame["prediction"],
            color=color,
            linestyle=style,
            linewidth=1.4,
            label=label,
        )
    ax.set_xlabel("Dimensionless settlement, se/B")
    ax.set_ylabel("Dimensionless load, q/cu")
    ax.legend(loc="lower right")
    ax.text(0.001, 10.4, "Shanghai field test; n = 16 points", fontsize=6.5)
    ax.set_xlim(0, 0.04)
    ax.set_ylim(0, 11)
    ax.grid(color="#D9D9D9", linewidth=0.45)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return save_figure(fig, output_root, "figure_external_field")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create publication figures from frozen artifacts.")
    parser.add_argument("--aggregate-root", type=Path, required=True)
    parser.add_argument("--source-holdout-root", type=Path, required=True)
    parser.add_argument("--external-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output_root.exists():
        raise FileExistsError(f"Output root already exists: {args.output_root}")
    args.output_root.mkdir(parents=True)
    configure()
    seed_metrics = pd.read_csv(args.aggregate_root / "seed_metrics.csv")
    curve_aggregate = pd.read_csv(args.aggregate_root / "per_curve_seed_aggregate.csv")
    source_payload = json.loads((args.source_holdout_root / "metrics.json").read_text())
    external = pd.read_csv(args.external_root / "averaged_predictions.csv")
    outputs = {
        "main_benchmark": main_benchmark(seed_metrics, args.output_root),
        "paired_curve_delta": paired_delta(curve_aggregate, args.output_root),
        "source_holdout_safety": source_safety(source_payload["source_metrics"], args.output_root),
        "external_field": external_field(external, args.output_root),
    }
    contract = {
        "backend": "Python matplotlib only",
        "font": "Arial",
        "final_width_mm": 89,
        "core_conclusion": "Cross-fitted local trust improves grouped curve prediction while preserving EPR behavior outside supported source domains.",
        "evidence_chain": {
            "figure_main_benchmark": "five-seed corrected-protocol comparison",
            "figure_paired_curve_delta": "curve-level paired effect and failure distribution",
            "figure_source_holdout_safety": "zero-shot source fallback versus ungated extrapolation",
            "figure_external_field": "untouched Shanghai field non-regression",
        },
        "statistics": {
            "main_n": "5 model seeds; 53 grouped curves per seed",
            "paired_n": "53 curves after averaging over five seeds",
            "paired_test": "200,000-replicate paired curve bootstrap and two-sided sign-flip",
            "external_n": "16 vector-digitized field points on one independent curve",
        },
        "source_data": {
            "aggregate_seed_metrics_sha256": sha256_file(args.aggregate_root / "seed_metrics.csv"),
            "aggregate_curve_metrics_sha256": sha256_file(args.aggregate_root / "per_curve_seed_aggregate.csv"),
            "source_holdout_metrics_sha256": sha256_file(args.source_holdout_root / "metrics.json"),
            "external_predictions_sha256": sha256_file(args.external_root / "averaged_predictions.csv"),
        },
        "exports": outputs,
    }
    (args.output_root / "figure_qa_manifest.json").write_text(
        json.dumps(contract, indent=2, sort_keys=True) + "\n"
    )
    (args.output_root / "failure_ledger.jsonl").write_text("")
    print(json.dumps(contract, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
