#!/usr/bin/env python3
"""Render separate Nature-style RQ5.5 pairwise-preference forest plots."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aiproblem_founder.benchmark_agent.r5_io import (  # noqa: E402
    artifact_manifest,
    write_json,
)

PALETTE = {
    "current60": "#579FCA",
    "replication60": "#DE7D82",
    "overall": "#F7DC7C",
    "zero": "#777777",
}
MODEL_LABELS = {
    "M04": "M04",
    "M05": "M05",
    "M01": "M01",
    "M03": "M03",
    "M02": "M02",
    "M06": "M06",
}


def _configure() -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 7,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.7,
        }
    )


def _track(summary: dict[str, Any], key: str) -> dict[str, Any]:
    try:
        result = summary["track_summaries"][key]["contamination_strata"][
            "recall_clean"
        ]
    except KeyError as exc:
        raise ValueError(f"missing recall-clean pairwise result track: {key}") from exc
    if result.get("not_estimable"):
        raise ValueError(f"recall-clean pairwise result is not estimable: {key}")
    return result


def _forest(
    *,
    effect: dict[str, Any],
    title: str,
    color: str,
    output_path: Path,
) -> None:
    model_ci = effect.get("per_model_bootstrap_ci")
    if not isinstance(model_ci, dict) or set(model_ci) != set(MODEL_LABELS):
        raise ValueError("pairwise summary lacks the frozen six-model CIs")
    models = list(MODEL_LABELS)
    y_positions = list(range(len(models), 0, -1))
    fig, ax = plt.subplots(figsize=(3.55, 2.75))
    for y, model in zip(y_positions, models):
        row = model_ci[model]
        center = float(row["mean"])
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
            markersize=4.2,
            elinewidth=1.0,
            capsize=2.2,
            zorder=3,
        )
    overall_y = 0
    overall = float(effect["paired_preference_score"])
    overall_low = float(effect["ci95_low"])
    overall_high = float(effect["ci95_high"])
    ax.errorbar(
        overall,
        overall_y,
        xerr=[[overall - overall_low], [overall_high - overall]],
        fmt="D",
        color="#222222",
        ecolor="#222222",
        markerfacecolor=PALETTE["overall"],
        markeredgewidth=0.6,
        markersize=4.7,
        elinewidth=1.2,
        capsize=2.4,
        zorder=4,
    )
    ax.axvline(0, color=PALETTE["zero"], linewidth=0.8, linestyle="--", zorder=1)
    ax.set_yticks([*y_positions, overall_y])
    ax.set_yticklabels([*(MODEL_LABELS[model] for model in models), "Overall"])
    ax.set_xlabel("Paired preference score (higher favors E2)")
    ax.set_ylabel("Evaluated model")
    ax.set_title(title, loc="left", pad=6)
    ax.set_xlim(-1, 1)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.set_ylim(-0.75, len(models) + 0.75)
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.55, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout(pad=0.8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    _configure()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    evidence_effect = _track(
        summary, "replication60|E2_vs_E0|evidence_aware"
    )
    question_effect = _track(
        summary, "replication60|E2_vs_E0|question_only"
    )
    evidence_path = (
        args.output_dir / "fig5e_pairwise_preference_evidence_aware.pdf"
    )
    question_path = (
        args.output_dir / "fig5f_pairwise_preference_question_only.pdf"
    )
    _forest(
        effect=evidence_effect,
        title="a  Evidence-aware E2 vs E0 (human override)",
        color=PALETTE["replication60"],
        output_path=evidence_path,
    )
    _forest(
        effect=question_effect,
        title="b  Question-only robustness (model proxy)",
        color=PALETTE["current60"],
        output_path=question_path,
    )
    claim_gate = summary.get("claim_gate") or {}
    human_validation = summary.get("human_validation") or {}
    source_path = write_json(
        args.output_dir / "figure_source_data.json",
        {
            "denominator": "recall_clean",
            "claim_status": claim_gate.get("status"),
            "human_validation_status": human_validation.get("status"),
            "evidence_aware_review_provenance": (
                "qualified_human_override_for_reviewed_pairs"
            ),
            "question_only_review_provenance": "dual_model_proxy_judges",
            "evidence_aware": evidence_effect,
            "question_only": question_effect,
        },
    )
    manifest = artifact_manifest(
        {
            "analysis_summary": args.summary,
            "figure_source_data": source_path,
            "fig5e_evidence_aware": evidence_path,
            "fig5f_question_only": question_path,
        },
        version="r5-rq55-pairwise-figures-v1",
        figure_count=2,
        format="pdf",
        font="Arial",
        denominator="recall_clean",
        claim_status=claim_gate.get("status"),
        human_validation_status=human_validation.get("status"),
        evidence_aware_review_provenance=(
            "qualified_human_override_for_reviewed_pairs"
        ),
        question_only_review_provenance="dual_model_proxy_judges",
        separate_pdf_panels=True,
        complete=True,
    )
    write_json(args.output_dir / "manifest.json", manifest)
    print(
        json.dumps(
            manifest,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
