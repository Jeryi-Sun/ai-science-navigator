#!/usr/bin/env python3
"""Render the submission-focused RQ3 feasibility/actionability effect panel."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as font_manager  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aiproblem_founder.benchmark_agent.r5_io import (  # noqa: E402
    artifact_manifest,
    write_json,
)

VERSION = "r5-rq3-evidence-conditioned-effects-figure-v1"
EXPECTED_ANALYSIS_SEED = 20260807
EXPECTED_CLAIM_STATUS = (
    "HUMAN_OVERRIDE_COMPLETE_FEASIBILITY_POSITIVE_WITH_INFERENCE_LIMIT_"
    "ACTIONABILITY_VALIDITY_FAILED"
)
ENDPOINTS = ("feasibility", "actionability")
WINNERS = ("E0", "tie", "E2")
COLORS = {
    "feasibility": "#579FCA",
    "actionability": "#DE7D82",
    "neutral": "#666666",
    "grid": "#D9D9D9",
}


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> Path:
    if not rows:
        raise ValueError(f"cannot write empty source-data table: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    if any(list(row) != fields for row in rows):
        raise ValueError(f"inconsistent CSV columns: {path.name}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _validate_inputs(
    analysis: dict[str, Any],
    human_validity: dict[str, Any],
    human_rows: list[dict[str, Any]],
) -> None:
    if analysis.get("analysis_seed") != EXPECTED_ANALYSIS_SEED:
        raise ValueError("analysis seed does not match the frozen figure contract")
    if analysis.get("claim_status") != EXPECTED_CLAIM_STATUS:
        raise ValueError("analysis claim status does not match the frozen boundary")
    if analysis.get("pair_count") != 720:
        raise ValueError("combined analysis must contain 720 unique pairs")
    if analysis.get("human_override", {}).get("human_reviewed_pair_count") != 533:
        raise ValueError("analysis must bind all 533 planned human reviews")
    if analysis.get("human_override", {}).get("proxy_consensus_pair_count") != 187:
        raise ValueError("analysis must retain exactly 187 proxy-consensus pairs")
    if human_validity.get("reviewed_pair_count") != 533 or len(human_rows) != 533:
        raise ValueError("human-validity input must contain 533 reviewed pairs")
    if human_validity.get("reviewer_count") != 1:
        raise ValueError("figure contract expects one human reviewer")
    final = analysis.get("stratified_sensitivity", {}).get("cohort", {}).get("final70")
    if not isinstance(final, dict) or set(final) != set(ENDPOINTS):
        raise ValueError("missing frozen final70 endpoint summaries")
    for endpoint in ENDPOINTS:
        row = final[endpoint]
        if row.get("pair_count") != 420 or row.get("model_count") != 6:
            raise ValueError(f"invalid final70 denominator for {endpoint}")
        if row.get("positive_model_n") != 6:
            raise ValueError(f"all six generator effects must be positive for {endpoint}")
    gates = human_validity.get("validity_gate", {}).get(
        "proxy_consensus_retention_by_dimension", {}
    )
    if gates.get("feasibility", {}).get("passed") is not True:
        raise ValueError("feasibility human-validity gate must pass")
    if gates.get("actionability", {}).get("passed") is not False:
        raise ValueError("actionability human-validity gate must fail")


def _source_data(
    analysis: dict[str, Any],
    human_validity: dict[str, Any],
    human_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    final = analysis["stratified_sensitivity"]["cohort"]["final70"]
    holm = analysis["reviewed_final"]
    gates = human_validity["validity_gate"][
        "proxy_consensus_retention_by_dimension"
    ]
    effect_rows: list[dict[str, Any]] = []
    for endpoint in ENDPOINTS:
        row = final[endpoint]
        for model, estimate in row["per_model_effects"].items():
            effect_rows.append(
                {
                    "endpoint": endpoint,
                    "estimate_type": "generator_mean",
                    "generator": model,
                    "e2_minus_e0_score_points": estimate,
                    "ci95_low": "",
                    "ci95_high": "",
                    "pair_n": 70,
                    "positive_generators": row["positive_model_n"],
                    "generator_n": row["model_count"],
                    "exact_model_sign_test_p": row["two_sided_model_sign_test_p"],
                    "holm_adjusted_p": holm[endpoint][
                        "two_sided_model_sign_test_holm_p"
                    ],
                    "human_validity_gate": "passed" if gates[endpoint]["passed"] else "failed",
                }
            )
        effect_rows.append(
            {
                "endpoint": endpoint,
                "estimate_type": "hierarchical_cross_model_mean",
                "generator": "all_six_generators",
                "e2_minus_e0_score_points": row["mean"],
                "ci95_low": row["ci95_low"],
                "ci95_high": row["ci95_high"],
                "pair_n": row["pair_count"],
                "positive_generators": row["positive_model_n"],
                "generator_n": row["model_count"],
                "exact_model_sign_test_p": row["two_sided_model_sign_test_p"],
                "holm_adjusted_p": holm[endpoint][
                    "two_sided_model_sign_test_holm_p"
                ],
                "human_validity_gate": "passed" if gates[endpoint]["passed"] else "failed",
            }
        )

    agreement = human_validity["agreement_sample"]
    validity_rows = [
        {
            "endpoint": endpoint,
            "subset": "final70_stratified_25pct_proxy_agreement_sample",
            "pair_n": agreement[endpoint]["pair_count"],
            "winner_agreement": agreement[endpoint]["winner_raw_agreement"],
            "quadratic_weighted_kappa": agreement[endpoint][
                "quadratic_weighted_kappa"
            ],
            "winner_overturn_rate": agreement[endpoint]["winner_overturn_rate"],
            "minimum_kappa": 0.60,
            "maximum_overturn_rate": 0.20,
            "retention_gate_passed": gates[endpoint]["passed"],
        }
        for endpoint in ENDPOINTS
    ]

    agreement_rows = [
        row
        for row in human_rows
        if row["sampling_reason"] == "stratified_25pct_proxy_agreements"
    ]
    if len(agreement_rows) != 63:
        raise ValueError("winner-transition audit must contain 63 agreement pairs")
    transitions = Counter(
        (
            row["proxy_winners"]["actionability"],
            row["human_winners"]["actionability"],
        )
        for row in agreement_rows
    )
    transition_rows = [
        {
            "endpoint": "actionability",
            "subset": "final70_stratified_25pct_proxy_agreement_sample",
            "proxy_winner": proxy,
            "human_winner": human,
            "count": transitions[(proxy, human)],
            "fraction_of_63": transitions[(proxy, human)] / 63,
        }
        for proxy in WINNERS
        for human in WINNERS
    ]

    final70_rows = [row for row in human_rows if row["cohort"] == "final70"]
    if len(final70_rows) != 233:
        raise ValueError("final70 audit diagnostics must contain 233 reviewed pairs")
    diagnostic_rows: list[dict[str, Any]] = []
    for source, winner_key, score_key in (
        ("model_proxy", "proxy_winners", "proxy_condition_scores"),
        ("human_reviewer", "human_winners", "condition_scores"),
    ):
        tie_n = sum(
            row[winner_key]["actionability"] == "tie" for row in final70_rows
        )
        ceiling_n = sum(
            row[score_key]["E0"]["actionability"] == 4
            and row[score_key]["E2"]["actionability"] == 4
            for row in final70_rows
        )
        for metric, count in (("winner_tie", tie_n), ("both_conditions_score_4", ceiling_n)):
            diagnostic_rows.append(
                {
                    "endpoint": "actionability",
                    "subset": "final70_human_audit_enriched_for_proxy_disagreements",
                    "source": source,
                    "diagnostic": metric,
                    "count": count,
                    "pair_n": len(final70_rows),
                    "fraction": count / len(final70_rows),
                    "prevalence_eligible": False,
                }
            )
    return effect_rows, validity_rows, transition_rows, diagnostic_rows


def _configure_matplotlib() -> str:
    font_path = font_manager.findfont("Arial", fallback_to_default=False)
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 7,
            "axes.labelsize": 8,
            "axes.titlesize": 8.5,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    return font_path


def _plot_effect_panel(effect_rows: list[dict[str, Any]], output_dir: Path) -> dict[str, Path]:
    fig, ax = plt.subplots(figsize=(3.50, 2.35))
    y_positions = {"feasibility": 1.0, "actionability": 0.0}
    jitter = np.linspace(-0.11, 0.11, 6)
    for endpoint in ENDPOINTS:
        rows = [
            row
            for row in effect_rows
            if row["endpoint"] == endpoint
            and row["estimate_type"] == "generator_mean"
        ]
        rows.sort(key=lambda row: row["generator"])
        overall = next(
            row
            for row in effect_rows
            if row["endpoint"] == endpoint
            and row["estimate_type"] == "hierarchical_cross_model_mean"
        )
        y = y_positions[endpoint]
        color = COLORS[endpoint]
        ax.scatter(
            [row["e2_minus_e0_score_points"] for row in rows],
            y + jitter,
            s=14,
            facecolors=color if endpoint == "feasibility" else "white",
            edgecolors=color,
            linewidths=0.75,
            zorder=3,
        )
        center = float(overall["e2_minus_e0_score_points"])
        low = float(overall["ci95_low"])
        high = float(overall["ci95_high"])
        ax.errorbar(
            center,
            y,
            xerr=[[center - low], [high - center]],
            fmt="D",
            markersize=5.0,
            markerfacecolor=color if endpoint == "feasibility" else "white",
            markeredgecolor=color,
            markeredgewidth=1.0,
            ecolor=color,
            elinewidth=1.35,
            capsize=2.5,
            zorder=4,
        )
    ax.axvline(0, color=COLORS["neutral"], linewidth=0.8, linestyle="--", zorder=1)
    ax.set_xlim(-0.10, 1.40)
    ax.set_xticks(np.arange(0, 1.26, 0.25))
    ax.set_ylim(-0.55, 1.55)
    ax.set_yticks([1.0, 0.0])
    ax.set_yticklabels(
        [
            "Feasibility\n(validity gate passed)",
            "Actionability\n(validity gate not passed)",
        ]
    )
    ax.set_xlabel("E2 - E0 score difference (0-4 points)")
    ax.set_ylabel("Endpoint")
    ax.set_title("Effect of matched maturity evidence", loc="left", pad=5)
    ax.grid(axis="x", color=COLORS["grid"], linewidth=0.55, zorder=0)
    fig.subplots_adjust(left=0.43, right=0.98, bottom=0.25, top=0.84)

    stem = output_dir / "fig_rq3_evidence_conditioned_effects"
    paths = {
        "pdf": stem.with_suffix(".pdf"),
        "svg": stem.with_suffix(".svg"),
        "tiff": stem.with_suffix(".tiff"),
        "png": stem.with_suffix(".png"),
    }
    fig.savefig(paths["pdf"])
    fig.savefig(paths["svg"])
    fig.savefig(paths["tiff"], dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(paths["png"], dpi=300)
    plt.close(fig)
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-summary", type=Path, required=True)
    parser.add_argument("--human-validity-summary", type=Path, required=True)
    parser.add_argument("--human-scores", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    analysis = _read_json(args.analysis_summary)
    human_validity = _read_json(args.human_validity_summary)
    human_rows = _read_jsonl(args.human_scores)
    _validate_inputs(analysis, human_validity, human_rows)
    effect_rows, validity_rows, transition_rows, diagnostic_rows = _source_data(
        analysis, human_validity, human_rows
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    effect_csv = _write_csv(args.output_dir / "effect_source_data.csv", effect_rows)
    validity_csv = _write_csv(
        args.output_dir / "human_validity_source_data.csv", validity_rows
    )
    transition_csv = _write_csv(
        args.output_dir / "actionability_winner_transitions_source_data.csv",
        transition_rows,
    )
    diagnostic_csv = _write_csv(
        args.output_dir / "actionability_audit_diagnostics_source_data.csv",
        diagnostic_rows,
    )
    source_json = write_json(
        args.output_dir / "figure_source_data.json",
        {
            "version": VERSION,
            "analysis_seed": EXPECTED_ANALYSIS_SEED,
            "claim_status": EXPECTED_CLAIM_STATUS,
            "effect_data": effect_rows,
            "human_validity_data": validity_rows,
            "actionability_winner_transitions": transition_rows,
            "actionability_audit_diagnostics": diagnostic_rows,
        },
    )
    contract = write_json(
        args.output_dir / "figure_contract.json",
        {
            "core_conclusion": (
                "Matched maturity evidence improves evidence-grounded feasibility "
                "across all six generators; actionability remains a positive secondary "
                "signal whose human-validity gate was not passed."
            ),
            "archetype": "single-panel quantitative summary",
            "backend": "Python matplotlib",
            "final_width_mm": 89,
            "panel_role": "main effect with embedded claim boundary",
            "primary_denominator": "fresh final70; 420 item-generator pairs",
            "interval": "model-item hierarchical bootstrap 95% CI",
            "analysis_seed": EXPECTED_ANALYSIS_SEED,
            "review_risk": (
                "The actionability estimate mixes 233 human-overridden and 187 "
                "proxy-consensus pairs; its marker is open and the failed validity "
                "gate is stated directly in the panel and legend."
            ),
        },
    )
    font_path = _configure_matplotlib()
    figure_paths = _plot_effect_panel(effect_rows, args.output_dir)

    legend_path = args.output_dir / "FIGURE_LEGEND.en.md"
    legend_path.write_text(
        "# Extended Data Fig. X | Evidence-conditioned proposal quality\n\n"
        "Matched task-relevant maturity evidence (E2) is compared with the research "
        "question alone (E0) in the fresh 70-family cohort. Small circles show mean "
        "within-item E2-E0 score differences for each of six evaluated generators; "
        "diamonds and horizontal lines show cross-model means and model-item hierarchical "
        "bootstrap 95% confidence intervals (n = 420 item-generator pairs per endpoint; "
        "analysis seed 20260807). Filled blue marks denote evidence-grounded feasibility, "
        "whose proxy-consensus retention audit passed. Open rose marks denote startup "
        "actionability, whose human-validity gate did not pass. Both endpoints were positive "
        "in 6/6 generators. Exact six-model sign-test P = 0.03125 for each endpoint and "
        "Holm-adjusted P = 0.0625 across the two co-primary tests. The actionability estimate "
        "therefore remains a secondary hybrid signal and is not interpreted as a human-"
        "validated primary effect. Source data are provided as Source Data files.\n",
        encoding="utf-8",
    )
    notes_path = args.output_dir / "FIGURE_NOTES.zh.md"
    notes_path.write_text(
        "# Proposal feasibility and actionability\n\n"
        "The solid blue marker identifies feasibility, which met the human validity criterion. "
        "The open rose marker identifies actionability, which had a positive estimate but did not meet that criterion. "
        "The CSVs include diagnostics for 63 agreement checks and 233 final-panel reviews. "
        "The 70-question analysis is primary. The combined 120-question analysis is descriptive.\n",
        encoding="utf-8",
    )
    manifest_path = args.output_dir / "manifest.json"
    write_json(
        manifest_path,
        artifact_manifest(
            {
                "analysis_summary": args.analysis_summary,
                "human_validity_summary": args.human_validity_summary,
                "human_scores": args.human_scores,
                "effect_source_data": effect_csv,
                "human_validity_source_data": validity_csv,
                "winner_transition_source_data": transition_csv,
                "audit_diagnostic_source_data": diagnostic_csv,
                "figure_source_data": source_json,
                "figure_contract": contract,
                "figure_pdf": figure_paths["pdf"],
                "figure_svg": figure_paths["svg"],
                "figure_tiff": figure_paths["tiff"],
                "figure_png": figure_paths["png"],
                "figure_legend": legend_path,
                "figure_notes": notes_path,
            },
            version=VERSION,
            status="submission_focused_single_panel_complete",
            backend="python_matplotlib",
            font="Arial",
            font_path=font_path,
            final_width_mm=89,
            separate_pdf_panels=True,
            figure_count=1,
            analysis_seed=EXPECTED_ANALYSIS_SEED,
            complete=True,
        ),
    )
    print(json.dumps({"manifest": str(manifest_path), **{k: str(v) for k, v in figure_paths.items()}}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
