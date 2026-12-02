#!/usr/bin/env python3
"""Finalize V12 artifacts without fitting or changing any model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from run_v12_baseline_closure import (
    build_model_registry,
    evaluate_predictions,
    sha256,
    utc_now,
    write_json,
)


ENSEMBLES = [
    "voting_2024",
    "inverse_inner_mae_2024",
    "linear_stacking_2024",
    "nested_best_published_tabular",
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    tabular_path = args.output_dir / "tabular_predictions.csv"
    ann_path = args.output_dir / "ann_predictions.csv"
    if not tabular_path.exists() or not ann_path.exists():
        raise FileNotFoundError("tabular and ANN predictions must both exist before finalization")
    tabular = pd.read_csv(tabular_path)
    ann = pd.read_csv(ann_path)
    predictions = tabular.merge(
        ann,
        on=["Sample Number", "River_Name", "outer_fold"],
        how="inner",
        validate="one_to_one",
    ).sort_values("Sample Number")
    if len(predictions) != protocol["data"]["expected_rows"]:
        raise RuntimeError("final merged prediction count mismatch")
    baseline_columns = [*build_model_registry().keys(), *ENSEMBLES, "official_ann_2023"]
    metrics, per_site, per_fold = evaluate_predictions(predictions, baseline_columns, protocol)
    status: str
    if metrics["claim_gate_passed"]:
        status = "same_protocol_published_baseline_superiority_supported"
    elif metrics["candidate_better_than_every_evaluated_baseline"]:
        status = "numerically_positive_but_preregistered_gate_inconclusive"
    else:
        status = "published_baseline_superiority_not_supported"
    metrics["claim_status"] = status
    metrics["experiment_id"] = protocol["experiment_id"]
    metrics["candidate_experiment_id"] = protocol["candidate"]["experiment_id"]
    metrics["literature_search_cutoff"] = "2026-07-17"
    metrics["candidate_method_or_weight_changed_in_v12"] = False
    predictions.to_csv(args.output_dir / "predictions.csv", index=False)
    per_site.to_csv(args.output_dir / "per_group_metrics.csv", index=False)
    per_fold.to_csv(args.output_dir / "per_fold_metrics.csv", index=False)
    write_json(args.output_dir / "metrics.json", metrics)
    ordered = sorted(
        metrics["summaries"],
        key=lambda name: metrics["summaries"][name]["mean_site_mae_log10"],
    )
    registry = build_model_registry()
    ranking = []
    for rank, name in enumerate(ordered, start=1):
        if name == protocol["candidate"]["prediction_column"]:
            origin = "frozen_candidate"
        elif name == "official_ann_2023":
            origin = "direct_2023_exact_architecture"
        elif name in ENSEMBLES:
            origin = "direct_2024_ensemble"
        else:
            origin = registry[name]["origin"]
        ranking.append(
            {
                "rank": rank,
                "method": name,
                "origin": origin,
                "mean_site_mae_log10": metrics["summaries"][name]["mean_site_mae_log10"],
            }
        )
    allowed_claim = None
    if metrics["claim_gate_passed"]:
        allowed_claim = (
            "Under preregistered five-fold site-grouped out-of-fold evaluation of 8,117 "
            "BedloadWeb measurements from 134 rivers using the same seven inputs, the frozen "
            "V11 model achieved lower mean-site log-error than all eligible published and "
            "reproducible baseline families identified through 2026-07-17. This is pooled "
            "grouped cross-validation, not untouched external validation."
        )
    sota = {
        "created_at_utc": utc_now(),
        "experiment_id": protocol["experiment_id"],
        "claim_status": status,
        "claim_gate_passed": metrics["claim_gate_passed"],
        "sota_claim_allowed": metrics["claim_gate_passed"],
        "allowed_claim": allowed_claim,
        "prohibited_claims": [
            "all methods ever published",
            "independent final test",
            "external generalization",
            "universal river deployment",
        ],
        "strongest_evaluated_baseline": metrics["strongest_evaluated_baseline"],
        "primary_preregistered_comparator": protocol["primary_comparator"],
        "ranking": ranking,
        "published_numbers_compared_across_heterogeneous_protocols": False,
    }
    write_json(args.output_dir / "sota_comparison.json", sota)
    candidate_name = protocol["candidate"]["prediction_column"]
    strongest = metrics["strongest_evaluated_baseline"]
    candidate_site = per_site.loc[
        per_site["method"] == candidate_name, ["River_Name", "mae_log10"]
    ].rename(columns={"mae_log10": "candidate_mae_log10"})
    baseline_site = per_site.loc[
        per_site["method"] == strongest, ["River_Name", "mae_log10"]
    ].rename(columns={"mae_log10": "strongest_baseline_mae_log10"})
    recommendations = candidate_site.merge(
        baseline_site, on="River_Name", validate="one_to_one"
    )
    recommendations["recommended_method"] = recommendations.apply(
        lambda row: candidate_name
        if row["candidate_mae_log10"] < row["strongest_baseline_mae_log10"]
        else strongest,
        axis=1,
    )
    recommendations["recommendation_is_posthoc_descriptive_only"] = True
    recommendations.to_csv(args.output_dir / "recommendations.csv", index=False)
    fold_csv = args.output_dir / "fold_manifest.csv"
    fold_frame = pd.read_csv(fold_csv)
    write_json(
        args.output_dir / "fold_manifest.json",
        {
            "created_at_utc": utc_now(),
            "csv": str(fold_csv),
            "csv_sha256": sha256(fold_csv),
            "source_outer_manifest_sha256": protocol["folds"]["outer_manifest_sha256"],
            "rows": int(len(fold_frame)),
            "sites": int(fold_frame["River_Name"].nunique()),
            "outer_fold_rows": fold_frame.groupby("outer_fold").size().sort_index().tolist(),
            "outer_fold_sites": fold_frame.groupby("outer_fold")["River_Name"]
            .nunique()
            .sort_index()
            .tolist(),
            "candidate_refit": False,
        },
    )
    negative = {
        "created_at_utc": utc_now(),
        "claim_status": status,
        "claim_gate_passed": metrics["claim_gate_passed"],
        "failed_gates": [name for name, passed in metrics["gate_checks"].items() if not passed],
        "preserved_regardless_of_outcome": True,
        "candidate_rerun_or_modification_allowed": False,
    }
    write_json(args.output_dir / "negative_inconclusive_evidence.json", negative)
    contract_files = [
        "data_manifest.json",
        "fold_manifest.json",
        "run_config.json",
        "metrics.json",
        "sota_comparison.json",
        "predictions.csv",
        "per_group_metrics.csv",
        "failure_ledger.jsonl",
        "recommendations.csv",
        "baseline_selection_ledger.json",
        "negative_inconclusive_evidence.json",
    ]
    missing = [name for name in contract_files if not (args.output_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"artifact contract missing: {missing}")
    write_json(
        args.output_dir / "artifact_contract.json",
        {
            "created_at_utc": utc_now(),
            "status": "complete",
            "files": {
                name: {"sha256": sha256(args.output_dir / name), "bytes": (args.output_dir / name).stat().st_size}
                for name in contract_files
            },
            "candidate_refit": False,
        },
    )
    print(
        json.dumps(
            {
                "status": status,
                "claim_gate_passed": metrics["claim_gate_passed"],
                "strongest_baseline": strongest,
                "candidate_mean_site_mae_log10": metrics["summaries"][candidate_name][
                    "mean_site_mae_log10"
                ],
                "strongest_baseline_mean_site_mae_log10": metrics["summaries"][strongest][
                    "mean_site_mae_log10"
                ],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
