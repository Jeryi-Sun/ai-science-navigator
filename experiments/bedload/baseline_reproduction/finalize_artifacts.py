from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
from datetime import datetime, timezone
from pathlib import Path


def read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-dir", type=Path, required=True)
    args = parser.parse_args()
    artifact_dir = args.artifact_dir.resolve()

    metrics = read_json(artifact_dir / "metrics.json")
    archived = read_json(artifact_dir / "archived_ann_reproduction.json")
    retraining = read_json(artifact_dir / "published_ann_retraining.json")
    folds = read_json(artifact_dir / "fold_manifest.json")
    manifest = read_json(artifact_dir / "data_manifest.json")
    corrected_tabular = read_json(artifact_dir / "corrected_tabular_metrics.json")
    corrected_ann = read_json(artifact_dir / "corrected_ann_metrics.json")
    formula_audit = read_json(artifact_dir / "recking_formula_audit.json")

    if archived["status"] != "pass":
        raise RuntimeError("Archived ANN reproduction did not pass.")
    if archived["visible_gpus"] or retraining["visible_gpus"]:
        raise RuntimeError("Baseline execution unexpectedly exposed a GPU.")
    if not retraining["aggregate"]["within_plus_or_minus_5_percent"]:
        raise RuntimeError("The predeclared random-row ANN reproduction gate did not pass.")
    if folds["rows"] != 8117 or folds["sites"] != 134 or folds["manifest_version"] != 2:
        raise RuntimeError("Frozen fold manifest does not cover the full audited dataset.")
    if folds["final"]["sites"] != 27 or folds["final"]["opened_for_model_selection"]:
        raise RuntimeError("The untouched final-site contract is invalid.")
    if corrected_tabular["final_partition_rows_scored_or_tuned"] != 0:
        raise RuntimeError("Tabular baselines accessed the final partition.")
    if corrected_ann["final_partition_rows_scored_or_tuned"] != 0:
        raise RuntimeError("ANN baselines accessed the final partition.")
    if formula_audit["candidate_recking_residual_allowed"]:
        raise RuntimeError("The unresolved formula implementation was incorrectly released for candidate use.")

    metrics["archived_savedmodel_reproduction"] = archived
    metrics["published_random_row_ann_retraining"] = retraining
    metrics["corrected_protocol_fold_manifest"] = folds
    metrics["corrected_tabular_baselines"] = corrected_tabular
    metrics["corrected_ann_baseline"] = corrected_ann
    metrics["recking_formula_reproduction_audit"] = formula_audit
    metrics["candidate_method_started"] = False
    write_json(artifact_dir / "metrics.json", metrics)

    raw = metrics["published_protocol"]["metrics_on_archived_row_multiset"]
    unique = metrics["sensitivity"]["metrics_after_unique_id_aggregation"]
    corrected_scores = {
        model_name: values["mean_site_mae_log10_across_fold_seed_runs"]
        for model_name, values in corrected_tabular["aggregate"].items()
    }
    corrected_scores["ann_6x600"] = corrected_ann["aggregate"][
        "mean_site_mae_log10_across_fold_seed_runs"
    ]
    strongest_corrected = min(corrected_scores, key=corrected_scores.get)
    comparison = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "comparison_scope": "published and reconstructed baselines only; no candidate method",
        "primary_metric": "mean absolute error in natural-log bed-load flux (lower is better)",
        "published_protocol": [
            {
                "rank": 1,
                "baseline": "Official archived Hosseiny et al. ANN SavedModel",
                "protocol": "archived 1624-row multiset",
                "ln_mae_recomputed": raw["ANN"]["ln_mae_all"],
                "ln_mae_published": metrics["published_protocol"]["published_ln_mae"]["ANN"],
                "reproduction_status": "exact_within_numerical_tolerance",
            },
            {
                "rank": 2,
                "baseline": "Recking (2013) workbook predictions",
                "protocol": "archived 1624-row multiset",
                "ln_mae_recomputed": raw["Recking"]["ln_mae_all"],
                "ln_mae_published": metrics["published_protocol"]["published_ln_mae"]["Recking"],
                "reproduction_status": "prediction_rows_available_but_published_summary_inconsistent",
            },
        ],
        "unique_observation_id_sensitivity": {
            "rows": unique["ANN"]["n"],
            "ann_ln_mae": unique["ANN"]["ln_mae_all"],
            "recking_ln_mae": unique["Recking"]["ln_mae_all"],
        },
        "retrained_archived_config_ann": {
            "architecture": "6 x Dense(600)-BatchNorm-Dropout(0.1), sigmoid output",
            "ln_mae_by_seed": [run["metrics"]["ln_mae_all"] for run in retraining["runs"]],
            "median_ln_mae": retraining["aggregate"]["median_retrained_ln_mae"],
            "relative_difference_from_published": retraining["aggregate"]["relative_difference_of_median"],
            "predeclared_plus_or_minus_5_percent_gate": "pass",
        },
        "corrected_protocol": {
            "status": "development_baselines_complete_final_partition_unopened",
            "fold_manifest_sha256": folds["csv_sha256"],
            "group_unit": folds["group_unit"],
            "final_sites": folds["final"]["sites"],
            "development_sites": folds["development"]["sites"],
            "pilot_outer_folds": folds["development"]["pilot_fold_subset"],
            "mean_site_mae_log10": corrected_scores,
            "strongest_corrected_baseline": strongest_corrected,
            "formula_status": formula_audit["implementation_status"],
            "final_partition_opened": False,
            "candidate_method_started": False,
        },
        "claim_status": "promising_but_needs_modeling",
        "allowed_claim": (
            "The official ANN archive is executable and its published ANN test metric is reproducible; "
            "a three-run reconstruction meets the predeclared random-row reproduction gate, while the "
            "archived test provenance and row-wise protocol are not leakage-safe."
        ),
        "prohibited_claims": [
            "No claim that the archived 1624 rows are 1624 independent observations.",
            "No claim that the author's original training split has been reconstructed.",
            "No claim of superiority on the frozen site-grouped protocol.",
            "No SOTA or mainline-candidate claim.",
            "No claim that a full-dataset Recking implementation has been validated.",
        ],
    }
    write_json(artifact_dir / "sota_comparison.json", comparison)
    write_json(
        artifact_dir / "environment_manifest.json",
        {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "server_run_root": str(artifact_dir.parent),
            "python_archived_ann": archived["python_version"],
            "tensorflow": archived["tensorflow_version"],
            "scikit_learn": importlib.metadata.version("scikit-learn"),
            "xgboost": importlib.metadata.version("xgboost"),
            "catboost": importlib.metadata.version("catboost"),
            "gpu_visible": False,
            "official_data_files": manifest["files"],
            "candidate_method_started": False,
        },
    )
    write_json(
        artifact_dir / "run_config.json",
        {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "phase": "published_baseline_reproduction_and_corrected_fold_freeze",
            "published_protocol_ann_reproduced": True,
            "corrected_protocol_development_baselines_completed": True,
            "corrected_protocol_final_partition_opened": False,
            "strongest_corrected_baseline": strongest_corrected,
            "candidate_method_started": False,
            "cpu_only": True,
            "random_row_model_seeds": retraining["training"]["seeds"],
            "site_fold_seed": folds["seed"],
            "site_fold_manifest_sha256": folds["csv_sha256"],
        },
    )
    required = [
        "data_manifest.json",
        "fold_manifest.json",
        "run_config.json",
        "metrics.json",
        "sota_comparison.json",
        "predictions.csv",
        "per_group_metrics.csv",
        "failure_ledger.jsonl",
        "recommendations.csv",
        "baseline_selection_ledger.md",
        "baseline_selection_ledger.json",
        "corrected_tabular_metrics.json",
        "corrected_ann_metrics.json",
        "recking_formula_audit.json",
        "negative_inconclusive_evidence.md",
        "verification_note.md",
    ]
    missing = [name for name in required if not (artifact_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Required artifact contract is incomplete: {missing}")
    with (artifact_dir / "recommendations.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["priority", "decision", "reason"])
        writer.writeheader()
        writer.writerows(
            [
                {
                    "priority": 1,
                    "decision": "do_not_start_candidate",
                    "reason": "The Recking implementation is unresolved and candidate execution is not approved.",
                },
                {
                    "priority": 2,
                    "decision": f"use_{strongest_corrected}_as_current_primary_gate",
                    "reason": "It has the lowest frozen development-fold mean site-balanced log10 MAE.",
                },
                {
                    "priority": 3,
                    "decision": "keep_final_27_sites_unopened",
                    "reason": "They are reserved for one post-selection evaluation only.",
                },
            ]
        )
    print(json.dumps({"status": "pass", "required_artifacts": required}, indent=2))


if __name__ == "__main__":
    main()
