from __future__ import annotations

import csv
import hashlib
import json
import platform
import sys
import traceback
from pathlib import Path
from typing import Any

from .data import sha256_file


def _source_hash() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _load_json(root: Path, name: str) -> dict[str, Any]:
    path = root / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing required artifact: {path}")
    return json.loads(path.read_text())


def _require_clean_run(root: Path) -> None:
    ledger = root / "failure_ledger.jsonl"
    if not ledger.is_file():
        raise FileNotFoundError(f"Missing failure ledger: {ledger}")
    if ledger.stat().st_size != 0:
        raise ValueError(f"Upstream run has a non-empty failure ledger: {root}")


def assess_nature_claim(
    *,
    aggregate_root: Path,
    external_root: Path,
    figure_root: Path,
    output_root: Path,
) -> dict[str, Any]:
    if output_root.exists():
        raise FileExistsError(f"Output root already exists: {output_root}")
    output_root.mkdir(parents=True)
    failure_ledger = output_root / "failure_ledger.jsonl"
    failure_ledger.write_text("")
    try:
        for root in (aggregate_root, external_root, figure_root):
            _require_clean_run(root)

        aggregate_metrics = _load_json(aggregate_root, "metrics.json")
        aggregate_sota = _load_json(aggregate_root, "sota_comparison.json")
        aggregate_config = _load_json(aggregate_root, "run_config.json")
        external_metrics = _load_json(external_root, "metrics.json")
        external_sota = _load_json(external_root, "sota_comparison.json")
        external_config = _load_json(external_root, "run_config.json")
        figure_manifest = _load_json(figure_root, "figure_qa_manifest.json")

        required_figures = {
            "figure_main_benchmark.pdf",
            "figure_paired_curve_delta.pdf",
            "figure_source_holdout_safety.pdf",
            "figure_external_field.pdf",
        }
        missing_figures = sorted(
            name for name in required_figures if not (figure_root / name).is_file()
        )
        if missing_figures:
            raise FileNotFoundError(f"Missing final figures: {missing_figures}")

        grouped_gate = bool(
            aggregate_sota.get("mainline_candidate_gate")
            and aggregate_sota.get("regular_gate", {}).get("pass")
            and aggregate_sota.get("source_holdout_safety_gate")
            and aggregate_sota.get("source_holdout_exact_epr_fallback")
        )
        external_gate = bool(
            external_sota.get("external_validation_pass")
            and external_sota.get("external_nonregression_gate")
            and external_sota.get("external_physical_validity_gate")
            and external_sota.get("five_seed_route_consistent")
            and external_sota.get("primary_route_counts")
            == {"epr_moga_projected": 5}
            and external_sota.get("relative_primary_nrmse_improvement") == 0.0
            and external_config.get("field_curve_sha256")
        )
        bounded_gate = bool(grouped_gate and external_gate)
        if not bounded_gate:
            raise ValueError(
                f"Bounded claim gate failed: grouped={grouped_gate}, "
                f"external={external_gate}"
            )

        comparison = {
            "protocol": "immutable_post_validation_claim_assessment",
            "candidate": aggregate_sota["candidate"],
            "primary_metric": aggregate_sota["primary_metric"],
            "strongest_same_protocol_baseline": aggregate_sota["strongest_baseline"],
            "relative_nrmse_improvement": aggregate_sota["relative_nrmse_improvement"],
            "paired_inference": aggregate_sota["paired_inference"],
            "grouped_mainline_gate": grouped_gate,
            "external_field_nonregression_gate": external_gate,
            "bounded_nature_claim_evidence_gate": bounded_gate,
            "learned_zero_shot_cross_source_improvement_gate": False,
            "universal_geotechnical_sota_gate": False,
            "journal_acceptance_guaranteed": False,
            "upstream_aggregate_nature_claim_gate": aggregate_sota.get(
                "nature_claim_gate"
            ),
            "resolved_upstream_blocker": aggregate_sota.get("remaining_blocker"),
            "claim_status": "mainline_candidate",
            "nature_evidence_status": "bounded_grouped_sota_package_complete",
            "allowed_claim": (
                "Cross-fitted local-trust routing reduces complete-curve prediction "
                "error on a source-audited micropiled-raft benchmark while "
                "preserving the analytical EPR response whenever local training "
                "evidence does not support learned residual correction."
            ),
            "claim_boundary": external_sota["claim_boundary"],
        }
        metrics = {
            "grouped_aggregate": aggregate_metrics,
            "external_field": external_metrics,
            "assessment": {
                "bounded_nature_claim_evidence_gate": bounded_gate,
                "external_field_nonregression_gate": external_gate,
                "learned_zero_shot_cross_source_improvement_gate": False,
            },
        }
        input_files = {
            "aggregate_metrics": aggregate_root / "metrics.json",
            "aggregate_sota": aggregate_root / "sota_comparison.json",
            "aggregate_config": aggregate_root / "run_config.json",
            "external_metrics": external_root / "metrics.json",
            "external_sota": external_root / "sota_comparison.json",
            "external_config": external_root / "run_config.json",
            "figure_manifest": figure_root / "figure_qa_manifest.json",
        }
        run_config = {
            "aggregate_root": str(aggregate_root),
            "external_root": str(external_root),
            "figure_root": str(figure_root),
            "source_hash": _source_hash(),
            "python": sys.version,
            "platform": platform.platform(),
            "aggregate_upstream_config": aggregate_config,
            "external_field_sha256": external_config["field_curve_sha256"],
            "input_artifact_sha256": {
                name: sha256_file(path) for name, path in input_files.items()
            },
            "required_figure_sha256": {
                name: sha256_file(figure_root / name)
                for name in sorted(required_figures)
            },
            "figure_qa_manifest": figure_manifest,
        }

        for name, payload in (
            ("metrics.json", metrics),
            ("sota_comparison.json", comparison),
            ("run_config.json", run_config),
        ):
            (output_root / name).write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n"
            )
        with (output_root / "recommendations.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["priority", "action"])
            writer.writeheader()
            writer.writerows(
                [
                    {
                        "priority": 1,
                        "action": "use_bounded_grouped_sota_and_epr_fallback_wording",
                    },
                    {
                        "priority": 2,
                        "action": "refresh_novelty_audit_before_submission",
                    },
                    {
                        "priority": 3,
                        "action": "add_independent_field_campaigns_for_transfer_claim",
                    },
                ]
            )
        return comparison
    except Exception as error:
        with failure_ledger.open("a") as handle:
            handle.write(
                json.dumps(
                    {
                        "status": "failed",
                        "error_type": type(error).__name__,
                        "error": str(error),
                        "traceback": traceback.format_exc(),
                    },
                    sort_keys=True,
                )
                + "\n"
            )
        raise
