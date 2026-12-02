#!/usr/bin/env python3
"""Prepare, import, and analyze the focused RQ5.5 v4 experiment."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aiproblem_founder.benchmark_agent.r5_evidence_quality_v4 import (  # noqa: E402
    DEFAULT_REVIEWERS,
    freeze_stage_restricted_cohort,
    import_evidence_audit_outputs,
    merge_evidence_audit_consensus,
    prepare_evidence_audit_packets,
    select_effect_blind_pilot,
)
from aiproblem_founder.benchmark_agent.r5_evidence_pool_repair_v4 import (  # noqa: E402
    DEFAULT_MODEL as DEFAULT_REPAIR_MODEL,
    combine_evidence_qualified_sets,
    import_source_pool_repair_outputs,
    materialize_repaired_candidates,
    prepare_source_pool_repair_packets,
)
from aiproblem_founder.benchmark_agent.r5_feasibility_v4 import (  # noqa: E402
    DEFAULT_GENERATORS,
    DEFAULT_JUDGES,
    analyze_focused_results,
    analyze_treatment_fidelity,
    import_boundary_outputs,
    import_generation_outputs,
    prepare_boundary_packets,
    prepare_generation_packets,
)


def _named_paths(values: list[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        name, separator, path = value.partition("=")
        if not separator or not name or not path or name in result:
            raise ValueError(f"invalid named path: {value!r}")
        result[name] = Path(path)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    command = sub.add_parser("evidence-prepare")
    command.add_argument("--candidate", type=Path, action="append", required=True)
    command.add_argument("--reviewer", action="append", default=None)
    command.add_argument("--output-dir", type=Path, required=True)

    command = sub.add_parser("cohort-freeze")
    command.add_argument("--maturity-packets", type=Path, required=True)
    command.add_argument("--stage-reference", type=Path, required=True)
    command.add_argument("--expected-stage", required=True)
    command.add_argument("--minimum-items", type=int, default=30)
    command.add_argument("--output-dir", type=Path, required=True)

    command = sub.add_parser("pilot-select")
    command.add_argument("--maturity-packets", type=Path, required=True)
    command.add_argument("--stage-reference", type=Path, required=True)
    command.add_argument("--target-size", type=int, default=18)
    command.add_argument("--seed", type=int, default=20260801)
    command.add_argument("--output-dir", type=Path, required=True)

    command = sub.add_parser("evidence-import")
    command.add_argument("--packet", action="append", required=True)
    command.add_argument("--reviewer-output", action="append", required=True)
    command.add_argument("--output-dir", type=Path, required=True)

    command = sub.add_parser("evidence-merge")
    command.add_argument("--reviews", type=Path, required=True)
    command.add_argument("--public-input", type=Path, required=True)
    command.add_argument("--minimum-confidence", type=float, default=0.6)
    command.add_argument("--output-dir", type=Path, required=True)

    command = sub.add_parser("repair-prepare")
    command.add_argument("--repair-queue", type=Path, required=True)
    command.add_argument("--source-pools", type=Path, required=True)
    command.add_argument("--model", default=DEFAULT_REPAIR_MODEL)
    command.add_argument("--max-sources", type=int, default=12)
    command.add_argument("--output-dir", type=Path, required=True)

    command = sub.add_parser("repair-import")
    command.add_argument("--packet", type=Path, required=True)
    command.add_argument("--model-output", type=Path, required=True)
    command.add_argument("--output-dir", type=Path, required=True)

    command = sub.add_parser("repair-materialize")
    command.add_argument("--repairs", type=Path, required=True)
    command.add_argument("--output-dir", type=Path, required=True)

    command = sub.add_parser("evidence-combine")
    command.add_argument("--maturity", action="append", required=True)
    command.add_argument("--stage-reference", action="append", required=True)
    command.add_argument("--output-dir", type=Path, required=True)

    command = sub.add_parser("generation-prepare")
    command.add_argument("--maturity-packets", type=Path, required=True)
    command.add_argument("--model", action="append", default=None)
    command.add_argument("--output-dir", type=Path, required=True)

    command = sub.add_parser("generation-import")
    command.add_argument("--packet", action="append", required=True)
    command.add_argument("--model-output", action="append", required=True)
    command.add_argument("--output-dir", type=Path, required=True)

    command = sub.add_parser("fidelity")
    command.add_argument("--maturity-packets", type=Path, required=True)
    command.add_argument("--generations", type=Path, required=True)
    command.add_argument("--minimum-e2-linkage", type=float, default=0.8)
    command.add_argument("--output-dir", type=Path, required=True)

    command = sub.add_parser("boundary-prepare")
    command.add_argument("--maturity-packets", type=Path, required=True)
    command.add_argument("--generations", type=Path, required=True)
    command.add_argument("--judge", action="append", default=None)
    command.add_argument("--output-dir", type=Path, required=True)

    command = sub.add_parser("boundary-import")
    command.add_argument("--packet", action="append", required=True)
    command.add_argument("--judge-output", action="append", required=True)
    command.add_argument("--output-dir", type=Path, required=True)

    command = sub.add_parser("stats")
    command.add_argument("--generations", type=Path, required=True)
    command.add_argument("--stage-reference", type=Path, required=True)
    command.add_argument("--boundary-scores", type=Path, required=True)
    command.add_argument("--treatment-summary", type=Path, required=True)
    command.add_argument("--minimum-formal-models", type=int, default=6)
    command.add_argument(
        "--analysis-role",
        choices=("posthoc_pilot", "outcome_blind_stage_restricted"),
        default="posthoc_pilot",
    )
    command.add_argument("--output-dir", type=Path, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "evidence-prepare":
        result = prepare_evidence_audit_packets(
            candidate_paths=args.candidate,
            reviewers=args.reviewer or DEFAULT_REVIEWERS,
            output_dir=args.output_dir,
        )
    elif args.command == "evidence-import":
        result = import_evidence_audit_outputs(
            packet_paths=_named_paths(args.packet),
            output_paths=_named_paths(args.reviewer_output),
            output_dir=args.output_dir,
        )
    elif args.command == "evidence-merge":
        result = merge_evidence_audit_consensus(
            reviews_path=args.reviews,
            public_input_path=args.public_input,
            minimum_confidence=args.minimum_confidence,
            output_dir=args.output_dir,
        )
    elif args.command == "repair-prepare":
        result = prepare_source_pool_repair_packets(
            repair_queue_path=args.repair_queue,
            source_pools_path=args.source_pools,
            model=args.model,
            max_sources=args.max_sources,
            output_dir=args.output_dir,
        )
    elif args.command == "repair-import":
        result = import_source_pool_repair_outputs(
            packet_path=args.packet,
            output_path=args.model_output,
            output_dir=args.output_dir,
        )
    elif args.command == "repair-materialize":
        result = materialize_repaired_candidates(
            repairs_path=args.repairs,
            output_dir=args.output_dir,
        )
    elif args.command == "evidence-combine":
        result = combine_evidence_qualified_sets(
            maturity_paths=_named_paths(args.maturity),
            stage_reference_paths=_named_paths(args.stage_reference),
            output_dir=args.output_dir,
        )
    elif args.command == "pilot-select":
        result = select_effect_blind_pilot(
            maturity_packets_path=args.maturity_packets,
            stage_reference_path=args.stage_reference,
            target_size=args.target_size,
            seed=args.seed,
            output_dir=args.output_dir,
        )
    elif args.command == "cohort-freeze":
        result = freeze_stage_restricted_cohort(
            maturity_packets_path=args.maturity_packets,
            stage_reference_path=args.stage_reference,
            expected_stage=args.expected_stage,
            minimum_items=args.minimum_items,
            output_dir=args.output_dir,
        )
    elif args.command == "generation-prepare":
        result = prepare_generation_packets(
            maturity_packets_path=args.maturity_packets,
            models=args.model or DEFAULT_GENERATORS,
            output_dir=args.output_dir,
        )
    elif args.command == "generation-import":
        result = import_generation_outputs(
            packet_paths=_named_paths(args.packet),
            output_paths=_named_paths(args.model_output),
            output_dir=args.output_dir,
        )
    elif args.command == "fidelity":
        result = analyze_treatment_fidelity(
            maturity_packets_path=args.maturity_packets,
            generations_path=args.generations,
            minimum_e2_linkage=args.minimum_e2_linkage,
            output_dir=args.output_dir,
        )
    elif args.command == "boundary-prepare":
        result = prepare_boundary_packets(
            maturity_packets_path=args.maturity_packets,
            generations_path=args.generations,
            judges=args.judge or DEFAULT_JUDGES,
            output_dir=args.output_dir,
        )
    elif args.command == "boundary-import":
        result = import_boundary_outputs(
            packet_paths=_named_paths(args.packet),
            output_paths=_named_paths(args.judge_output),
            output_dir=args.output_dir,
        )
    else:
        result = analyze_focused_results(
            generations_path=args.generations,
            stage_reference_path=args.stage_reference,
            boundary_scores_path=args.boundary_scores,
            treatment_summary_path=args.treatment_summary,
            minimum_formal_models=args.minimum_formal_models,
            analysis_role=args.analysis_role,
            output_dir=args.output_dir,
        )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
