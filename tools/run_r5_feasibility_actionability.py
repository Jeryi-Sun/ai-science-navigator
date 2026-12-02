#!/usr/bin/env python3
"""Build, generate, judge, review, and analyze RQ5.5 E0/E2 cohorts."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aiproblem_founder.benchmark_agent.r5_feasibility_actionability import (  # noqa: E402
    DEFAULT_GENERATORS,
    DEFAULT_STAGE_TARGETS,
    JUDGES,
    READINESS,
    analyze_results,
    build_and_select_pilot,
    combine_cohorts,
    import_generation_outputs,
    import_human_audit,
    import_judge_outputs,
    import_review_outputs,
    prepare_generation_packets,
    prepare_human_audit_packets,
    prepare_judge_packets,
    prepare_review_packets,
    rebase_generation_outputs,
)


def _named_paths(values: list[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"expected NAME=PATH: {value!r}")
        name, path = value.split("=", 1)
        if not name or name in result:
            raise ValueError(f"invalid or duplicate name: {name!r}")
        result[name] = Path(path)
    return result


def _stage_targets(values: list[str]) -> dict[str, int]:
    if not values:
        return dict(DEFAULT_STAGE_TARGETS)
    result: dict[str, int] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"expected STAGE=N: {value!r}")
        stage, count_text = value.split("=", 1)
        if stage not in READINESS or stage in result:
            raise ValueError(f"invalid or duplicate readiness stage: {stage!r}")
        count = int(count_text)
        if count <= 0:
            raise ValueError(f"stage target must be positive: {value!r}")
        result[stage] = count
    if set(result) != set(READINESS):
        raise ValueError(f"stage targets must cover: {', '.join(READINESS)}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    command = sub.add_parser("build-data")
    command.add_argument("--candidates", type=Path, required=True)
    command.add_argument("--annotations", type=Path, required=True)
    command.add_argument("--reassessments", type=Path, required=True)
    command.add_argument("--leakage-labels", type=Path, required=True)
    command.add_argument("--human-records", type=Path)
    command.add_argument("--human-key", type=Path)
    command.add_argument("--output-dir", type=Path, required=True)
    command.add_argument("--seed", type=int, default=20260802)
    command.add_argument("--stage-target", action="append", default=[])
    command.add_argument("--cohort-label", default="pilot50")
    command.add_argument("--selection-status")
    command.add_argument("--exclude-hidden-reference", action="append", type=Path, default=[])

    command = sub.add_parser("generation-prepare")
    command.add_argument("--public-input", type=Path, required=True)
    command.add_argument("--output-dir", type=Path, required=True)
    command.add_argument("--model", action="append", default=[])

    command = sub.add_parser("generation-import")
    command.add_argument("--packet", action="append", default=[], required=True)
    command.add_argument("--output", action="append", default=[], required=True)
    command.add_argument("--output-dir", type=Path, required=True)

    command = sub.add_parser("generation-rebase")
    command.add_argument("--packet", action="append", default=[], required=True)
    command.add_argument("--source-output", action="append", default=[], required=True)
    command.add_argument("--output-dir", type=Path, required=True)

    command = sub.add_parser("judge-prepare")
    command.add_argument("--public-input", type=Path, required=True)
    command.add_argument("--generations", type=Path, required=True)
    command.add_argument("--output-dir", type=Path, required=True)

    command = sub.add_parser("judge-import")
    command.add_argument("--packet", action="append", default=[], required=True)
    command.add_argument("--output", action="append", default=[], required=True)
    command.add_argument("--condition-key", type=Path, required=True)
    command.add_argument("--output-dir", type=Path, required=True)
    command.add_argument("--allow-unverified-provider", action="store_true")

    command = sub.add_parser("review-prepare")
    command.add_argument("--public-input", type=Path, required=True)
    command.add_argument("--generations", type=Path, required=True)
    command.add_argument("--judge-scores", type=Path, required=True)
    command.add_argument("--output-dir", type=Path, required=True)

    command = sub.add_parser("review-import")
    command.add_argument("--packets", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--review-key", type=Path, required=True)
    command.add_argument("--output-dir", type=Path, required=True)

    command = sub.add_parser("human-audit-prepare")
    command.add_argument("--public-input", type=Path, required=True)
    command.add_argument("--hidden-reference", type=Path, required=True)
    command.add_argument("--generations", type=Path, required=True)
    command.add_argument("--judge-scores", type=Path, required=True)
    command.add_argument("--reviewed-conflicts", type=Path)
    command.add_argument("--agreement-sample-fraction", type=float, default=0.25)
    command.add_argument("--seed", type=int, default=20260804)
    command.add_argument("--packet-label", default="final70")
    command.add_argument("--output-dir", type=Path, required=True)

    command = sub.add_parser("combine-cohorts")
    command.add_argument("--public-input", action="append", default=[], required=True)
    command.add_argument("--hidden-reference", action="append", default=[], required=True)
    command.add_argument("--generations", action="append", default=[], required=True)
    command.add_argument("--judge-scores", action="append", default=[], required=True)
    command.add_argument("--reviewed-conflicts", action="append", default=[], required=True)
    command.add_argument("--output-dir", type=Path, required=True)

    command = sub.add_parser("human-audit-import")
    command.add_argument("--completed-packets", type=Path, required=True)
    command.add_argument("--coordinator-key", type=Path, required=True)
    command.add_argument("--output-dir", type=Path, required=True)

    command = sub.add_parser("stats")
    command.add_argument("--judge-scores", type=Path, required=True)
    command.add_argument("--generations", type=Path, required=True)
    command.add_argument("--hidden-reference", type=Path, required=True)
    command.add_argument("--reviewed-conflicts", type=Path)
    command.add_argument("--human-audit-scores", type=Path)
    command.add_argument("--human-audit-summary", type=Path)
    command.add_argument("--output-dir", type=Path, required=True)
    command.add_argument("--expected-items", type=int, default=50)
    command.add_argument("--expected-models", type=int, default=6)
    command.add_argument("--seed", type=int, default=20260802)
    command.add_argument("--cohort-label", default="pilot50")
    command.add_argument("--claim-status", default="PILOT_ONLY_NOT_CONFIRMATORY")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "build-data":
            result = build_and_select_pilot(
                candidates_path=args.candidates,
                annotations_path=args.annotations,
                reassessments_path=args.reassessments,
                leakage_labels_path=args.leakage_labels,
                human_records_path=args.human_records,
                human_key_path=args.human_key,
                output_dir=args.output_dir,
                seed=args.seed,
                stage_targets=_stage_targets(args.stage_target),
                cohort_label=args.cohort_label,
                selection_status=args.selection_status,
                exclude_hidden_reference_paths=args.exclude_hidden_reference,
            )
        elif args.command == "generation-prepare":
            result = prepare_generation_packets(
                public_input_path=args.public_input,
                output_dir=args.output_dir,
                models=args.model or DEFAULT_GENERATORS,
            )
        elif args.command == "generation-import":
            result = import_generation_outputs(
                packet_paths=_named_paths(args.packet),
                output_paths=_named_paths(args.output),
                output_dir=args.output_dir,
            )
        elif args.command == "generation-rebase":
            result = rebase_generation_outputs(
                packet_paths=_named_paths(args.packet),
                source_output_paths=_named_paths(args.source_output),
                output_dir=args.output_dir,
            )
        elif args.command == "judge-prepare":
            result = prepare_judge_packets(
                public_input_path=args.public_input,
                generations_path=args.generations,
                output_dir=args.output_dir,
            )
        elif args.command == "judge-import":
            packet_paths = _named_paths(args.packet)
            output_paths = _named_paths(args.output)
            if set(packet_paths) != set(JUDGES) or set(output_paths) != set(JUDGES):
                raise ValueError("judge import requires both frozen judges")
            result = import_judge_outputs(
                packet_paths=packet_paths,
                output_paths=output_paths,
                condition_key_path=args.condition_key,
                output_dir=args.output_dir,
                require_verified_provider=not args.allow_unverified_provider,
            )
        elif args.command == "review-prepare":
            result = prepare_review_packets(
                public_input_path=args.public_input,
                generations_path=args.generations,
                judge_scores_path=args.judge_scores,
                output_dir=args.output_dir,
            )
        elif args.command == "review-import":
            result = import_review_outputs(
                packets_path=args.packets,
                output_path=args.output,
                review_key_path=args.review_key,
                output_dir=args.output_dir,
            )
        elif args.command == "human-audit-prepare":
            result = prepare_human_audit_packets(
                public_input_path=args.public_input,
                hidden_reference_path=args.hidden_reference,
                generations_path=args.generations,
                judge_scores_path=args.judge_scores,
                reviewed_conflicts_path=args.reviewed_conflicts,
                agreement_sample_fraction=args.agreement_sample_fraction,
                seed=args.seed,
                packet_label=args.packet_label,
                output_dir=args.output_dir,
            )
        elif args.command == "combine-cohorts":
            result = combine_cohorts(
                public_input_paths=_named_paths(args.public_input),
                hidden_reference_paths=_named_paths(args.hidden_reference),
                generations_paths=_named_paths(args.generations),
                judge_scores_paths=_named_paths(args.judge_scores),
                reviewed_conflicts_paths=_named_paths(args.reviewed_conflicts),
                output_dir=args.output_dir,
            )
        elif args.command == "human-audit-import":
            result = import_human_audit(
                completed_packets_path=args.completed_packets,
                coordinator_key_path=args.coordinator_key,
                output_dir=args.output_dir,
            )
        elif args.command == "stats":
            result = analyze_results(
                judge_scores_path=args.judge_scores,
                generations_path=args.generations,
                hidden_reference_path=args.hidden_reference,
                reviewed_conflicts_path=args.reviewed_conflicts,
                human_audit_scores_path=args.human_audit_scores,
                human_audit_summary_path=args.human_audit_summary,
                output_dir=args.output_dir,
                expected_items=args.expected_items,
                expected_models=args.expected_models,
                seed=args.seed,
                cohort_label=args.cohort_label,
                claim_status=args.claim_status,
            )
        else:
            raise AssertionError(f"unhandled command: {args.command}")
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({key: str(value) for key, value in result.items()}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
