#!/usr/bin/env python3
"""Prepare, import, audit, and analyze the RQ5.5 context-proposal experiment."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aiproblem_founder.benchmark_agent.r5_context_proposal import (  # noqa: E402
    DEFAULT_GENERATORS,
    JUDGES,
    analyze_results,
    freeze_common_generation_support,
    freeze_outputs_for_packet_resume,
    import_generation_outputs,
    import_human_audit,
    import_judge_outputs,
    prepare_generation_packets,
    prepare_human_audit,
    prepare_judge_packets,
)


def _named_paths(values: list[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"expected NAME=PATH: {value!r}")
        name, raw_path = value.split("=", 1)
        if not name or name in result:
            raise ValueError(f"invalid or duplicate name: {name!r}")
        result[name] = Path(raw_path)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    command = sub.add_parser("generation-prepare")
    command.add_argument("--public-input", type=Path, required=True)
    command.add_argument("--output-dir", type=Path, required=True)
    command.add_argument("--model", action="append", default=[])
    command.add_argument("--item-id", action="append")

    command = sub.add_parser("generation-import")
    command.add_argument("--packet", action="append", required=True)
    command.add_argument("--output", action="append", required=True)
    command.add_argument("--output-dir", type=Path, required=True)

    command = sub.add_parser("generation-support-freeze")
    command.add_argument("--packet", action="append", required=True)
    command.add_argument("--output", action="append", required=True)
    command.add_argument("--error", action="append", default=[])
    command.add_argument("--output-dir", type=Path, required=True)

    command = sub.add_parser("judge-prepare")
    command.add_argument("--public-input", type=Path, required=True)
    command.add_argument("--generations", type=Path, required=True)
    command.add_argument("--output-dir", type=Path, required=True)

    command = sub.add_parser("output-resume-freeze")
    command.add_argument("--packet", action="append", required=True)
    command.add_argument("--output", action="append", required=True)
    command.add_argument("--output-dir", type=Path, required=True)

    command = sub.add_parser("judge-import")
    command.add_argument("--packet", action="append", required=True)
    command.add_argument("--output", action="append", required=True)
    command.add_argument("--condition-key", type=Path, required=True)
    command.add_argument("--output-dir", type=Path, required=True)
    command.add_argument("--allow-unverified-provider", action="store_true")

    command = sub.add_parser("human-audit-prepare")
    command.add_argument("--public-input", type=Path, required=True)
    command.add_argument("--hidden-reference", type=Path, required=True)
    command.add_argument("--generations", type=Path, required=True)
    command.add_argument("--judge-scores", type=Path, required=True)
    command.add_argument("--output-dir", type=Path, required=True)
    command.add_argument("--agreement-sample-fraction", type=float, default=0.25)
    command.add_argument("--seed", type=int, default=20260809)
    command.add_argument(
        "--review-mode",
        choices=("independent_blind", "human_verified_llm_drafted"),
        default="independent_blind",
    )

    command = sub.add_parser("human-audit-import")
    command.add_argument("--completed-packets", type=Path, required=True)
    command.add_argument("--coordinator-key", type=Path, required=True)
    command.add_argument("--output-dir", type=Path, required=True)

    command = sub.add_parser("stats")
    command.add_argument("--judge-scores", type=Path, required=True)
    command.add_argument("--generations", type=Path, required=True)
    command.add_argument("--hidden-reference", type=Path, required=True)
    command.add_argument("--human-audit-scores", type=Path)
    command.add_argument("--output-dir", type=Path, required=True)
    command.add_argument("--expected-items", type=int, default=120)
    command.add_argument("--expected-models", type=int, default=6)
    command.add_argument("--seed", type=int, default=20260809)
    command.add_argument("--bootstrap-iterations", type=int, default=10000)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "generation-prepare":
            result = prepare_generation_packets(
                public_input_path=args.public_input,
                output_dir=args.output_dir,
                models=args.model or DEFAULT_GENERATORS,
                item_ids=args.item_id,
            )
        elif args.command == "generation-import":
            result = import_generation_outputs(
                packet_paths=_named_paths(args.packet),
                output_paths=_named_paths(args.output),
                output_dir=args.output_dir,
            )
        elif args.command == "generation-support-freeze":
            result = freeze_common_generation_support(
                packet_paths=_named_paths(args.packet),
                output_paths=_named_paths(args.output),
                error_paths=_named_paths(args.error) if args.error else None,
                output_dir=args.output_dir,
            )
        elif args.command == "output-resume-freeze":
            result = freeze_outputs_for_packet_resume(
                packet_paths=_named_paths(args.packet),
                output_paths=_named_paths(args.output),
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
        elif args.command == "human-audit-prepare":
            result = prepare_human_audit(
                public_input_path=args.public_input,
                hidden_reference_path=args.hidden_reference,
                generations_path=args.generations,
                judge_scores_path=args.judge_scores,
                output_dir=args.output_dir,
                agreement_sample_fraction=args.agreement_sample_fraction,
                seed=args.seed,
                review_mode=args.review_mode,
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
                human_audit_scores_path=args.human_audit_scores,
                output_dir=args.output_dir,
                expected_items=args.expected_items,
                expected_models=args.expected_models,
                seed=args.seed,
                bootstrap_iterations=args.bootstrap_iterations,
            )
        else:
            raise AssertionError(args.command)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
