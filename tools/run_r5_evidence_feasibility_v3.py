#!/usr/bin/env python3
"""Prepare, import, and analyze RQ5.5 evidence-feasibility v3 reviews."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aiproblem_founder.benchmark_agent.r5_evidence_feasibility_v3 import (  # noqa: E402
    JUDGES,
    analyze_feasibility_scores,
    import_feasibility_outputs,
    prepare_feasibility_packets,
)


def _named_paths(values: list[str], expected: tuple[str, ...]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        name, separator, path = value.partition("=")
        if not separator or name not in expected or name in result or not path:
            raise ValueError(f"invalid named path: {value!r}")
        result[name] = Path(path)
    if set(result) != set(expected):
        raise ValueError(f"named paths must cover: {', '.join(expected)}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--public-input", type=Path, required=True)
    prepare.add_argument("--generations", type=Path, required=True)
    prepare.add_argument("--output-dir", type=Path, required=True)
    prepare.add_argument("--model", action="append", required=True)
    prepare.add_argument("--expected-item-count", type=int, required=True)

    import_scores = subparsers.add_parser("import")
    import_scores.add_argument("--packets-dir", type=Path, required=True)
    import_scores.add_argument("--hidden-key", type=Path, required=True)
    import_scores.add_argument("--judge-output", action="append", required=True)
    import_scores.add_argument("--output-dir", type=Path, required=True)

    stats = subparsers.add_parser("stats")
    stats.add_argument("--scores", type=Path, required=True)
    stats.add_argument("--output-dir", type=Path, required=True)
    stats.add_argument("--model", action="append", required=True)
    stats.add_argument("--expected-item-count", type=int, required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "prepare":
        result = prepare_feasibility_packets(
            public_input_path=args.public_input,
            generations_path=args.generations,
            output_dir=args.output_dir,
            models=args.model,
            expected_item_count=args.expected_item_count,
        )
    elif args.command == "import":
        result = import_feasibility_outputs(
            packets_dir=args.packets_dir,
            hidden_key_path=args.hidden_key,
            judge_output_paths=_named_paths(args.judge_output, JUDGES),
            output_dir=args.output_dir,
        )
    else:
        result = analyze_feasibility_scores(
            scores_path=args.scores,
            output_dir=args.output_dir,
            models=args.model,
            expected_item_count=args.expected_item_count,
        )
    print(json.dumps(result, ensure_ascii=False, default=str, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
