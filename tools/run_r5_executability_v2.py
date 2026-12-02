#!/usr/bin/env python3
"""Prepare, import, and analyze readiness-aware RQ5.5 executability-v2 scores."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aiproblem_founder.benchmark_agent.r5_executability_v2 import (  # noqa: E402
    JUDGES,
    analyze_executability_scores,
    import_executability_outputs,
    prepare_executability_packets,
)


def _judge_outputs(values: list[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        judge, separator, path = value.partition("=")
        if not separator or not judge or not path or judge in result:
            raise ValueError("--judge-output must use unique JUDGE=PATH values")
        result[judge] = Path(path)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--public-input", type=Path, required=True)
    prepare.add_argument("--generations", type=Path, required=True)
    prepare.add_argument("--output-dir", type=Path, required=True)
    prepare.add_argument("--expected-item-count", type=int, default=60)

    importer = subparsers.add_parser("import")
    importer.add_argument("--packets-dir", type=Path, required=True)
    importer.add_argument("--hidden-key", type=Path, required=True)
    importer.add_argument(
        "--judge-output",
        action="append",
        required=True,
        help="Exact JUDGE=PATH external output; repeat for both judges.",
    )
    importer.add_argument("--technical-missing", type=Path)
    importer.add_argument("--output-dir", type=Path, required=True)

    stats = subparsers.add_parser("stats")
    stats.add_argument("--scores", type=Path, required=True)
    stats.add_argument("--contamination", type=Path, required=True)
    stats.add_argument("--generations", type=Path, required=True)
    stats.add_argument("--technical-missing", type=Path)
    stats.add_argument("--output-dir", type=Path, required=True)

    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            result = prepare_executability_packets(
                public_input_path=args.public_input,
                generations_path=args.generations,
                output_dir=args.output_dir,
                expected_item_count=args.expected_item_count,
            )
        elif args.command == "import":
            outputs = _judge_outputs(args.judge_output)
            if set(outputs) != set(JUDGES):
                raise ValueError(f"--judge-output must cover {list(JUDGES)}")
            result = import_executability_outputs(
                packets_dir=args.packets_dir,
                hidden_key_path=args.hidden_key,
                judge_output_paths=outputs,
                technical_missing_path=args.technical_missing,
                output_dir=args.output_dir,
            )
        else:
            result = analyze_executability_scores(
                scores_path=args.scores,
                contamination_path=args.contamination,
                generations_path=args.generations,
                technical_missing_path=args.technical_missing,
                output_dir=args.output_dir,
            )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {key: str(value) for key, value in result.items()},
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
