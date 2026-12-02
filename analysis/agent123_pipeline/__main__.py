"""Command-line entry point for Agent1-Agent3 semantic analysis."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .common import AnalysisError
from .pipeline import build_snapshot, validate


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build reproducible Agent1-Agent3 semantic-type reports"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "build"):
        command = subparsers.add_parser(name)
        command.add_argument("--config", required=True)
        command.add_argument("--project-root")
        command.add_argument(
            "--allow-partial",
            nargs="*",
            choices=("agent2", "agent3"),
            default=[],
        )
        if name == "build":
            command.add_argument("--snapshot-id", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "validate":
            result = validate(
                args.config,
                project_root=args.project_root,
                allow_partial=args.allow_partial,
            )
            print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        else:
            output = build_snapshot(
                args.config,
                snapshot_id=args.snapshot_id,
                project_root=args.project_root,
                allow_partial=args.allow_partial,
            )
            print(str(Path(output).resolve()))
    except AnalysisError as exc:
        print(f"analysis failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
