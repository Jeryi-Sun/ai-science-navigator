#!/usr/bin/env python3
"""Prepare resumable R5 packet shards or merge completed shard outputs."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aiproblem_founder.benchmark_agent.r5_packet_shards import (  # noqa: E402
    merge_packet_output_shards,
    prepare_packet_output_shards,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    command = sub.add_parser("prepare")
    command.add_argument("--packets", type=Path, required=True)
    command.add_argument("--existing-outputs", type=Path, required=True)
    command.add_argument("--shard-count", type=int, required=True)
    command.add_argument("--output-dir", type=Path, required=True)
    command = sub.add_parser("merge")
    command.add_argument("--packets", type=Path, required=True)
    command.add_argument("--output", type=Path, action="append", required=True)
    command.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare_packet_output_shards(
            packets_path=args.packets,
            existing_outputs_path=args.existing_outputs,
            shard_count=args.shard_count,
            output_dir=args.output_dir,
        )
    else:
        result = merge_packet_output_shards(
            packets_path=args.packets,
            output_paths=args.output,
            output_dir=args.output_dir,
        )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
