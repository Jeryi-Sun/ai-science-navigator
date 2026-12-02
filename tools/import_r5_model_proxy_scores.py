#!/usr/bin/env python3
"""Prepare blind R5 score packets or import complete model-proxy score panels."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aiproblem_founder.benchmark_agent.r5_io import R5DataError
from aiproblem_founder.benchmark_agent.r5_model_proxy_scores import (
    import_model_proxy_scores,
    prepare_model_proxy_score_packets,
)


def _judge_outputs(values: list[str]) -> dict[str, list[Path]]:
    result: dict[str, list[Path]] = {}
    for value in values:
        judge, separator, path = value.partition("=")
        if not separator or not judge.strip() or not path.strip():
            raise R5DataError("--judge-output must use MODEL=PATH")
        result.setdefault(judge.strip(), []).append(Path(path))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--generations", type=Path, required=True)
    prepare.add_argument("--dataset", type=Path, required=True)
    prepare.add_argument("--output-dir", type=Path, required=True)
    prepare.add_argument("--shard-count", type=int, default=12)

    ingest = subparsers.add_parser("import")
    ingest.add_argument("--generations", type=Path, required=True)
    ingest.add_argument("--dataset", type=Path, required=True)
    ingest.add_argument("--packets", type=Path, required=True)
    ingest.add_argument("--judge-output", action="append", required=True)
    ingest.add_argument("--source-protocol", type=Path)
    ingest.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.mode == "prepare":
        manifest = prepare_model_proxy_score_packets(
            generations_path=args.generations,
            dataset_path=args.dataset,
            output_dir=args.output_dir,
            shard_count=args.shard_count,
        )
        print(f"packets={manifest['packet_count']} shards={manifest['shard_count']}")
        return
    manifest = import_model_proxy_scores(
        generations_path=args.generations,
        dataset_path=args.dataset,
        packets_path=args.packets,
        judge_outputs=_judge_outputs(args.judge_output),
        output_dir=args.output_dir,
        source_protocol_path=args.source_protocol,
    )
    print(
        f"generations={manifest['generation_count']} "
        f"scores={manifest['completed_score_count']} judges={manifest['judges']}"
    )


if __name__ == "__main__":
    main()
