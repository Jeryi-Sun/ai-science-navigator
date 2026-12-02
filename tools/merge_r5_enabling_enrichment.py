#!/usr/bin/env python3
"""Validate targeted retrieval and build the enriched blind candidate screen."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aiproblem_founder.benchmark_agent.r5_enabling_enrichment import (  # noqa: E402
    merge_enabling_retrieval,
)
from aiproblem_founder.benchmark_agent.r5_io import R5DataError  # noqa: E402


DEFAULT_ROOT = Path(
    "runs/benchmark/r5_20260716_v1/dataset_rebuild/"
    "dual_solvedness_sufficiency_v3/extension_003_enabling_enrichment_v1"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--retrieval-output", type=Path, action="append")
    parser.add_argument("--seed", type=int, default=20260724)
    args = parser.parse_args()
    outputs = args.retrieval_output or sorted(
        args.root.glob("shard_*/retrieval_output.jsonl")
    )
    if not outputs:
        raise R5DataError("no retrieval outputs were supplied or discovered")
    result = merge_enabling_retrieval(
        queue_path=args.root / "retrieval_queue.jsonl",
        retrieval_output_paths=outputs,
        output_dir=args.root / "merged",
        seed=args.seed,
    )
    print(
        f"items={result['item_count']} new_sources={result['new_source_count']} "
        f"statuses={result['retrieval_status_counts']}"
    )


if __name__ == "__main__":
    main()
