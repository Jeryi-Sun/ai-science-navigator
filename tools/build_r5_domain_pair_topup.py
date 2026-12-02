#!/usr/bin/env python3
"""Build a blind R5 top-up packet for an under-capacity domain/class cell."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aiproblem_founder.benchmark_agent.r5_domain_pair_topup import (  # noqa: E402
    export_domain_pair_topup,
)
from aiproblem_founder.benchmark_agent.r5_io import read_jsonl  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen-root", type=Path, action="append", required=True)
    parser.add_argument("--retrieval-queue", type=Path, action="append", required=True)
    parser.add_argument("--target-domain", action="append", required=True)
    parser.add_argument("--target-n", type=int, required=True)
    parser.add_argument("--exclude-items", type=Path, action="append", default=[])
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    excluded = {
        str(row.get("item_id") or "").strip()
        for path in args.exclude_items
        for row in read_jsonl(path)
    } - {""}
    result = export_domain_pair_topup(
        screen_roots=args.screen_root,
        retrieval_queue_paths=args.retrieval_queue,
        output_root=args.output_root,
        target_domains=set(args.target_domain),
        target_n=args.target_n,
        exclude_item_ids=excluded,
    )
    print(
        f"selected={result['selected_item_count']} "
        f"eligible={result['eligible_candidate_count']}"
    )


if __name__ == "__main__":
    main()
