#!/usr/bin/env python3
"""Build the targeted enabling-evidence retrieval queue for extension_003."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aiproblem_founder.benchmark_agent.r5_enabling_enrichment import (  # noqa: E402
    export_enabling_enrichment_queue,
)


BASE = Path(
    "runs/benchmark/r5_20260716_v1/dataset_rebuild/dual_solvedness_sufficiency_v3"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--screen-packet-dir",
        type=Path,
        default=BASE / "extension_003_candidate_screen_v1/ordinary_stratified",
    )
    parser.add_argument(
        "--cross-deduplicated-items",
        type=Path,
        default=(
            BASE
            / "extension_003_reassessment_v1/cross_family_dedup/"
            "deduplicated_items.jsonl"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BASE / "extension_003_enabling_enrichment_v1",
    )
    parser.add_argument("--target-n", type=int, default=40)
    parser.add_argument("--start-rank", type=int, default=1)
    args = parser.parse_args()
    result = export_enabling_enrichment_queue(
        screen_packet_dir=args.screen_packet_dir,
        cross_deduplicated_items_path=args.cross_deduplicated_items,
        output_dir=args.output_dir,
        target_n=args.target_n,
        start_rank=args.start_rank,
    )
    print(
        f"selected={result['selected_item_count']} "
        f"eligible={result['eligible_retained_candidate_count']}"
    )


if __name__ == "__main__":
    main()
