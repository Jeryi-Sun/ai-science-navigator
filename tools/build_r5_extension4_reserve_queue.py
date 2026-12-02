#!/usr/bin/env python3
"""Freeze a prior-disjoint extension_004 retrieval queue from audited reserves."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aiproblem_founder.benchmark_agent.r5_extension4_reserve import (  # noqa: E402
    export_extension4_reserve_queue,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reserve", type=Path, required=True)
    parser.add_argument("--prior-cross-deduplicated", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target-n", type=int, default=60)
    parser.add_argument("--start-rank", type=int, default=1)
    args = parser.parse_args()
    result = export_extension4_reserve_queue(
        reserve_path=args.reserve,
        prior_cross_deduplicated_path=args.prior_cross_deduplicated,
        output_dir=args.output_dir,
        target_n=args.target_n,
        start_rank=args.start_rank,
    )
    print(
        f"selected={result['selected_count']} eligible={result['eligible_count']} "
        f"excluded={result['exclusion_counts']}"
    )


if __name__ == "__main__":
    main()
