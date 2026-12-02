#!/usr/bin/env python3
"""Build the blind packet for all joint old-plus-extension duplicate pairs."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aiproblem_founder.benchmark_agent.r5_cross_duplicate_audit import (  # noqa: E402
    export_cross_duplicate_audit,
)


DEFAULT_ROOT = Path(
    "runs/benchmark/r5_20260716_v1/dataset_rebuild/"
    "dual_solvedness_sufficiency_v3/extension_003_reassessment_v1/"
    "cross_family_dedup"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cross-dedup-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_ROOT.parent / "cross_family_duplicate_audit_packets",
    )
    parser.add_argument("--seed", type=int, default=20260723)
    args = parser.parse_args()
    result = export_cross_duplicate_audit(
        reassessments_path=args.cross_dedup_root / "combined_reassessments.jsonl",
        duplicate_candidates_path=(
            args.cross_dedup_root / "duplicate_candidate_audit.jsonl"
        ),
        output_dir=args.output_dir,
        seed=args.seed,
    )
    print(
        f"joint_items={result['joint_item_count']} "
        f"duplicate_pairs={result['duplicate_pair_audit_n']}"
    )


if __name__ == "__main__":
    main()
