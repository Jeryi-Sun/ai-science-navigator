#!/usr/bin/env python3
"""Add newly confirmed open items to the audited R5 family pool."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aiproblem_founder.benchmark_agent.r5_final_pool_extension import (  # noqa: E402
    export_final_pool_extension,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-deduplicated", type=Path, required=True)
    parser.add_argument("--confirmed-open", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--semantic-threshold", type=float, default=0.82)
    args = parser.parse_args()
    result = export_final_pool_extension(
        base_deduplicated_path=args.base_deduplicated,
        confirmed_open_paths=args.confirmed_open,
        output_dir=args.output_dir,
        semantic_threshold=args.semantic_threshold,
    )
    print(
        f"new={result['new_item_count']} "
        f"candidate_pairs={result['new_candidate_pair_count']} "
        f"audit_pending={result['family_audit_pending']}"
    )


if __name__ == "__main__":
    main()
