#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from micropiled_raft_ai.local_trust_aggregate import aggregate_local_trust


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate five local-trust seeds.")
    parser.add_argument("--run-root", type=Path, action="append", required=True)
    parser.add_argument("--seed", type=int, action="append", required=True)
    parser.add_argument("--source-holdout-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = aggregate_local_trust(
        run_roots=args.run_root,
        seeds=args.seed,
        source_holdout_root=args.source_holdout_root,
        output_root=args.output_root,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
