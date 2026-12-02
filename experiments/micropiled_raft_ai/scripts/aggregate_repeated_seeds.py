#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from micropiled_raft_ai.repeated_aggregate import aggregate_repeated_seeds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate five frozen repeated seeds.")
    parser.add_argument("--run-root", type=Path, action="append", required=True)
    parser.add_argument("--seed", type=int, action="append", required=True)
    parser.add_argument("--source-holdout-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=200_000)
    parser.add_argument("--sign-flip-replicates", type=int, default=200_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = aggregate_repeated_seeds(
        run_roots=args.run_root,
        seeds=args.seed,
        source_holdout_root=args.source_holdout_root,
        output_root=args.output_root,
        bootstrap_replicates=args.bootstrap_replicates,
        sign_flip_replicates=args.sign_flip_replicates,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
