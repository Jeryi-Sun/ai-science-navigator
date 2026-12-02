#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from micropiled_raft_ai.source_holdout_runner import run_source_holdout


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run leave-one-source-out gate.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--fold-manifest", type=Path, required=True)
    parser.add_argument("--data-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260716)
    parser.add_argument("--thread-count", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_source_holdout(
        dataset_path=args.dataset,
        fold_manifest_path=args.fold_manifest,
        data_manifest_path=args.data_manifest,
        output_root=args.output_root,
        seed=args.seed,
        thread_count=args.thread_count,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
