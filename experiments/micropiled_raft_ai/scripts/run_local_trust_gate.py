#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from micropiled_raft_ai.local_trust_runner import run_local_trust_gate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run frozen local-trust gate.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--fold-manifest", type=Path, required=True)
    parser.add_argument("--data-manifest", type=Path, required=True)
    parser.add_argument("--base-run-root", type=Path, required=True)
    parser.add_argument("--protocol", choices=("repeated", "source_holdout"), required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--thread-count", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_local_trust_gate(
        dataset_path=args.dataset,
        fold_manifest_path=args.fold_manifest,
        data_manifest_path=args.data_manifest,
        base_run_root=args.base_run_root,
        protocol=args.protocol,
        output_root=args.output_root,
        seed=args.seed,
        thread_count=args.thread_count,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
