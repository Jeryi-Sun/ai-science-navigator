#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from micropiled_raft_ai.external_field_runner import run_external_field_validation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run untouched Han-Ye field validation.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--fold-manifest", type=Path, required=True)
    parser.add_argument("--data-manifest", type=Path, required=True)
    parser.add_argument("--field-curve", type=Path, required=True)
    parser.add_argument("--field-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--thread-count", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_external_field_validation(
        dataset_path=args.dataset,
        fold_manifest_path=args.fold_manifest,
        data_manifest_path=args.data_manifest,
        field_curve_path=args.field_curve,
        field_manifest_path=args.field_manifest,
        output_root=args.output_root,
        seeds=[20260716, 20260717, 20260718, 20260719, 20260720],
        thread_count=args.thread_count,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
