#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from micropiled_raft_ai.nature_claim_assessment import assess_nature_claim


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Assess the immutable grouped and external evidence package."
    )
    parser.add_argument("--aggregate-root", type=Path, required=True)
    parser.add_argument("--external-root", type=Path, required=True)
    parser.add_argument("--figure-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = assess_nature_claim(
        aggregate_root=args.aggregate_root,
        external_root=args.external_root,
        figure_root=args.figure_root,
        output_root=args.output_root,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
