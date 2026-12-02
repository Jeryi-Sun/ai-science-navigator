#!/usr/bin/env python3
"""Run strong external scalar architectures on the public 419-case benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "experiments" / "salt_cavern_geomech_ai" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from salt_cavern_geomech_ai.scalar_419_baseline_reproduction import reproduce_scalar_419_baselines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--materialization-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[20260741, 20260742, 20260743])
    parser.add_argument("--outer-splits", type=int, default=5)
    parser.add_argument("--inner-splits", type=int, default=3)
    args = parser.parse_args()
    metrics = reproduce_scalar_419_baselines(
        train_csv=args.materialization_dir / "train.csv",
        test_csv=args.materialization_dir / "test.csv",
        leakage_audit_json=args.materialization_dir / "leakage_audit.json",
        out_dir=args.out,
        seeds=args.seeds,
        outer_splits=args.outer_splits,
        inner_splits=args.inner_splits,
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

