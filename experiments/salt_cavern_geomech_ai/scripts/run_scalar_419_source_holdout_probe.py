#!/usr/bin/env python3
"""Run the preregistered source-study holdout probe."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "experiments" / "salt_cavern_geomech_ai" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from salt_cavern_geomech_ai.scalar_419_source_holdout import run_source_holdout_probe


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--materialization-dir", type=Path, required=True)
    parser.add_argument("--source-audit-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[20260741, 20260742, 20260743])
    args = parser.parse_args()
    metrics = run_source_holdout_probe(
        train_csv=args.materialization_dir / "train.csv",
        test_csv=args.materialization_dir / "test.csv",
        source_assignments_csv=args.source_audit_dir / "source_study_assignments.csv",
        out_dir=args.out,
        seeds=args.seeds,
    )
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
