#!/usr/bin/env python3
"""Run the leakage-safe scalar-419 physics ExtraTrees candidate and ablations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "experiments" / "salt_cavern_geomech_ai" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from salt_cavern_geomech_ai.scalar_419_candidate import run_scalar_419_candidate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--materialization-dir", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[20260741, 20260742, 20260743])
    parser.add_argument("--outer-splits", type=int, default=5)
    args = parser.parse_args()
    metrics = run_scalar_419_candidate(
        train_csv=args.materialization_dir / "train.csv",
        test_csv=args.materialization_dir / "test.csv",
        baseline_predictions_csv=args.baseline_dir / "predictions.csv",
        baseline_metrics_json=args.baseline_dir / "metrics.json",
        out_dir=args.out,
        seeds=args.seeds,
        outer_splits=args.outer_splits,
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
