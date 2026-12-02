#!/usr/bin/env python3
"""Run the exact released HOA budget under the frozen grouped protocol."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "experiments" / "salt_cavern_geomech_ai" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from salt_cavern_geomech_ai.scalar_419_exact_hoa import reproduce_exact_hoa_grouped


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--materialization-dir", type=Path, required=True)
    parser.add_argument("--candidate-run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[20260741, 20260742, 20260743])
    parser.add_argument("--outer-splits", type=int, default=5)
    parser.add_argument("--inner-splits", type=int, default=5)
    parser.add_argument("--population", type=int, default=120)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--task-retries", type=int, default=1)
    args = parser.parse_args()
    metrics = reproduce_exact_hoa_grouped(
        train_csv=args.materialization_dir / "train.csv",
        test_csv=args.materialization_dir / "test.csv",
        candidate_predictions_csv=args.candidate_run_dir / "predictions.csv",
        candidate_metrics_json=args.candidate_run_dir / "metrics.json",
        out_dir=args.out,
        seeds=args.seeds,
        outer_splits=args.outer_splits,
        inner_splits=args.inner_splits,
        population=args.population,
        iterations=args.iterations,
        workers=args.workers,
        task_retries=args.task_retries,
    )
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
