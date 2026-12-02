#!/usr/bin/env python3
"""Time one nested-CV HOA optimizer task without producing claim artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold


REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "experiments" / "salt_cavern_geomech_ai" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from salt_cavern_geomech_ai.scalar_419_benchmark import FEATURE_NAMES, TARGET_NAMES, assign_neighbor_component_groups
from salt_cavern_geomech_ai.scalar_419_exact_hoa import BASE_MODELS, _run_optimizer_task


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--materialization-dir", type=Path, required=True)
    parser.add_argument("--model", choices=BASE_MODELS, required=True)
    parser.add_argument("--target", choices=TARGET_NAMES, default=TARGET_NAMES[0])
    parser.add_argument("--seed", type=int, default=20260741)
    parser.add_argument("--outer-fold", type=int, default=0)
    parser.add_argument("--inner-splits", type=int, default=5)
    parser.add_argument("--population", type=int, default=120)
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows = _read(args.materialization_dir / "train.csv") + _read(args.materialization_dir / "test.csv")
    x = np.asarray([[float(row[name]) for name in FEATURE_NAMES] for row in rows], dtype=float)
    y = np.asarray([float(row[args.target]) for row in rows], dtype=float)
    groups = np.asarray(assign_neighbor_component_groups(rows), dtype=int)
    folds = list(GroupKFold(n_splits=5).split(x, groups=groups))
    train_index, _ = folds[args.outer_fold]
    task = {
        "task_id": f"timing_fold{args.outer_fold}_{args.target}_{args.model}",
        "seed": args.seed,
        "fold": args.outer_fold,
        "target": args.target,
        "model_name": args.model,
        "x_train": x[train_index],
        "y_train": y[train_index],
        "groups_train": groups[train_index],
        "inner_splits": args.inner_splits,
        "population": args.population,
        "iterations": args.iterations,
    }
    started = time.monotonic()
    result = _run_optimizer_task(task)
    elapsed = time.monotonic() - started
    payload = {
        "status": "timing_only_nonclaim",
        "elapsed_seconds": elapsed,
        "seconds_per_objective_call": elapsed / result["objective_calls"],
        "projected_seconds_at_120x200_without_additional_cache_effects": elapsed
        * (120 * 201)
        / result["objective_calls"],
        "result": result,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


if __name__ == "__main__":
    main()
