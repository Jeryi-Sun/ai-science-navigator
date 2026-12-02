#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from micropiled_raft_ai.runner import run_corrected_baselines


DEFAULT_MODELS = [
    "epr_moga",
    "ridge",
    "elastic_net",
    "gradient_boosting",
    "hist_gradient_boosting",
    "random_forest",
    "extra_trees",
    "svr_rbf",
    "knn",
    "gpr",
    "xgboost",
    "lightgbm",
    "catboost",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run corrected grouped baselines.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--fold-manifest", type=Path, required=True)
    parser.add_argument("--data-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260716)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_corrected_baselines(
        dataset_path=args.dataset,
        fold_manifest_path=args.fold_manifest,
        data_manifest_path=args.data_manifest,
        output_root=args.output_root,
        seed=args.seed,
        model_names=args.models,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
