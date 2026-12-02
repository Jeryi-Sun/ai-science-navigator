#!/usr/bin/env python3
"""Freeze the R5 maturity benchmark from independent-review final labels."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aiproblem_founder.benchmark_agent.r5_human_review_freeze import (
    assemble_human_reviewed_maturity_inputs,
    freeze_human_reviewed_maturity_benchmark,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(
        "runs/benchmark/r5_20260716_v1/dataset_rebuild/"
        "dual_solvedness_sufficiency_v3"
    )
    parser.add_argument("--reassessment-root", type=Path, default=root)
    parser.add_argument(
        "--prevalence-final-items",
        type=Path,
        default=root
        / "prevalence_human_audit_v1/prevalence_results/prevalence_final_items.jsonl",
    )
    parser.add_argument("--confirmed-open", action="append", type=Path, required=True)
    parser.add_argument("--question-leakage-labels", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument(
        "--staging-dir", type=Path, default=root / "human_review_freeze_staging_v1"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=root / "frozen_human_benchmark_v1"
    )
    parser.add_argument("--dataset-version", default="r5-human-reviewed-20260718-v1")
    parser.add_argument("--per-class", type=int, default=40)
    parser.add_argument("--prevalence-sample-size", type=int, default=383)
    parser.add_argument("--min-domains-per-class", type=int, default=4)
    parser.add_argument("--max-e3-token-ratio-delta", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=20260716)
    args = parser.parse_args()
    deduplicated_items = (
        args.reassessment_root
        / "human_adjudicated_v1/family_dedup/deduplicated_items.jsonl"
    )
    if args.prepare_only:
        manifest = assemble_human_reviewed_maturity_inputs(
            deduplicated_items_path=deduplicated_items,
            prevalence_final_items_path=args.prevalence_final_items,
            confirmed_open_candidate_paths=args.confirmed_open,
            output_dir=args.staging_dir,
        )
        print(
            f"prepared={manifest['reviewed_item_count']} "
            "question_leakage_review=pending"
        )
        return
    if args.question_leakage_labels is None:
        parser.error(
            "--question-leakage-labels is required unless --prepare-only is used"
        )
    manifest = freeze_human_reviewed_maturity_benchmark(
        deduplicated_items_path=deduplicated_items,
        prevalence_final_items_path=args.prevalence_final_items,
        confirmed_open_candidate_paths=args.confirmed_open,
        question_leakage_labels_path=args.question_leakage_labels,
        staging_dir=args.staging_dir,
        output_dir=args.output_dir,
        dataset_version=args.dataset_version,
        per_class=args.per_class,
        prevalence_sample_size=args.prevalence_sample_size,
        min_domains_per_class=args.min_domains_per_class,
        max_e3_token_ratio_delta=args.max_e3_token_ratio_delta,
        seed=args.seed,
    )
    print(
        f"balanced={manifest['balanced_count']} "
        f"classes={manifest['balanced_class_counts']} "
        f"prevalence={manifest['prevalence_sample_count']}"
    )


if __name__ == "__main__":
    main()
