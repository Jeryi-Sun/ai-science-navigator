#!/usr/bin/env python3
"""Freeze repaired R5 reassessments after blind review and adjudication."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aiproblem_founder.benchmark_agent.r5_reassessment_freeze import (
    freeze_reassessed_benchmark,
)
from tools.run_r5_reassessment import _inputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-root",
        type=Path,
        default=Path("runs/benchmark/r5_20260716_v1/dataset_rebuild"),
    )
    parser.add_argument(
        "--reassessment-root",
        type=Path,
        default=Path(
            "runs/benchmark/r5_20260716_v1/dataset_rebuild/"
            "dual_solvedness_sufficiency_v3"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "runs/benchmark/r5_20260716_v1/dataset_rebuild/"
            "dual_solvedness_sufficiency_v3/frozen_benchmark_v1"
        ),
    )
    parser.add_argument("--dataset-version", default="r5-repaired-20260717-v1")
    parser.add_argument("--per-class", type=int, default=40)
    parser.add_argument("--min-domains-per-class", type=int, default=4)
    parser.add_argument("--max-e3-token-ratio-delta", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=20260716)
    parser.add_argument("--minimum-scientific-agreement", type=float, default=0.80)
    parser.add_argument("--minimum-maturity-agreement", type=float, default=0.70)
    parser.add_argument("--minimum-enabling-agreement", type=float, default=0.65)
    parser.add_argument("--allow-provisional-machine-labels", action="store_true")
    args = parser.parse_args()
    if (
        args.allow_provisional_machine_labels
        and "provisional" not in args.output_dir.name.casefold()
    ):
        parser.error("provisional machine labels require a provisional output directory")
    _, source_cards, dossiers = _inputs(args.run_root, through_extension=2)
    manifest = freeze_reassessed_benchmark(
        deduplicated_items_path=(
            args.reassessment_root
            / "human_adjudicated_v1/family_dedup/deduplicated_items.jsonl"
        ),
        audit_manifest_path=args.reassessment_root / "human_adjudicated_v1/manifest.json",
        source_card_paths=source_cards,
        dossier_paths=dossiers,
        output_dir=args.output_dir,
        dataset_version=args.dataset_version,
        ordinary_validation_report_path=(
            args.reassessment_root
            / "human_adjudicated_v1/ordinary_validation_report.json"
        ),
        per_class=args.per_class,
        min_domains_per_class=args.min_domains_per_class,
        max_e3_token_ratio_delta=args.max_e3_token_ratio_delta,
        seed=args.seed,
        minimum_scientific_agreement=args.minimum_scientific_agreement,
        minimum_maturity_agreement=args.minimum_maturity_agreement,
        minimum_enabling_agreement=args.minimum_enabling_agreement,
        allow_provisional_machine_labels=args.allow_provisional_machine_labels,
    )
    print(
        f"calibration={manifest['calibration_count']} "
        f"open_method={manifest['open_method_count']} "
        f"solved_controls={manifest['already_solved_control_count']}"
    )


if __name__ == "__main__":
    main()
