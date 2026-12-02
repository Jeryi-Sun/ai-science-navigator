#!/usr/bin/env python3
"""Build the blind audit for the retained R5 probability sample."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aiproblem_founder.benchmark_agent.r5_prevalence_audit import (
    export_prevalence_audit,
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
            "dual_solvedness_sufficiency_v3/prevalence_human_audit_v1"
        ),
    )
    parser.add_argument("--seed", type=int, default=20260719)
    args = parser.parse_args()
    _, source_cards, dossiers = _inputs(args.run_root, through_extension=2)
    manifest = export_prevalence_audit(
        deduplicated_items_path=(
            args.reassessment_root
            / "human_adjudicated_v1/family_dedup/deduplicated_items.jsonl"
        ),
        adjudication_manifest_path=(
            args.reassessment_root / "human_adjudicated_v1/manifest.json"
        ),
        source_card_paths=source_cards,
        dossier_paths=dossiers,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    print(
        f"prevalence={manifest['prevalence_item_count']} "
        f"enrichment={manifest['enrichment_item_count']}"
    )


if __name__ == "__main__":
    main()
