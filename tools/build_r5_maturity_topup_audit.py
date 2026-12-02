#!/usr/bin/env python3
"""Build a machine-C/D top-up screen for the balanced R5 maturity benchmark."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aiproblem_founder.benchmark_agent.r5_maturity_topup_audit import (
    export_maturity_topup_audit,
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
    parser.add_argument("--machine-class", choices=("C", "D"), default="C")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "runs/benchmark/r5_20260716_v1/dataset_rebuild/"
            "dual_solvedness_sufficiency_v3/maturity_topup_machine_c_v1"
        ),
    )
    parser.add_argument("--seed", type=int, default=20260720)
    args = parser.parse_args()
    _, source_cards, dossiers = _inputs(args.run_root, through_extension=2)
    manifest = export_maturity_topup_audit(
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
        machine_maturity_class=args.machine_class,
        seed=args.seed,
    )
    print(
        f"machine_class={manifest['machine_maturity_class']} "
        f"candidates={manifest['candidate_count']} "
        f"roles={manifest['sample_role_counts']}"
    )


if __name__ == "__main__":
    main()
