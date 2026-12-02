#!/usr/bin/env python3
"""Build the extension-003 blind high-recall A/B candidate review packet."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aiproblem_founder.benchmark_agent.r5_extension_candidate_audit import (  # noqa: E402
    export_extension_candidate_audit,
)
from tools.run_r5_extension3_reassessment import (  # noqa: E402
    DEFAULT_RUN_ROOT,
    DEFAULT_SOURCE_ROOT,
    extension3_inputs,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument(
        "--reassessment-root",
        type=Path,
        default=(
            DEFAULT_RUN_ROOT
            / "dual_solvedness_sufficiency_v3"
            / "extension_003_reassessment_v1"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            DEFAULT_RUN_ROOT
            / "dual_solvedness_sufficiency_v3"
            / "extension_003_candidate_screen_v1"
        ),
    )
    parser.add_argument("--exclude-near-b", action="store_true")
    parser.add_argument(
        "--eligibility-overrides",
        type=Path,
        default=(
            DEFAULT_SOURCE_ROOT
            / "ab_extension_003"
            / "tranche_004"
            / "model_audit_resolution.jsonl"
        ),
    )
    parser.add_argument("--seed", type=int, default=20260722)
    args = parser.parse_args()

    _, source_cards, dossiers = extension3_inputs(
        run_root=args.run_root, source_root=args.source_root
    )
    manifest = export_extension_candidate_audit(
        deduplicated_items_path=(
            args.reassessment_root / "family_dedup" / "deduplicated_items.jsonl"
        ),
        source_card_paths=source_cards,
        dossier_paths=dossiers,
        output_dir=args.output_dir,
        eligibility_overrides_path=args.eligibility_overrides,
        include_near_b=not args.exclude_near_b,
        seed=args.seed,
    )
    print(
        f"extension3_candidates={manifest['candidate_count']} "
        f"machine_classes={manifest['machine_class_counts']}"
    )


if __name__ == "__main__":
    main()
