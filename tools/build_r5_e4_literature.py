#!/usr/bin/env python3
"""Build E4 literature packets for the frozen repaired R5 benchmark."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aiproblem_founder.benchmark_agent.r5_e4_literature import (
    build_e4_literature_packets,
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
        "--dataset",
        type=Path,
        default=Path(
            "runs/benchmark/r5_20260716_v1/dataset_rebuild/"
            "dual_solvedness_sufficiency_v3/frozen_benchmark_v1/"
            "calibration_public_input.jsonl"
        ),
    )
    parser.add_argument(
        "--source-protocol",
        type=Path,
        default=Path("papers/Result/R5-method-proposal/source_protocol.yaml"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "runs/benchmark/r5_20260716_v1/dataset_rebuild/"
            "dual_solvedness_sufficiency_v3/frozen_benchmark_v1/e4"
        ),
    )
    parser.add_argument("--evidence-cutoff-year", type=int, default=2026)
    args = parser.parse_args()
    _, source_cards, _ = _inputs(args.run_root, through_extension=2)
    manifest = build_e4_literature_packets(
        dataset_path=args.dataset,
        source_card_paths=source_cards,
        source_protocol_path=args.source_protocol,
        output_dir=args.output_dir,
        evidence_cutoff_year=args.evidence_cutoff_year,
    )
    print(
        f"e4_items={manifest['item_count']} "
        f"frozen_sources={manifest['source_count']}"
    )


if __name__ == "__main__":
    main()
