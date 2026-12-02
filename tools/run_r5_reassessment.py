#!/usr/bin/env python3
"""Run the repaired R5 dual-solvedness, sufficiency, dedup, and role aggregation."""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aiproblem_founder.benchmark_agent.r5_family_dedup import (
    run_family_deduplication,
)
from aiproblem_founder.benchmark_agent.r5_reassessment import (
    aggregate_reassessment_by_role,
    merge_reassessment_shards,
    run_reassessment,
)
from aiproblem_founder.benchmark_agent.r5_reassessment_audit import (
    export_reassessment_audit_packets,
)
from aiproblem_founder.benchmark_agent.r5_reassessment_acceptance import (
    build_reassessment_acceptance_report,
)
from aiproblem_founder.shared.settings import ApiSettings


_EXTENSION_TRANCHES = {1: 7, 2: 8}


def _campaign_dirs(run_root: Path, *, through_extension: int) -> list[Path]:
    if through_extension not in _EXTENSION_TRANCHES:
        raise ValueError(f"unsupported extension round: {through_extension}")
    directories = [
        run_root / f"formal_tranche_{tranche:03d}" for tranche in range(1, 12)
    ]
    for round_number in range(1, through_extension + 1):
        extension_root = run_root / f"pre_evidence_extension_{round_number:03d}"
        directories.extend(
            extension_root / f"tranche_{tranche:03d}"
            for tranche in range(1, _EXTENSION_TRANCHES[round_number] + 1)
        )
    return directories


def _inputs(
    run_root: Path, *, through_extension: int
) -> tuple[Path, list[Path], list[Path]]:
    campaign_dirs = _campaign_dirs(run_root, through_extension=through_extension)
    source_cards = [path / "merged" / "source_cards.jsonl" for path in campaign_dirs]
    dossiers = [path / "dossiers" / "dossiers.jsonl" for path in campaign_dirs]
    queue = (
        run_root
        / f"pre_evidence_extension_{through_extension:03d}"
        / "combined_evidence_queue.jsonl"
    )
    missing = [
        str(path) for path in [queue, *source_cards, *dossiers] if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"R5 reassessment inputs are incomplete ({len(missing)} missing): {missing[:8]}"
        )
    return queue, source_cards, dossiers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-root",
        type=Path,
        default=Path("runs/benchmark/r5_20260716_v1/dataset_rebuild"),
    )
    parser.add_argument("--through-extension", type=int, choices=(1, 2), default=2)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(
            "runs/benchmark/r5_20260716_v1/dataset_rebuild/"
            "dual_solvedness_sufficiency_v3"
        ),
    )
    parser.add_argument(
        "--stage",
        action="append",
        choices=("assess", "merge", "dedup", "aggregate", "audit", "acceptance"),
        help="Repeat to run selected stages; default runs all stages.",
    )
    parser.add_argument("--model", default="M04")
    parser.add_argument(
        "--endpoint",
        default=os.environ.get("AIPROBLEM_OPENROUTER_ENDPOINT"), required=not os.environ.get("AIPROBLEM_OPENROUTER_ENDPOINT"),
    )
    parser.add_argument("--max-workers", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=1)
    parser.add_argument("--end-index", type=int, default=None)
    parser.add_argument(
        "--assessment-shard-dir",
        action="append",
        type=Path,
        help="Assessment directory to merge; repeat for each mutually exclusive shard.",
    )
    parser.add_argument("--semantic-threshold", type=float, default=0.82)
    parser.add_argument("--nearest-neighbors", type=int, default=12)
    parser.add_argument("--merge-confidence", type=float, default=0.80)
    parser.add_argument("--ordinary-audit-n", type=int, default=80)
    args = parser.parse_args()

    queue, source_cards, dossiers = _inputs(
        args.run_root, through_extension=args.through_extension
    )
    stages = args.stage or [
        "assess",
        "dedup",
        "aggregate",
        "audit",
        "acceptance",
    ]
    settings = replace(
        ApiSettings.from_env(),
        openrouter_endpoint=args.endpoint,
        openrouter_model=args.model,
        openrouter_review_model=args.model,
        judge_max_tokens=3000,
        llm_timeout_seconds=300.0,
        retries=2,
    )
    assessment_dir = args.output_root / "assessment"
    dedup_dir = args.output_root / "family_dedup"
    aggregate_dir = args.output_root / "role_aggregation"
    if "assess" in stages:
        manifest = run_reassessment(
            queue_path=queue,
            source_card_paths=source_cards,
            dossier_paths=dossiers,
            output_dir=assessment_dir,
            model=args.model,
            settings=settings,
            max_workers=args.max_workers,
            limit=args.limit,
            start_index=args.start_index,
            end_index=args.end_index,
        )
        print(f"assessment_items={manifest['item_count']}")
    if "merge" in stages:
        if not args.assessment_shard_dir:
            parser.error("--stage merge requires repeated --assessment-shard-dir")
        manifest = merge_reassessment_shards(
            queue_path=queue,
            shard_dirs=args.assessment_shard_dir,
            output_dir=assessment_dir,
        )
        print(
            f"merged_assessment_items={manifest['item_count']} "
            f"shards={manifest['shard_count']}"
        )
    if "dedup" in stages:
        manifest = run_family_deduplication(
            reassessments_path=assessment_dir / "reassessments.jsonl",
            output_dir=dedup_dir,
            model=args.model,
            settings=settings,
            semantic_threshold=args.semantic_threshold,
            nearest_neighbors=args.nearest_neighbors,
            merge_confidence=args.merge_confidence,
            max_workers=args.max_workers,
        )
        print(
            f"dedup_retained={manifest['retained_item_count']} "
            f"merged={manifest['merged_duplicate_item_count']} "
            f"candidate_pairs={manifest['candidate_pair_count']}"
        )
    if "aggregate" in stages:
        manifest = aggregate_reassessment_by_role(
            reassessments_path=dedup_dir / "deduplicated_items.jsonl",
            output_dir=aggregate_dir,
        )
        print(
            f"prevalence={manifest['role_counts']['prevalence']} "
            f"enrichment={manifest['role_counts']['enrichment']}"
        )
    if "audit" in stages:
        manifest = export_reassessment_audit_packets(
            reassessments_path=assessment_dir / "reassessments.jsonl",
            duplicate_candidates_path=(
                dedup_dir / "duplicate_candidate_audit.jsonl"
            ),
            source_card_paths=source_cards,
            dossier_paths=dossiers,
            output_dir=args.output_root / "human_audit",
            ordinary_n=args.ordinary_audit_n,
        )
        print(
            f"breakthrough_audit={manifest['breakthrough_audit_n']} "
            f"duplicate_audit={manifest['duplicate_pair_audit_n']} "
            f"ordinary_audit={manifest['ordinary_stratified_audit_n']}"
        )
    if "acceptance" in stages:
        extension2_cards = source_cards[-_EXTENSION_TRANCHES[2] :]
        report = build_reassessment_acceptance_report(
            reassessments_path=assessment_dir / "reassessments.jsonl",
            dedup_dir=dedup_dir,
            aggregate_dir=aggregate_dir,
            audit_dir=args.output_root / "human_audit",
            extension2_source_card_paths=extension2_cards,
            output_path=args.output_root / "acceptance_report.json",
        )
        print(f"machine_acceptance_pass={report['machine_acceptance_pass']}")


if __name__ == "__main__":
    main()
