#!/usr/bin/env python3
"""Run extension-003 dual-solvedness, sufficiency, dedup, and audit stages."""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aiproblem_founder.benchmark_agent.r5_family_dedup import (  # noqa: E402
    run_family_deduplication,
)
from aiproblem_founder.benchmark_agent.r5_io import (  # noqa: E402
    R5DataError,
    artifact_manifest,
    read_jsonl,
    write_json,
    write_jsonl,
)
from aiproblem_founder.benchmark_agent.r5_reassessment import (  # noqa: E402
    REASSESSMENT_VERSION,
    merge_reassessment_shards,
    run_reassessment,
)
from aiproblem_founder.benchmark_agent.r5_schema import normalize_space  # noqa: E402
from aiproblem_founder.benchmark_agent.r5_reassessment_audit import (  # noqa: E402
    export_reassessment_audit_packets,
)
from aiproblem_founder.shared.settings import ApiSettings  # noqa: E402


DEFAULT_RUN_ROOT = Path("runs/benchmark/r5_20260716_v1/dataset_rebuild")
DEFAULT_SOURCE_ROOT = Path("papers/Result/R5-method-proposal/source_cards")
CAMPAIGN_DATASET_DIR = "pre_evidence_extension_003_evidence_priority_v1"
CAMPAIGN_SOURCE_DIR = "ab_extension_003"


def combine_reassessments(
    *, base_path: Path, extension_path: Path, output_dir: Path
) -> Path:
    base_rows = read_jsonl(base_path)
    extension_rows = read_jsonl(extension_path)
    combined = [*base_rows, *extension_rows]
    item_ids = [normalize_space(row.get("item_id")) for row in combined]
    if any(not item_id for item_id in item_ids) or len(item_ids) != len(set(item_ids)):
        raise R5DataError("cross-dedup reassessments have missing or duplicate item IDs")
    if any(row.get("reassessment_version") != REASSESSMENT_VERSION for row in combined):
        raise R5DataError("cross-dedup reassessments mix protocol versions")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = write_jsonl(output_dir / "combined_reassessments.jsonl", combined)
    role_counts = {
        role: sum(normalize_space(row.get("sample_role")) == role for row in combined)
        for role in ("prevalence", "enrichment")
    }
    manifest = artifact_manifest(
        {
            "base_reassessments": base_path,
            "extension_reassessments": extension_path,
            "combined_reassessments": output_path,
        },
        stage="r5_extension3_cross_family_dedup_input",
        reassessment_version=REASSESSMENT_VERSION,
        base_item_count=len(base_rows),
        extension_item_count=len(extension_rows),
        combined_item_count=len(combined),
        role_counts=role_counts,
        prevalence_aggregation_performed=False,
    )
    write_json(output_dir / "combined_manifest.json", manifest)
    return output_path


def extension3_inputs(
    *, run_root: Path, source_root: Path
) -> tuple[Path, list[Path], list[Path]]:
    dataset_root = run_root / CAMPAIGN_DATASET_DIR
    source_campaign_root = source_root / CAMPAIGN_SOURCE_DIR
    queue = dataset_root / "selected_evidence_queue.jsonl"
    source_cards = [
        dataset_root / f"tranche_{tranche:03d}" / "merged" / "source_cards.jsonl"
        for tranche in range(1, 5)
    ]
    dossiers = [
        dataset_root / f"tranche_{tranche:03d}" / "dossiers" / "dossiers.jsonl"
        for tranche in range(1, 5)
    ]
    source_parts = [
        source_campaign_root / f"tranche_{tranche:03d}"
        for tranche in range(1, 5)
    ]
    missing = [
        str(path)
        for path in [queue, *source_cards, *dossiers, *source_parts]
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"extension-003 reassessment inputs are incomplete ({len(missing)} missing): "
            f"{missing[:8]}"
        )
    return queue, source_cards, dossiers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=(
            DEFAULT_RUN_ROOT
            / "dual_solvedness_sufficiency_v3"
            / "extension_003_reassessment_v1"
        ),
    )
    parser.add_argument(
        "--stage",
        action="append",
        choices=("assess", "merge", "dedup", "cross-dedup", "audit"),
        help="Repeat to run selected stages; default runs all stages.",
    )
    parser.add_argument("--model", default="M04")
    parser.add_argument(
        "--endpoint", default=os.environ.get("AIPROBLEM_OPENROUTER_ENDPOINT"), required=not os.environ.get("AIPROBLEM_OPENROUTER_ENDPOINT")
    )
    parser.add_argument("--max-workers", type=int, default=5)
    parser.add_argument("--start-index", type=int, default=1)
    parser.add_argument("--end-index", type=int, default=None)
    parser.add_argument(
        "--assessment-output-dir",
        type=Path,
        help="Write an assess stage to a disjoint shard directory.",
    )
    parser.add_argument(
        "--assessment-shard-dir",
        action="append",
        type=Path,
        help="Assessment shard to merge; repeat for each mutually exclusive shard.",
    )
    parser.add_argument("--semantic-threshold", type=float, default=0.82)
    parser.add_argument("--nearest-neighbors", type=int, default=12)
    parser.add_argument("--merge-confidence", type=float, default=0.80)
    parser.add_argument(
        "--base-reassessments",
        type=Path,
        default=(
            DEFAULT_RUN_ROOT
            / "dual_solvedness_sufficiency_v3"
            / "assessment"
            / "reassessments.jsonl"
        ),
    )
    parser.add_argument("--ordinary-audit-n", type=int, default=80)
    args = parser.parse_args()

    if not 60 <= args.ordinary_audit_n <= 100:
        raise R5DataError("ordinary audit size must remain within the frozen 60-100 range")

    queue, source_cards, dossiers = extension3_inputs(
        run_root=args.run_root, source_root=args.source_root
    )
    settings = replace(
        ApiSettings.from_env(),
        openrouter_endpoint=args.endpoint,
        openrouter_model=args.model,
        openrouter_review_model=args.model,
        judge_max_tokens=3000,
        llm_timeout_seconds=300.0,
        retries=2,
    )
    stages = args.stage or ["assess", "dedup", "audit"]
    assessment_dir = args.output_root / "assessment"
    active_assessment_dir = args.assessment_output_dir or assessment_dir
    dedup_dir = args.output_root / "family_dedup"

    if "assess" in stages:
        manifest = run_reassessment(
            queue_path=queue,
            source_card_paths=source_cards,
            dossier_paths=dossiers,
            output_dir=active_assessment_dir,
            model=args.model,
            settings=settings,
            max_workers=args.max_workers,
            start_index=args.start_index,
            end_index=args.end_index,
        )
        print(f"extension3_assessment_items={manifest['item_count']}")

    if "merge" in stages:
        if not args.assessment_shard_dir:
            parser.error("--stage merge requires repeated --assessment-shard-dir")
        manifest = merge_reassessment_shards(
            queue_path=queue,
            shard_dirs=args.assessment_shard_dir,
            output_dir=assessment_dir,
        )
        print(
            f"extension3_merged_assessment_items={manifest['item_count']} "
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
            f"extension3_dedup_retained={manifest['retained_item_count']} "
            f"merged={manifest['merged_duplicate_item_count']} "
            f"candidate_pairs={manifest['candidate_pair_count']}"
        )

    if "cross-dedup" in stages:
        cross_dedup_dir = args.output_root / "cross_family_dedup"
        combined_path = combine_reassessments(
            base_path=args.base_reassessments,
            extension_path=assessment_dir / "reassessments.jsonl",
            output_dir=cross_dedup_dir,
        )
        manifest = run_family_deduplication(
            reassessments_path=combined_path,
            output_dir=cross_dedup_dir,
            model=args.model,
            settings=settings,
            semantic_threshold=args.semantic_threshold,
            nearest_neighbors=args.nearest_neighbors,
            merge_confidence=args.merge_confidence,
            max_workers=args.max_workers,
        )
        print(
            f"extension3_cross_dedup_retained={manifest['retained_item_count']} "
            f"merged={manifest['merged_duplicate_item_count']} "
            f"candidate_pairs={manifest['candidate_pair_count']}"
        )

    if "audit" in stages:
        manifest = export_reassessment_audit_packets(
            reassessments_path=assessment_dir / "reassessments.jsonl",
            duplicate_candidates_path=dedup_dir / "duplicate_candidate_audit.jsonl",
            source_card_paths=source_cards,
            dossier_paths=dossiers,
            output_dir=args.output_root / "model_proxy_audit_packets",
            ordinary_n=args.ordinary_audit_n,
            seed=20260721,
        )
        print(
            f"extension3_breakthrough_audit={manifest['breakthrough_audit_n']} "
            f"duplicate_audit={manifest['duplicate_pair_audit_n']} "
            f"ordinary_audit={manifest['ordinary_stratified_audit_n']}"
        )


if __name__ == "__main__":
    main()
