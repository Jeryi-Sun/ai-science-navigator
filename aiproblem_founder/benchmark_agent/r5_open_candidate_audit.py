"""Build a blind screening packet for all machine-open R5 candidates."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from .r5_io import R5DataError, artifact_manifest, read_json, read_jsonl, write_json
from .r5_reassessment import ENABLING_DIMENSIONS
from .r5_reassessment_audit import (
    AUDIT_SCHEMA_VERSION,
    _blind_id,
    _evidence_packet,
    _index,
    _write_double_blind,
)
from .r5_schema import normalize_space


OPEN_CANDIDATE_AUDIT_VERSION = "r5-open-candidate-screen-v1"


def export_open_candidate_audit(
    *,
    deduplicated_items_path: Path,
    adjudication_manifest_path: Path,
    source_card_paths: list[Path],
    dossier_paths: list[Path],
    output_dir: Path,
    seed: int = 20260718,
) -> dict[str, Any]:
    adjudication_manifest = read_json(adjudication_manifest_path)
    if adjudication_manifest.get("blind_review_complete") is not True:
        raise R5DataError("open candidate screening requires completed upstream audit")
    rows = read_jsonl(deduplicated_items_path)
    by_id = {normalize_space(row.get("item_id")): row for row in rows}
    if not rows or "" in by_id or len(by_id) != len(rows):
        raise R5DataError("open candidate input has missing or duplicate item IDs")
    cards = _index(
        source_card_paths,
        key_fn=lambda row: row.get("item_id"),
        source="open candidate source cards",
    )
    dossiers = _index(
        dossier_paths,
        key_fn=lambda row: (row.get("_r5_web_evidence") or {}).get("item_id"),
        source="open candidate dossiers",
    )
    candidates = sorted(
        [
            row
            for row in rows
            if row.get("benchmark_eligible") is not False
            and row.get("opportunity_category") == "ai_ready_open"
            and row.get("maturity_class") in {"A", "B"}
            and int(row["scientific_problem_solvedness"]["level"]) < 4
        ],
        key=lambda row: row["item_id"],
    )
    if not candidates:
        raise R5DataError("open candidate screen has no eligible candidates")
    missing = {
        row["item_id"] for row in candidates
        if row["item_id"] not in cards or row["item_id"] not in dossiers
    }
    if missing:
        raise R5DataError(f"open candidate evidence coverage is incomplete: {sorted(missing)[:5]}")

    packets: list[dict[str, Any]] = []
    keys: list[dict[str, Any]] = []
    for row in candidates:
        item_id = row["item_id"]
        annotation_id = _blind_id("open_candidate", item_id, seed)
        packets.append({
            "annotation_id": annotation_id,
            **_evidence_packet(row, cards[item_id], dossiers[item_id]),
            "human_scientific_problem_solvedness": None,
            "human_ai_solvedness": None,
            "human_enabling_conditions": {
                dimension: "" for dimension in ENABLING_DIMENSIONS
            },
            "human_maturity_class": "",
            "human_primary_bottleneck": "",
            "human_confidence": None,
            "notes": "",
        })
        keys.append({
            "annotation_id": annotation_id,
            "item_id": item_id,
            "sample_role": row["sample_role"],
            "machine_scientific_problem_solvedness": row[
                "scientific_problem_solvedness"
            ],
            "machine_ai_solvedness": row["ai_solvedness"],
            "machine_enabling_conditions": row["enabling_conditions"],
            "machine_maturity_class": row["maturity_class"],
            "machine_opportunity_category": row["opportunity_category"],
        })
    random.Random(seed).shuffle(packets)
    packet_paths = _write_double_blind(
        output_dir=output_dir / "ordinary_stratified",
        packets=packets,
        key_rows=keys,
        source_name="all_machine_open_candidates_for_high_recall_screening",
    )
    manifest = artifact_manifest(
        {
            "deduplicated_items": deduplicated_items_path,
            "adjudication_manifest": adjudication_manifest_path,
            "source_snapshot": packet_paths["source_snapshot"],
            "annotation_key": packet_paths["annotation_key"],
        },
        audit_schema_version=AUDIT_SCHEMA_VERSION,
        open_candidate_audit_version=OPEN_CANDIDATE_AUDIT_VERSION,
        seed=seed,
        candidate_count=len(candidates),
        machine_class_counts={
            maturity: sum(row["maturity_class"] == maturity for row in candidates)
            for maturity in ("A", "B")
        },
        candidate_definition=(
            "benchmark_eligible and machine opportunity_category=ai_ready_open and "
            "machine maturity_class in A/B and scientific solvedness <4"
        ),
        screening_reviewer_pending=True,
        confirmation_reviewer_pending=True,
        final_benchmark_lock_pending=True,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "manifest.json", manifest)
    return manifest
