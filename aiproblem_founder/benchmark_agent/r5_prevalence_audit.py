"""Build a blind audit for every retained R5 probability-sample family."""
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


PREVALENCE_AUDIT_VERSION = "r5-probability-sample-audit-v1"


def export_prevalence_audit(
    *,
    deduplicated_items_path: Path,
    adjudication_manifest_path: Path,
    source_card_paths: list[Path],
    dossier_paths: list[Path],
    output_dir: Path,
    seed: int = 20260719,
) -> dict[str, Any]:
    adjudication_manifest = read_json(adjudication_manifest_path)
    if adjudication_manifest.get("blind_review_complete") is not True:
        raise R5DataError("prevalence audit requires completed upstream audit")
    rows = read_jsonl(deduplicated_items_path)
    by_id = {normalize_space(row.get("item_id")): row for row in rows}
    if not rows or "" in by_id or len(by_id) != len(rows):
        raise R5DataError("prevalence input has missing or duplicate item IDs")
    prevalence_rows = sorted(
        [row for row in rows if row.get("sample_role") == "prevalence"],
        key=lambda row: row["item_id"],
    )
    if not prevalence_rows:
        raise R5DataError("deduplicated input contains no prevalence items")
    invalid_probability = [
        row["item_id"]
        for row in prevalence_rows
        if float(row.get("prevalence_inclusion_probability") or 0.0) <= 0
    ]
    if invalid_probability:
        raise R5DataError(
            "prevalence items lack positive inclusion probability: "
            f"{invalid_probability[:5]}"
        )
    leaked_probability = [
        row["item_id"]
        for row in rows
        if row.get("sample_role") == "enrichment"
        and float(row.get("prevalence_inclusion_probability") or 0.0) != 0.0
    ]
    if leaked_probability:
        raise R5DataError(
            "enrichment items carry prevalence probability: "
            f"{leaked_probability[:5]}"
        )

    cards = _index(
        source_card_paths,
        key_fn=lambda row: row.get("item_id"),
        source="prevalence source cards",
    )
    dossiers = _index(
        dossier_paths,
        key_fn=lambda row: (row.get("_r5_web_evidence") or {}).get("item_id"),
        source="prevalence dossiers",
    )
    missing = {
        row["item_id"]
        for row in prevalence_rows
        if row["item_id"] not in cards or row["item_id"] not in dossiers
    }
    if missing:
        raise R5DataError(
            f"prevalence evidence coverage is incomplete: {sorted(missing)[:5]}"
        )

    packets: list[dict[str, Any]] = []
    keys: list[dict[str, Any]] = []
    for row in prevalence_rows:
        item_id = row["item_id"]
        annotation_id = _blind_id("prevalence", item_id, seed)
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
            "sample_role": "prevalence",
            "prevalence_inclusion_probability": float(
                row["prevalence_inclusion_probability"]
            ),
            "deduplicated_problem_family_id": row[
                "deduplicated_problem_family_id"
            ],
            "split_assignment": row["split_assignment"],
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
        source_name="all_retained_probability_sample_families",
    )
    manifest = artifact_manifest(
        {
            "deduplicated_items": deduplicated_items_path,
            "adjudication_manifest": adjudication_manifest_path,
            "source_snapshot": packet_paths["source_snapshot"],
            "annotation_key": packet_paths["annotation_key"],
        },
        audit_schema_version=AUDIT_SCHEMA_VERSION,
        prevalence_audit_version=PREVALENCE_AUDIT_VERSION,
        seed=seed,
        prevalence_item_count=len(prevalence_rows),
        sample_role="prevalence",
        probability_sample=True,
        enrichment_item_count=0,
        publication_prevalence_pending_independent_review=True,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "manifest.json", manifest)
    return manifest
