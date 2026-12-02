"""Build a blind top-up audit from machine near-mature R5 candidates."""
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


MATURITY_TOPUP_AUDIT_VERSION = "r5-machine-c-maturity-topup-screen-v1"


def export_maturity_topup_audit(
    *,
    deduplicated_items_path: Path,
    adjudication_manifest_path: Path,
    source_card_paths: list[Path],
    dossier_paths: list[Path],
    output_dir: Path,
    machine_maturity_class: str = "C",
    seed: int = 20260720,
) -> dict[str, Any]:
    target_class = normalize_space(machine_maturity_class).upper()
    if target_class not in {"C", "D"}:
        raise R5DataError("maturity top-up target must be machine class C or D")
    adjudication_manifest = read_json(adjudication_manifest_path)
    if adjudication_manifest.get("blind_review_complete") is not True:
        raise R5DataError("maturity top-up requires completed upstream audit")
    rows = read_jsonl(deduplicated_items_path)
    by_id = {normalize_space(row.get("item_id")): row for row in rows}
    if not rows or "" in by_id or len(by_id) != len(rows):
        raise R5DataError("maturity top-up input has missing or duplicate item IDs")
    candidates = sorted(
        [
            row
            for row in rows
            if row.get("benchmark_eligible") is not False
            and row.get("sample_role") == "enrichment"
            and row.get("maturity_class") == target_class
            and int(row["scientific_problem_solvedness"]["level"]) < 4
        ],
        key=lambda row: row["item_id"],
    )
    if not candidates:
        raise R5DataError(f"machine class {target_class} top-up has no candidates")
    cards = _index(
        source_card_paths,
        key_fn=lambda row: row.get("item_id"),
        source="maturity top-up source cards",
    )
    dossiers = _index(
        dossier_paths,
        key_fn=lambda row: (row.get("_r5_web_evidence") or {}).get("item_id"),
        source="maturity top-up dossiers",
    )
    missing = {
        row["item_id"]
        for row in candidates
        if row["item_id"] not in cards or row["item_id"] not in dossiers
    }
    if missing:
        raise R5DataError(
            f"maturity top-up evidence coverage is incomplete: {sorted(missing)[:5]}"
        )

    packets: list[dict[str, Any]] = []
    keys: list[dict[str, Any]] = []
    for row in candidates:
        item_id = row["item_id"]
        annotation_id = _blind_id(f"topup_{target_class}", item_id, seed)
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
            "prevalence_inclusion_probability": float(
                row.get("prevalence_inclusion_probability") or 0.0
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
        source_name=f"all_machine_{target_class}_open_status_topup_candidates",
    )
    role_counts = {
        role: sum(row["sample_role"] == role for row in candidates)
        for role in ("prevalence", "enrichment")
    }
    manifest = artifact_manifest(
        {
            "deduplicated_items": deduplicated_items_path,
            "adjudication_manifest": adjudication_manifest_path,
            "source_snapshot": packet_paths["source_snapshot"],
            "annotation_key": packet_paths["annotation_key"],
        },
        audit_schema_version=AUDIT_SCHEMA_VERSION,
        maturity_topup_audit_version=MATURITY_TOPUP_AUDIT_VERSION,
        seed=seed,
        machine_maturity_class=target_class,
        candidate_count=len(candidates),
        sample_role_counts=role_counts,
        candidate_definition=(
            f"benchmark_eligible and sample_role=enrichment and "
            f"machine maturity_class={target_class} "
            "and scientific solvedness <4"
        ),
        use_for_prevalence=False,
        screening_reviewer_pending=True,
        confirmation_reviewer_pending=True,
        final_benchmark_lock_pending=True,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "manifest.json", manifest)
    return manifest
