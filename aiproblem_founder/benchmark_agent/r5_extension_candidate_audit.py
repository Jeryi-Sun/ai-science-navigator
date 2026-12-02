"""Blind high-recall candidate audit for an enrichment-only R5 extension."""
from __future__ import annotations

import random
from collections import Counter
from pathlib import Path
from typing import Any

from .r5_io import R5DataError, artifact_manifest, read_jsonl, write_json
from .r5_reassessment import ENABLING_DIMENSIONS
from .r5_reassessment_audit import (
    AUDIT_SCHEMA_VERSION,
    _blind_id,
    _evidence_packet,
    _index,
    _write_double_blind,
)
from .r5_schema import normalize_space


EXTENSION_CANDIDATE_AUDIT_VERSION = "r5-extension-candidate-screen-v1"


def _is_near_b(row: dict[str, Any]) -> bool:
    conditions = row.get("enabling_conditions") or {}
    statuses = [
        normalize_space((conditions.get(dimension) or {}).get("status")).lower()
        for dimension in ENABLING_DIMENSIONS
    ]
    return (
        normalize_space(row.get("maturity_class")).upper() == "C"
        and statuses.count("absent") == 0
        and statuses.count("sufficient") >= 4
    )


def export_extension_candidate_audit(
    *,
    deduplicated_items_path: Path,
    source_card_paths: list[Path],
    dossier_paths: list[Path],
    output_dir: Path,
    eligibility_overrides_path: Path | None = None,
    include_near_b: bool = True,
    seed: int = 20260722,
) -> dict[str, Any]:
    rows = read_jsonl(deduplicated_items_path)
    by_id = {normalize_space(row.get("item_id")): row for row in rows}
    if not rows or "" in by_id or len(by_id) != len(rows):
        raise R5DataError("extension candidate input has missing or duplicate item IDs")
    invalid_roles = sorted({normalize_space(row.get("sample_role")) for row in rows} - {"enrichment"})
    if invalid_roles:
        raise R5DataError(
            f"extension candidate input must be enrichment-only, found {invalid_roles}"
        )
    eligibility_overrides: dict[str, dict[str, Any]] = {}
    if eligibility_overrides_path is not None:
        for override in read_jsonl(eligibility_overrides_path):
            item_id = normalize_space(override.get("item_id"))
            eligible = override.get("benchmark_eligible")
            if not item_id or item_id in eligibility_overrides or type(eligible) is not bool:
                raise R5DataError(
                    "eligibility overrides have missing/duplicate IDs or non-boolean labels"
                )
            if item_id not in by_id:
                raise R5DataError(f"eligibility override references unknown item {item_id}")
            eligibility_overrides[item_id] = override

    cards = _index(
        source_card_paths,
        key_fn=lambda row: row.get("item_id"),
        source="extension candidate source cards",
    )
    dossiers = _index(
        dossier_paths,
        key_fn=lambda row: (row.get("_r5_web_evidence") or {}).get("item_id"),
        source="extension candidate dossiers",
    )
    candidates = sorted(
        [
            row
            for row in rows
            if row.get("benchmark_eligible") is not False
            and eligibility_overrides.get(row["item_id"], {}).get(
                "benchmark_eligible", True
            )
            and int(row["scientific_problem_solvedness"]["level"]) < 4
            and (
                normalize_space(row.get("maturity_class")).upper() in {"A", "B"}
                or (include_near_b and _is_near_b(row))
            )
        ],
        key=lambda row: row["item_id"],
    )
    if not candidates:
        raise R5DataError("extension candidate screen has no eligible candidates")
    missing = {
        row["item_id"]
        for row in candidates
        if row["item_id"] not in cards or row["item_id"] not in dossiers
    }
    if missing:
        raise R5DataError(
            f"extension candidate evidence coverage is incomplete: {sorted(missing)[:5]}"
        )

    packets: list[dict[str, Any]] = []
    keys: list[dict[str, Any]] = []
    for row in candidates:
        item_id = row["item_id"]
        annotation_id = _blind_id("extension_candidate", item_id, seed)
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
            "near_b_recall_candidate": _is_near_b(row),
        })

    random.Random(seed).shuffle(packets)
    packet_paths = _write_double_blind(
        output_dir=output_dir / "ordinary_stratified",
        packets=packets,
        key_rows=keys,
        source_name="extension_enrichment_open_candidate_high_recall_screen",
    )
    class_counts = Counter(
        normalize_space(row.get("maturity_class")).upper() for row in candidates
    )
    manifest_artifacts = {
            "deduplicated_items": deduplicated_items_path,
            "source_snapshot": packet_paths["source_snapshot"],
            "annotation_key": packet_paths["annotation_key"],
    }
    if eligibility_overrides_path is not None:
        manifest_artifacts["eligibility_overrides"] = eligibility_overrides_path
    excluded_overrides = sorted(
        item_id
        for item_id, override in eligibility_overrides.items()
        if override["benchmark_eligible"] is False
    )
    manifest = artifact_manifest(
        manifest_artifacts,
        audit_schema_version=AUDIT_SCHEMA_VERSION,
        extension_candidate_audit_version=EXTENSION_CANDIDATE_AUDIT_VERSION,
        seed=seed,
        candidate_count=len(candidates),
        machine_class_counts={name: class_counts.get(name, 0) for name in "ABCD"},
        include_near_b=include_near_b,
        eligibility_override_count=len(eligibility_overrides),
        eligibility_excluded_item_ids=excluded_overrides,
        candidate_definition=(
            "enrichment-only, benchmark-eligible, scientific solvedness <4, and "
            "machine A/B or near-B C with no absent condition and >=4 sufficient conditions"
        ),
        use_for_prevalence=False,
        independent_model_reviewers_required=2,
        disagreement_adjudication_required=True,
        final_benchmark_lock_pending=True,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "manifest.json", manifest)
    return manifest
