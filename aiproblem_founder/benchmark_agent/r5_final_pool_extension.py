"""Extend an audited R5 family pool with newly confirmed open candidates."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .r5_family_dedup import build_family_candidate_pairs, materialize_family_assignments
from .r5_io import R5DataError, artifact_manifest, read_jsonl, write_json, write_jsonl
from .r5_reassessment import ENABLING_DIMENSIONS, classify_reassessment
from .r5_schema import normalize_doi, normalize_space


VERSION = "r5-final-family-pool-extension-v1"


def _confirmed_open_reassessment(row: dict[str, Any]) -> dict[str, Any]:
    item_id = normalize_space(row.get("item_id"))
    question = normalize_space(row.get("research_question"))
    conditions = row.get("human_enabling_conditions") or {}
    if (
        not item_id
        or not question
        or row.get("confirmed_open_eligible") is not True
        or row.get("human_maturity_class") not in {"A", "B"}
        or int(row.get("human_scientific_problem_solvedness") or 0) >= 4
        or set(conditions) != set(ENABLING_DIMENSIONS)
    ):
        raise R5DataError(f"invalid confirmed open candidate {item_id!r}")
    classification = classify_reassessment({
        "scientific_problem_solvedness": {
            "level": int(row["human_scientific_problem_solvedness"])
        },
        "enabling_conditions": {
            dimension: {"status": conditions[dimension]}
            for dimension in ENABLING_DIMENSIONS
        },
    })
    if classification["maturity_class"] != row["human_maturity_class"]:
        raise R5DataError(f"inconsistent confirmed maturity for {item_id}")
    sources = [source for source in row.get("sources") or [] if isinstance(source, dict)]
    source_urls = sorted({
        normalize_space(source.get("url")) for source in sources
        if normalize_space(source.get("url"))
    })
    source_dois = sorted({
        doi for source in sources
        if (doi := normalize_doi(source.get("doi") or source.get("url")))
    })
    dossier = row.get("evidence_dossier") or {}
    confidence = float(row.get("human_confidence") or 0.0)
    scientific_level = int(row["human_scientific_problem_solvedness"])
    ai_level = int(row["human_ai_solvedness"])
    return {
        "item_id": item_id,
        "research_question": question,
        "broad_domain": normalize_space(row.get("broad_domain")),
        "domain": normalize_space(row.get("domain")),
        "scientific_objective": normalize_space(
            dossier.get("problem_description") or question
        ),
        "target_endpoint": normalize_space(
            dossier.get("objective_function_evidence") or "not operationalized"
        ),
        "evaluation_protocol": normalize_space(
            dossier.get("validation_path") or "not operationalized"
        ),
        "source_dois": source_dois,
        "source_urls": source_urls,
        "sample_role": "enrichment",
        "prevalence_inclusion_probability": 0.0,
        "scientific_problem_solvedness": {
            "level": scientific_level,
            "confidence": confidence,
            "reasoning": normalize_space(row.get("notes")),
            "key_evidence_urls": source_urls if scientific_level > 1 else [],
        },
        "ai_solvedness": {
            "level": ai_level,
            "confidence": confidence,
            "reasoning": normalize_space(row.get("notes")),
            "key_evidence_urls": source_urls if ai_level > 1 else [],
        },
        "enabling_conditions": {
            dimension: {
                "status": conditions[dimension],
                "rationale": normalize_space(row.get("notes")),
                "evidence_urls": source_urls,
            }
            for dimension in ENABLING_DIMENSIONS
        },
        "maturity_class": classification["maturity_class"],
        "bottlenecks": classification["bottlenecks"],
        "readiness_target": classification["readiness_target"],
        "opportunity_category": "ai_ready_open",
        "model": "independent_model_proxy_review",
        "legacy_problem_family_id": item_id,
    }


def export_final_pool_extension(
    *,
    base_deduplicated_path: Path,
    confirmed_open_paths: list[Path],
    output_dir: Path,
    semantic_threshold: float = 0.82,
) -> dict[str, Any]:
    base = read_jsonl(base_deduplicated_path)
    base_ids = {normalize_space(row.get("item_id")) for row in base}
    if not base or "" in base_ids or len(base_ids) != len(base):
        raise R5DataError("base family pool has missing or duplicate item IDs")
    new_by_id: dict[str, dict[str, Any]] = {}
    already_present: set[str] = set()
    for path in confirmed_open_paths:
        for row in read_jsonl(path):
            item_id = normalize_space(row.get("item_id"))
            if item_id in base_ids:
                already_present.add(item_id)
                continue
            if not item_id or item_id in new_by_id:
                raise R5DataError(f"new confirmed open item repeats: {item_id!r}")
            new_by_id[item_id] = _confirmed_open_reassessment(row)
    if not new_by_id:
        raise R5DataError("no new confirmed open items extend the family pool")
    combined = [*base, *new_by_id.values()]
    all_candidates = build_family_candidate_pairs(
        combined, semantic_threshold=semantic_threshold
    )
    new_ids = set(new_by_id)
    candidates = [
        row for row in all_candidates
        if row["left_item_id"] in new_ids or row["right_item_id"] in new_ids
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    combined_path = write_jsonl(output_dir / "combined_reassessments.jsonl", combined)
    candidate_path = write_jsonl(output_dir / "new_candidate_pairs.jsonl", candidates)
    paths: dict[str, Path] = {
        "base_deduplicated_items": base_deduplicated_path,
        "combined_reassessments": combined_path,
        "new_candidate_pairs": candidate_path,
    }
    finalization_pending = bool(candidates)
    materialized: dict[str, Any] | None = None
    if not candidates:
        materialized = materialize_family_assignments(
            combined, [], merge_confidence=0.0
        )
        paths.update({
            "deduplicated_items": write_jsonl(
                output_dir / "deduplicated_items.jsonl", materialized["retained_items"]
            ),
            "all_items_with_family": write_jsonl(
                output_dir / "all_items_with_family.jsonl", materialized["all_items"]
            ),
        })
    manifest = artifact_manifest(
        paths,
        version=VERSION,
        base_item_count=len(base),
        new_item_count=len(new_by_id),
        already_present_confirmed_count=len(already_present),
        combined_item_count=len(combined),
        new_candidate_pair_count=len(candidates),
        candidate_pairs_restricted_to_new_items=True,
        semantic_threshold=semantic_threshold,
        family_audit_pending=finalization_pending,
        final_retained_item_count=(
            materialized["retained_item_count"] if materialized else None
        ),
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest
