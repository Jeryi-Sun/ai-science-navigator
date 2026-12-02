"""Build a leakage-audited reserve tranche for additional R5 enrichment."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

from .r5_family_dedup import normalized_research_question
from .r5_io import R5DataError, artifact_manifest, read_jsonl, write_json, write_jsonl
from .r5_reassessment import ENABLING_DIMENSIONS
from .r5_schema import normalize_doi, normalize_space


VERSION = "r5-extension-004-reserve-enrichment-v1"


def _seed_triage(row: dict[str, Any]) -> dict[str, Any]:
    return ((row.get("_r5_pre_evidence") or {}).get("seed_evidence_triage") or {})


def _source_dois(row: dict[str, Any]) -> set[str]:
    values = row.get("source_dois") or row.get("supporting_source_ids") or []
    return {doi for value in values if (doi := normalize_doi(value))}


def _item_id(row: dict[str, Any]) -> str:
    metadata = row.get("_r5") or {}
    return normalize_space(metadata.get("stable_problem_id") or row.get("item_id"))


def _round_robin(rows: list[dict[str, Any]], target_n: int) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, str], deque[dict[str, Any]]] = defaultdict(deque)
    for row in rows:
        metadata = row.get("_r5") or {}
        triage = _seed_triage(row)
        buckets[(
            normalize_space(metadata.get("broad_field")) or "unknown",
            normalize_space(triage.get("preliminary_class")),
        )].append(row)
    keys = sorted(buckets)
    selected: list[dict[str, Any]] = []
    while keys and len(selected) < target_n:
        remaining: list[tuple[str, str]] = []
        for key in keys:
            if buckets[key] and len(selected) < target_n:
                selected.append(buckets[key].popleft())
            if buckets[key]:
                remaining.append(key)
        keys = remaining
    if len(selected) != target_n:
        raise R5DataError(f"could only select {len(selected)} of {target_n} reserve items")
    return selected


def export_extension4_reserve_queue(
    *,
    reserve_path: Path,
    prior_cross_deduplicated_path: Path,
    output_dir: Path,
    target_n: int = 60,
    start_rank: int = 1,
) -> dict[str, Any]:
    """Freeze a new, non-overlapping retrieval tranche from pre-audited reserves."""
    reserve = read_jsonl(reserve_path)
    prior = read_jsonl(prior_cross_deduplicated_path)
    if target_n <= 0 or start_rank <= 0:
        raise R5DataError("target_n and start_rank must be positive")

    prior_questions = {
        normalized_research_question(row.get("research_question")) for row in prior
    }
    prior_questions.discard("")
    prior_dois = {doi for row in prior for doi in _source_dois(row)}
    prior_ids = {
        normalize_space(row.get(field))
        for row in prior
        for field in (
            "item_id",
            "legacy_problem_family_id",
            "deduplicated_problem_family_id",
        )
        if normalize_space(row.get(field))
    }

    exclusions = Counter()
    eligible: list[dict[str, Any]] = []
    seen_questions: set[str] = set()
    seen_dois: set[str] = set()
    seen_ids: set[str] = set()
    for row in reserve:
        metadata = row.get("_r5") or {}
        pre = row.get("_r5_pre_evidence") or {}
        triage = _seed_triage(row)
        leakage = pre.get("question_only_leakage_review") or {}
        item_id = _item_id(row)
        question = normalize_space(row.get("canonical_problem"))
        normalized_question = normalized_research_question(question)
        dois = _source_dois(row)
        family_ids = {
            item_id,
            normalize_space(metadata.get("problem_family_id")),
        } - {""}
        if triage.get("preliminary_class") not in {"A", "B"}:
            exclusions["not_preliminary_ab"] += 1
            continue
        if triage.get("evidence_priority") not in {"high", "medium"}:
            exclusions["low_evidence_priority"] += 1
            continue
        if (
            leakage.get("complete") is not True
            or leakage.get("question_discloses_target_method") is not False
            or normalize_space(leakage.get("method_disclosure_risk")).lower()
            != "none"
        ):
            exclusions["question_leakage_not_cleared"] += 1
            continue
        if not item_id or not question or not normalized_question:
            exclusions["missing_identity_or_question"] += 1
            continue
        if normalized_question in prior_questions or dois & prior_dois or family_ids & prior_ids:
            exclusions["overlap_with_prior_pool"] += 1
            continue
        if (
            normalized_question in seen_questions
            or bool(dois & seen_dois)
            or bool(family_ids & seen_ids)
        ):
            exclusions["duplicate_within_reserve"] += 1
            continue
        seen_questions.add(normalized_question)
        seen_dois.update(dois)
        seen_ids.update(family_ids)
        eligible.append(row)

    eligible.sort(key=lambda row: (
        0 if _seed_triage(row).get("evidence_priority") == "high" else 1,
        -float(_seed_triage(row).get("confidence") or 0.0),
        _item_id(row),
    ))
    if len(eligible) < start_rank + target_n - 1:
        raise R5DataError(
            f"rank window start={start_rank}, target_n={target_n} exceeds "
            f"{len(eligible)} leakage-safe, prior-disjoint reserve items"
        )
    ranked = _round_robin(eligible, len(eligible))
    selected = ranked[start_rank - 1 : start_rank - 1 + target_n]
    queue: list[dict[str, Any]] = []
    for row in selected:
        metadata = row.get("_r5") or {}
        pre = row.get("_r5_pre_evidence") or {}
        triage = _seed_triage(row)
        question = normalize_space(row.get("canonical_problem"))
        queue.append({
            "item_id": _item_id(row),
            "upstream_annotation_id": normalize_space(triage.get("annotation_id")),
            "research_question": question,
            "broad_domain": normalize_space(metadata.get("broad_field")),
            "domain": normalize_space(row.get("domain") or metadata.get("subfield")),
            "seed_source_urls": sorted(
                f"https://doi.org/{doi}" for doi in _source_dois(row)
            ),
            "current_sources": [],
            "current_evidence_dossier": {
                "problem_description": question,
                "data_or_simulator_evidence": "No independently verified operational evidence is frozen yet.",
                "objective_function_evidence": "No independently verified operational evidence is frozen yet.",
                "search_space_evidence": "No independently verified operational evidence is frozen yet.",
                "current_bottlenecks": "No independently verified operational evidence is frozen yet.",
                "validation_path": "No independently verified operational evidence is frozen yet.",
                "existing_ai_attempts": "No independently verified AI-primary evidence is frozen yet.",
            },
            "current_scientific_problem_solvedness": 1,
            "current_ai_solvedness": 1,
            "current_maturity_class": "D",
            "current_enabling_conditions": {
                dimension: "absent" for dimension in ENABLING_DIMENSIONS
            },
            "missing_or_weak_dimensions": list(ENABLING_DIMENSIONS),
            "non_sufficient_dimension_count": len(ENABLING_DIMENSIONS),
            "current_primary_bottleneck": "evidence_quality",
            "current_review_confidence": 0.0,
            "current_review_notes": "Pending independent public-evidence retrieval and blind review.",
            "sample_role": "enrichment",
            "selection_provenance": {
                "seed_preliminary_class": triage.get("preliminary_class"),
                "seed_evidence_priority": triage.get("evidence_priority"),
                "seed_triage_model": triage.get("actual_model_id"),
                "question_leakage_review": pre.get("question_only_leakage_review"),
                "seed_triage_permitted_use": "retrieval prioritization only",
            },
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    queue_path = write_jsonl(output_dir / "retrieval_queue.jsonl", queue)
    manifest = artifact_manifest(
        {
            "reserve_queue": reserve_path,
            "prior_cross_deduplicated_items": prior_cross_deduplicated_path,
            "retrieval_queue": queue_path,
        },
        version=VERSION,
        target_n=target_n,
        start_rank=start_rank,
        end_rank=start_rank + target_n - 1,
        reserve_count=len(reserve),
        eligible_count=len(eligible),
        selected_count=len(queue),
        exclusion_counts=dict(sorted(exclusions.items())),
        selected_preliminary_class_counts=dict(sorted(Counter(
            row["selection_provenance"]["seed_preliminary_class"] for row in queue
        ).items())),
        selected_domain_counts=dict(sorted(Counter(
            row["broad_domain"] for row in queue
        ).items())),
        exact_question_overlap_with_prior=0,
        shared_seed_doi_overlap_with_prior=0,
        question_leakage_review_complete=True,
        use_for_prevalence=False,
        final_labels_pending=True,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest
