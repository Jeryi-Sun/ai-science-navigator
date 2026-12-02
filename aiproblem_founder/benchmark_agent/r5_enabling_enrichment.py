"""Select evidence-limited near-mature items for targeted public-literature retrieval."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from .r5_io import R5DataError, artifact_manifest, read_jsonl, write_json, write_jsonl
from .r5_reassessment import ENABLING_DIMENSIONS
from .r5_reassessment_audit import _blind_id, _write_double_blind
from .r5_schema import normalize_space


VERSION = "r5-targeted-enabling-evidence-enrichment-v1"
REVIEWED_DIMENSIONS = tuple(
    dimension for dimension in ENABLING_DIMENSIONS if dimension != "evidence_quality"
)
SOURCE_TYPES = {
    "primary_paper",
    "official_dataset",
    "official_code",
    "standard_or_protocol",
}


def _index(rows: list[dict[str, Any]], *, source: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        annotation_id = normalize_space(row.get("annotation_id"))
        if not annotation_id or annotation_id in result:
            raise R5DataError(f"{source} has missing or duplicate annotation IDs")
        result[annotation_id] = row
    return result


def _visible_fields(row: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in row.items()
        if not key.startswith("human_") and key != "notes"
    }


def export_enabling_enrichment_queue(
    *,
    screen_packet_dir: Path,
    cross_deduplicated_items_path: Path,
    output_dir: Path,
    target_n: int = 40,
    start_rank: int = 1,
) -> dict[str, Any]:
    source_rows = read_jsonl(screen_packet_dir / "source_snapshot.jsonl")
    reviewer_rows = read_jsonl(screen_packet_dir / "reviewer_a.jsonl")
    key_rows = read_jsonl(screen_packet_dir / "annotation_key.hidden.jsonl")
    source_by_id = _index(source_rows, source="candidate screen source")
    reviewer_by_id = _index(reviewer_rows, source="candidate screen reviewer")
    key_by_id = _index(key_rows, source="candidate screen key")
    if not source_by_id or not (
        set(source_by_id) == set(reviewer_by_id) == set(key_by_id)
    ):
        raise R5DataError("candidate screen source, reviewer, and key coverage differ")

    retained_ids = {
        normalize_space(row.get("item_id"))
        for row in read_jsonl(cross_deduplicated_items_path)
    }
    if "" in retained_ids:
        raise R5DataError("cross-family retained items contain an empty ID")

    ranked: list[dict[str, Any]] = []
    for annotation_id, source in source_by_id.items():
        review = reviewer_by_id[annotation_id]
        key = key_by_id[annotation_id]
        item_id = normalize_space(key.get("item_id"))
        if _visible_fields(review) != source:
            raise R5DataError(f"reviewer altered frozen source {annotation_id}")
        if item_id not in retained_ids:
            continue
        scientific = review.get("human_scientific_problem_solvedness")
        conditions = review.get("human_enabling_conditions")
        if type(scientific) is not int or not isinstance(conditions, dict):
            raise R5DataError(f"reviewer labels are incomplete for {annotation_id}")
        if scientific >= 4:
            continue
        missing = sorted(
            dimension
            for dimension, status in conditions.items()
            if status != "sufficient"
        )
        ranked.append({
            "item_id": item_id,
            "upstream_annotation_id": annotation_id,
            "research_question": source.get("research_question"),
            "broad_domain": source.get("broad_domain"),
            "domain": source.get("domain"),
            "current_sources": source.get("sources") or [],
            "current_evidence_dossier": source.get("evidence_dossier") or {},
            "current_scientific_problem_solvedness": scientific,
            "current_ai_solvedness": review.get("human_ai_solvedness"),
            "current_maturity_class": review.get("human_maturity_class"),
            "current_enabling_conditions": conditions,
            "missing_or_weak_dimensions": missing,
            "non_sufficient_dimension_count": len(missing),
            "current_primary_bottleneck": review.get("human_primary_bottleneck"),
            "current_review_confidence": review.get("human_confidence"),
            "current_review_notes": review.get("notes"),
            "sample_role": normalize_space(key.get("sample_role")) or "enrichment",
        })

    ranked.sort(key=lambda row: (
        row["non_sufficient_dimension_count"],
        -float(row.get("current_review_confidence") or 0.0),
        row["item_id"],
    ))
    if start_rank <= 0:
        raise R5DataError("start_rank must be positive")
    start_index = start_rank - 1
    if target_n <= 0 or start_index + target_n > len(ranked):
        raise R5DataError(
            f"rank window start={start_rank}, target_n={target_n} is invalid "
            f"for {len(ranked)} retained candidates"
        )
    selected = ranked[start_index : start_index + target_n]
    output_dir.mkdir(parents=True, exist_ok=True)
    queue_path = write_jsonl(output_dir / "retrieval_queue.jsonl", selected)
    missing_counts = Counter(
        dimension
        for row in selected
        for dimension in row["missing_or_weak_dimensions"]
    )
    manifest = artifact_manifest(
        {
            "screen_source": screen_packet_dir / "source_snapshot.jsonl",
            "screen_reviewer": screen_packet_dir / "reviewer_a.jsonl",
            "cross_deduplicated_items": cross_deduplicated_items_path,
            "retrieval_queue": queue_path,
        },
        version=VERSION,
        target_n=target_n,
        start_rank=start_rank,
        end_rank=start_rank + target_n - 1,
        eligible_retained_candidate_count=len(ranked),
        selected_item_count=len(selected),
        selected_non_sufficient_count_distribution=dict(sorted(Counter(
            row["non_sufficient_dimension_count"] for row in selected
        ).items())),
        selected_missing_dimension_counts=dict(sorted(missing_counts.items())),
        selection_rule=(
            "cross-family retained, scientific solvedness <4, ascending number "
            "of non-sufficient enabling dimensions, then confidence and item ID; "
            "select the frozen inclusive rank window"
        ),
        retrieval_scope="public_literature_targeted_enabling_evidence",
        use_for_prevalence=False,
        final_maturity_review_pending=True,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def _validate_retrieval_row(
    queue_row: dict[str, Any], output_row: dict[str, Any]
) -> dict[str, Any]:
    expected_fields = {
        "item_id",
        "research_question",
        "retrieval_status",
        "new_sources",
        "enabling_evidence",
        "retrieval_queries",
        "notes",
    }
    if set(output_row) != expected_fields:
        raise R5DataError(
            f"{queue_row['item_id']}: retrieval fields differ from frozen schema"
        )
    if output_row["item_id"] != queue_row["item_id"] or output_row[
        "research_question"
    ] != queue_row["research_question"]:
        raise R5DataError(f"{queue_row['item_id']}: retrieval changed frozen identity")
    if output_row["retrieval_status"] not in {
        "complete",
        "insufficient_exact_evidence",
    }:
        raise R5DataError(f"{queue_row['item_id']}: invalid retrieval status")
    sources = output_row["new_sources"]
    if not isinstance(sources, list) or len(sources) > 6:
        raise R5DataError(f"{queue_row['item_id']}: new_sources must contain at most 6")
    source_fields = {
        "url",
        "title",
        "publication_year",
        "venue_or_owner",
        "source_type",
        "source_quality",
        "relevance",
        "ai_primary_method",
        "breakthrough_evidence",
        "supports_dimensions",
        "evidence_summary",
        "access_or_verification_note",
    }
    urls: set[str] = set()
    normalized_sources: list[dict[str, Any]] = []
    current_urls = {
        normalize_space(source.get("url"))
        for source in queue_row.get("current_sources") or []
        if isinstance(source, dict) and normalize_space(source.get("url"))
    }
    for source in sources:
        if not isinstance(source, dict) or set(source) != source_fields:
            raise R5DataError(f"{queue_row['item_id']}: malformed new source")
        url = normalize_space(source.get("url"))
        if (
            not url.startswith(("http://", "https://"))
            or url in urls
            or url in current_urls
        ):
            raise R5DataError(f"{queue_row['item_id']}: duplicate or invalid source URL")
        urls.add(url)
        year = source.get("publication_year")
        if year is not None and (
            type(year) is not int or year < 1800 or year > 2100
        ):
            raise R5DataError(f"{queue_row['item_id']}: invalid publication year")
        supports = source.get("supports_dimensions")
        if (
            source.get("source_type") not in SOURCE_TYPES
            or source.get("source_quality") not in {"high", "moderate"}
            or source.get("relevance") not in {"exact", "adjacent"}
            or source.get("ai_primary_method") not in {"yes", "no", "unclear"}
            or type(source.get("breakthrough_evidence")) is not bool
            or not isinstance(supports, list)
            or not set(supports) <= set(REVIEWED_DIMENSIONS)
        ):
            raise R5DataError(f"{queue_row['item_id']}: invalid source labels")
        for text_field in (
            "title",
            "venue_or_owner",
            "evidence_summary",
            "access_or_verification_note",
        ):
            if not normalize_space(source.get(text_field)):
                raise R5DataError(
                    f"{queue_row['item_id']}: source lacks {text_field}"
                )
        normalized_sources.append({**source, "url": url})

    evidence = output_row.get("enabling_evidence")
    if not isinstance(evidence, dict) or set(evidence) != set(REVIEWED_DIMENSIONS):
        raise R5DataError(f"{queue_row['item_id']}: enabling evidence is incomplete")
    evidence_fields = {
        "evidence_summary",
        "evidence_urls",
        "operational_details",
        "remaining_limitations",
    }
    for dimension, value in evidence.items():
        if not isinstance(value, dict) or set(value) != evidence_fields:
            raise R5DataError(
                f"{queue_row['item_id']}: malformed evidence for {dimension}"
            )
        evidence_urls = value.get("evidence_urls")
        if (
            not isinstance(evidence_urls, list)
            or len(evidence_urls) != len(set(evidence_urls))
            or not set(evidence_urls) <= urls
        ):
            raise R5DataError(
                f"{queue_row['item_id']}: evidence URLs escape new_sources"
            )
        for text_field in (
            "evidence_summary",
            "operational_details",
            "remaining_limitations",
        ):
            if not isinstance(value.get(text_field), str):
                raise R5DataError(
                    f"{queue_row['item_id']}: {dimension} lacks {text_field}"
                )
    queries = output_row.get("retrieval_queries")
    if (
        not isinstance(queries, list)
        or not queries
        or any(not normalize_space(query) for query in queries)
        or not isinstance(output_row.get("notes"), str)
    ):
        raise R5DataError(f"{queue_row['item_id']}: retrieval trace is incomplete")
    return {**output_row, "new_sources": normalized_sources}


def merge_enabling_retrieval(
    *,
    queue_path: Path,
    retrieval_output_paths: list[Path],
    output_dir: Path,
    seed: int = 20260724,
) -> dict[str, Any]:
    queue = read_jsonl(queue_path)
    by_id = {normalize_space(row.get("item_id")): row for row in queue}
    if not queue or "" in by_id or len(by_id) != len(queue):
        raise R5DataError("enrichment queue has missing or duplicate item IDs")
    raw_outputs = [
        row for path in retrieval_output_paths for row in read_jsonl(path)
    ]
    raw_by_id = {normalize_space(row.get("item_id")): row for row in raw_outputs}
    if len(raw_by_id) != len(raw_outputs) or set(raw_by_id) != set(by_id):
        raise R5DataError("retrieval outputs do not cover the queue exactly")
    outputs = [
        _validate_retrieval_row(row, raw_by_id[row["item_id"]]) for row in queue
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    merged_path = write_jsonl(output_dir / "merged_retrieval_output.jsonl", outputs)
    packets: list[dict[str, Any]] = []
    keys: list[dict[str, Any]] = []
    dossier_field = {
        "data_or_simulator": "data_or_simulator_evidence",
        "objective_or_benchmark": "objective_function_evidence",
        "search_space": "search_space_evidence",
        "incumbent_bottleneck": "current_bottlenecks",
        "validation_path": "validation_path",
    }
    for queue_row, output in zip(queue, outputs):
        evidence = output["enabling_evidence"]
        dossier = dict(queue_row.get("current_evidence_dossier") or {})
        for dimension, field in dossier_field.items():
            value = evidence[dimension]
            supplement = (
                f"Targeted public-evidence supplement: {value['evidence_summary']} "
                f"Operational details: {value['operational_details']} "
                f"Remaining limitations: {value['remaining_limitations']} "
                f"Sources: {', '.join(value['evidence_urls']) or 'none found'}."
            )
            existing = normalize_space(dossier.get(field))
            dossier[field] = f"{existing} {supplement}".strip()
        sources = [
            *(queue_row.get("current_sources") or []),
            *output["new_sources"],
        ]
        annotation_id = _blind_id("enriched_candidate", queue_row["item_id"], seed)
        packets.append({
            "annotation_id": annotation_id,
            "research_question": queue_row["research_question"],
            "broad_domain": queue_row.get("broad_domain"),
            "domain": queue_row.get("domain"),
            "sources": sources,
            "evidence_dossier": dossier,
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
            "item_id": queue_row["item_id"],
            "sample_role": queue_row["sample_role"],
            "upstream_annotation_id": queue_row["upstream_annotation_id"],
            "retrieval_status": output["retrieval_status"],
            "upstream_maturity_class": queue_row["current_maturity_class"],
            "upstream_enabling_conditions": queue_row[
                "current_enabling_conditions"
            ],
        })
    packet_paths = _write_double_blind(
        output_dir=output_dir / "enriched_candidate_screen/ordinary_stratified",
        packets=packets,
        key_rows=keys,
        source_name="targeted_enabling_evidence_candidate_screen",
    )
    exact_high_counts = Counter(
        sum(
            source.get("relevance") == "exact"
            and source.get("source_quality") == "high"
            for source in output["new_sources"]
        )
        for output in outputs
    )
    status_counts = Counter(output["retrieval_status"] for output in outputs)
    source_count = sum(len(output["new_sources"]) for output in outputs)
    manifest = artifact_manifest(
        {
            "retrieval_queue": queue_path,
            "merged_retrieval_output": merged_path,
            "audit_source_snapshot": packet_paths["source_snapshot"],
            "audit_annotation_key": packet_paths["annotation_key"],
        },
        version=VERSION,
        seed=seed,
        item_count=len(outputs),
        new_source_count=source_count,
        retrieval_status_counts=dict(sorted(status_counts.items())),
        new_exact_high_source_count_distribution=dict(sorted(exact_high_counts.items())),
        all_queue_items_covered=True,
        evidence_urls_closed_over_new_sources=True,
        independent_maturity_review_pending=True,
        use_for_prevalence=False,
    )
    write_json(output_dir / "merge_manifest.json", manifest)
    return manifest
