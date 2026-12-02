"""Auditable web-evidence evidence ingestion for the R5 maturity dataset.

The reviewer web search itself happens outside the dev-server runtime.  Its
results are frozen as source cards, then this module validates those cards and
uses the configured OpenAI-compatible model only to synthesize source-grounded
EvidenceDossiers and solved-level assessments.  No model is allowed to add
references that are absent from the frozen cards.
"""
from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from ..shared.settings import ApiSettings
from .r5_io import (
    R5DataError,
    atomic_write_text,
    artifact_manifest,
    now_iso,
    read_json,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from .r5_llm import preflight_exact_model, strict_validated_chat_json


WEB_EVIDENCE_VERSION = "r5-web-evidence-v1"
DOSSIER_SYNTHESIS_VERSION = "r5-web-evidence-dossier-v3"
SOLVED_ASSESSMENT_VERSION = "r5-web-evidence-solved-v2"
SOLVED_PROVENANCE_NORMALIZATION_VERSION = "r5-web-evidence-solved-provenance-v1"
_LEGACY_PILOT_SOURCE_RUN_ID = "r5-pipeline-pilot-web-evidence-v1"
_SOURCE_STATUSES = {"exact_match_found", "supporting_sources_only", "no_indexed_result"}
_RELEVANCE = {"exact", "adjacent", "context"}
_AI_PRIMARY = {"yes", "no", "unclear"}
_SOURCE_QUALITY = {"high", "moderate", "low", "unverified"}
_VENUE_TIERS = {"tier1", "tier2", "other", "unknown"}
_MISSING_LABELS = {
    "search_space",
    "objective_function",
    "data_or_simulator",
    "incumbent_bottleneck",
    "existing_ai_attempts",
    "validation_path",
    "evidence_quality",
}
_SUPPORT_DIMENSIONS = _MISSING_LABELS - {"evidence_quality"}
_DOSSIER_FIELDS = {
    "problem_description",
    "search_space_evidence",
    "objective_function_evidence",
    "data_or_simulator_evidence",
    "existing_ai_attempts",
    "current_bottlenecks",
    "validation_path",
    "missing_evidence",
}
_SOLVED_FIELDS = {
    "solved_level",
    "key_paper_url",
    "reasoning",
    "missing_evidence",
    "confidence",
}
_SOLVED_LABELS = {
    1: "Untouched by AI",
    2: "Initial Attempts",
    3: "Active SOTA Effort",
    4: "Major Progress",
    5: "Solved & SOTA",
}
_MATURITY_CATEGORIES = (
    "ai_ready_open",
    "already_ai_mature_and_solved",
    "near_mature",
    "currently_immature",
)
_BOTTLENECK_ORDER = (
    "data_or_simulator",
    "objective_function",
    "search_space",
    "incumbent_bottleneck",
    "evidence_quality",
)


def _load_discovery(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".jsonl":
        rows = read_jsonl(path)
    else:
        payload = read_json(path)
        rows = payload if isinstance(payload, list) else payload.get("clusters", [])
    if not rows or not all(isinstance(row, dict) for row in rows):
        raise R5DataError(f"discovery pool is empty or malformed: {path}")
    return rows


def _discovery_item_id(row: dict[str, Any]) -> str:
    return str((row.get("_r5") or {}).get("stable_problem_id") or "").strip()


def _require_text(value: Any, field: str, *, item_id: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise R5DataError(f"{item_id}: empty {field}")
    return text


def _validate_source(source: dict[str, Any], *, item_id: str, index: int) -> dict[str, Any]:
    prefix = f"{item_id}: source[{index}]"
    if not isinstance(source, dict):
        raise R5DataError(f"{prefix} is not an object")
    result = dict(source)
    for field in ("title", "url", "evidence_summary"):
        result[field] = _require_text(result.get(field), f"source[{index}].{field}", item_id=item_id)
    if not result["url"].startswith(("https://", "http://")):
        raise R5DataError(f"{prefix}.url must be HTTP(S)")
    for field, allowed in (
        ("relevance", _RELEVANCE),
        ("ai_primary_method", _AI_PRIMARY),
        ("source_quality", _SOURCE_QUALITY),
        ("venue_tier", _VENUE_TIERS),
    ):
        value = str(result.get(field) or "").strip().lower()
        if value not in allowed:
            raise R5DataError(f"{prefix}.{field}={value!r}; allowed={sorted(allowed)}")
        result[field] = value
    year = result.get("publication_year")
    if year not in (None, ""):
        try:
            result["publication_year"] = int(year)
        except (TypeError, ValueError) as exc:
            raise R5DataError(f"{prefix}.publication_year must be an integer or null") from exc
    result["doi"] = str(result.get("doi") or "").strip()
    result["venue"] = str(result.get("venue") or "").strip()
    result["breakthrough_evidence"] = bool(result.get("breakthrough_evidence", False))
    return result


def validate_web_source_cards(
    *, discovery_pool_path: Path, source_cards_path: Path, support_map_path: Path
) -> dict[str, Any]:
    """Validate exact one-to-one coverage between a frozen queue and source cards."""
    discovery = _load_discovery(discovery_pool_path)
    cards = read_jsonl(source_cards_path)
    support_rows = read_jsonl(support_map_path)
    support_by_id: dict[str, dict[str, Any]] = {}
    for support in support_rows:
        item_id = _require_text(support.get("item_id"), "item_id", item_id="support_map")
        if item_id in support_by_id:
            raise R5DataError(f"duplicate support-map item_id: {item_id}")
        dimensions = support.get("supported_dimensions")
        if not isinstance(dimensions, list):
            raise R5DataError(f"{item_id}: supported_dimensions must be a list")
        normalized = [str(value).strip() for value in dimensions if str(value).strip()]
        unknown = sorted(set(normalized) - _SUPPORT_DIMENSIONS)
        if unknown:
            raise R5DataError(f"{item_id}: unknown supported dimensions={unknown}")
        if len(normalized) != len(set(normalized)):
            raise R5DataError(f"{item_id}: duplicate supported dimensions")
        support_by_id[item_id] = {
            "supported_dimensions": sorted(normalized),
            "annotation_basis": _require_text(
                support.get("annotation_basis"), "annotation_basis", item_id=item_id
            ),
        }
    discovery_by_id: dict[str, dict[str, Any]] = {}
    for row in discovery:
        item_id = _discovery_item_id(row)
        if not item_id:
            raise R5DataError("discovery row is missing _r5.stable_problem_id")
        if item_id in discovery_by_id:
            raise R5DataError(f"duplicate discovery item_id: {item_id}")
        discovery_by_id[item_id] = row

    validated_cards: list[dict[str, Any]] = []
    card_ids: set[str] = set()
    source_urls: set[tuple[str, str]] = set()
    for card in cards:
        item_id = _require_text(card.get("item_id"), "item_id", item_id="source_card")
        if item_id in card_ids:
            raise R5DataError(f"duplicate source-card item_id: {item_id}")
        card_ids.add(item_id)
        if item_id not in discovery_by_id:
            raise R5DataError(f"source card has unknown item_id: {item_id}")
        cluster = discovery_by_id[item_id]
        if str(card.get("retrieval_backend") or "").strip() != "web_evidence":
            raise R5DataError(f"{item_id}: retrieval_backend must be web_evidence")
        if str(card.get("evidence_version") or "").strip() != WEB_EVIDENCE_VERSION:
            raise R5DataError(f"{item_id}: evidence_version must be {WEB_EVIDENCE_VERSION}")
        question = _require_text(card.get("research_question"), "research_question", item_id=item_id)
        domain = _require_text(card.get("domain"), "domain", item_id=item_id)
        if question != str(cluster.get("canonical_problem") or "").strip():
            raise R5DataError(f"{item_id}: research_question does not exactly match discovery")
        if domain != str(cluster.get("domain") or "").strip():
            raise R5DataError(f"{item_id}: domain does not exactly match discovery")
        status = str(card.get("search_result_status") or "").strip().lower()
        if status not in _SOURCE_STATUSES:
            raise R5DataError(f"{item_id}: invalid search_result_status={status!r}")
        queries = card.get("queries")
        if not isinstance(queries, list) or not queries:
            raise R5DataError(f"{item_id}: queries must be a non-empty list")
        normalized_queries: list[dict[str, str]] = []
        for query_index, query in enumerate(queries):
            if not isinstance(query, dict):
                raise R5DataError(f"{item_id}: query[{query_index}] is not an object")
            normalized_queries.append({
                "criterion": _require_text(
                    query.get("criterion"), f"query[{query_index}].criterion", item_id=item_id
                ),
                "query": _require_text(
                    query.get("query"), f"query[{query_index}].query", item_id=item_id
                ),
            })
        sources = card.get("sources")
        if not isinstance(sources, list) or not sources:
            raise R5DataError(f"{item_id}: sources must include at least the frozen seed source")
        normalized_sources = []
        for source_index, source in enumerate(sources):
            normalized = _validate_source(source, item_id=item_id, index=source_index)
            dedupe_key = (item_id, normalized["url"])
            if dedupe_key in source_urls:
                raise R5DataError(f"{item_id}: duplicate source URL {normalized['url']}")
            source_urls.add(dedupe_key)
            normalized_sources.append(normalized)
        if status == "no_indexed_result" and any(
            source["source_quality"] != "unverified" for source in normalized_sources
        ):
            raise R5DataError(
                f"{item_id}: no_indexed_result may contain only unverified frozen seed sources"
            )
        support = support_by_id.get(item_id)
        if support is None:
            raise R5DataError(f"{item_id}: support-map row is missing")
        dimensions = set(support["supported_dimensions"])
        if status == "no_indexed_result" and dimensions:
            raise R5DataError(f"{item_id}: no_indexed_result cannot support evidence dimensions")
        exact_ai_exists = any(
            source["relevance"] == "exact" and source["ai_primary_method"] == "yes"
            for source in normalized_sources
        )
        if ("existing_ai_attempts" in dimensions) != exact_ai_exists:
            raise R5DataError(
                f"{item_id}: existing_ai_attempts support must match exact AI-primary sources"
            )
        validated_cards.append({
            **card,
            "item_id": item_id,
            "research_question": question,
            "domain": domain,
            "search_result_status": status,
            "queries": normalized_queries,
            "sources": normalized_sources,
            "supported_dimensions": support["supported_dimensions"],
            "support_annotation_basis": support["annotation_basis"],
        })

    missing = sorted(set(discovery_by_id) - card_ids)
    extra = sorted(card_ids - set(discovery_by_id))
    if missing or extra:
        raise R5DataError(f"source-card coverage mismatch: missing={missing}, extra={extra}")
    support_missing = sorted(set(discovery_by_id) - set(support_by_id))
    support_extra = sorted(set(support_by_id) - set(discovery_by_id))
    if support_missing or support_extra:
        raise R5DataError(
            f"support-map coverage mismatch: missing={support_missing}, extra={support_extra}"
        )
    ordered_cards = [next(card for card in validated_cards if card["item_id"] == item_id)
                     for item_id in discovery_by_id]
    return {
        "discovery": discovery,
        "cards": ordered_cards,
        "discovery_by_id": discovery_by_id,
        "counts": {
            "items": len(ordered_cards),
            "sources": sum(len(card["sources"]) for card in ordered_cards),
            "exact_ai_primary_sources": sum(
                source["relevance"] == "exact" and source["ai_primary_method"] == "yes"
                for card in ordered_cards for source in card["sources"]
            ),
            "supported_dimension_counts": {
                dimension: sum(
                    dimension in card["supported_dimensions"] for card in ordered_cards
                )
                for dimension in sorted(_SUPPORT_DIMENSIONS)
            },
        },
    }


def slice_web_evidence_queue(
    *,
    input_path: Path,
    start_index: int,
    end_index: int,
    output_dir: Path,
    tranche_id: str,
) -> dict[str, Any]:
    """Freeze a one-based inclusive queue slice for parallel web retrieval."""
    rows = _load_discovery(input_path)
    if start_index < 1 or end_index < start_index or end_index > len(rows):
        raise R5DataError(
            f"invalid queue slice [{start_index}, {end_index}] for {len(rows)} rows"
        )
    tranche = str(tranche_id or "").strip()
    if not tranche:
        raise R5DataError("tranche_id must be non-empty")
    selected = rows[start_index - 1:end_index]
    item_ids = [_discovery_item_id(row) for row in selected]
    if any(not item_id for item_id in item_ids):
        raise R5DataError("queue slice contains a row without _r5.stable_problem_id")
    if len(item_ids) != len(set(item_ids)):
        raise R5DataError("queue slice contains duplicate stable problem IDs")

    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "queue.jsonl"
    json_path = output_dir / "queue.json"
    write_jsonl(jsonl_path, selected)
    write_json(json_path, selected)
    manifest = artifact_manifest(
        {"input_queue": input_path, "queue_jsonl": jsonl_path, "queue_json": json_path},
        stage="web_evidence_queue_slice",
        tranche_id=tranche,
        source_start_index=start_index,
        source_end_index=end_index,
        item_count=len(selected),
        item_ids=item_ids,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def merge_web_source_card_parts(
    *,
    discovery_pool_path: Path,
    source_card_parts: list[Path],
    support_map_parts: list[Path],
    output_dir: Path,
) -> dict[str, Any]:
    """Merge disjoint retrieval checkpoints and validate exact queue coverage."""
    if not source_card_parts or len(source_card_parts) != len(support_map_parts):
        raise R5DataError(
            "source-card and support-map part lists must be non-empty and have equal length"
        )
    cards: list[dict[str, Any]] = []
    supports: list[dict[str, Any]] = []
    for card_path, support_path in zip(source_card_parts, support_map_parts, strict=True):
        cards.extend(read_jsonl(card_path))
        supports.extend(read_jsonl(support_path))

    output_dir.mkdir(parents=True, exist_ok=True)
    staged_cards = output_dir / ".source_cards.candidate.jsonl"
    staged_supports = output_dir / ".dimension_support.candidate.jsonl"
    write_jsonl(staged_cards, cards)
    write_jsonl(staged_supports, supports)
    try:
        validated = validate_web_source_cards(
            discovery_pool_path=discovery_pool_path,
            source_cards_path=staged_cards,
            support_map_path=staged_supports,
        )
        order = [_discovery_item_id(row) for row in validated["discovery"]]
        card_by_id = {str(row["item_id"]): row for row in cards}
        support_by_id = {str(row["item_id"]): row for row in supports}
        cards_path = output_dir / "source_cards.jsonl"
        support_path = output_dir / "dimension_support.jsonl"
        write_jsonl(cards_path, [card_by_id[item_id] for item_id in order])
        write_jsonl(support_path, [support_by_id[item_id] for item_id in order])
    finally:
        staged_cards.unlink(missing_ok=True)
        staged_supports.unlink(missing_ok=True)

    part_artifacts: dict[str, Path] = {"discovery_pool": discovery_pool_path}
    for index, path in enumerate(source_card_parts, start=1):
        part_artifacts[f"source_card_part_{index:03d}"] = path
    for index, path in enumerate(support_map_parts, start=1):
        part_artifacts[f"support_map_part_{index:03d}"] = path
    part_artifacts.update({"source_cards": cards_path, "support_map": support_path})
    manifest = artifact_manifest(
        part_artifacts,
        stage="web_evidence_source_card_merge",
        part_count=len(source_card_parts),
        **validated["counts"],
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def merge_web_model_stage_parts(
    *,
    discovery_pool_path: Path,
    stage: str,
    part_paths: list[Path],
    model_call_parts: list[Path],
    output_dir: Path,
) -> dict[str, Any]:
    """Merge parallel grounded-model checkpoints with exact item coverage."""
    stage_name = str(stage or "").strip().lower()
    stage_specs = {
        "dossier": ("dossiers.jsonl", _DOSSIER_FIELDS),
        "solved": ("solved_assessments.jsonl", _SOLVED_FIELDS),
    }
    if stage_name not in stage_specs:
        raise R5DataError(f"unsupported web model stage: {stage_name!r}")
    if not part_paths or len(part_paths) != len(model_call_parts):
        raise R5DataError(
            "model-stage and model-call part lists must be non-empty and have equal length"
        )
    discovery = _load_discovery(discovery_pool_path)
    order = [_discovery_item_id(row) for row in discovery]
    if any(not item_id for item_id in order) or len(order) != len(set(order)):
        raise R5DataError("discovery queue has missing or duplicate stable problem IDs")

    rows: list[dict[str, Any]] = []
    calls: list[dict[str, Any]] = []
    for part_path, calls_path in zip(part_paths, model_call_parts, strict=True):
        rows.extend(read_jsonl(part_path))
        calls.extend(read_jsonl(calls_path))
    required_fields = stage_specs[stage_name][1]
    row_by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        metadata = row.get("_r5_web_evidence")
        if not isinstance(metadata, dict):
            raise R5DataError(f"{stage_name} row is missing _r5_web_evidence metadata")
        item_id = _require_text(metadata.get("item_id"), "item_id", item_id=stage_name)
        if item_id in row_by_id:
            raise R5DataError(f"duplicate {stage_name} item_id: {item_id}")
        missing_fields = sorted(required_fields - set(row))
        if missing_fields:
            raise R5DataError(f"{item_id}: {stage_name} row missing fields={missing_fields}")
        row_by_id[item_id] = row
    missing = sorted(set(order) - set(row_by_id))
    extra = sorted(set(row_by_id) - set(order))
    if missing or extra:
        raise R5DataError(
            f"{stage_name} coverage mismatch: missing={missing}, extra={extra}"
        )

    call_by_id: dict[str, dict[str, Any]] = {}
    for call in calls:
        item_id = _require_text(call.get("item_id"), "item_id", item_id="model_call")
        if item_id in call_by_id:
            raise R5DataError(f"duplicate {stage_name} model-call item_id: {item_id}")
        if str(call.get("stage") or "").strip() != stage_name:
            raise R5DataError(f"{item_id}: model-call stage does not match {stage_name}")
        call_by_id[item_id] = call
    call_missing = sorted(set(order) - set(call_by_id))
    call_extra = sorted(set(call_by_id) - set(order))
    if call_missing or call_extra:
        raise R5DataError(
            f"{stage_name} model-call coverage mismatch: "
            f"missing={call_missing}, extra={call_extra}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / stage_specs[stage_name][0]
    calls_path = output_dir / "model_calls.jsonl"
    write_jsonl(output_path, [row_by_id[item_id] for item_id in order])
    write_jsonl(calls_path, [call_by_id[item_id] for item_id in order])
    artifacts: dict[str, Path] = {
        "discovery_pool": discovery_pool_path,
        stage_name: output_path,
        "model_calls": calls_path,
    }
    for index, path in enumerate(part_paths, start=1):
        artifacts[f"{stage_name}_part_{index:03d}"] = path
    for index, path in enumerate(model_call_parts, start=1):
        artifacts[f"model_call_part_{index:03d}"] = path
    manifest = artifact_manifest(
        artifacts,
        stage=f"web_evidence_{stage_name}_merge",
        part_count=len(part_paths),
        item_count=len(order),
        models=sorted({str(call.get("model") or "") for call in calls}),
        total_http_retries=sum(max(int(call.get("attempts", 1)) - 1, 0) for call in calls),
        total_validation_retries=sum(
            max(int(call.get("validation_attempts", 1)) - 1, 0) for call in calls
        ),
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def merge_agent3_ranked_parts(
    *, discovery_pool_path: Path, part_paths: list[Path], output_dir: Path
) -> dict[str, Any]:
    """Merge stable-ID Agent3 shards and recompute a global deterministic rank."""
    if not part_paths:
        raise R5DataError("Agent3 part list must be non-empty")
    discovery = _load_discovery(discovery_pool_path)
    expected_ids = [_discovery_item_id(row) for row in discovery]
    if any(not item_id for item_id in expected_ids) or len(expected_ids) != len(set(expected_ids)):
        raise R5DataError("Agent3 discovery queue has missing or duplicate stable IDs")
    rows: list[dict[str, Any]] = []
    for part_path in part_paths:
        rows.extend(read_jsonl(part_path))
    required = {
        "item_id",
        "overall_class",
        "total_score",
        "confidence",
        "judge_provider",
        "judge_model",
    }
    by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        item_id = _require_text(row.get("item_id"), "item_id", item_id="agent3")
        if item_id in by_id:
            raise R5DataError(f"duplicate Agent3 item_id: {item_id}")
        missing = sorted(required - set(row))
        if missing:
            raise R5DataError(f"{item_id}: Agent3 row missing fields={missing}")
        if str(row.get("overall_class") or "").upper() not in {"A", "B", "C", "D"}:
            raise R5DataError(f"{item_id}: invalid Agent3 overall_class")
        by_id[item_id] = dict(row)
    missing_ids = sorted(set(expected_ids) - set(by_id))
    extra_ids = sorted(set(by_id) - set(expected_ids))
    if missing_ids or extra_ids:
        raise R5DataError(
            f"Agent3 coverage mismatch: missing={missing_ids}, extra={extra_ids}"
        )
    providers = {str(row.get("judge_provider") or "") for row in rows}
    models = {str(row.get("judge_model") or "") for row in rows}
    if len(providers) != 1 or len(models) != 1 or "" in providers or "" in models:
        raise R5DataError(
            f"Agent3 shards mix or omit judge provenance: providers={providers}, models={models}"
        )
    class_order = {"A": 4, "B": 3, "C": 2, "D": 1}
    ordered = sorted(
        by_id.values(),
        key=lambda row: (
            -class_order[str(row["overall_class"]).upper()],
            -int(row["total_score"]),
            -float(row["confidence"]),
            str(row["item_id"]),
        ),
    )
    for rank, row in enumerate(ordered, start=1):
        row["shard_rank"] = row.get("rank")
        row["rank"] = rank

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "ranked.jsonl"
    write_jsonl(output_path, ordered)
    artifacts: dict[str, Path] = {
        "discovery_pool": discovery_pool_path,
        "ranked": output_path,
    }
    for index, path in enumerate(part_paths, start=1):
        artifacts[f"ranked_part_{index:03d}"] = path
    manifest = artifact_manifest(
        artifacts,
        stage="web_evidence_agent3_merge",
        part_count=len(part_paths),
        item_count=len(ordered),
        judge_provider=next(iter(providers)),
        judge_model=next(iter(models)),
        class_counts=dict(Counter(str(row["overall_class"]).upper() for row in ordered)),
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def _validate_dossier_payload(payload: dict[str, Any]) -> dict[str, Any]:
    if set(payload) != _DOSSIER_FIELDS:
        raise R5DataError(
            f"dossier fields mismatch: expected={sorted(_DOSSIER_FIELDS)}, got={sorted(payload)}"
        )
    result: dict[str, Any] = {}
    for field in sorted(_DOSSIER_FIELDS - {"missing_evidence"}):
        result[field] = _require_text(payload.get(field), field, item_id="model_dossier")
    missing = payload.get("missing_evidence")
    if not isinstance(missing, list):
        raise R5DataError("model_dossier: missing_evidence must be a list")
    normalized_missing = [str(value).strip() for value in missing if str(value).strip()]
    unknown = sorted(set(normalized_missing) - _MISSING_LABELS)
    if unknown:
        raise R5DataError(f"model_dossier: unknown missing_evidence labels={unknown}")
    if len(normalized_missing) != len(set(normalized_missing)):
        raise R5DataError("model_dossier: duplicate missing_evidence labels")
    result["missing_evidence"] = normalized_missing
    return result


def _required_missing_for_card(card: dict[str, Any]) -> set[str]:
    supported = set(card["supported_dimensions"])
    required = set(_SUPPORT_DIMENSIONS) - supported
    exact_quality = any(
        source["relevance"] == "exact"
        and source["source_quality"] in {"high", "moderate"}
        for source in card["sources"]
    )
    if not exact_quality:
        required.add("evidence_quality")
    return required


def _validate_dossier_for_card(
    payload: dict[str, Any], *, card: dict[str, Any]
) -> dict[str, Any]:
    result = _validate_dossier_payload(payload)
    missing = set(result["missing_evidence"])
    required = _required_missing_for_card(card)
    if missing != required:
        raise R5DataError(
            "missing_evidence must be the exact complement of the audited support map; "
            f"absent={sorted(required - missing)}, unexpected={sorted(missing - required)}"
        )
    return result


def _dossier_prompt(card: dict[str, Any], cluster: dict[str, Any]) -> tuple[str, str]:
    system = (
        "You synthesize evidence dossiers for a scientific benchmark. Use ONLY the frozen "
        "source card. Never infer that a dataset, simulator, benchmark, bottleneck, or AI "
        "method exists unless a source summary explicitly supports it. Negative evidence "
        "must be stated as missing, not repaired with general knowledge. Direct scientific "
        "studies are evidence about the problem but are not automatically AI attempts. "
        "The card's supported_dimensions field is an audited annotation: synthesize positive "
        "evidence for every supported dimension and use an explicit no-evidence statement for "
        "every unsupported dimension. Experimental measurements, cohorts, trials, numerical "
        "simulations, and automatic verifiers all count as data-or-simulator feedback. "
        "Return one JSON object with exactly the requested fields and no prose."
    )
    schema = {
        "problem_description": "source-grounded description",
        "search_space_evidence": "supported evidence or explicit no-evidence statement",
        "objective_function_evidence": "supported metric/objective or explicit no-evidence statement",
        "data_or_simulator_evidence": "supported data/simulator/verifier or explicit no-evidence statement",
        "existing_ai_attempts": "only exact/adjacent AI-primary sources; distinguish relevance",
        "current_bottlenecks": "documented incumbent limits or explicit no-evidence statement",
        "validation_path": "feasible source-grounded validation or explicit no-evidence statement",
        "missing_evidence": sorted(_MISSING_LABELS),
    }
    user = (
        "Synthesize the dossier. For this audited card, missing_evidence MUST equal exactly "
        f"{json.dumps(sorted(_required_missing_for_card(card)))}. Do not add or omit labels.\n\n"
        f"Discovery metadata:\n{json.dumps(cluster, ensure_ascii=False, sort_keys=True)}\n\n"
        f"Frozen source card:\n{json.dumps(card, ensure_ascii=False, sort_keys=True)}\n\n"
        f"Output schema:\n{json.dumps(schema, ensure_ascii=False, sort_keys=True)}"
    )
    return system, user


def _references(card: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "source": "web_evidence",
            "source_id": source["url"],
            "title": source["title"],
            "abstract": source["evidence_summary"],
            "url": source["url"],
            "domain": card["domain"],
            "published_year": source.get("publication_year"),
            "score": 0.0,
            "raw": {
                "doi": source.get("doi", ""),
                "venue": source.get("venue", ""),
                "venue_tier": source["venue_tier"],
                "relevance": source["relevance"],
                "ai_primary_method": source["ai_primary_method"],
                "source_quality": source["source_quality"],
                "breakthrough_evidence": source["breakthrough_evidence"],
                "retrieval_backend": "web_evidence",
            },
        }
        for source in card["sources"]
    ]


def _search_trace(card: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "round": index,
            "tool": "web_evidence",
            "criterion": query["criterion"],
            "query": query["query"],
            "thought": "Frozen user-authorized web-search query.",
            "got": len(card["sources"]),
        }
        for index, query in enumerate(card["queries"], start=1)
    ]


def _resume_rows(
    path: Path,
    *,
    metadata_key: str,
    model: str,
    input_sha: str,
    support_map_sha: str,
    protocol_version: str,
) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = read_jsonl(path)
    for row in rows:
        metadata = row.get(metadata_key) or {}
        if (metadata.get("model") != model
                or metadata.get("source_cards_sha256") != input_sha
                or metadata.get("support_map_sha256") != support_map_sha
                or metadata.get("protocol_version") != protocol_version):
            raise R5DataError(
                f"cannot resume {path}: model, input hash, or protocol version changed"
            )
    return rows


def build_web_dossiers(
    *,
    discovery_pool_path: Path,
    source_cards_path: Path,
    support_map_path: Path,
    output_dir: Path,
    model: str,
    settings: ApiSettings,
    limit: int | None = None,
    chat_fn: Callable[..., tuple[dict[str, Any], dict[str, Any]]] = strict_validated_chat_json,
    preflight_fn: Callable[..., dict[str, Any]] = preflight_exact_model,
) -> dict[str, Any]:
    bundle = validate_web_source_cards(
        discovery_pool_path=discovery_pool_path,
        source_cards_path=source_cards_path,
        support_map_path=support_map_path,
    )
    cards = bundle["cards"][:limit] if limit is not None else bundle["cards"]
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "dossiers.jsonl"
    calls_path = output_dir / "model_calls.jsonl"
    source_sha = sha256_file(source_cards_path)
    support_sha = sha256_file(support_map_path)
    preflight = preflight_fn(model, settings)
    rows = _resume_rows(
        output_path, metadata_key="_r5_web_evidence", model=model, input_sha=source_sha,
        support_map_sha=support_sha,
        protocol_version=DOSSIER_SYNTHESIS_VERSION,
    )
    calls = read_jsonl(calls_path) if calls_path.exists() else []
    completed = {str((row.get("_r5_web_evidence") or {}).get("item_id")) for row in rows}
    for card in cards:
        item_id = card["item_id"]
        if item_id in completed:
            continue
        cluster = bundle["discovery_by_id"][item_id]
        system, user = _dossier_prompt(card, cluster)
        payload, call_meta = chat_fn(
            model=model,
            system_prompt=system,
            user_prompt=user,
            settings=settings,
            max_tokens=min(settings.agent2_max_tokens, 6000),
            validator=lambda value, active_card=card: _validate_dossier_for_card(
                value, card=active_card
            ),
            temperature=0.0,
            retries=settings.retries,
            validation_retries=2,
            seed=20260716 + len(rows),
            extra_payload={"chat_template_kwargs": {"enable_thinking": False}},
        )
        row = {
            "problem_name": card["research_question"],
            "domain": card["domain"],
            **payload,
            "references": _references(card),
            "search_trace": _search_trace(card),
            "topic_id": str(cluster.get("topic_id") or ""),
            "_r5_web_evidence": {
                "item_id": item_id,
                "evidence_version": WEB_EVIDENCE_VERSION,
                "retrieval_backend": "web_evidence",
                "protocol_version": DOSSIER_SYNTHESIS_VERSION,
                "retrieved_at": card.get("retrieved_at"),
                "search_result_status": card["search_result_status"],
                "model": model,
                "source_cards_sha256": source_sha,
                "support_map_sha256": support_sha,
            },
        }
        rows.append(row)
        calls.append({"item_id": item_id, "stage": "dossier", "model": model, **call_meta})
        write_jsonl(output_path, rows)
        write_jsonl(calls_path, calls)
    expected_ids = [card["item_id"] for card in cards]
    actual_ids = [str((row.get("_r5_web_evidence") or {}).get("item_id")) for row in rows]
    if actual_ids != expected_ids:
        raise R5DataError(f"dossier output order/coverage mismatch: expected={expected_ids}, got={actual_ids}")
    manifest = artifact_manifest(
        {"discovery_pool": discovery_pool_path, "source_cards": source_cards_path,
         "support_map": support_map_path,
         "dossiers": output_path, "model_calls": calls_path},
        stage="web_evidence_dossier_synthesis",
        evidence_version=WEB_EVIDENCE_VERSION,
        protocol_version=DOSSIER_SYNTHESIS_VERSION,
        retrieval_backend="web_evidence",
        model=model,
        model_preflight=preflight,
        item_count=len(rows),
        source_count=sum(len(card["sources"]) for card in cards),
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def _exact_ai_sources(card: dict[str, Any]) -> list[dict[str, Any]]:
    return [source for source in card["sources"]
            if source["relevance"] == "exact" and source["ai_primary_method"] == "yes"]


def _canonical_evidence_url(value: Any) -> str:
    """Normalize DOI URLs without treating different publisher URLs as equivalent."""
    raw = str(value or "").strip()
    if not raw:
        return ""
    parsed = urlsplit(raw)
    host = parsed.netloc.casefold()
    if host not in {"doi.org", "dx.doi.org"}:
        return raw
    path = parsed.path.rstrip("/").casefold()
    return urlunsplit(("https", "doi.org", path, "", ""))


def _validate_solved_payload(payload: dict[str, Any], *, card: dict[str, Any]) -> dict[str, Any]:
    if set(payload) != _SOLVED_FIELDS:
        raise R5DataError(
            f"solved fields mismatch: expected={sorted(_SOLVED_FIELDS)}, got={sorted(payload)}"
        )
    level = payload.get("solved_level")
    if isinstance(level, str) and level.strip().isdigit():
        level = int(level.strip())
    if isinstance(level, bool) or not isinstance(level, int) or level not in _SOLVED_LABELS:
        raise R5DataError("solved_level must be an integer from 1 to 5")
    confidence = payload.get("confidence")
    if isinstance(confidence, str):
        try:
            confidence = float(confidence.strip())
        except ValueError as exc:
            raise R5DataError("confidence string must contain a number") from exc
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise R5DataError("confidence must be numeric")
    confidence = float(confidence)
    if not 0.0 <= confidence <= 1.0:
        raise R5DataError("confidence must be in [0, 1]")
    key_url = str(payload.get("key_paper_url") or "").strip()
    exact_ai = _exact_ai_sources(card)
    exact_ai_urls = {source["url"] for source in exact_ai}
    exact_ai_urls_by_canonical = {
        _canonical_evidence_url(source["url"]): source["url"] for source in exact_ai
    }
    if not exact_ai and level != 1:
        raise R5DataError("without an exact AI-primary source, solved_level must be 1")
    if exact_ai and level < 2:
        raise R5DataError("an exact AI-primary source requires solved_level of at least 2")
    if level == 1 and key_url:
        raise R5DataError("level 1 must have an empty key_paper_url")
    if level > 1 and key_url not in exact_ai_urls:
        key_url = exact_ai_urls_by_canonical.get(_canonical_evidence_url(key_url), key_url)
    if level > 1 and key_url not in exact_ai_urls:
        raise R5DataError("level >1 requires a key URL from an exact AI-primary source")
    top_exact_ai = [source for source in exact_ai if source["venue_tier"] in {"tier1", "tier2"}]
    if level >= 3 and len(top_exact_ai) < 2:
        raise R5DataError("level >=3 requires at least two exact top-venue AI-primary sources")
    breakthrough = [source for source in top_exact_ai
                    if source["source_quality"] == "high" and source["breakthrough_evidence"]]
    if level >= 4 and not breakthrough:
        raise R5DataError("level >=4 requires explicit high-quality breakthrough evidence")
    missing = payload.get("missing_evidence")
    if isinstance(missing, str):
        missing = [missing] if missing.strip() else []
    if not isinstance(missing, list):
        raise R5DataError("solved missing_evidence must be a list")
    return {
        "solved_level": level,
        "key_paper_url": key_url,
        "reasoning": _require_text(payload.get("reasoning"), "reasoning", item_id="solved"),
        "missing_evidence": [str(value).strip() for value in missing if str(value).strip()],
        "confidence": confidence,
    }


def _solved_prompt(card: dict[str, Any], dossier: dict[str, Any]) -> tuple[str, str]:
    system = (
        "You are a strict reviewer assessing how thoroughly AI has solved an exact scientific "
        "problem. Use ONLY the frozen source card and dossier. A non-AI study may show that the "
        "scientific question has been studied or answered, but it is not evidence that AI solved "
        "the problem. Adjacent AI work is not exact-problem evidence. Return one JSON object only."
    )
    rubric = {
        1: "No exact AI-primary solution paper detected.",
        2: "One or more exact but sporadic AI-primary attempts; no top-venue breakthrough.",
        3: "At least two exact top-venue AI-primary papers; active SOTA effort, no dominant solution.",
        4: "Explicit top-venue AI breakthrough on the core metric, but important gaps remain.",
        5: "AI decisively solves the problem and is an established benchmark at the ceiling.",
    }
    user = (
        f"Problem: {card['research_question']}\nDomain: {card['domain']}\n\n"
        f"Rubric:\n{json.dumps(rubric, ensure_ascii=False, sort_keys=True)}\n\n"
        f"Frozen source card:\n{json.dumps(card, ensure_ascii=False, sort_keys=True)}\n\n"
        f"Dossier:\n{json.dumps(dossier, ensure_ascii=False, sort_keys=True)}\n\n"
        "Output exactly these keys and JSON types: solved_level (integer), key_paper_url "
        "(string), reasoning (string), missing_evidence (JSON array of strings), confidence "
        "(unquoted JSON number from 0 to 1). key_paper_url is empty for level 1 and otherwise "
        "must exactly equal the URL "
        "of an exact AI-primary source in the card. No exact AI-primary source means level 1; "
        "one or more exact AI-primary sources means at least level 2."
    )
    return system, user


def assess_web_solved(
    *,
    discovery_pool_path: Path,
    source_cards_path: Path,
    support_map_path: Path,
    dossiers_path: Path,
    output_dir: Path,
    model: str,
    settings: ApiSettings,
    limit: int | None = None,
    chat_fn: Callable[..., tuple[dict[str, Any], dict[str, Any]]] = strict_validated_chat_json,
    preflight_fn: Callable[..., dict[str, Any]] = preflight_exact_model,
) -> dict[str, Any]:
    bundle = validate_web_source_cards(
        discovery_pool_path=discovery_pool_path,
        source_cards_path=source_cards_path,
        support_map_path=support_map_path,
    )
    cards = bundle["cards"][:limit] if limit is not None else bundle["cards"]
    dossier_by_question = {
        (str(row.get("problem_name") or "").strip(), str(row.get("domain") or "").strip()): row
        for row in read_jsonl(dossiers_path)
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "solved_assessments.jsonl"
    calls_path = output_dir / "model_calls.jsonl"
    source_sha = sha256_file(source_cards_path)
    support_sha = sha256_file(support_map_path)
    preflight = preflight_fn(model, settings)
    rows = _resume_rows(
        output_path, metadata_key="_r5_web_evidence", model=model, input_sha=source_sha,
        support_map_sha=support_sha,
        protocol_version=SOLVED_ASSESSMENT_VERSION,
    )
    calls = read_jsonl(calls_path) if calls_path.exists() else []
    completed = {str((row.get("_r5_web_evidence") or {}).get("item_id")) for row in rows}
    for rank, card in enumerate(cards, start=1):
        item_id = card["item_id"]
        if item_id in completed:
            continue
        key = (card["research_question"], card["domain"])
        dossier = dossier_by_question.get(key)
        if dossier is None:
            raise R5DataError(f"{item_id}: matching dossier is missing")
        system, user = _solved_prompt(card, dossier)
        payload, call_meta = chat_fn(
            model=model,
            system_prompt=system,
            user_prompt=user,
            settings=settings,
            max_tokens=min(settings.judge_max_tokens, 5000),
            validator=lambda value, active_card=card: _validate_solved_payload(
                value, card=active_card
            ),
            temperature=0.0,
            retries=settings.retries,
            validation_retries=2,
            seed=20261716 + len(rows),
            extra_payload={"chat_template_kwargs": {"enable_thinking": False}},
        )
        exact_ai = _exact_ai_sources(card)
        hit_rows = [
            {
                "title": source["title"],
                "url": source["url"],
                "year": source.get("publication_year"),
                "venue": source.get("venue", ""),
                "venue_tier": source["venue_tier"],
                "doi": source.get("doi", ""),
                "abstract_excerpt": source["evidence_summary"][:600],
            }
            for source in exact_ai
        ]
        row = {
            "cluster_rank": rank,
            "canonical_problem": card["research_question"],
            "domain": card["domain"],
            "solved_level": payload["solved_level"],
            "solved_label": _SOLVED_LABELS[payload["solved_level"]],
            "tier1_hits": [hit for hit in hit_rows if hit["venue_tier"] == "tier1"],
            "tier2_hits": [hit for hit in hit_rows if hit["venue_tier"] == "tier2"],
            "key_paper_url": payload["key_paper_url"],
            "reasoning": payload["reasoning"],
            "missing_evidence": payload["missing_evidence"],
            "confidence": payload["confidence"],
            "assessed_at": now_iso(),
            "source_run_id": f"r5-web-evidence-{source_sha[:12]}",
            "_r5_web_evidence": {
                "item_id": item_id,
                "evidence_version": WEB_EVIDENCE_VERSION,
                "retrieval_backend": "web_evidence",
                "protocol_version": SOLVED_ASSESSMENT_VERSION,
                "model": model,
                "source_cards_sha256": source_sha,
                "support_map_sha256": support_sha,
                "exact_ai_primary_source_count": len(exact_ai),
            },
        }
        rows.append(row)
        calls.append({"item_id": item_id, "stage": "solved", "model": model, **call_meta})
        write_jsonl(output_path, rows)
        write_jsonl(calls_path, calls)
    expected_ids = [card["item_id"] for card in cards]
    actual_ids = [str((row.get("_r5_web_evidence") or {}).get("item_id")) for row in rows]
    if actual_ids != expected_ids:
        raise R5DataError(f"solved output order/coverage mismatch: expected={expected_ids}, got={actual_ids}")
    manifest = artifact_manifest(
        {"discovery_pool": discovery_pool_path, "source_cards": source_cards_path,
         "support_map": support_map_path,
         "dossiers": dossiers_path, "solved_assessments": output_path,
         "model_calls": calls_path},
        stage="web_evidence_solved_assessment",
        evidence_version=WEB_EVIDENCE_VERSION,
        protocol_version=SOLVED_ASSESSMENT_VERSION,
        retrieval_backend="web_evidence",
        model=model,
        model_preflight=preflight,
        item_count=len(rows),
        solved_level_counts={
            str(level): sum(row["solved_level"] == level for row in rows)
            for level in _SOLVED_LABELS
        },
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def normalize_web_solved_provenance(
    *,
    input_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Create a new solved layer with deterministic source-card run IDs."""
    rows = read_jsonl(input_path)
    if not rows:
        raise R5DataError("solved provenance input is empty")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "solved_assessments.jsonl"
    if input_path.resolve() == output_path.resolve():
        raise R5DataError("solved provenance normalization must not overwrite its input")
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    changed = 0
    for row in rows:
        meta = row.get("_r5_web_evidence") or {}
        item_id = _require_text(meta.get("item_id"), "_r5_web_evidence.item_id", item_id="solved")
        if item_id in seen:
            raise R5DataError(f"duplicate solved item_id: {item_id}")
        seen.add(item_id)
        source_sha = str(meta.get("source_cards_sha256") or "").strip().lower()
        if len(source_sha) != 64 or any(char not in "0123456789abcdef" for char in source_sha):
            raise R5DataError(f"{item_id}: invalid source_cards_sha256")
        expected = f"r5-web-evidence-{source_sha[:12]}"
        current = str(row.get("source_run_id") or "").strip()
        if current not in {_LEGACY_PILOT_SOURCE_RUN_ID, expected}:
            raise R5DataError(
                f"{item_id}: unexpected source_run_id {current!r}; expected legacy or {expected!r}"
            )
        updated = dict(row)
        updated["source_run_id"] = expected
        normalized.append(updated)
        changed += int(current != expected)
    write_jsonl(output_path, normalized)
    manifest = artifact_manifest(
        {"input_solved": input_path, "normalized_solved": output_path},
        stage="web_evidence_solved_provenance_normalization",
        protocol_version=SOLVED_PROVENANCE_NORMALIZATION_VERSION,
        item_count=len(normalized),
        changed_rows=changed,
        unchanged_rows=len(normalized) - changed,
        source_run_id_definition="r5-web-evidence-<first12(source_cards_sha256)>",
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def summarize_web_maturity_pilot(
    *,
    candidates_path: Path,
    source_cards_path: Path,
    support_map_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Produce figure-ready R2 diagnostics for a stratified pipeline pilot."""
    candidates = read_jsonl(candidates_path)
    cards = read_jsonl(source_cards_path)
    supports = read_jsonl(support_map_path)
    card_by_id = {str(row.get("item_id") or ""): row for row in cards}
    support_by_id = {str(row.get("item_id") or ""): row for row in supports}
    if len(card_by_id) != len(cards) or len(support_by_id) != len(supports):
        raise R5DataError("duplicate item_id in source cards or support map")

    rows: list[dict[str, Any]] = []
    category_counts: Counter[str] = Counter()
    bottleneck_counts: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()
    solved_counts: Counter[int] = Counter()
    for candidate in candidates:
        item_id = str(candidate.get("item_id") or "").strip()
        if not item_id or item_id not in card_by_id or item_id not in support_by_id:
            raise R5DataError(f"{item_id or '<empty>'}: source card or support-map row missing")
        machine_class = str(candidate.get("agent3_overall_class") or "").strip().upper()
        if machine_class not in {"A", "B", "C", "D"}:
            raise R5DataError(f"{item_id}: invalid Agent3 class {machine_class!r}")
        try:
            solved_level = int(candidate.get("solved_level"))
        except (TypeError, ValueError) as exc:
            raise R5DataError(f"{item_id}: invalid solved_level") from exc
        if machine_class in {"A", "B"} and solved_level < 4:
            category = "ai_ready_open"
        elif machine_class in {"A", "B"}:
            category = "already_ai_mature_and_solved"
        elif machine_class == "C":
            category = "near_mature"
        else:
            category = "currently_immature"

        supported = set(support_by_id[item_id].get("supported_dimensions") or [])
        missing = sorted(set(_SUPPORT_DIMENSIONS) - supported)
        card = card_by_id[item_id]
        exact_quality = any(
            source.get("relevance") == "exact"
            and source.get("source_quality") in {"high", "moderate"}
            for source in card.get("sources") or []
        )
        if not exact_quality:
            missing.append("evidence_quality")
        ordered_missing = [name for name in _BOTTLENECK_ORDER if name in missing]
        dominant = ordered_missing[0] if ordered_missing else "none"
        if machine_class in {"C", "D"}:
            bottleneck_counts.update(ordered_missing)
        exact_ai_count = sum(
            source.get("relevance") == "exact"
            and source.get("ai_primary_method") == "yes"
            for source in card.get("sources") or []
        )
        category_counts[category] += 1
        class_counts[machine_class] += 1
        solved_counts[solved_level] += 1
        rows.append({
            "item_id": item_id,
            "research_question": candidate.get("research_question"),
            "broad_field": candidate.get("broad_field"),
            "broad_domain": candidate.get("broad_domain"),
            "agent1_tractability_stratum": (
                candidate.get("_r5_pre_evidence") or {}
            ).get("agent1_tractability_stratum"),
            "agent3_overall_class": machine_class,
            "solved_level": solved_level,
            "maturity_category": category,
            "supported_dimensions": sorted(supported),
            "missing_enabling_conditions": ordered_missing,
            "dominant_bottleneck": dominant,
            "exact_ai_primary_source_count": exact_ai_count,
        })

    for category in _MATURITY_CATEGORIES:
        category_counts.setdefault(category, 0)
    summary = {
        "analysis_scope": "pipeline_pilot_only",
        "sampling_design": "stratified_diagnostic_5_per_agent1_tractability_stratum",
        "prevalence_estimand_valid": False,
        "warning": (
            "This stratified pipeline pilot validates the retrieval and classification chain; "
            "unweighted proportions are not population prevalence estimates."
        ),
        "item_count": len(rows),
        "maturity_category_counts": dict(category_counts),
        "agent3_class_counts": dict(sorted(class_counts.items())),
        "solved_level_counts": {
            str(level): solved_counts.get(level, 0) for level in range(1, 6)
        },
        "cd_bottleneck_counts": {
            name: bottleneck_counts.get(name, 0) for name in _BOTTLENECK_ORDER
        },
        "retrieval_backend": "web_evidence",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "summary.json"
    rows_path = output_dir / "maturity_rows.jsonl"
    composition_path = output_dir / "fig3a_maturity_composition.jsonl"
    bottlenecks_path = output_dir / "fig3b_cd_bottlenecks.jsonl"
    report_path = output_dir / "REPORT.md"
    write_json(summary_path, summary)
    write_jsonl(rows_path, rows)
    write_jsonl(composition_path, [
        {"maturity_category": category, "count": category_counts[category]}
        for category in _MATURITY_CATEGORIES
    ])
    write_jsonl(bottlenecks_path, [
        {"bottleneck": name, "count": bottleneck_counts.get(name, 0)}
        for name in _BOTTLENECK_ORDER
    ])
    report = (
        "# R5 maturity pipeline pilot\n\n"
        "[VERIFIED] This artifact covers a stratified diagnostic pilot of "
        f"{len(rows)} problems (five per Agent1 tractability stratum). It is not a "
        "population prevalence estimate.\n\n"
        "## Maturity composition\n\n"
        "| Category | Count |\n|---|---:|\n"
        + "".join(
            f"| {category} | {category_counts[category]} |\n"
            for category in _MATURITY_CATEGORIES
        )
        + "\n## C/D bottlenecks\n\n"
        "| Missing enabling condition | Count |\n|---|---:|\n"
        + "".join(
            f"| {name} | {bottleneck_counts.get(name, 0)} |\n"
            for name in _BOTTLENECK_ORDER
        )
        + "\nCounts can overlap because one problem may lack multiple enabling conditions.\n"
    )
    atomic_write_text(report_path, report)
    manifest = artifact_manifest(
        {
            "candidates": candidates_path,
            "source_cards": source_cards_path,
            "support_map": support_map_path,
            "summary": summary_path,
            "maturity_rows": rows_path,
            "fig3a_maturity_composition": composition_path,
            "fig3b_cd_bottlenecks": bottlenecks_path,
            "report": report_path,
        },
        stage="web_evidence_maturity_pilot_summary",
        item_count=len(rows),
        prevalence_estimand_valid=False,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest
