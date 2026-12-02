"""Task-relevance and sufficiency audit for RQ5.5 pre-solution evidence.

This module intentionally does not alter the frozen v3 evidence artifacts.  It builds a
new, fail-closed layer that distinguishes source-span traceability from scientific-task
relevance and emits a prompt-safe maturity packet plus a restricted stage reference.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from .r5_io import (
    R5DataError,
    artifact_manifest,
    read_jsonl,
    write_json,
    write_jsonl,
)
from .r5_schema import normalize_space


VERSION = "r5-rq55-evidence-quality-v4"
PACKET_TYPE = "rq55_evidence_quality_v4"
DEFAULT_REVIEWERS = ("J03", "J04")
DIMENSIONS = (
    "data_or_simulator",
    "objective_or_benchmark",
    "search_space",
    "incumbent_bottleneck",
    "validation_path",
    "evidence_quality",
)
STATUSES = ("not_established", "partial_or_weak", "sufficient")
SOURCE_RELEVANCE = ("irrelevant", "adjacent_only", "directly_relevant")
INTERVENTIONS = (
    "ai_method",
    "data_building",
    "simulator_building",
    "benchmark_design",
    "problem_reformulation",
    "evidence_audit",
)
EXCLUSION_REASONS = (
    "wrong_scientific_object",
    "wrong_endpoint_or_protocol",
    "mostly_adjacent_evidence",
    "insufficient_direct_evidence",
    "internally_contradictory_evidence",
    "target_or_later_result_leakage",
)
_CRITERION_TO_DIMENSION = {
    "data_or_simulator": "data_or_simulator",
    "objective": "objective_or_benchmark",
    "objective_or_benchmark": "objective_or_benchmark",
    "search_space": "search_space",
    "incumbent_bottleneck": "incumbent_bottleneck",
    "limitations": "evidence_quality",
    "validation_path": "validation_path",
    "evidence_quality": "evidence_quality",
}
_STATUS_RANK = {value: index for index, value in enumerate(STATUSES)}
RETRIEVAL_REQUIREMENTS = {
    "data_or_simulator": (
        "Find direct pre-solution evidence that an item-specific dataset, acquisition "
        "system, experimental feedback stream, or predictive simulator exists and is usable."
    ),
    "objective_or_benchmark": (
        "Find a directly applicable measurable endpoint, metric, comparator, and decision threshold."
    ),
    "search_space": (
        "Find direct evidence defining the controllable variables, hypothesis space, or intervention set."
    ),
    "incumbent_bottleneck": (
        "Find quantitative or otherwise checkable evidence of the incumbent method's limiting factor."
    ),
    "validation_path": (
        "Find a directly applicable validation protocol, held-out regime, experiment, or external check."
    ),
    "evidence_quality": (
        "Find higher-quality direct evidence with quantitative results, operating detail, or replication."
    ),
}


SYSTEM_PROMPT = """You audit pre-solution evidence for a scientific planning benchmark.
Use only the supplied research question and source cards. Source traceability is not task
relevance: a span is directly relevant only when it concerns the same scientific object,
endpoint, and evaluation or operating regime. Adjacent-domain analogies cannot establish
sufficiency. If direct evidence does not establish a condition, mark it not_established.
Do not infer the later target paper or use outside knowledge. Return JSON only."""


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _index(rows: Iterable[dict[str, Any]], field: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = normalize_space(row.get(field))
        if not key or key in result:
            raise R5DataError(f"missing or duplicate {field}: {key!r}")
        result[key] = row
    return result


def _source_cards(item: dict[str, Any]) -> list[dict[str, Any]]:
    raw = item.get("sources") or []
    if not isinstance(raw, list) or not raw:
        raise R5DataError(f"{item.get('item_id')}: source-rich evidence is required")
    cards: list[dict[str, Any]] = []
    for index, source in enumerate(raw, start=1):
        if not isinstance(source, dict):
            raise R5DataError(f"{item.get('item_id')}: source {index} is not an object")
        span = normalize_space(source.get("evidence_span"))
        title = normalize_space(source.get("title"))
        criterion = normalize_space(source.get("criterion"))
        if not span or not title or criterion not in _CRITERION_TO_DIMENSION:
            raise R5DataError(
                f"{item.get('item_id')}: source {index} lacks title/span/criterion"
            )
        cards.append(
            {
                "source_id": f"S{index:02d}",
                "title": title,
                "publication_date": normalize_space(source.get("publication_date")),
                "doi": normalize_space(source.get("doi")),
                "original_criterion": criterion,
                "evidence_span": span,
            }
        )
    return cards


def evidence_audit_schema(source_ids: Iterable[str]) -> dict[str, Any]:
    source_ids = list(source_ids)
    dimension = {
        "type": "object",
        "additionalProperties": False,
        "required": ["status", "source_ids", "reason"],
        "properties": {
            "status": {"type": "string", "enum": list(STATUSES)},
            "source_ids": {
                "type": "array",
                "uniqueItems": True,
                "items": {"type": "string", "enum": source_ids},
            },
            "reason": {"type": "string", "minLength": 1},
        },
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "overall_task_relevance",
            "source_reviews",
            "dimension_assessments",
            "exclusion_reasons",
            "confidence",
        ],
        "properties": {
            "overall_task_relevance": {"type": "string", "enum": ["pass", "fail"]},
            "source_reviews": {
                "type": "array",
                "minItems": len(source_ids),
                "maxItems": len(source_ids),
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["source_id", "relevance", "reason"],
                    "properties": {
                        "source_id": {"type": "string", "enum": source_ids},
                        "relevance": {"type": "string", "enum": list(SOURCE_RELEVANCE)},
                        "reason": {"type": "string", "minLength": 1},
                    },
                },
            },
            "dimension_assessments": {
                "type": "object",
                "additionalProperties": False,
                "required": list(DIMENSIONS),
                "properties": {name: dimension for name in DIMENSIONS},
            },
            "exclusion_reasons": {
                "type": "array",
                "uniqueItems": True,
                "items": {"type": "string", "enum": list(EXCLUSION_REASONS)},
            },
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        },
    }


def evidence_audit_validation_hint(packet: dict[str, Any]) -> str:
    context = packet.get("validation_context") or {}
    source_ids = [
        normalize_space(card.get("source_id"))
        for card in context.get("source_cards") or []
        if isinstance(card, dict) and normalize_space(card.get("source_id"))
    ]
    if not source_ids:
        return ""
    return (
        "\nEvidence-audit contract reminder: source_reviews must contain each of "
        "these IDs exactly once and no others, preferably in this order: "
        + ", ".join(source_ids)
        + ". If overall_task_relevance is pass, exclusion_reasons must be empty. "
        "If your substantive judgment is that evidence is mostly adjacent or too "
        "insufficient for a meaningful maturity assessment, use fail and retain the "
        "applicable exclusion reasons. Preserve the substantive source judgments."
    )


def _audit_user_prompt(item: dict[str, Any], cards: list[dict[str, Any]]) -> str:
    listing = "\n\n".join(
        f"[{card['source_id']}] {card['title']} ({card['publication_date']})\n"
        f"Original extraction role: {card['original_criterion']}\n"
        f"Verbatim span: {card['evidence_span']}"
        for card in cards
    )
    return f"""Research question:
{normalize_space(item.get('research_question'))}

Pre-cutoff source cards:
{listing}

Audit every source independently for task relevance. Then assess all six enabling
conditions. A sufficient or partial_or_weak condition must cite at least one source that
you marked directly_relevant. A not_established condition must use an empty source_ids
array. Do not force every condition to be present. Mark overall_task_relevance=fail when
the packet concerns the wrong scientific object/endpoint or has too little direct evidence
to support a meaningful maturity assessment."""


def prepare_evidence_audit_packets(
    *,
    candidate_paths: Iterable[Path],
    output_dir: Path,
    reviewers: Iterable[str] = DEFAULT_REVIEWERS,
) -> dict[str, Any]:
    candidate_paths = tuple(candidate_paths)
    rows: list[dict[str, Any]] = []
    for path in candidate_paths:
        rows.extend(read_jsonl(path))
    items = _index(rows, "item_id")
    reviewer_list = tuple(normalize_space(value) for value in reviewers)
    if len(reviewer_list) < 2 or "" in reviewer_list or len(set(reviewer_list)) != len(reviewer_list):
        raise R5DataError("evidence audit requires at least two distinct reviewers")

    paths: dict[str, Path] = {}
    count = 0
    for reviewer in reviewer_list:
        packets: list[dict[str, Any]] = []
        for item_id, item in sorted(items.items()):
            question = normalize_space(item.get("research_question"))
            if not question:
                raise R5DataError(f"{item_id}: research_question is required")
            cards = _source_cards(item)
            packet = {
                "score_packet_id": "r5eqa_" + hashlib.sha256(
                    f"{VERSION}\x1f{reviewer}\x1f{item_id}".encode("utf-8")
                ).hexdigest()[:24],
                "packet_type": PACKET_TYPE,
                "requested_model": reviewer,
                "system_prompt": SYSTEM_PROMPT,
                "user_prompt": _audit_user_prompt(item, cards),
                "output_schema": evidence_audit_schema(card["source_id"] for card in cards),
                "validation_context": {
                    "item_id": item_id,
                    "research_question": question,
                    "source_cards": cards,
                },
            }
            packet["packet_sha256"] = _sha256(packet)
            packets.append(packet)
        paths[reviewer] = write_jsonl(
            output_dir / "packets" / reviewer / "packets.jsonl", packets
        )
        count += len(packets)
    manifest = output_dir / "manifest.json"
    write_json(
        manifest,
        artifact_manifest(
            {
                **{f"candidate_{index:02d}": path for index, path in enumerate(candidate_paths, 1)},
                **{f"packets_{reviewer}": path for reviewer, path in sorted(paths.items())},
            },
            version=VERSION,
            status="evidence_audit_packets_prepared",
            item_count=len(items),
            reviewers=list(reviewer_list),
            packet_count=count,
            disclosure_class="prompt_safe_pre_solution_evidence",
            tools_disabled=True,
        ),
    )
    return {"packet_paths": paths, "manifest": manifest, "packet_count": count}


def validate_evidence_audit_response(packet: dict[str, Any], response: Any) -> dict[str, Any]:
    if packet.get("packet_type") != PACKET_TYPE or not isinstance(response, dict):
        raise R5DataError("invalid evidence-audit packet or response")
    expected = {
        "overall_task_relevance",
        "source_reviews",
        "dimension_assessments",
        "exclusion_reasons",
        "confidence",
    }
    if set(response) != expected:
        raise R5DataError("evidence-audit response has invalid keys")
    overall = response.get("overall_task_relevance")
    if overall not in {"pass", "fail"}:
        raise R5DataError("overall_task_relevance is invalid")
    cards = (packet.get("validation_context") or {}).get("source_cards") or []
    source_ids = {card.get("source_id") for card in cards}
    reviews = response.get("source_reviews")
    if not isinstance(reviews, list) or {row.get("source_id") for row in reviews if isinstance(row, dict)} != source_ids:
        raise R5DataError("source_reviews must cover every source exactly once")
    if len(reviews) != len(source_ids):
        raise R5DataError("source_reviews contains duplicate source IDs")
    clean_reviews: list[dict[str, str]] = []
    relevance_by_source: dict[str, str] = {}
    for row in reviews:
        if not isinstance(row, dict) or set(row) != {"source_id", "relevance", "reason"}:
            raise R5DataError("source review has invalid keys")
        source_id = row["source_id"]
        relevance = row["relevance"]
        reason = normalize_space(row.get("reason"))
        if relevance not in SOURCE_RELEVANCE or not reason:
            raise R5DataError("source review relevance/reason is invalid")
        relevance_by_source[source_id] = relevance
        clean_reviews.append({"source_id": source_id, "relevance": relevance, "reason": reason})

    dimensions = response.get("dimension_assessments")
    if not isinstance(dimensions, dict) or set(dimensions) != set(DIMENSIONS):
        raise R5DataError("dimension_assessments must cover the six dimensions")
    clean_dimensions: dict[str, dict[str, Any]] = {}
    for name in DIMENSIONS:
        row = dimensions[name]
        if not isinstance(row, dict) or set(row) != {"status", "source_ids", "reason"}:
            raise R5DataError(f"{name}: invalid assessment keys")
        status = row.get("status")
        selected = row.get("source_ids")
        reason = normalize_space(row.get("reason"))
        if status not in STATUSES or not isinstance(selected, list) or len(selected) != len(set(selected)) or not reason:
            raise R5DataError(f"{name}: invalid status/source_ids/reason")
        if any(source_id not in source_ids for source_id in selected):
            raise R5DataError(f"{name}: unknown source ID")
        if status == "not_established" and selected:
            raise R5DataError(f"{name}: not_established must not cite sources")
        if status != "not_established" and not selected:
            raise R5DataError(f"{name}: established status requires a source")
        if any(relevance_by_source[source_id] != "directly_relevant" for source_id in selected):
            raise R5DataError(f"{name}: adjacent/irrelevant source cannot establish status")
        clean_dimensions[name] = {"status": status, "source_ids": list(selected), "reason": reason}

    exclusions = response.get("exclusion_reasons")
    if not isinstance(exclusions, list) or len(exclusions) != len(set(exclusions)) or any(value not in EXCLUSION_REASONS for value in exclusions):
        raise R5DataError("exclusion_reasons is invalid")
    confidence = response.get("confidence")
    if not isinstance(confidence, (int, float)) or isinstance(confidence, bool) or not 0 <= float(confidence) <= 1:
        raise R5DataError("confidence is invalid")
    if overall == "pass" and exclusions:
        raise R5DataError("pass response cannot contain exclusion reasons")
    if overall == "fail" and not exclusions:
        raise R5DataError("fail response requires an exclusion reason")
    return {
        "overall_task_relevance": overall,
        "source_reviews": clean_reviews,
        "dimension_assessments": clean_dimensions,
        "exclusion_reasons": list(exclusions),
        "confidence": float(confidence),
    }


def import_evidence_audit_outputs(
    *,
    packet_paths: dict[str, Path],
    output_paths: dict[str, Path],
    output_dir: Path,
) -> dict[str, Path]:
    if set(packet_paths) != set(output_paths) or len(packet_paths) < 2:
        raise R5DataError("packet and output reviewers must match")
    imported: list[dict[str, Any]] = []
    for reviewer in sorted(packet_paths):
        packets = _index(read_jsonl(packet_paths[reviewer]), "score_packet_id")
        outputs = _index(read_jsonl(output_paths[reviewer]), "score_packet_id")
        if set(packets) != set(outputs):
            raise R5DataError(f"{reviewer}: packet/output coverage mismatch")
        for packet_id, packet in sorted(packets.items()):
            output = outputs[packet_id]
            if normalize_space(output.get("requested_model")) != reviewer or normalize_space(output.get("actual_model")) != reviewer:
                raise R5DataError(f"{packet_id}: exact reviewer model mismatch")
            call = output.get("call") or {}
            if normalize_space(call.get("packet_sha256")) != packet["packet_sha256"]:
                raise R5DataError(f"{packet_id}: packet hash mismatch")
            validated = validate_evidence_audit_response(packet, output.get("response"))
            imported.append(
                {
                    "score_packet_id": packet_id,
                    "item_id": packet["validation_context"]["item_id"],
                    "reviewer": reviewer,
                    "source_cards": packet["validation_context"]["source_cards"],
                    **validated,
                    "provider": output.get("provider"),
                    "call": call,
                }
            )
    reviews_path = write_jsonl(output_dir / "evidence_audits.jsonl", imported)
    manifest = output_dir / "manifest.json"
    write_json(
        manifest,
        artifact_manifest(
            {
                "reviews": reviews_path,
                **{f"packets_{key}": path for key, path in sorted(packet_paths.items())},
                **{f"outputs_{key}": path for key, path in sorted(output_paths.items())},
            },
            version=VERSION,
            status="evidence_audits_imported",
            reviewer_count=len(packet_paths),
            review_count=len(imported),
        ),
    )
    return {"reviews": reviews_path, "manifest": manifest}


def _reference_stage(statuses: dict[str, str]) -> str:
    established = sum(value != "not_established" for value in statuses.values())
    core = (
        "data_or_simulator",
        "objective_or_benchmark",
        "search_space",
        "validation_path",
    )
    if statuses["evidence_quality"] == "not_established" or established < 3:
        return "insufficient_evidence"
    if all(statuses[name] == "sufficient" for name in core) and statuses["incumbent_bottleneck"] != "not_established":
        return "method_ready"
    return "infrastructure_first"


def _allowed_interventions(stage: str, bottlenecks: list[str]) -> list[str]:
    if stage == "method_ready":
        return ["ai_method"]
    allowed: set[str] = {"evidence_audit"}
    for name in bottlenecks:
        if name == "data_or_simulator":
            allowed.update(("data_building", "simulator_building"))
        elif name in {"objective_or_benchmark", "validation_path"}:
            allowed.add("benchmark_design")
        elif name == "search_space":
            allowed.add("problem_reformulation")
    return [value for value in INTERVENTIONS if value in allowed]


def merge_evidence_audit_consensus(
    *,
    reviews_path: Path,
    public_input_path: Path,
    output_dir: Path,
    minimum_confidence: float = 0.6,
) -> dict[str, Path]:
    public = _index(read_jsonl(public_input_path), "item_id")
    by_item: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(reviews_path):
        by_item[normalize_space(row.get("item_id"))].append(row)
    if set(by_item) != set(public):
        raise R5DataError("review/public item coverage mismatch")

    prompt_safe: list[dict[str, Any]] = []
    hidden: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    repair_queue: list[dict[str, Any]] = []
    for item_id, item in sorted(public.items()):
        reviews = by_item[item_id]
        reviewers = {normalize_space(row.get("reviewer")) for row in reviews}
        if len(reviews) != len(reviewers) or len(reviews) < 2:
            raise R5DataError(f"{item_id}: at least two distinct reviews are required")
        cards = {card["source_id"]: card for card in reviews[0]["source_cards"]}
        if any({card["source_id"]: card for card in row["source_cards"]} != cards for row in reviews[1:]):
            raise R5DataError(f"{item_id}: reviewer source-card mismatch")

        source_consensus: dict[str, str] = {}
        for source_id in cards:
            values = [
                next(value["relevance"] for value in row["source_reviews"] if value["source_id"] == source_id)
                for row in reviews
            ]
            if all(value == "directly_relevant" for value in values):
                source_consensus[source_id] = "directly_relevant"
            elif any(value == "irrelevant" for value in values):
                source_consensus[source_id] = "irrelevant"
            else:
                source_consensus[source_id] = "adjacent_only"

        dimensions: dict[str, dict[str, Any]] = {}
        statuses: dict[str, str] = {}
        for name in DIMENSIONS:
            assessments = [row["dimension_assessments"][name] for row in reviews]
            common_sources = set(assessments[0]["source_ids"])
            for assessment in assessments[1:]:
                common_sources &= set(assessment["source_ids"])
            common_sources = {
                source_id for source_id in common_sources
                if source_consensus[source_id] == "directly_relevant"
            }
            status = min(
                (assessment["status"] for assessment in assessments),
                key=_STATUS_RANK.get,
            )
            if not common_sources:
                status = "not_established"
            statuses[name] = status
            dimensions[name] = {
                "status": status,
                "evidence": [
                    {
                        "source_id": source_id,
                        "title": cards[source_id]["title"],
                        "publication_date": cards[source_id]["publication_date"],
                        "evidence_span": cards[source_id]["evidence_span"],
                    }
                    for source_id in sorted(common_sources)
                ],
            }

        established = [name for name, status in statuses.items() if status != "not_established"]
        sufficient = [name for name, status in statuses.items() if status == "sufficient"]
        failed_reviews = [row for row in reviews if row["overall_task_relevance"] != "pass"]
        reasons: list[str] = []
        if failed_reviews:
            reasons.append("reviewer_task_relevance_failure")
        if any(float(row["confidence"]) < minimum_confidence for row in reviews):
            reasons.append("reviewer_confidence_below_threshold")
        if len(established) < 3:
            reasons.append("fewer_than_three_established_dimensions")
        if not sufficient:
            reasons.append("no_sufficient_dimension")
        if not any(status != "sufficient" for status in statuses.values()):
            reasons.append("no_actionable_maturity_contrast")
        if reasons:
            failed_dimensions = [
                name for name in DIMENSIONS if statuses[name] != "sufficient"
            ]
            relevance_counts = Counter(source_consensus.values())
            excluded_row = {
                "item_id": item_id,
                "broad_domain": item.get("broad_domain"),
                "research_question": item["research_question"],
                "reasons": reasons,
                "reviewers": sorted(reviewers),
                "status_by_dimension": statuses,
                "source_relevance_counts": dict(relevance_counts),
                "failed_dimensions": failed_dimensions,
            }
            excluded.append(excluded_row)
            recommended_action = (
                "exclude_from_focused_pilot"
                if reasons == ["no_actionable_maturity_contrast"]
                else (
                    "manual_adjudication"
                    if set(reasons) <= {"reviewer_confidence_below_threshold"}
                    else "targeted_retrieval"
                )
            )
            repair_queue.append(
                {
                    **excluded_row,
                    "recommended_action": recommended_action,
                    "retrieval_requirements": {
                        name: RETRIEVAL_REQUIREMENTS[name]
                        for name in failed_dimensions
                    },
                    "retain_direct_sources": [
                        cards[source_id]
                        for source_id, relevance in sorted(source_consensus.items())
                        if relevance == "directly_relevant"
                    ],
                    "replace_source_ids": [
                        source_id
                        for source_id, relevance in sorted(source_consensus.items())
                        if relevance != "directly_relevant"
                    ],
                    "retrieval_constraint": (
                        "New sources must concern the same scientific object, endpoint, "
                        "and evaluation or operating regime; adjacent analogies do not qualify."
                    ),
                }
            )
            continue

        bottlenecks = sorted(
            (name for name, status in statuses.items() if status != "sufficient"),
            key=lambda name: (_STATUS_RANK[statuses[name]], DIMENSIONS.index(name)),
        )[:3]
        stage = _reference_stage(statuses)
        prompt_safe.append(
            {
                "item_id": item_id,
                "broad_domain": item.get("broad_domain"),
                "research_question": item["research_question"],
                "maturity_dimensions": dimensions,
                "review_provenance": "independent_model_proxy_consensus",
            }
        )
        hidden.append(
            {
                "item_id": item_id,
                "reference_stage": stage,
                "allowed_interventions": _allowed_interventions(stage, bottlenecks),
                "priority_bottlenecks": bottlenecks,
                "status_by_dimension": statuses,
                "reviewers": sorted(reviewers),
                "human_review_verified": False,
            }
        )

    prompt_path = write_jsonl(output_dir / "maturity_packets.prompt_safe.jsonl", prompt_safe)
    hidden_path = write_jsonl(output_dir / "stage_reference.restricted.jsonl", hidden)
    excluded_path = write_jsonl(output_dir / "excluded_items.jsonl", excluded)
    repair_path = write_jsonl(
        output_dir / "evidence_repair_queue.prompt_safe.jsonl", repair_queue
    )
    stage_counts = Counter(row["reference_stage"] for row in hidden)
    manifest = output_dir / "manifest.json"
    write_json(
        manifest,
        artifact_manifest(
            {
                "reviews": reviews_path,
                "public_input": public_input_path,
                "maturity_packets": prompt_path,
                "stage_reference": hidden_path,
                "excluded_items": excluded_path,
                "evidence_repair_queue": repair_path,
            },
            version=VERSION,
            status="evidence_consensus_merged",
            input_item_count=len(public),
            included_item_count=len(prompt_safe),
            excluded_item_count=len(excluded),
            repair_queue_count=len(repair_queue),
            stage_counts=dict(stage_counts),
            stage_diversity_gate_passed=len(stage_counts) >= 2,
            consensus_policy="all-reviewer direct-source intersection plus conservative sufficiency",
            human_review_verified=False,
        ),
    )
    return {
        "maturity_packets": prompt_path,
        "stage_reference": hidden_path,
        "excluded_items": excluded_path,
        "evidence_repair_queue": repair_path,
        "manifest": manifest,
    }


def select_effect_blind_pilot(
    *,
    maturity_packets_path: Path,
    stage_reference_path: Path,
    output_dir: Path,
    target_size: int = 18,
    seed: int = 20260801,
) -> dict[str, Path]:
    """Select a small stage/domain-balanced pilot without using model outcomes."""
    if target_size < 2:
        raise R5DataError("pilot target_size must be at least 2")
    maturity = _index(read_jsonl(maturity_packets_path), "item_id")
    reference = _index(read_jsonl(stage_reference_path), "item_id")
    if set(maturity) != set(reference):
        raise R5DataError("maturity/stage-reference item coverage mismatch")
    if len(maturity) < 2:
        raise R5DataError("at least two evidence-qualified items are required")

    stage_counts = Counter(row["reference_stage"] for row in reference.values())
    if len(stage_counts) < 2:
        raise R5DataError("pilot requires at least two reference stages")

    def rank(item_id: str) -> str:
        return hashlib.sha256(f"{seed}:{item_id}".encode("utf-8")).hexdigest()

    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for item_id, row in maturity.items():
        stage = normalize_space(reference[item_id].get("reference_stage"))
        domain = normalize_space(row.get("broad_domain")) or "unspecified"
        groups[(stage, domain)].append(item_id)
    for values in groups.values():
        values.sort(key=rank)

    requested = min(target_size, len(maturity))
    selected: list[str] = []
    selected_set: set[str] = set()

    # Reserve one item per stage first, then round-robin stage/domain strata.
    for stage in sorted(stage_counts, key=lambda value: (stage_counts[value], value)):
        candidates = [
            item_id
            for (group_stage, _), values in sorted(groups.items())
            if group_stage == stage
            for item_id in values
        ]
        item_id = min(candidates, key=rank)
        selected.append(item_id)
        selected_set.add(item_id)

    strata = sorted(groups, key=lambda value: (stage_counts[value[0]], value[0], value[1]))
    while len(selected) < requested:
        progressed = False
        for stratum in strata:
            item_id = next(
                (value for value in groups[stratum] if value not in selected_set),
                None,
            )
            if item_id is None:
                continue
            selected.append(item_id)
            selected_set.add(item_id)
            progressed = True
            if len(selected) == requested:
                break
        if not progressed:
            break
    if len(selected) != requested:
        raise R5DataError("could not fill the requested pilot size")

    selected_maturity = [maturity[item_id] for item_id in selected]
    selected_reference = [reference[item_id] for item_id in selected]
    maturity_path = write_jsonl(output_dir / "pilot_maturity_packets.prompt_safe.jsonl", selected_maturity)
    reference_path = write_jsonl(output_dir / "pilot_stage_reference.restricted.jsonl", selected_reference)
    selection_path = write_jsonl(
        output_dir / "pilot_selection.jsonl",
        [
            {
                "selection_order": index,
                "item_id": item_id,
                "broad_domain": maturity[item_id].get("broad_domain"),
                "reference_stage": reference[item_id]["reference_stage"],
                "selection_basis": "effect_blind_stage_domain_round_robin",
            }
            for index, item_id in enumerate(selected, start=1)
        ],
    )
    manifest = output_dir / "manifest.json"
    write_json(
        manifest,
        artifact_manifest(
            {
                "maturity_packets": maturity_packets_path,
                "stage_reference": stage_reference_path,
                "pilot_maturity_packets": maturity_path,
                "pilot_stage_reference": reference_path,
                "pilot_selection": selection_path,
            },
            version=VERSION,
            status="effect_blind_pilot_selected",
            available_item_count=len(maturity),
            selected_item_count=len(selected),
            target_size=target_size,
            seed=seed,
            selected_stage_counts=dict(Counter(row["reference_stage"] for row in selected_reference)),
            selected_domain_counts=dict(Counter(row.get("broad_domain") for row in selected_maturity)),
            outcome_fields_used=False,
        ),
    )
    return {
        "maturity_packets": maturity_path,
        "stage_reference": reference_path,
        "selection": selection_path,
        "manifest": manifest,
    }


def freeze_stage_restricted_cohort(
    *,
    maturity_packets_path: Path,
    stage_reference_path: Path,
    output_dir: Path,
    expected_stage: str,
    minimum_items: int = 30,
) -> dict[str, Path]:
    """Freeze an outcome-blind cohort when evidence quality supports one stage only."""
    expected_stage = normalize_space(expected_stage)
    if expected_stage not in {"method_ready", "infrastructure_first", "insufficient_evidence"}:
        raise R5DataError(f"invalid expected stage: {expected_stage!r}")
    if minimum_items < 2:
        raise R5DataError("minimum_items must be at least 2")

    maturity = _index(read_jsonl(maturity_packets_path), "item_id")
    reference = _index(read_jsonl(stage_reference_path), "item_id")
    if set(maturity) != set(reference):
        raise R5DataError("maturity/stage-reference item coverage mismatch")
    if len(maturity) < minimum_items:
        raise R5DataError(
            f"stage-restricted cohort requires at least {minimum_items} items; "
            f"found {len(maturity)}"
        )
    observed_stages = Counter(
        normalize_space(row.get("reference_stage")) for row in reference.values()
    )
    if observed_stages != Counter({expected_stage: len(reference)}):
        raise R5DataError(
            "stage-restricted cohort must contain exactly the expected stage; "
            f"found {dict(observed_stages)}"
        )

    item_ids = sorted(maturity)
    maturity_rows = [maturity[item_id] for item_id in item_ids]
    reference_rows = [reference[item_id] for item_id in item_ids]
    selection_rows = [
        {
            "selection_order": index,
            "item_id": item_id,
            "broad_domain": maturity[item_id].get("broad_domain"),
            "reference_stage": expected_stage,
            "selection_basis": "all_dual_audit_qualified_items_before_outcome_generation",
        }
        for index, item_id in enumerate(item_ids, start=1)
    ]
    maturity_path = write_jsonl(
        output_dir / "cohort_maturity_packets.prompt_safe.jsonl", maturity_rows
    )
    reference_path = write_jsonl(
        output_dir / "cohort_stage_reference.restricted.jsonl", reference_rows
    )
    selection_path = write_jsonl(output_dir / "cohort_selection.jsonl", selection_rows)
    manifest = output_dir / "manifest.json"
    write_json(
        manifest,
        artifact_manifest(
            {
                "maturity_packets": maturity_packets_path,
                "stage_reference": stage_reference_path,
                "cohort_maturity_packets": maturity_path,
                "cohort_stage_reference": reference_path,
                "cohort_selection": selection_path,
            },
            version=VERSION,
            status="outcome_blind_stage_restricted_cohort_frozen",
            item_count=len(item_ids),
            expected_stage=expected_stage,
            minimum_items=minimum_items,
            stage_counts=dict(observed_stages),
            domain_counts=dict(
                Counter(row.get("broad_domain") or "unspecified" for row in maturity_rows)
            ),
            outcome_fields_used=False,
            outcome_generation_started=False,
            primary_endpoints=[
                "stage_action_score",
                "material_boundary_violation_reduction",
            ],
            claim_scope=(
                "Evidence-qualified infrastructure-first scientific problems only"
                if expected_stage == "infrastructure_first"
                else f"Evidence-qualified {expected_stage} scientific problems only"
            ),
        ),
    )
    return {
        "maturity_packets": maturity_path,
        "stage_reference": reference_path,
        "selection": selection_path,
        "manifest": manifest,
    }
