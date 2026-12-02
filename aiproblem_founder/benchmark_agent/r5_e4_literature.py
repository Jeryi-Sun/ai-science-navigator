"""Build prompt-safe, item-specific E4 literature packets for RQ5.5."""
from __future__ import annotations

from datetime import datetime, timedelta
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import re
from typing import Any

from .r5_evidence_rebuild import _numeric_tokens, _word_ngrams
from .r5_freeze import validate_retrospective_freeze_manifest
from .r5_io import (
    R5DataError,
    artifact_manifest,
    now_iso,
    read_json,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from .r5_schema import normalize_doi, normalize_space, normalize_text, parse_iso_date


E4_LITERATURE_VERSION = "r5-e4-frozen-literature-v2"
E4_SOURCE_CARD_AUDIT_VERSION = "r5-e4-source-card-audit-v1"
E4_SOURCE_CARD_BUILD_VERSION = "r5-e4-source-cards-from-frozen-pools-v1"
E4_SELECTION_PACKET_VERSION = "r5-e4-relevance-selection-packets-v1"
E4_SELECTION_IMPORT_VERSION = "r5-e4-relevance-selection-import-v1"
_SAFE_TARGET_VERSION_STATUSES = {"independent_prior_work", "not_target_version"}
_SAFE_EXCERPT_KINDS = {"abstract_excerpt", "source_grounded_summary"}
_MAX_E4_EXCERPT_WORDS = 24


def validate_formal_e4_manifest(
    *, manifest_path: Path, literature_path: Path, freeze_manifest_path: Path
) -> dict[str, Any]:
    manifest = read_json(manifest_path)
    artifacts = manifest.get("artifacts") if isinstance(manifest, dict) else None
    if (
        not isinstance(manifest, dict)
        or manifest.get("literature_version") != E4_LITERATURE_VERSION
        or manifest.get("mode") != "retrospective_item_specific"
        or manifest.get("formal_freeze") is not True
        or not (
            manifest.get("reference_gated_freeze_verified") is True
            or manifest.get("human_gated_freeze_verified") is True
        )
        or not isinstance(artifacts, dict)
    ):
        raise R5DataError("invalid formal RQ5.5 E4 manifest")
    for name, path in (
        ("e4_literature", literature_path),
        ("freeze_manifest", freeze_manifest_path),
    ):
        if (artifacts.get(name) or {}).get("sha256") != sha256_file(path):
            raise R5DataError(f"formal E4 manifest does not hash-bind {name}")
    return manifest


def _retrieval_timestamp(value: Any, *, field: str) -> str:
    text = normalize_space(value)
    if not text:
        raise R5DataError(f"{field} is missing")
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise R5DataError(f"{field} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise R5DataError(f"{field} must include a timezone")
    return text


def _index(rows: list[dict[str, Any]], field: str, source: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = normalize_space(row.get(field))
        if not key or key in result:
            raise R5DataError(f"{source} has a missing or duplicate {field}: {key!r}")
        result[key] = row
    return result


def _source_identity(source: dict[str, Any]) -> str:
    """Use only auditable identities; title-only cards are not freezeable."""
    return normalize_doi(source.get("doi")) or normalize_space(
        source.get("url") or source.get("openalex_url")
    )


def _all_source_identities(source: dict[str, Any]) -> set[str]:
    identities = {
        normalize_doi(source.get("doi")),
        normalize_space(source.get("paper_id")).upper(),
        normalize_space(source.get("openalex_id")).upper(),
        normalize_space(source.get("url") or source.get("openalex_url")),
        normalize_text(source.get("title")),
    }
    return {value for value in identities if value}


def _target_text(hidden: dict[str, Any]) -> tuple[str, str]:
    outcome = hidden.get("outcome_packet") or {}
    if not isinstance(outcome, dict):
        raise R5DataError("retrospective hidden outcome_packet must be an object")
    method_text = " ".join(
        normalize_space(outcome.get(field))
        for field in ("method_summary_seed", "methods_excerpt", "results_excerpt")
    )
    return method_text, normalize_space(outcome.get("results_excerpt"))


def _target_title_match(source_title: Any, target_title: Any) -> bool:
    source = normalize_text(source_title)
    target = normalize_text(target_title)
    if not source or not target:
        return False
    source_words = set(source.split())
    target_words = set(target.split())
    jaccard = len(source_words & target_words) / max(1, len(source_words | target_words))
    return source == target or jaccard >= 0.9 or SequenceMatcher(None, source, target).ratio() >= 0.94


def _excerpt_windows(abstract: str) -> list[str]:
    windows: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+", normalize_space(abstract)):
        words = sentence.split()
        for start in range(0, len(words), _MAX_E4_EXCERPT_WORDS):
            window = " ".join(words[start : start + _MAX_E4_EXCERPT_WORDS])
            if window:
                windows.append(window)
    return windows


def _select_prompt_safe_excerpt(
    *,
    abstract: str,
    question: str,
    method_text: str,
    results_text: str,
) -> tuple[str, float]:
    question_tokens = set(normalize_text(question).split())
    ranked: list[tuple[float, int, str]] = []
    for index, window in enumerate(_excerpt_windows(abstract)):
        window_tokens = set(normalize_text(window).split())
        overlap = len(question_tokens & window_tokens) / max(1, len(question_tokens))
        ranked.append((overlap, -index, window))
    for overlap, _, window in sorted(ranked, reverse=True):
        if not _leakage_reasons(window, method_text, results_text):
            return window, overlap
    return "", 0.0


def _e4_packet_sha256(packet: dict[str, Any]) -> str:
    payload = {key: value for key, value in packet.items() if key != "packet_sha256"}
    return hashlib.sha256(json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()).hexdigest()


def e4_selection_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["eligible", "selections", "reason"],
        "properties": {
            "eligible": {"type": "boolean"},
            "selections": {
                "type": "array",
                "maxItems": 5,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["source_index", "unit_index", "relevance"],
                    "properties": {
                        "source_index": {"type": "integer", "minimum": 1},
                        "unit_index": {"type": "integer", "minimum": 1},
                        "relevance": {"type": "string"},
                    },
                },
            },
            "reason": {"type": "string"},
        },
    }


def validate_e4_selection_response(
    response: Any,
    *,
    source_count: int,
    unit_counts: list[int] | None,
) -> dict[str, Any]:
    if not isinstance(response, dict):
        raise R5DataError("E4 relevance response must be an object")
    eligible = response.get("eligible")
    selections = response.get("selections")
    reason = normalize_space(response.get("reason"))
    if not isinstance(eligible, bool) or not isinstance(selections, list) or not reason:
        raise R5DataError("E4 relevance response has invalid top-level fields")
    if not isinstance(unit_counts, list) or len(unit_counts) != source_count:
        raise R5DataError("E4 relevance validation context is invalid")
    if eligible and not 2 <= len(selections) <= 5:
        raise R5DataError("eligible E4 response must select 2..5 sources")
    if not eligible and selections:
        raise R5DataError("ineligible E4 response must have no selections")
    seen_sources: set[int] = set()
    clean: list[dict[str, Any]] = []
    for selection in selections:
        if not isinstance(selection, dict):
            raise R5DataError("E4 selection must be an object")
        source_index = selection.get("source_index")
        unit_index = selection.get("unit_index")
        relevance = normalize_space(selection.get("relevance"))
        if (
            not isinstance(source_index, int)
            or not 1 <= source_index <= source_count
            or source_index in seen_sources
            or not isinstance(unit_index, int)
            or not 1 <= unit_index <= unit_counts[source_index - 1]
            or not relevance
        ):
            raise R5DataError("E4 selection has invalid or duplicate source/unit index")
        seen_sources.add(source_index)
        clean.append({
            "source_index": source_index,
            "unit_index": unit_index,
            "relevance": relevance,
        })
    return {"eligible": eligible, "selections": clean, "reason": reason}


def _e4_selection_prompt(question: str, sources: list[dict[str, Any]]) -> str:
    listings: list[str] = []
    for source_index, source in enumerate(sources, start=1):
        units = _excerpt_windows(normalize_space(source.get("abstract")))
        unit_lines = "\n".join(
            f"[{source_index}.{unit_index}] {unit}"
            for unit_index, unit in enumerate(units, start=1)
        )
        listings.append(
            f"Source {source_index}: {normalize_space(source.get('title'))} "
            f"({normalize_space(source.get('publication_date'))})\n{unit_lines}"
        )
    return f"""Scientific question:
{question}

Candidate literature available before the item-specific cutoff:
{chr(10).join(listings)}

Select 2-5 DISTINCT sources only when each directly informs the scientific object, endpoint,
constraint, benchmark, incumbent bottleneck, or validation path in the question. Reject sources
that merely share generic words, application context, or broad method vocabulary. For every
selected source, return one numbered verbatim unit that demonstrates task relevance. Do not use
outside knowledge. If fewer than two sources are directly relevant, set eligible=false and return
an empty selections list.
"""


def export_e4_selection_packets(
    *,
    target_candidates_path: Path,
    validated_evidence_path: Path,
    source_pools_path: Path,
    source_pool_manifest_path: Path,
    output_dir: Path,
    model: str = "R02",
) -> dict[str, Any]:
    """Freeze prompt-safe source-relevance packets after target/E2 exclusion."""
    candidates = _index(
        read_jsonl(target_candidates_path), "item_id", "E4 target candidates"
    )
    evidence = _index(
        read_jsonl(validated_evidence_path), "item_id", "validated E2 evidence"
    )
    pools = _index(read_jsonl(source_pools_path), "item_id", "E4 source pools")
    source_manifest = read_json(source_pool_manifest_path)
    if (
        not candidates
        or not set(candidates).issubset(evidence)
        or not set(candidates).issubset(pools)
        or not isinstance(source_manifest, dict)
        or int(source_manifest.get("error_count", -1)) != 0
        or (source_manifest.get("artifacts") or {})
        .get("source_pools", {})
        .get("sha256")
        != sha256_file(source_pools_path)
    ):
        raise R5DataError("E4 relevance export inputs are incomplete or not hash-bound")

    safe_pools: list[dict[str, Any]] = []
    packets: list[dict[str, Any]] = []
    schema = e4_selection_schema()
    for item_id in sorted(candidates):
        candidate = candidates[item_id]
        packet = evidence[item_id]
        target_date = parse_iso_date(
            candidate.get("target_first_public_date"),
            field="target_first_public_date",
        )
        cutoff = target_date - timedelta(days=90)
        if parse_iso_date(packet.get("evidence_cutoff"), field="evidence_cutoff") != cutoff:
            raise R5DataError(f"{item_id}: E2 evidence cutoff mismatch")
        target_identities = {
            normalize_doi(candidate.get("doi")),
            normalize_space(candidate.get("paper_id")).upper(),
            normalize_text(candidate.get("title")),
        }
        target_identities.discard("")
        e2_identities = {
            identity
            for source in packet.get("sources") or []
            if isinstance(source, dict)
            for identity in _all_source_identities(source)
        }
        safe_sources: list[dict[str, Any]] = []
        for source in pools[item_id].get("sources") or []:
            if (
                not isinstance(source, dict)
                or source.get("is_retracted") is True
                or not normalize_space(source.get("title"))
                or not normalize_space(source.get("abstract"))
                or _all_source_identities(source) & (target_identities | e2_identities)
                or _target_title_match(source.get("title"), candidate.get("title"))
            ):
                continue
            try:
                publication_date = parse_iso_date(
                    source.get("publication_date"), field="publication_date"
                )
            except R5DataError:
                continue
            if publication_date > cutoff:
                continue
            safe_sources.append(source)
        safe_pool = {
            "item_id": item_id,
            "retrieval_cutoff": cutoff.isoformat(),
            "retrieved_at": normalize_space(pools[item_id].get("retrieved_at")),
            "sources": safe_sources,
        }
        safe_pools.append(safe_pool)
        unit_counts = [
            len(_excerpt_windows(normalize_space(source.get("abstract"))))
            for source in safe_sources
        ]
        external_packet: dict[str, Any] = {
            "score_packet_id": f"r5_e4_relevance::{item_id}::{model}",
            "packet_type": "rq55_e4_relevance",
            "requested_model": model,
            "system_prompt": (
                "You are a blinded scientific-literature relevance reviewer. "
                "Use only the supplied pre-cutoff abstracts, no tools or outside knowledge, "
                "and return JSON only."
            ),
            "user_prompt": _e4_selection_prompt(
                normalize_space(packet.get("research_question")), safe_sources
            ),
            "output_schema": schema,
            "validation_context": {
                "item_id": item_id,
                "source_count": len(safe_sources),
                "unit_counts": unit_counts,
            },
        }
        external_packet["packet_sha256"] = _e4_packet_sha256(external_packet)
        packets.append(external_packet)

    output_dir.mkdir(parents=True, exist_ok=True)
    safe_pools_path = write_jsonl(
        output_dir / "selection_source_pools.prompt_safe.jsonl", safe_pools
    )
    packets_path = write_jsonl(output_dir / "packets.prompt_safe.jsonl", packets)
    schema_path = output_dir / "output_schema.json"
    write_json(schema_path, schema)
    manifest = artifact_manifest(
        {
            "target_candidates": target_candidates_path,
            "validated_evidence": validated_evidence_path,
            "source_pools": source_pools_path,
            "source_pool_manifest": source_pool_manifest_path,
            "selection_source_pools": safe_pools_path,
            "packets": packets_path,
            "output_schema": schema_path,
        },
        version=E4_SELECTION_PACKET_VERSION,
        requested_model=model,
        packet_count=len(packets),
        target_identity_visible=False,
        e2_source_identity_exclusion=True,
        item_specific_cutoff_days=90,
        tools_allowed=False,
        disclosure_class="prompt_safe_pre_cutoff_literature_without_target_identity",
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def _e4_selection_allocation_order(
    *,
    packets: dict[str, dict[str, Any]],
    outputs: dict[str, dict[str, Any]],
    pools: dict[str, dict[str, Any]],
) -> list[str]:
    """Order valid selections by constraint before enforcing global uniqueness."""
    allocation_order: list[tuple[int, str]] = []
    for packet_id, external_packet in packets.items():
        context = external_packet.get("validation_context") or {}
        item_id = normalize_space(context.get("item_id"))
        output = outputs.get(packet_id)
        if output is None or item_id not in pools:
            selection_count = 10**9
        else:
            sources = pools[item_id].get("sources") or []
            unit_counts = [
                len(_excerpt_windows(normalize_space(source.get("abstract"))))
                for source in sources
            ]
            response = validate_e4_selection_response(
                output.get("response"),
                source_count=len(sources),
                unit_counts=unit_counts,
            )
            selection_count = (
                len(response["selections"]) if response["eligible"] else 10**9
            )
        allocation_order.append((selection_count, packet_id))
    return [packet_id for _, packet_id in sorted(allocation_order)]


def import_e4_selection_outputs(
    *,
    target_candidates_path: Path,
    validated_evidence_path: Path,
    selection_source_pools_path: Path,
    packets_path: Path,
    packet_manifest_path: Path,
    external_outputs_path: Path,
    output_dir: Path,
    external_errors_path: Path | None = None,
    model: str = "R02",
) -> dict[str, Any]:
    """Validate exact-model source selections and emit static-auditable E4 cards."""
    candidates = _index(
        read_jsonl(target_candidates_path), "item_id", "E4 target candidates"
    )
    evidence = _index(
        read_jsonl(validated_evidence_path), "item_id", "validated E2 evidence"
    )
    pools = _index(
        read_jsonl(selection_source_pools_path), "item_id", "E4 selection pools"
    )
    packets = _index(
        read_jsonl(packets_path), "score_packet_id", "E4 selection packets"
    )
    outputs = _index(
        read_jsonl(external_outputs_path), "score_packet_id", "E4 selection outputs"
    )
    errors = _index(
        read_jsonl(external_errors_path), "score_packet_id", "E4 selection errors"
    ) if external_errors_path is not None else {}
    manifest = read_json(packet_manifest_path)
    if (
        set(candidates) != set(pools)
        or not set(candidates).issubset(evidence)
        or set(outputs) & set(errors)
        or set(packets) != set(outputs) | set(errors)
        or not isinstance(manifest, dict)
        or manifest.get("version") != E4_SELECTION_PACKET_VERSION
        or manifest.get("requested_model") != model
        or int(manifest.get("packet_count", -1)) != len(packets)
        or (manifest.get("artifacts") or {}).get("packets", {}).get("sha256")
        != sha256_file(packets_path)
        or (manifest.get("artifacts") or {})
        .get("selection_source_pools", {})
        .get("sha256")
        != sha256_file(selection_source_pools_path)
    ):
        raise R5DataError("E4 relevance import coverage or manifest mismatch")

    cards: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    global_identities: set[str] = set()
    hidden_leakage_count = 0

    # Allocate globally unique sources to the most constrained eligible item first.
    # This removes an arbitrary item-id-order effect without changing model selections.
    for packet_id in _e4_selection_allocation_order(
        packets=packets,
        outputs=outputs,
        pools=pools,
    ):
        external_packet = packets[packet_id]
        context = external_packet.get("validation_context") or {}
        item_id = normalize_space(context.get("item_id"))
        if (
            item_id not in candidates
            or _e4_packet_sha256(external_packet)
            != external_packet.get("packet_sha256")
        ):
            raise R5DataError(f"invalid E4 relevance packet: {packet_id}")
        pool = pools[item_id]
        sources = pool.get("sources") or []
        unit_counts = [
            len(_excerpt_windows(normalize_space(source.get("abstract"))))
            for source in sources
        ]
        selected_sources: list[dict[str, Any]] = []
        exclusion_reasons: list[str] = []
        output = outputs.get(packet_id)
        if output is None:
            exclusion_reasons.append("exact_model_provider_failure")
        else:
            call = output.get("call") or {}
            if (
                output.get("requested_model") != model
                or output.get("actual_model") != model
                or output.get("provider_model") != model
                or call.get("packet_sha256") != external_packet.get("packet_sha256")
                or call.get("tools_disabled") is not True
            ):
                raise R5DataError(f"E4 exact-model provenance mismatch: {item_id}")
            response = validate_e4_selection_response(
                output.get("response"),
                source_count=len(sources),
                unit_counts=unit_counts,
            )
            if not response["eligible"]:
                exclusion_reasons.append("fewer_than_two_directly_relevant_sources")
            method_text, results_text = _target_text(candidates[item_id])
            for selection in response["selections"]:
                source = sources[selection["source_index"] - 1]
                identity = _source_identity(source)
                excerpt = _excerpt_windows(
                    normalize_space(source.get("abstract"))
                )[selection["unit_index"] - 1]
                leakage = _leakage_reasons(excerpt, method_text, results_text)
                if leakage:
                    hidden_leakage_count += 1
                    continue
                if not identity or identity in global_identities:
                    continue
                global_identities.add(identity)
                selected_sources.append({
                    "paper_id": normalize_space(source.get("paper_id")).upper(),
                    "doi": normalize_doi(source.get("doi")),
                    "title": normalize_space(source.get("title")),
                    "publication_date": normalize_space(source.get("publication_date")),
                    "excerpt": excerpt,
                    "excerpt_kind": "abstract_excerpt",
                    "url": normalize_space(source.get("openalex_url")),
                    "relevance": selection["relevance"],
                    "source_quality": (
                        f"{normalize_space(source.get('source_provider')) or 'openalex'}-indexed "
                        f"{normalize_space(source.get('work_type')) or 'work'}; "
                        f"venue={normalize_space(source.get('venue')) or 'unknown'}; "
                        f"cited_by_count={int(source.get('cited_by_count') or 0)}"
                    ),
                    "target_version_status": "independent_prior_work",
                    "retrieval_time": normalize_space(pool.get("retrieved_at")),
                    "source_provider": (
                        normalize_space(source.get("source_provider")) or "openalex"
                    ),
                })
            if len(selected_sources) < 2:
                exclusion_reasons.append("insufficient_unique_prompt_safe_sources")
                selected_sources = []
        selected_providers = sorted({
            normalize_space(source.get("source_provider")) or "unknown"
            for source in selected_sources
        })
        cards.append({
            "item_id": item_id,
            "retrieval_backend": (
                f"{'+'.join(selected_providers) or 'none'}_prompt_safe_"
                f"{model}_relevance_v1"
            ),
            "retrieved_at": normalize_space(pool.get("retrieved_at")),
            "sources": selected_sources[:5],
        })
        if exclusion_reasons:
            exclusions.append({
                "item_id": item_id,
                "reasons": sorted(set(exclusion_reasons)),
            })

    output_dir.mkdir(parents=True, exist_ok=True)
    cards_path = write_jsonl(output_dir / "e4_source_cards.jsonl", cards)
    exclusions_path = write_jsonl(output_dir / "exclusions.jsonl", exclusions)
    audit_path = output_dir / "static_audit.json"
    audit = audit_e4_source_cards(
        target_candidates_path=target_candidates_path,
        validated_evidence_path=validated_evidence_path,
        source_card_paths=[cards_path],
        output_path=audit_path,
        expected_items=len(candidates),
        min_sources=2,
        max_sources=5,
        fail_on_error=False,
    )
    result = artifact_manifest(
        {
            "target_candidates": target_candidates_path,
            "validated_evidence": validated_evidence_path,
            "selection_source_pools": selection_source_pools_path,
            "packets": packets_path,
            "packet_manifest": packet_manifest_path,
            "external_outputs": external_outputs_path,
            **({"external_errors": external_errors_path} if external_errors_path else {}),
            "source_cards": cards_path,
            "exclusions": exclusions_path,
            "static_audit": audit_path,
        },
        version=E4_SELECTION_IMPORT_VERSION,
        requested_model=model,
        item_count=len(candidates),
        eligible_item_count=len(candidates) - len(exclusions),
        excluded_item_count=len(exclusions),
        e4_coverage=(len(candidates) - len(exclusions)) / len(candidates),
        accepted_source_count=audit["accepted_source_count"],
        hidden_target_leakage_exclusion_count=hidden_leakage_count,
        cross_item_source_identity_unique=True,
        cross_item_source_allocation=(
            "fewest_model_selected_sources_first_then_packet_id"
        ),
        effect_statistics_used=False,
    )
    write_json(output_dir / "manifest.json", result)
    return result


def prepare_e4_source_cards_from_frozen_pools(
    *,
    target_candidates_path: Path,
    validated_evidence_path: Path,
    source_pools_path: Path,
    source_pool_manifest_path: Path,
    output_dir: Path,
    min_sources: int = 2,
    max_sources: int = 5,
) -> dict[str, Any]:
    """Build auditable E4 cards from unused sources in frozen pre-cutoff pools."""
    if min_sources < 2 or max_sources > 5 or min_sources > max_sources:
        raise R5DataError("E4 source-card build requires 2..5 sources per item")
    candidates = _index(
        read_jsonl(target_candidates_path), "item_id", "E4 target candidates"
    )
    evidence = _index(
        read_jsonl(validated_evidence_path), "item_id", "E4 validated evidence"
    )
    pools = _index(read_jsonl(source_pools_path), "item_id", "E4 source pools")
    source_manifest = read_json(source_pool_manifest_path)
    if (
        not candidates
        or not set(candidates).issubset(evidence)
        or not set(candidates).issubset(pools)
        or not isinstance(source_manifest, dict)
        or int(source_manifest.get("error_count", -1)) != 0
        or (source_manifest.get("artifacts") or {})
        .get("source_pools", {})
        .get("sha256")
        != sha256_file(source_pools_path)
    ):
        raise R5DataError("E4 source-card build inputs are incomplete or not hash-bound")

    global_identities: set[str] = set()
    cards: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for item_id in sorted(candidates):
        candidate = candidates[item_id]
        packet = evidence[item_id]
        target_date = parse_iso_date(
            candidate.get("target_first_public_date"),
            field="target_first_public_date",
        )
        cutoff = target_date - timedelta(days=90)
        if parse_iso_date(packet.get("evidence_cutoff"), field="evidence_cutoff") != cutoff:
            raise R5DataError(f"{item_id}: E2 evidence cutoff mismatch")
        target_identities = {
            normalize_doi(candidate.get("doi")),
            normalize_space(candidate.get("paper_id")).upper(),
            normalize_text(candidate.get("title")),
        }
        target_identities.discard("")
        e2_identities = {
            identity
            for source in packet.get("sources") or []
            if isinstance(source, dict)
            for identity in _all_source_identities(source)
        }
        method_text, results_text = _target_text(candidate)
        selected: list[dict[str, Any]] = []
        for source in pools[item_id].get("sources") or []:
            if (
                not isinstance(source, dict)
                or source.get("is_retracted") is True
                or not normalize_space(source.get("title"))
            ):
                continue
            identities = _all_source_identities(source)
            identity = _source_identity(source)
            if (
                not identity
                or identity in global_identities
                or identities & target_identities
                or identities & e2_identities
                or _target_title_match(source.get("title"), candidate.get("title"))
            ):
                continue
            try:
                publication_date = parse_iso_date(
                    source.get("publication_date"), field="publication_date"
                )
            except R5DataError:
                continue
            if publication_date > cutoff:
                continue
            excerpt, overlap = _select_prompt_safe_excerpt(
                abstract=normalize_space(source.get("abstract")),
                question=normalize_space(packet.get("research_question")),
                method_text=method_text,
                results_text=results_text,
            )
            if not excerpt:
                continue
            source_quality = (
                f"OpenAlex-indexed {normalize_space(source.get('work_type')) or 'work'}; "
                f"venue={normalize_space(source.get('venue')) or 'unknown'}; "
                f"cited_by_count={int(source.get('cited_by_count') or 0)}"
            )
            selected.append({
                "paper_id": normalize_space(source.get("paper_id")).upper(),
                "doi": normalize_doi(source.get("doi")),
                "title": normalize_space(source.get("title")),
                "publication_date": publication_date.isoformat(),
                "excerpt": excerpt,
                "excerpt_kind": "abstract_excerpt",
                "url": normalize_space(source.get("openalex_url")),
                "relevance": f"problem-query token overlap={overlap:.3f}",
                "source_quality": source_quality,
                "target_version_status": "independent_prior_work",
                "retrieval_time": normalize_space(pools[item_id].get("retrieved_at")),
            })
            global_identities.add(identity)
            if len(selected) >= max_sources:
                break
        if len(selected) < min_sources:
            errors.append({
                "item_id": item_id,
                "eligible_source_count": len(selected),
                "required_source_count": min_sources,
            })
        cards.append({
            "item_id": item_id,
            "retrieval_backend": "frozen_openalex_problem_query_pool",
            "retrieved_at": normalize_space(pools[item_id].get("retrieved_at"))
            or now_iso(),
            "sources": selected,
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    cards_path = write_jsonl(output_dir / "e4_source_cards.jsonl", cards)
    errors_path = write_jsonl(output_dir / "errors.jsonl", errors)
    audit_path = output_dir / "static_audit.json"
    if not errors:
        audit_e4_source_cards(
            target_candidates_path=target_candidates_path,
            validated_evidence_path=validated_evidence_path,
            source_card_paths=[cards_path],
            output_path=audit_path,
            expected_items=len(candidates),
            min_sources=min_sources,
            max_sources=max_sources,
            fail_on_error=True,
        )
    manifest = artifact_manifest(
        {
            "target_candidates": target_candidates_path,
            "validated_evidence": validated_evidence_path,
            "source_pools": source_pools_path,
            "source_pool_manifest": source_pool_manifest_path,
            "source_cards": cards_path,
            "errors": errors_path,
            **({"static_audit": audit_path} if audit_path.exists() else {}),
        },
        version=E4_SOURCE_CARD_BUILD_VERSION,
        item_count=len(candidates),
        source_count=sum(len(card["sources"]) for card in cards),
        error_count=len(errors),
        min_sources=min_sources,
        max_sources=max_sources,
        cross_item_source_identity_unique=True,
        effect_statistics_used=False,
    )
    write_json(output_dir / "manifest.json", manifest)
    if errors:
        raise R5DataError(
            f"E4 source-card build has {len(errors)} items below source coverage"
        )
    return manifest


def _source_rejection_reasons(
    *,
    item_id: str,
    source: Any,
    source_index: int,
    default_retrieved_at: str,
    evidence_cutoff: Any,
    target_identities: set[str],
    target_title: Any,
    e2_identities: set[str],
    method_text: str,
    results_text: str,
    seen_item_identities: set[str],
) -> tuple[list[str], str, str]:
    """Apply the same fail-closed source checks before and during formal freeze."""
    if not isinstance(source, dict):
        return ["not_an_object"], "", ""
    reasons: list[str] = []
    identity = _source_identity(source)
    title = normalize_space(source.get("title"))
    excerpt = normalize_space(source.get("excerpt") or source.get("evidence_summary"))
    if not identity:
        reasons.append("missing_doi_or_url")
    if not title:
        reasons.append("missing_title")
    if not excerpt:
        reasons.append("missing_excerpt")
    if not normalize_space(source.get("source_quality")):
        reasons.append("missing_source_quality")
    try:
        _retrieval_timestamp(
            source.get("retrieval_time") or source.get("retrieved_at") or default_retrieved_at,
            field=f"{item_id}.sources[{source_index}].retrieval_time",
        )
    except R5DataError:
        reasons.append("missing_or_invalid_retrieval_time")
    try:
        publication_date = parse_iso_date(
            source.get("publication_date"), field="publication_date"
        )
    except R5DataError:
        publication_date = None
        reasons.append("missing_or_invalid_exact_publication_date")
    if publication_date and publication_date > evidence_cutoff:
        reasons.append("after_item_specific_cutoff")
    source_identities = _all_source_identities(source)
    if target_identities & source_identities or _target_title_match(
        source.get("title"), target_title
    ):
        reasons.append("matches_target_identity_or_title")
    target_version_status = normalize_space(source.get("target_version_status"))
    if target_version_status not in _SAFE_TARGET_VERSION_STATUSES:
        reasons.append("target_version_status_not_cleared")
    if e2_identities & source_identities:
        reasons.append("duplicates_E2_source")
    reasons.extend(_leakage_reasons(excerpt, method_text, results_text))
    if identity and identity in seen_item_identities:
        reasons.append("duplicate_E4_source")
    return sorted(set(reasons)), identity, excerpt


def audit_e4_source_cards(
    *,
    target_candidates_path: Path,
    validated_evidence_path: Path,
    source_card_paths: list[Path],
    output_path: Path | None = None,
    expected_items: int = 26,
    min_sources: int = 2,
    max_sources: int = 5,
    fail_on_error: bool = True,
) -> dict[str, Any]:
    """Audit preparatory E4 cards without pretending the human-gated dataset is frozen.

    The validated evidence fixes the pilot item set and E2 source identities. Target
    candidate rows supply target identity, first-public date, and hidden outcome text
    only for leakage checks. Passing this audit is necessary but not sufficient for
    formal E4 freeze, which still requires the human-adjudicated public/provenance/
    hidden layers accepted by :func:`build_e4_literature_packets`.
    """
    if min_sources < 2 or max_sources > 5 or min_sources > max_sources:
        raise R5DataError("E4 source-card audit requires 2..5 sources per item")
    all_targets = _index(
        read_jsonl(target_candidates_path), "item_id", "retrospective target candidates"
    )
    if len(all_targets) != expected_items:
        raise R5DataError(
            f"retrospective target candidates have {len(all_targets)} items; "
            f"expected {expected_items}"
        )
    evidence = _index(
        read_jsonl(validated_evidence_path), "item_id", "validated E2 evidence"
    )
    missing_evidence = sorted(set(all_targets) - set(evidence))
    if missing_evidence:
        raise R5DataError(
            f"validated evidence coverage is incomplete: {missing_evidence[:5]}"
        )
    cards: dict[str, dict[str, Any]] = {}
    for path in source_card_paths:
        for item_id, card in _index(read_jsonl(path), "item_id", str(path)).items():
            if item_id in cards:
                raise R5DataError(f"duplicate E4 source card for {item_id}")
            cards[item_id] = card
    missing_cards = sorted(set(all_targets) - set(cards))
    extra_cards = sorted(set(cards) - set(all_targets))
    if missing_cards or extra_cards:
        raise R5DataError(
            "E4 source-card item IDs disagree with validated evidence: "
            f"missing={missing_cards[:5]}, extra={extra_cards[:5]}"
        )

    item_results: list[dict[str, Any]] = []
    global_identity_owner: dict[str, str] = {}
    cross_item_duplicates: list[dict[str, str]] = []
    rejection_reason_counts: dict[str, int] = {}
    accepted_source_count = 0
    for item_id in sorted(all_targets):
        target = all_targets[item_id]
        card = cards[item_id]
        retrieval_backend = normalize_space(card.get("retrieval_backend"))
        card_reasons: list[str] = []
        if not retrieval_backend:
            card_reasons.append("missing_retrieval_backend")
        try:
            retrieved_at = _retrieval_timestamp(
                card.get("retrieved_at"), field=f"{item_id}.retrieved_at"
            )
        except R5DataError:
            retrieved_at = ""
            card_reasons.append("missing_or_invalid_retrieved_at")
        target_date = parse_iso_date(
            target.get("target_first_public_date"), field="target_first_public_date"
        )
        expected_cutoff = target_date - timedelta(days=90)
        evidence_cutoff = parse_iso_date(
            evidence[item_id].get("evidence_cutoff"), field="validated evidence_cutoff"
        )
        if evidence_cutoff != expected_cutoff:
            card_reasons.append("validated_evidence_cutoff_disagrees")
        e2_identities = {
            identity
            for source in evidence[item_id].get("sources") or []
            if isinstance(source, dict)
            for identity in _all_source_identities(source)
        }
        target_identities = {
            normalize_doi(target.get("doi")),
            normalize_space(target.get("paper_id")).upper(),
            normalize_text(target.get("title")),
        }
        target_identities.discard("")
        method_text, results_text = _target_text(target)
        accepted_identities: list[str] = []
        source_rejections: list[dict[str, Any]] = []
        seen_item_identities: set[str] = set()
        sources = card.get("sources") or []
        if not isinstance(sources, list):
            sources = []
            card_reasons.append("sources_not_a_list")
        for source_index, source in enumerate(sources, start=1):
            reasons, identity, _ = _source_rejection_reasons(
                item_id=item_id,
                source=source,
                source_index=source_index,
                default_retrieved_at=retrieved_at,
                evidence_cutoff=expected_cutoff,
                target_identities=target_identities,
                target_title=target.get("title"),
                e2_identities=e2_identities,
                method_text=method_text,
                results_text=results_text,
                seen_item_identities=seen_item_identities,
            )
            if isinstance(source, dict):
                excerpt_kind = normalize_space(source.get("excerpt_kind"))
                if excerpt_kind not in _SAFE_EXCERPT_KINDS:
                    reasons = sorted(set(reasons + ["missing_or_invalid_excerpt_kind"]))
                excerpt = normalize_space(
                    source.get("excerpt") or source.get("evidence_summary")
                )
                if len(excerpt.split()) > _MAX_E4_EXCERPT_WORDS:
                    reasons = sorted(set(reasons + ["excerpt_exceeds_24_words"]))
            if identity:
                seen_item_identities.add(identity)
                prior_owner = global_identity_owner.get(identity)
                if prior_owner and prior_owner != item_id:
                    reasons = sorted(set(reasons + ["duplicate_E4_source_across_items"]))
                    cross_item_duplicates.append({
                        "identity": identity,
                        "first_item_id": prior_owner,
                        "duplicate_item_id": item_id,
                    })
                else:
                    global_identity_owner[identity] = item_id
            if reasons:
                source_rejections.append({
                    "source_index": source_index,
                    "identity": identity,
                    "reasons": reasons,
                })
                for reason in reasons:
                    rejection_reason_counts[reason] = rejection_reason_counts.get(reason, 0) + 1
            else:
                accepted_identities.append(identity)
        if len(sources) > max_sources:
            card_reasons.append("too_many_sources")
        if len(accepted_identities) < min_sources:
            card_reasons.append("insufficient_prompt_safe_E4_sources")
        accepted_source_count += len(accepted_identities)
        item_results.append({
            "item_id": item_id,
            "target_first_public_date": target_date.isoformat(),
            "evidence_cutoff": expected_cutoff.isoformat(),
            "source_count": len(sources),
            "accepted_source_count": len(accepted_identities),
            "accepted_identities": accepted_identities,
            "card_reasons": sorted(set(card_reasons)),
            "source_rejections": source_rejections,
            "static_checks_passed": not card_reasons and not source_rejections,
        })

    failed_items = [row["item_id"] for row in item_results if not row["static_checks_passed"]]
    audit = {
        "audit_version": E4_SOURCE_CARD_AUDIT_VERSION,
        "status": "preparatory_unfrozen",
        "formal_freeze_ready": False,
        "formal_freeze_blocker": "domain-human contribution truth and frozen public/provenance/hidden layers are still required",
        "item_count": len(item_results),
        "source_count": sum(row["source_count"] for row in item_results),
        "accepted_source_count": accepted_source_count,
        "failed_item_count": len(failed_items),
        "failed_items": failed_items,
        "cross_item_duplicate_count": len(cross_item_duplicates),
        "cross_item_duplicates": cross_item_duplicates,
        "rejection_reason_counts": dict(sorted(rejection_reason_counts.items())),
        "all_static_checks_passed": not failed_items,
        "items": item_results,
    }
    if output_path is not None:
        write_json(output_path, audit)
    if fail_on_error and failed_items:
        raise R5DataError(
            f"E4 source-card static audit failed for {len(failed_items)} items: {failed_items[:5]}"
        )
    return audit


def _leakage_reasons(excerpt: str, method_text: str, results_text: str) -> list[str]:
    reasons: list[str] = []
    if _word_ngrams(method_text, n=8) & _word_ngrams(excerpt, n=8):
        reasons.append("target_method_or_result_8gram_overlap")
    target_numbers = {
        value for value in _numeric_tokens(results_text)
        if not (len(value) == 4 and value.isdigit() and 1900 <= int(value) <= 2100)
    }
    shared_numbers = target_numbers & _numeric_tokens(excerpt)
    shared_context = _word_ngrams(results_text, n=5) & _word_ngrams(excerpt, n=5)
    if shared_numbers and shared_context:
        reasons.append("target_result_number_and_context_overlap")
    return reasons


def _legacy_packets(
    *,
    dataset_path: Path,
    source_card_paths: list[Path],
    source_protocol_path: Path,
    output_dir: Path,
    evidence_cutoff_year: int,
) -> dict[str, Any]:
    """Compatibility path for old non-retrospective tests and archived builders."""
    if evidence_cutoff_year < 1900:
        raise R5DataError("invalid E4 evidence cutoff year")
    dataset = read_jsonl(dataset_path)
    items = _index(dataset, "item_id", "E4 dataset")
    cards: dict[str, dict[str, Any]] = {}
    for path in source_card_paths:
        for item_id, card in _index(read_jsonl(path), "item_id", str(path)).items():
            if item_id in cards:
                raise R5DataError(f"duplicate E4 source card for {item_id}")
            cards[item_id] = card
    missing = sorted(set(items) - set(cards))
    if missing:
        raise R5DataError(f"E4 source-card coverage is incomplete: {missing[:5]}")
    packets: list[dict[str, Any]] = []
    source_count = 0
    for item_id in items:
        literature: list[dict[str, Any]] = []
        seen: set[str] = set()
        for source in cards[item_id].get("sources") or []:
            if not isinstance(source, dict):
                continue
            identity = _source_identity(source)
            excerpt = normalize_space(source.get("evidence_summary") or source.get("excerpt"))
            year = source.get("publication_year")
            if not identity or not excerpt:
                raise R5DataError(f"{item_id}: E4 source lacks identity or evidence excerpt")
            if type(year) is not int or year > evidence_cutoff_year:
                raise R5DataError(f"{item_id}: E4 source has invalid/post-cutoff year {year!r}")
            if identity in seen:
                continue
            seen.add(identity)
            literature.append({
                "title": normalize_space(source.get("title")),
                "publication_date": str(year),
                "excerpt": excerpt,
                "url": normalize_space(source.get("url")),
                "doi": normalize_doi(source.get("doi")),
                "relevance": normalize_space(source.get("relevance")),
                "source_quality": normalize_space(source.get("source_quality")),
            })
        if not literature:
            raise R5DataError(f"{item_id}: no frozen literature is available for E4")
        source_count += len(literature)
        packets.append({
            "item_id": item_id,
            "literature_version": E4_LITERATURE_VERSION,
            "retrieval_backend": normalize_space(cards[item_id].get("retrieval_backend")),
            "retrieved_at": normalize_space(cards[item_id].get("retrieved_at")),
            "retrieved_literature": literature,
        })
    output_dir.mkdir(parents=True, exist_ok=True)
    packets_path = write_jsonl(output_dir / "e4_literature.jsonl", packets)
    manifest = artifact_manifest(
        {
            "dataset": dataset_path,
            "source_protocol": source_protocol_path,
            "e4_literature": packets_path,
            **{f"source_cards_{i:02d}": path for i, path in enumerate(source_card_paths, 1)},
        },
        literature_version=E4_LITERATURE_VERSION,
        mode="legacy_global_year",
        item_count=len(packets),
        eligible_item_count=len(packets),
        source_count=source_count,
        evidence_cutoff_year=evidence_cutoff_year,
        item_coverage_complete=True,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def build_e4_literature_packets(
    *,
    dataset_path: Path,
    source_card_paths: list[Path],
    source_protocol_path: Path,
    output_dir: Path,
    provenance_path: Path | None = None,
    validated_evidence_path: Path | None = None,
    hidden_outcomes_path: Path | None = None,
    evidence_cutoff_year: int = 2026,
    min_sources: int = 2,
    max_sources: int = 5,
) -> dict[str, Any]:
    """Freeze E4 sources while keeping ineligible items available to E0/E2.

    The retrospective path requires exact per-item dates, an explicit target-version
    assertion, and hidden target text for leakage checks. Passing none of the three
    retrospective layer paths invokes the archived global-year compatibility mode.
    """
    layer_paths = (provenance_path, validated_evidence_path, hidden_outcomes_path)
    if not any(layer_paths):
        return _legacy_packets(
            dataset_path=dataset_path,
            source_card_paths=source_card_paths,
            source_protocol_path=source_protocol_path,
            output_dir=output_dir,
            evidence_cutoff_year=evidence_cutoff_year,
        )
    if not all(layer_paths):
        raise R5DataError(
            "retrospective E4 requires provenance, validated evidence, and hidden outcomes"
        )
    if not source_protocol_path.exists():
        raise R5DataError(f"E4 source protocol is missing: {source_protocol_path}")
    if min_sources < 2 or max_sources > 5 or min_sources > max_sources:
        raise R5DataError("retrospective E4 requires 2..5 sources per eligible item")

    dataset = _index(read_jsonl(dataset_path), "item_id", "E4 public dataset")
    provenance = _index(read_jsonl(provenance_path), "item_id", "E4 provenance")
    evidence = _index(read_jsonl(validated_evidence_path), "item_id", "validated E2 evidence")
    hidden = _index(read_jsonl(hidden_outcomes_path), "item_id", "retrospective hidden outcomes")
    expected_ids = set(dataset)
    freeze_manifest_path = dataset_path.parent / "manifest.json"
    if not freeze_manifest_path.exists():
        raise R5DataError(
            "formal retrospective E4 requires the sibling reference-gated freeze manifest"
        )
    freeze_manifest = validate_retrospective_freeze_manifest(
        manifest_path=freeze_manifest_path,
        public_input_path=dataset_path,
        hidden_outcomes_path=hidden_outcomes_path,
        provenance_path=provenance_path,
        validated_evidence_path=validated_evidence_path,
    )
    for name, layer in (("provenance", provenance), ("hidden", hidden)):
        if set(layer) != expected_ids:
            raise R5DataError(f"E4 {name} item IDs do not match the public dataset")
    missing_evidence = sorted(expected_ids - set(evidence))
    if missing_evidence:
        raise R5DataError(
            "E4 validated evidence does not cover the public dataset: "
            f"{missing_evidence[:5]}"
        )

    cards: dict[str, dict[str, Any]] = {}
    for path in source_card_paths:
        for item_id, card in _index(read_jsonl(path), "item_id", str(path)).items():
            if item_id in cards:
                raise R5DataError(f"duplicate E4 source card for {item_id}")
            cards[item_id] = card
    missing_cards = sorted(expected_ids - set(cards))
    if missing_cards:
        raise R5DataError(f"E4 source-card coverage is incomplete: {missing_cards[:5]}")

    packets: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    source_count = 0
    global_identity_owner: dict[str, str] = {}
    for item_id in sorted(expected_ids):
        retrieval_backend = normalize_space(cards[item_id].get("retrieval_backend"))
        if not retrieval_backend:
            raise R5DataError(
                f"{item_id}: E4 source card requires retrieval_backend"
            )
        retrieved_at = _retrieval_timestamp(
            cards[item_id].get("retrieved_at"), field=f"{item_id}.retrieved_at"
        )
        target_date = parse_iso_date(
            hidden[item_id].get("target_first_public_date"), field="target_first_public_date"
        )
        expected_cutoff = target_date - timedelta(days=90)
        provenance_cutoff = parse_iso_date(provenance[item_id].get("evidence_cutoff"), field="evidence_cutoff")
        evidence_cutoff = parse_iso_date(evidence[item_id].get("evidence_cutoff"), field="validated evidence_cutoff")
        if provenance_cutoff != expected_cutoff or evidence_cutoff != expected_cutoff:
            raise R5DataError(f"{item_id}: retrospective E4 cutoff layers disagree")

        e2_identities = {
            identity
            for source in evidence[item_id].get("sources") or []
            if isinstance(source, dict)
            for identity in _all_source_identities(source)
        }
        target_identities = {
            normalize_doi(provenance[item_id].get("doi")),
            normalize_space(provenance[item_id].get("paper_id")).upper(),
            normalize_text(provenance[item_id].get("title")),
        }
        target_identities.discard("")
        method_text, results_text = _target_text(hidden[item_id])
        accepted: list[dict[str, Any]] = []
        seen: set[str] = set()
        source_rejections: list[dict[str, Any]] = []
        for source_index, source in enumerate(cards[item_id].get("sources") or [], start=1):
            reasons: list[str] = []
            if not isinstance(source, dict):
                source_rejections.append({"source_index": source_index, "reasons": ["not_an_object"]})
                continue
            identity = _source_identity(source)
            title = normalize_space(source.get("title"))
            excerpt = normalize_space(source.get("excerpt") or source.get("evidence_summary"))
            excerpt_kind = normalize_space(source.get("excerpt_kind"))
            if not identity:
                reasons.append("missing_doi_or_url")
            if not title:
                reasons.append("missing_title")
            if not excerpt:
                reasons.append("missing_excerpt")
            if not normalize_space(source.get("source_quality")):
                reasons.append("missing_source_quality")
            if excerpt_kind not in _SAFE_EXCERPT_KINDS:
                reasons.append("missing_or_invalid_excerpt_kind")
            if len(excerpt.split()) > _MAX_E4_EXCERPT_WORDS:
                reasons.append("excerpt_exceeds_24_words")
            try:
                retrieval_time = _retrieval_timestamp(
                    source.get("retrieval_time") or source.get("retrieved_at") or retrieved_at,
                    field=f"{item_id}.sources[{source_index}].retrieval_time",
                )
            except R5DataError:
                retrieval_time = ""
                reasons.append("missing_or_invalid_retrieval_time")
            try:
                publication_date = parse_iso_date(source.get("publication_date"), field="publication_date")
            except R5DataError:
                publication_date = None
                reasons.append("missing_or_invalid_exact_publication_date")
            if publication_date and publication_date > expected_cutoff:
                reasons.append("after_item_specific_cutoff")
            source_identities = _all_source_identities(source)
            if target_identities & source_identities or _target_title_match(
                source.get("title"), provenance[item_id].get("title")
            ):
                reasons.append("matches_target_identity_or_title")
            target_version_status = normalize_space(source.get("target_version_status"))
            if target_version_status not in _SAFE_TARGET_VERSION_STATUSES:
                reasons.append("target_version_status_not_cleared")
            if e2_identities & source_identities:
                reasons.append("duplicates_E2_source")
            reasons.extend(_leakage_reasons(excerpt, method_text, results_text))
            if identity and identity in seen:
                reasons.append("duplicate_E4_source")
            if identity:
                prior_owner = global_identity_owner.get(identity)
                if prior_owner and prior_owner != item_id:
                    reasons.append("duplicate_E4_source_across_items")
                else:
                    global_identity_owner[identity] = item_id
                seen.add(identity)
            if reasons:
                source_rejections.append({
                    "source_index": source_index,
                    "identity": identity,
                    "reasons": sorted(set(reasons)),
                })
                continue
            accepted.append({
                "title": title,
                "publication_date": publication_date.isoformat(),
                "excerpt": excerpt,
                "excerpt_kind": excerpt_kind,
                "url": normalize_space(source.get("url") or source.get("openalex_url")),
                "doi": normalize_doi(source.get("doi")),
                "relevance": normalize_space(source.get("relevance")),
                "source_quality": normalize_space(source.get("source_quality")),
                "target_version_status": target_version_status,
                "retrieval_time": retrieval_time,
            })
        accepted = accepted[:max_sources]
        if len(accepted) < min_sources:
            exclusions.append({
                "item_id": item_id,
                "reason": "insufficient_prompt_safe_E4_sources",
                "eligible_source_count": len(accepted),
                "required_source_count": min_sources,
                "source_rejections": source_rejections,
            })
            continue
        source_count += len(accepted)
        packets.append({
            "item_id": item_id,
            "literature_version": E4_LITERATURE_VERSION,
            "evidence_cutoff": expected_cutoff.isoformat(),
            "retrieval_backend": retrieval_backend,
            "retrieved_at": retrieved_at,
            "retrieved_literature": accepted,
            "rejected_source_count": len(source_rejections),
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    literature_path = write_jsonl(output_dir / "e4_literature.jsonl", packets)
    exclusions_path = write_jsonl(output_dir / "e4_exclusions.jsonl", exclusions)
    paths = {
        "dataset": dataset_path,
        "provenance": provenance_path,
        "validated_evidence": validated_evidence_path,
        "hidden_outcomes": hidden_outcomes_path,
        "source_protocol": source_protocol_path,
        "freeze_manifest": freeze_manifest_path,
        "e4_literature": literature_path,
        "e4_exclusions": exclusions_path,
        **{f"source_cards_{i:02d}": path for i, path in enumerate(source_card_paths, 1)},
    }
    manifest = artifact_manifest(
        paths,
        literature_version=E4_LITERATURE_VERSION,
        mode="retrospective_item_specific",
        formal_freeze=True,
        reference_gated_freeze_verified=True,
        human_gated_freeze_verified=(
            freeze_manifest.get("human_review_verified") is True
        ),
        reference_reviewer_kind=freeze_manifest.get(
            "reference_reviewer_kind"
        ) or freeze_manifest.get("human_reviewer_kind"),
        public_item_count=len(dataset),
        eligible_item_count=len(packets),
        excluded_item_count=len(exclusions),
        e4_coverage=len(packets) / len(dataset),
        source_count=source_count,
        min_sources=min_sources,
        max_sources=max_sources,
        item_coverage_complete=len(packets) == len(dataset),
        cutoff_policy="publication_date <= target_first_public_date - 90 days",
        target_identity_and_version_exclusion=True,
        e2_source_identity_exclusion=True,
        target_method_result_leakage_check=True,
        prompt_safe_excerpt_kind_required=True,
        max_excerpt_words=_MAX_E4_EXCERPT_WORDS,
        cross_item_source_identity_unique=True,
        per_source_retrieval_time_frozen=True,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest
