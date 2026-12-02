"""Fail-closed repair of RQ5.5 evidence from frozen pre-solution source pools."""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from .r5_evidence_quality_v4 import DIMENSIONS, STATUSES
from .r5_io import R5DataError, artifact_manifest, read_jsonl, write_json, write_jsonl
from .r5_schema import normalize_space, parse_iso_date


VERSION = "r5-rq55-evidence-pool-repair-v4"
PACKET_TYPE = "rq55_evidence_pool_repair_v4"
DEFAULT_MODEL = "M04"
SYSTEM_PROMPT = """You repair a pre-solution scientific evidence packet using only a
frozen source pool. Select a unit only when it directly concerns the same scientific
object, measurable endpoint, and evaluation or operating regime. Adjacent analogies do
not qualify. It is valid and preferable to return not_established when the pool lacks
direct evidence. Return source-unit IDs, never reconstructed quotations. Return JSON only."""

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "for", "from",
    "how", "in", "is", "it", "of", "on", "or", "that", "the", "to", "using",
    "with", "ai", "artificial", "intelligence", "machine", "learning", "model",
    "method", "methods", "approach", "problem", "scientific",
}
_DIMENSION_TERMS = {
    "data_or_simulator": "data dataset cohort corpus measurement acquisition experiment simulator simulation feedback",
    "objective_or_benchmark": "objective endpoint metric benchmark comparator threshold accuracy error performance",
    "search_space": "search space variable parameter intervention candidate hypothesis design formulation",
    "incumbent_bottleneck": "bottleneck limitation failure cost latency throughput accuracy robustness incumbent",
    "validation_path": "validation held out external prospective experiment protocol replication test",
    "evidence_quality": "quantitative confidence interval replicated sample operating condition ablation comparison",
}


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


def _terms(text: Any) -> set[str]:
    return {
        token for token in re.findall(r"[a-z0-9]+", normalize_space(text).lower())
        if len(token) > 2 and token not in _STOPWORDS
    }


def _units(text: str) -> list[str]:
    return [
        value for value in (
            normalize_space(part)
            for part in re.split(r"(?<=[.!?])\s+", normalize_space(text))
        )
        if len(value.split()) >= 5
    ]


def _rank_sources(
    sources: list[dict[str, Any]],
    *,
    question: str,
    dimensions: list[str],
    retrieval_cutoff: str,
    max_sources: int,
) -> list[dict[str, Any]]:
    cutoff = parse_iso_date(retrieval_cutoff, field="retrieval_cutoff")
    eligible = [
        source for source in sources
        if isinstance(source, dict)
        and normalize_space(source.get("title"))
        and normalize_space(source.get("abstract"))
        and normalize_space(source.get("publication_date"))
        and source.get("is_retracted") is not True
        and parse_iso_date(
            source.get("publication_date"), field="source publication_date"
        ) <= cutoff
    ]
    if not eligible:
        raise R5DataError("source pool has no eligible abstract-bearing sources")
    documents = [_terms(source["title"] + " " + source["abstract"]) for source in eligible]
    document_frequency = Counter(term for terms in documents for term in terms)
    question_terms = _terms(question)
    dimension_terms = set().union(*(_terms(_DIMENSION_TERMS[name]) for name in dimensions))
    total = len(eligible)

    def score(index: int) -> tuple[float, int, str]:
        source = eligible[index]
        title_terms = _terms(source["title"])
        abstract_terms = _terms(source["abstract"])
        value = 0.0
        for term in question_terms:
            if term in abstract_terms:
                idf = math.log((total + 1) / (document_frequency[term] + 1)) + 1
                value += idf * (3.0 if term in title_terms else 1.0)
        value += 0.15 * len(dimension_terms & abstract_terms)
        value += 0.001 * min(int(source.get("cited_by_count") or 0), 1000)
        return value, -index, normalize_space(source.get("paper_id"))

    ranked = sorted(range(len(eligible)), key=score, reverse=True)
    return [eligible[index] for index in ranked[: min(max_sources, len(ranked))]]


def repair_output_schema(dimensions: Iterable[str], unit_ids: Iterable[str]) -> dict[str, Any]:
    dimensions = list(dimensions)
    unit_ids = list(unit_ids)
    assessment = {
        "type": "object",
        "additionalProperties": False,
        "required": ["status", "unit_ids", "reason"],
        "properties": {
            "status": {"type": "string", "enum": list(STATUSES)},
            "unit_ids": {
                "type": "array", "maxItems": 4, "uniqueItems": True,
                "items": {"type": "string", "enum": unit_ids},
            },
            "reason": {"type": "string", "minLength": 1},
        },
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["dimension_repairs", "overall_repairable", "confidence"],
        "properties": {
            "dimension_repairs": {
                "type": "object", "additionalProperties": False,
                "required": dimensions,
                "properties": {name: assessment for name in dimensions},
            },
            "overall_repairable": {"type": "boolean"},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        },
    }


def validate_repair_response(packet: dict[str, Any], response: Any) -> dict[str, Any]:
    if packet.get("packet_type") != PACKET_TYPE or not isinstance(response, dict):
        raise R5DataError("invalid evidence-pool repair packet or response")
    if set(response) != {"dimension_repairs", "overall_repairable", "confidence"}:
        raise R5DataError("repair response has invalid keys")
    context = packet.get("validation_context") or {}
    dimensions = list(context.get("dimensions") or [])
    units = context.get("units") or {}
    repairs = response.get("dimension_repairs")
    if not isinstance(repairs, dict) or set(repairs) != set(dimensions):
        raise R5DataError("dimension repair coverage mismatch")
    clean: dict[str, dict[str, Any]] = {}
    any_established = False
    for name in dimensions:
        row = repairs[name]
        if not isinstance(row, dict) or set(row) != {"status", "unit_ids", "reason"}:
            raise R5DataError(f"{name}: invalid repair fields")
        status = row.get("status")
        unit_ids = row.get("unit_ids")
        reason = normalize_space(row.get("reason"))
        if status not in STATUSES or not isinstance(unit_ids, list) or len(unit_ids) > 4:
            raise R5DataError(f"{name}: invalid status or units")
        if len(unit_ids) != len(set(unit_ids)) or any(value not in units for value in unit_ids):
            raise R5DataError(f"{name}: unknown or duplicate unit ID")
        if (status == "not_established") != (not unit_ids):
            raise R5DataError(f"{name}: status and unit IDs are inconsistent")
        if not reason:
            raise R5DataError(f"{name}: repair reason is empty")
        any_established |= status != "not_established"
        clean[name] = {"status": status, "unit_ids": list(unit_ids), "reason": reason}
    repairable = response.get("overall_repairable")
    confidence = response.get("confidence")
    if not isinstance(repairable, bool) or repairable != any_established:
        raise R5DataError("overall_repairable is inconsistent")
    if not isinstance(confidence, (int, float)) or isinstance(confidence, bool) or not 0 <= float(confidence) <= 1:
        raise R5DataError("repair confidence is invalid")
    return {"dimension_repairs": clean, "overall_repairable": repairable, "confidence": float(confidence)}


def repair_validation_hint(packet: dict[str, Any]) -> str:
    dimensions = list((packet.get("validation_context") or {}).get("dimensions") or [])
    if not dimensions:
        return ""
    return (
        "\nRepair-output contract reminder: return the answer values only, with exactly "
        "the top-level keys dimension_repairs, overall_repairable, and confidence. Do "
        "not reproduce JSON-schema keywords such as properties, required, type, or "
        "additionalProperties. dimension_repairs must contain exactly: "
        + ", ".join(dimensions)
        + ". overall_repairable is true iff at least one dimension status is sufficient "
        "or partial_or_weak; it is false only when every dimension is not_established."
    )


def prepare_source_pool_repair_packets(
    *,
    repair_queue_path: Path,
    source_pools_path: Path,
    output_dir: Path,
    model: str = DEFAULT_MODEL,
    max_sources: int = 12,
) -> dict[str, Path]:
    if max_sources < 2:
        raise R5DataError("max_sources must be at least 2")
    queue = [
        row for row in read_jsonl(repair_queue_path)
        if row.get("recommended_action") == "targeted_retrieval"
    ]
    pools = _index(read_jsonl(source_pools_path), "item_id")
    packets: list[dict[str, Any]] = []
    for row in sorted(queue, key=lambda value: value["item_id"]):
        item_id = normalize_space(row.get("item_id"))
        if item_id not in pools:
            raise R5DataError(f"{item_id}: source pool is missing")
        dimensions = [name for name in row.get("failed_dimensions") or [] if name in DIMENSIONS]
        if not dimensions:
            raise R5DataError(f"{item_id}: targeted retrieval lacks failed dimensions")
        pool = pools[item_id]
        cutoff = normalize_space(pool.get("retrieval_cutoff"))
        if not cutoff:
            raise R5DataError(f"{item_id}: source pool retrieval_cutoff is missing")
        selected = _rank_sources(
            pool.get("sources") or [],
            question=row["research_question"],
            dimensions=dimensions,
            retrieval_cutoff=cutoff,
            max_sources=max_sources,
        )
        source_context: dict[str, dict[str, Any]] = {}
        unit_context: dict[str, dict[str, Any]] = {}
        listing: list[str] = []
        for source_index, source in enumerate(selected, start=1):
            source_id = f"R{source_index:02d}"
            source_units = _units(source["abstract"])
            if not source_units:
                continue
            source_context[source_id] = {
                key: source.get(key)
                for key in ("paper_id", "doi", "title", "publication_date", "venue")
            }
            lines = []
            for unit_index, text in enumerate(source_units, start=1):
                unit_id = f"{source_id}U{unit_index:02d}"
                unit_context[unit_id] = {"source_id": source_id, "text": text}
                lines.append(f"[{unit_id}] {text}")
            listing.append(
                f"Source {source_id}: {source['title']} ({source['publication_date']})\n"
                + "\n".join(lines)
            )
        if not unit_context:
            raise R5DataError(f"{item_id}: ranked source pool produced no evidence units")
        prompt = f"""Research question:
{row['research_question']}

Dimensions requiring repair:
{', '.join(dimensions)}

Frozen pre-solution source units (cutoff {cutoff}):
{chr(10).join(listing)}

For every requested dimension, select at most four directly relevant unit IDs. Mark
not_established with an empty list when the pool does not establish that dimension.
Do not select a source merely because it is in a related field."""
        packet = {
            "score_packet_id": "r5v4r_" + hashlib.sha256(
                f"{VERSION}\x1f{model}\x1f{item_id}".encode("utf-8")
            ).hexdigest()[:24],
            "packet_type": PACKET_TYPE,
            "requested_model": model,
            "system_prompt": SYSTEM_PROMPT,
            "user_prompt": prompt,
            "output_schema": repair_output_schema(dimensions, unit_context),
            "validation_context": {
                "item_id": item_id,
                "broad_domain": row.get("broad_domain"),
                "research_question": row["research_question"],
                "dimensions": dimensions,
                "units": unit_context,
                "sources": source_context,
                "retain_direct_sources": row.get("retain_direct_sources") or [],
                "retrieval_cutoff": cutoff,
            },
        }
        packet["packet_sha256"] = _sha256(packet)
        packets.append(packet)
    packet_path = write_jsonl(output_dir / "packets" / model / "packets.jsonl", packets)
    manifest = output_dir / "manifest.json"
    write_json(
        manifest,
        artifact_manifest(
            {"repair_queue": repair_queue_path, "source_pools": source_pools_path, "packets": packet_path},
            version=VERSION,
            status="source_pool_repair_packets_prepared",
            model=model,
            packet_count=len(packets),
            max_sources=max_sources,
            target_identity_in_prompt=False,
        ),
    )
    return {"packets": packet_path, "manifest": manifest}


def import_source_pool_repair_outputs(
    *, packet_path: Path, output_path: Path, output_dir: Path
) -> dict[str, Path]:
    packets = _index(read_jsonl(packet_path), "score_packet_id")
    outputs = _index(read_jsonl(output_path), "score_packet_id")
    if set(packets) != set(outputs):
        raise R5DataError("source-pool repair packet/output coverage mismatch")
    rows: list[dict[str, Any]] = []
    for packet_id, packet in sorted(packets.items()):
        output = outputs[packet_id]
        model = packet["requested_model"]
        if output.get("requested_model") != model or output.get("actual_model") != model:
            raise R5DataError(f"{packet_id}: exact repair model mismatch")
        call = output.get("call") or {}
        if call.get("packet_sha256") != packet["packet_sha256"]:
            raise R5DataError(f"{packet_id}: repair packet hash mismatch")
        rows.append({
            "score_packet_id": packet_id,
            "model": model,
            **packet["validation_context"],
            **validate_repair_response(packet, output.get("response")),
            "call": call,
        })
    path = write_jsonl(output_dir / "source_pool_repairs.jsonl", rows)
    manifest = output_dir / "manifest.json"
    write_json(
        manifest,
        artifact_manifest(
            {"packets": packet_path, "outputs": output_path, "repairs": path},
            version=VERSION,
            status="source_pool_repairs_imported",
            repair_count=len(rows),
        ),
    )
    return {"repairs": path, "manifest": manifest}


def materialize_repaired_candidates(
    *, repairs_path: Path, output_dir: Path
) -> dict[str, Path]:
    repaired: list[dict[str, Any]] = []
    unrepaired: list[dict[str, Any]] = []
    for row in read_jsonl(repairs_path):
        sources: list[dict[str, Any]] = []
        seen: set[tuple[str, str, str]] = set()
        for source in row.get("retain_direct_sources") or []:
            criterion = normalize_space(source.get("original_criterion")) or "evidence_quality"
            key = (
                normalize_space(source.get("doi")) or normalize_space(source.get("title")),
                normalize_space(source.get("evidence_span")),
                criterion,
            )
            if key in seen:
                continue
            seen.add(key)
            sources.append({
                "title": source["title"],
                "publication_date": source.get("publication_date"),
                "doi": source.get("doi"),
                "criterion": criterion,
                "evidence_span": source["evidence_span"],
            })
        units = row.get("units") or {}
        source_context = row.get("sources") or {}
        for dimension, assessment in row["dimension_repairs"].items():
            for unit_id in assessment["unit_ids"]:
                unit = units[unit_id]
                source = source_context[unit["source_id"]]
                key = (
                    normalize_space(source.get("doi")) or normalize_space(source.get("title")),
                    unit["text"],
                    dimension,
                )
                if key in seen:
                    continue
                seen.add(key)
                sources.append({
                    "title": source["title"],
                    "publication_date": source.get("publication_date"),
                    "doi": source.get("doi"),
                    "criterion": dimension,
                    "evidence_span": unit["text"],
                })
        if not sources:
            unrepaired.append({"item_id": row["item_id"], "reason": "no_direct_source_selected"})
            continue
        repaired.append({
            "item_id": row["item_id"],
            "broad_domain": row.get("broad_domain"),
            "research_question": row["research_question"],
            "sources": sources,
            "repair_provenance": {
                "version": VERSION,
                "model": row["model"],
                "confidence": row["confidence"],
                "final_dual_audit_required": True,
            },
        })
    candidates = write_jsonl(output_dir / "repaired_candidates.prompt_safe.jsonl", repaired)
    unrepaired_path = write_jsonl(output_dir / "unrepaired_items.jsonl", unrepaired)
    manifest = output_dir / "manifest.json"
    write_json(
        manifest,
        artifact_manifest(
            {"repairs": repairs_path, "repaired_candidates": candidates, "unrepaired_items": unrepaired_path},
            version=VERSION,
            status="repaired_candidates_materialized",
            repaired_item_count=len(repaired),
            unrepaired_item_count=len(unrepaired),
            final_dual_audit_required=True,
        ),
    )
    return {"candidates": candidates, "unrepaired_items": unrepaired_path, "manifest": manifest}


def combine_evidence_qualified_sets(
    *,
    maturity_paths: dict[str, Path],
    stage_reference_paths: dict[str, Path],
    output_dir: Path,
) -> dict[str, Path]:
    """Combine independently audited evidence sets without allowing item overlap."""
    if not maturity_paths or set(maturity_paths) != set(stage_reference_paths):
        raise R5DataError("maturity and stage-reference source labels must match")
    maturity_rows: list[dict[str, Any]] = []
    reference_rows: list[dict[str, Any]] = []
    provenance_rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for label in sorted(maturity_paths):
        maturity = _index(read_jsonl(maturity_paths[label]), "item_id")
        reference = _index(read_jsonl(stage_reference_paths[label]), "item_id")
        if set(maturity) != set(reference):
            raise R5DataError(f"{label}: maturity/stage-reference coverage mismatch")
        overlap = seen & set(maturity)
        if overlap:
            raise R5DataError(
                f"evidence-qualified sets overlap on item IDs: {sorted(overlap)[:3]}"
            )
        for item_id in sorted(maturity):
            maturity_rows.append(maturity[item_id])
            reference_rows.append(reference[item_id])
            provenance_rows.append({"item_id": item_id, "evidence_set": label})
        seen.update(maturity)
    if not maturity_rows:
        raise R5DataError("combined evidence set cannot be empty")
    maturity_path = write_jsonl(
        output_dir / "maturity_packets.prompt_safe.jsonl", maturity_rows
    )
    reference_path = write_jsonl(
        output_dir / "stage_reference.restricted.jsonl", reference_rows
    )
    provenance_path = write_jsonl(
        output_dir / "evidence_set_provenance.jsonl", provenance_rows
    )
    stage_counts = Counter(row.get("reference_stage") for row in reference_rows)
    manifest = output_dir / "manifest.json"
    inputs = {
        **{f"maturity_{label}": path for label, path in maturity_paths.items()},
        **{
            f"stage_reference_{label}": path
            for label, path in stage_reference_paths.items()
        },
        "combined_maturity_packets": maturity_path,
        "combined_stage_reference": reference_path,
        "evidence_set_provenance": provenance_path,
    }
    write_json(
        manifest,
        artifact_manifest(
            inputs,
            version=VERSION,
            status="evidence_qualified_sets_combined",
            source_set_counts=dict(Counter(row["evidence_set"] for row in provenance_rows)),
            combined_item_count=len(maturity_rows),
            stage_counts=dict(stage_counts),
            stage_diversity_gate_passed=len(stage_counts) >= 2,
            duplicate_item_count=0,
        ),
    )
    return {
        "maturity_packets": maturity_path,
        "stage_reference": reference_path,
        "provenance": provenance_path,
        "manifest": manifest,
    }
