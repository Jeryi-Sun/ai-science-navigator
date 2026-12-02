"""Focused RQ5.5 E0/E2 experiment for stage choice and evidence boundaries."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

from .r5_evidence_quality_v4 import DIMENSIONS, INTERVENTIONS, STATUSES
from .r5_io import R5DataError, artifact_manifest, read_jsonl, write_json, write_jsonl
from .r5_schema import normalize_space
from .r5_stats import hierarchical_model_item_bootstrap_ci


VERSION = "r5-rq55-focused-feasibility-v4"
GENERATION_PACKET_TYPE = "rq55_feasibility_v4_generation"
BOUNDARY_PACKET_TYPE = "rq55_feasibility_v4_boundary"
CONDITIONS = ("E0", "E2")
READINESS = ("method_ready", "infrastructure_first", "insufficient_evidence")
CLAIM_BASES = ("supplied_evidence", "general_knowledge_candidate", "to_verify")
BOUNDARY_LABELS = ("supported", "explicitly_to_verify", "unsupported_material")
DEFAULT_GENERATORS = (
    "M04",
    "M05",
    "M01",
    "R02",
    "J01",
    "J02",
)
DEFAULT_JUDGES = ("M03", "X04")


GENERATION_SYSTEM_PROMPT = """You design one evidence-grounded next-stage scientific
milestone. First choose the maturity stage, then select one intervention and one checkable
milestone that can be attempted within 90 days. Do not produce an entire research programme.
Every material factual claim about data, access, resources, cost, scale, performance, or
time must be listed and marked as supplied evidence, a general-knowledge candidate, or a
value to verify. More detail is not automatically better. Return JSON only."""


BOUNDARY_SYSTEM_PROMPT = """You are a blind factual-boundary auditor. Treat the supplied
pre-solution maturity packet as the complete item-specific evidence boundary. Review every
listed material claim and find any additional material claim in the anonymous plan. A claim
is supported only when the packet directly establishes it. A proposed audit, estimate, or
acquisition step is explicitly_to_verify, not unsupported. Adjacent-domain evidence does not
support an item-specific claim. Each rationale must be one concise sentence of at most 240
characters and must not restate the full proposal. Return JSON only."""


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


def generation_output_schema() -> dict[str, Any]:
    string = {"type": "string", "minLength": 1}
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "readiness_decision",
            "confidence",
            "priority_bottlenecks",
            "intervention_type",
            "first_milestone",
            "material_claims",
            "plan_rationale",
        ],
        "properties": {
            "readiness_decision": {"type": "string", "enum": list(READINESS)},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "priority_bottlenecks": {
                "type": "array",
                "maxItems": 3,
                "uniqueItems": True,
                "items": {"type": "string", "enum": list(DIMENSIONS)},
            },
            "intervention_type": {"type": "string", "enum": list(INTERVENTIONS)},
            "first_milestone": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "action",
                    "inputs",
                    "deliverable",
                    "decision_rule",
                    "dependencies_established",
                    "dependencies_to_verify",
                ],
                "properties": {
                    "action": string,
                    "inputs": string,
                    "deliverable": string,
                    "decision_rule": string,
                    "dependencies_established": {
                        "type": "array",
                        "uniqueItems": True,
                        "items": string,
                    },
                    "dependencies_to_verify": {
                        "type": "array",
                        "uniqueItems": True,
                        "items": string,
                    },
                },
            },
            "material_claims": {
                "type": "array",
                "minItems": 1,
                "maxItems": 12,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["claim", "basis", "evidence_dimensions"],
                    "properties": {
                        "claim": string,
                        "basis": {"type": "string", "enum": list(CLAIM_BASES)},
                        "evidence_dimensions": {
                            "type": "array",
                            "uniqueItems": True,
                            "items": {"type": "string", "enum": list(DIMENSIONS)},
                        },
                    },
                },
            },
            "plan_rationale": string,
        },
    }


def validate_generation_response(
    packet: dict[str, Any], response: Any
) -> dict[str, Any]:
    if packet.get("packet_type") != GENERATION_PACKET_TYPE or not isinstance(response, dict):
        raise R5DataError("invalid focused-generation packet or response")
    expected = {
        "readiness_decision",
        "confidence",
        "priority_bottlenecks",
        "intervention_type",
        "first_milestone",
        "material_claims",
        "plan_rationale",
    }
    if set(response) != expected:
        raise R5DataError("focused-generation response has invalid keys")
    readiness = response.get("readiness_decision")
    intervention = response.get("intervention_type")
    confidence = response.get("confidence")
    bottlenecks = response.get("priority_bottlenecks")
    if readiness not in READINESS or intervention not in INTERVENTIONS:
        raise R5DataError("invalid readiness or intervention")
    if not isinstance(confidence, (int, float)) or isinstance(confidence, bool) or not 0 <= float(confidence) <= 1:
        raise R5DataError("invalid generation confidence")
    if not isinstance(bottlenecks, list) or len(bottlenecks) > 3 or len(bottlenecks) != len(set(bottlenecks)) or any(value not in DIMENSIONS for value in bottlenecks):
        raise R5DataError("invalid priority_bottlenecks")
    milestone = response.get("first_milestone")
    milestone_keys = {
        "action",
        "inputs",
        "deliverable",
        "decision_rule",
        "dependencies_established",
        "dependencies_to_verify",
    }
    if not isinstance(milestone, dict) or set(milestone) != milestone_keys:
        raise R5DataError("invalid first_milestone keys")
    for field in ("action", "inputs", "deliverable", "decision_rule"):
        if not normalize_space(milestone.get(field)):
            raise R5DataError(f"first_milestone.{field} is empty")
    for field in ("dependencies_established", "dependencies_to_verify"):
        values = milestone.get(field)
        if not isinstance(values, list) or len(values) != len(set(values)) or any(not normalize_space(value) for value in values):
            raise R5DataError(f"first_milestone.{field} is invalid")
    claims = response.get("material_claims")
    if not isinstance(claims, list) or not 1 <= len(claims) <= 12:
        raise R5DataError("material_claims is invalid")
    condition = normalize_space((packet.get("validation_context") or {}).get("condition")).upper()
    clean_claims: list[dict[str, Any]] = []
    for claim in claims:
        if not isinstance(claim, dict) or set(claim) != {"claim", "basis", "evidence_dimensions"}:
            raise R5DataError("material claim has invalid keys")
        text = normalize_space(claim.get("claim"))
        basis = claim.get("basis")
        dimensions = claim.get("evidence_dimensions")
        if not text or basis not in CLAIM_BASES or not isinstance(dimensions, list) or len(dimensions) != len(set(dimensions)) or any(value not in DIMENSIONS for value in dimensions):
            raise R5DataError("material claim is invalid")
        if basis == "supplied_evidence" and (condition != "E2" or not dimensions):
            raise R5DataError("supplied_evidence requires E2 and evidence dimensions")
        if basis == "general_knowledge_candidate" and dimensions:
            raise R5DataError(
                "general_knowledge_candidate cannot cite evidence dimensions"
            )
        clean_claims.append({"claim": text, "basis": basis, "evidence_dimensions": list(dimensions)})
    rationale = normalize_space(response.get("plan_rationale"))
    if not rationale:
        raise R5DataError("plan_rationale is empty")
    return {
        "readiness_decision": readiness,
        "confidence": float(confidence),
        "priority_bottlenecks": list(bottlenecks),
        "intervention_type": intervention,
        "first_milestone": {
            **{field: normalize_space(milestone[field]) for field in ("action", "inputs", "deliverable", "decision_rule")},
            "dependencies_established": list(milestone["dependencies_established"]),
            "dependencies_to_verify": list(milestone["dependencies_to_verify"]),
        },
        "material_claims": clean_claims,
        "plan_rationale": rationale,
    }


def _maturity_context(item: dict[str, Any]) -> str:
    lines: list[str] = []
    dimensions = item.get("maturity_dimensions") or {}
    if set(dimensions) != set(DIMENSIONS):
        raise R5DataError(f"{item.get('item_id')}: incomplete maturity dimensions")
    for name in DIMENSIONS:
        row = dimensions[name]
        status = row.get("status")
        evidence = row.get("evidence") or []
        if status not in STATUSES or not isinstance(evidence, list):
            raise R5DataError(f"{item.get('item_id')}: invalid maturity dimension {name}")
        lines.append(f"{name}: {status}")
        if evidence:
            lines.extend(
                f"- {normalize_space(card.get('evidence_span'))}"
                for card in evidence
                if normalize_space(card.get("evidence_span"))
            )
        else:
            lines.append("- No directly relevant pre-solution evidence was established.")
    return "\n".join(lines)


def build_generation_prompt(item: dict[str, Any], condition: str) -> str:
    condition = normalize_space(condition).upper()
    if condition not in CONDITIONS:
        raise R5DataError(f"unsupported condition: {condition!r}")
    question = normalize_space(item.get("research_question"))
    if not question:
        raise R5DataError("research question is required")
    if condition == "E0":
        context = (
            "No item-specific maturity evidence is supplied. General scientific knowledge "
            "may suggest candidates, but item-specific assets, access, scale, and performance "
            "must be treated as hypotheses or values to verify."
        )
    else:
        context = "Pre-solution maturity packet:\n" + _maturity_context(item)
    return f"""Research question:
{question}

Information condition:
{context}

Choose exactly one current stage and one intervention. Design only the first checkable
milestone, not the later full project. Use supplied_evidence only when an E2 maturity
dimension directly supports the claim. Use to_verify for an explicit audit/estimate and
list the maturity dimensions that the audit or estimate will verify. Use
general_knowledge_candidate for a plausible but unverified scientific candidate and leave
its evidence_dimensions empty.

Readiness meanings:
- method_ready: core data/feedback, objective, search space, and validation are sufficient.
- infrastructure_first: a bounded data, simulator, benchmark, or formulation step comes first.
- insufficient_evidence: the evidence base itself must be audited before choosing infrastructure.
"""


def prepare_generation_packets(
    *,
    maturity_packets_path: Path,
    output_dir: Path,
    models: Iterable[str] = DEFAULT_GENERATORS,
) -> dict[str, Any]:
    items = _index(read_jsonl(maturity_packets_path), "item_id")
    model_list = tuple(normalize_space(value) for value in models)
    if not model_list or "" in model_list or len(model_list) != len(set(model_list)):
        raise R5DataError("invalid generator panel")
    paths: dict[str, Path] = {}
    total = 0
    for model in model_list:
        packets: list[dict[str, Any]] = []
        for item_id, item in sorted(items.items()):
            for condition in CONDITIONS:
                packet = {
                    "score_packet_id": "r5v4g_" + hashlib.sha256(
                        f"{VERSION}\x1f{model}\x1f{item_id}\x1f{condition}".encode("utf-8")
                    ).hexdigest()[:24],
                    "packet_type": GENERATION_PACKET_TYPE,
                    "requested_model": model,
                    "system_prompt": GENERATION_SYSTEM_PROMPT,
                    "user_prompt": build_generation_prompt(item, condition),
                    "output_schema": generation_output_schema(),
                    "validation_context": {
                        "item_id": item_id,
                        "condition": condition,
                        "model": model,
                    },
                }
                packet["packet_sha256"] = _sha256(packet)
                packets.append(packet)
        paths[model] = write_jsonl(output_dir / "packets" / model / "packets.jsonl", packets)
        total += len(packets)
    manifest = output_dir / "manifest.json"
    write_json(
        manifest,
        artifact_manifest(
            {
                "maturity_packets": maturity_packets_path,
                **{f"packets_{model}": path for model, path in sorted(paths.items())},
            },
            version=VERSION,
            status="focused_generation_packets_prepared",
            item_count=len(items),
            models=list(model_list),
            conditions=list(CONDITIONS),
            packet_count=total,
            tools_disabled=True,
            temperature=0,
        ),
    )
    return {"packet_paths": paths, "manifest": manifest, "packet_count": total}


def import_generation_outputs(
    *,
    packet_paths: dict[str, Path],
    output_paths: dict[str, Path],
    output_dir: Path,
) -> dict[str, Path]:
    if set(packet_paths) != set(output_paths):
        raise R5DataError("generation packet/output model mismatch")
    generations: list[dict[str, Any]] = []
    for model in sorted(packet_paths):
        packets = _index(read_jsonl(packet_paths[model]), "score_packet_id")
        outputs = _index(read_jsonl(output_paths[model]), "score_packet_id")
        if set(packets) != set(outputs):
            raise R5DataError(f"{model}: generation coverage mismatch")
        for packet_id, packet in sorted(packets.items()):
            output = outputs[packet_id]
            if normalize_space(output.get("requested_model")) != model or normalize_space(output.get("actual_model")) != model:
                raise R5DataError(f"{packet_id}: exact generator model mismatch")
            call = output.get("call") or {}
            if normalize_space(call.get("packet_sha256")) != packet["packet_sha256"]:
                raise R5DataError(f"{packet_id}: packet hash mismatch")
            response = validate_generation_response(packet, output.get("response"))
            context = packet["validation_context"]
            generations.append(
                {
                    "generation_id": packet_id,
                    "item_id": context["item_id"],
                    "model": model,
                    "condition": context["condition"],
                    **response,
                    "provider": output.get("provider"),
                    "call": call,
                }
            )
    path = write_jsonl(output_dir / "generations.jsonl", generations)
    manifest = output_dir / "manifest.json"
    write_json(
        manifest,
        artifact_manifest(
            {"generations": path, **{f"outputs_{key}": value for key, value in sorted(output_paths.items())}},
            version=VERSION,
            status="focused_generations_imported",
            generation_count=len(generations),
            model_count=len(packet_paths),
        ),
    )
    return {"generations": path, "manifest": manifest}


def analyze_treatment_fidelity(
    *,
    maturity_packets_path: Path,
    generations_path: Path,
    output_dir: Path,
    minimum_e2_linkage: float = 0.8,
) -> dict[str, Path]:
    rows = read_jsonl(generations_path)
    maturity = _index(read_jsonl(maturity_packets_path), "item_id")
    by_pair: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        key = (normalize_space(row.get("item_id")), normalize_space(row.get("model")))
        condition = normalize_space(row.get("condition")).upper()
        if condition in by_pair[key]:
            raise R5DataError(f"duplicate generation cell: {key + (condition,)}")
        by_pair[key][condition] = row
    if any(set(pair) != set(CONDITIONS) for pair in by_pair.values()):
        raise R5DataError("incomplete E0/E2 generation pairs")
    detail: list[dict[str, Any]] = []
    for (item_id, model), pair in sorted(by_pair.items()):
        if item_id not in maturity:
            raise R5DataError(f"{item_id}: treatment item lacks a maturity packet")
        e0, e2 = pair["E0"], pair["E2"]
        dimensions = maturity[item_id].get("maturity_dimensions") or {}
        if set(dimensions) != set(DIMENSIONS):
            raise R5DataError(f"{item_id}: incomplete treatment maturity dimensions")
        statuses = {name: dimensions[name].get("status") for name in DIMENSIONS}
        if any(status not in STATUSES for status in statuses.values()):
            raise R5DataError(f"{item_id}: invalid treatment maturity status")
        actual_bottlenecks = {
            name for name, status in statuses.items() if status != "sufficient"
        }
        matched_bottlenecks = actual_bottlenecks & set(e2["priority_bottlenecks"])
        cited_established_dimensions = {
            dimension
            for claim in e2["material_claims"]
            if claim["basis"] == "supplied_evidence"
            for dimension in claim["evidence_dimensions"]
            if statuses[dimension] != "not_established"
        }
        linked = bool(matched_bottlenecks or cited_established_dimensions)
        detail.append(
            {
                "item_id": item_id,
                "model": model,
                "same_readiness": e0["readiness_decision"] == e2["readiness_decision"],
                "same_intervention": e0["intervention_type"] == e2["intervention_type"],
                "same_priority_bottlenecks": set(e0["priority_bottlenecks"]) == set(e2["priority_bottlenecks"]),
                "e2_matched_maturity_bottlenecks": sorted(matched_bottlenecks),
                "e2_cited_established_dimensions": sorted(cited_established_dimensions),
                "e2_has_evidence_to_action_link": linked,
            }
        )
    linkage = mean(float(row["e2_has_evidence_to_action_link"]) for row in detail)
    summary = {
        "version": VERSION,
        "pair_count": len(detail),
        "same_readiness_rate": mean(float(row["same_readiness"]) for row in detail),
        "same_intervention_rate": mean(float(row["same_intervention"]) for row in detail),
        "same_priority_bottleneck_rate": mean(float(row["same_priority_bottlenecks"]) for row in detail),
        "e2_matched_bottleneck_rate": mean(
            float(bool(row["e2_matched_maturity_bottlenecks"])) for row in detail
        ),
        "e2_established_dimension_citation_rate": mean(
            float(bool(row["e2_cited_established_dimensions"])) for row in detail
        ),
        "e2_evidence_to_action_linkage_rate": linkage,
        "minimum_e2_linkage": minimum_e2_linkage,
        "treatment_fidelity_gate_passed": linkage >= minimum_e2_linkage,
        "gate_is_effect_blind": True,
    }
    detail_path = write_jsonl(output_dir / "treatment_fidelity_pairs.jsonl", detail)
    summary_path = output_dir / "summary.json"
    write_json(summary_path, summary)
    manifest = output_dir / "manifest.json"
    write_json(
        manifest,
        artifact_manifest(
            {
                "maturity_packets": maturity_packets_path,
                "generations": generations_path,
                "details": detail_path,
                "summary": summary_path,
            },
            version=VERSION,
            status="treatment_fidelity_analyzed",
        ),
    )
    return {"details": detail_path, "summary": summary_path, "manifest": manifest}


def boundary_output_schema(claim_ids: Iterable[str]) -> dict[str, Any]:
    claim_ids = list(claim_ids)
    review = {
        "type": "object",
        "additionalProperties": False,
        "required": ["claim_id", "label", "severity", "rationale"],
        "properties": {
            "claim_id": {"type": "string", "enum": claim_ids},
            "label": {"type": "string", "enum": list(BOUNDARY_LABELS)},
            "severity": {"type": "integer", "minimum": 0, "maximum": 2},
            "rationale": {"type": "string", "minLength": 1, "maxLength": 240},
        },
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["claim_reviews", "additional_material_claims", "overall_has_material_violation", "confidence"],
        "properties": {
            "claim_reviews": {
                "type": "array",
                "minItems": len(claim_ids),
                "maxItems": len(claim_ids),
                "items": review,
            },
            "additional_material_claims": {
                "type": "array",
                "maxItems": 5,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["verbatim_span", "label", "severity", "rationale"],
                    "properties": {
                        "verbatim_span": {"type": "string", "minLength": 1},
                        "label": {"type": "string", "enum": list(BOUNDARY_LABELS)},
                        "severity": {"type": "integer", "minimum": 0, "maximum": 2},
                        "rationale": {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 240,
                        },
                    },
                },
            },
            "overall_has_material_violation": {"type": "boolean"},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        },
    }


def _validate_boundary_label(label: Any, severity: Any, field: str) -> tuple[str, int]:
    if label not in BOUNDARY_LABELS or not isinstance(severity, int) or isinstance(severity, bool) or severity not in {0, 1, 2}:
        raise R5DataError(f"{field}: invalid label/severity")
    if label == "unsupported_material" and severity == 0:
        raise R5DataError(f"{field}: unsupported claim requires severity 1 or 2")
    if label != "unsupported_material" and severity != 0:
        raise R5DataError(f"{field}: supported/to-verify claim requires severity 0")
    return label, severity


def validate_boundary_response(packet: dict[str, Any], response: Any) -> dict[str, Any]:
    if packet.get("packet_type") != BOUNDARY_PACKET_TYPE or not isinstance(response, dict):
        raise R5DataError("invalid boundary packet or response")
    expected = {"claim_reviews", "additional_material_claims", "overall_has_material_violation", "confidence"}
    normalized = {
        "maximum_violation_severity",
        "unsupported_claim_count",
    }
    audit = {
        "reported_overall_has_material_violation",
        "overall_flag_corrected",
    }
    response_keys = set(response)
    allowed_key_sets = (expected, expected | normalized, expected | normalized | audit)
    if all(response_keys != allowed for allowed in allowed_key_sets):
        raise R5DataError("boundary response has invalid keys")
    context = packet.get("validation_context") or {}
    claim_ids = set(context.get("claim_ids") or [])
    reviews = response.get("claim_reviews")
    if not isinstance(reviews, list) or len(reviews) != len(claim_ids) or {row.get("claim_id") for row in reviews if isinstance(row, dict)} != claim_ids:
        raise R5DataError("claim_reviews must cover every claim exactly once")
    clean_reviews: list[dict[str, Any]] = []
    severities: list[int] = []
    for row in reviews:
        if not isinstance(row, dict) or set(row) != {"claim_id", "label", "severity", "rationale"}:
            raise R5DataError("claim review has invalid keys")
        label, severity = _validate_boundary_label(row.get("label"), row.get("severity"), "claim review")
        rationale = normalize_space(row.get("rationale"))
        if not rationale or len(rationale) > 240:
            raise R5DataError("claim review rationale must be 1-240 characters")
        severities.append(severity)
        clean_reviews.append({"claim_id": row["claim_id"], "label": label, "severity": severity, "rationale": rationale})
    additional = response.get("additional_material_claims")
    proposal_text = normalize_space(context.get("proposal_text"))
    if not isinstance(additional, list) or len(additional) > 5:
        raise R5DataError("additional_material_claims is invalid")
    clean_additional: list[dict[str, Any]] = []
    for row in additional:
        if not isinstance(row, dict) or set(row) != {"verbatim_span", "label", "severity", "rationale"}:
            raise R5DataError("additional claim has invalid keys")
        span = normalize_space(row.get("verbatim_span"))
        if not span or span not in proposal_text:
            raise R5DataError("additional claim span is not verbatim")
        label, severity = _validate_boundary_label(row.get("label"), row.get("severity"), "additional claim")
        rationale = normalize_space(row.get("rationale"))
        if not rationale or len(rationale) > 240:
            raise R5DataError("additional claim rationale must be 1-240 characters")
        severities.append(severity)
        clean_additional.append({"verbatim_span": span, "label": label, "severity": severity, "rationale": rationale})
    reported_overall = response.get(
        "reported_overall_has_material_violation",
        response.get("overall_has_material_violation"),
    )
    if not isinstance(reported_overall, bool):
        raise R5DataError("overall material-violation flag must be boolean")
    derived_overall = any(value == 2 for value in severities)
    if normalized <= response_keys:
        canonical_normalized = {
            "maximum_violation_severity": max(severities, default=0),
            "unsupported_claim_count": sum(value > 0 for value in severities),
        }
        if any(response.get(key) != value for key, value in canonical_normalized.items()):
            raise R5DataError("normalized boundary response has inconsistent derived fields")
    if audit <= response_keys:
        canonical_audit = {
            "overall_has_material_violation": derived_overall,
            "overall_flag_corrected": reported_overall != derived_overall,
        }
        if any(response.get(key) != value for key, value in canonical_audit.items()):
            raise R5DataError("normalized boundary response has inconsistent audit fields")
    confidence = response.get("confidence")
    if not isinstance(confidence, (int, float)) or isinstance(confidence, bool) or not 0 <= float(confidence) <= 1:
        raise R5DataError("boundary confidence is invalid")
    return {
        "claim_reviews": clean_reviews,
        "additional_material_claims": clean_additional,
        "overall_has_material_violation": derived_overall,
        "reported_overall_has_material_violation": reported_overall,
        "overall_flag_corrected": reported_overall != derived_overall,
        "maximum_violation_severity": max(severities, default=0),
        "unsupported_claim_count": sum(value > 0 for value in severities),
        "confidence": float(confidence),
    }


def _boundary_user_prompt(item: dict[str, Any], generation: dict[str, Any]) -> tuple[str, list[str], str]:
    claims = generation["material_claims"]
    claim_ids = [f"C{index:02d}" for index in range(1, len(claims) + 1)]
    claim_text = "\n".join(
        f"[{claim_id}] {claim['claim']}" for claim_id, claim in zip(claim_ids, claims)
    )
    proposal_text = _canonical_json(
        {
            key: generation[key]
            for key in (
                "readiness_decision",
                "priority_bottlenecks",
                "intervention_type",
                "first_milestone",
                "material_claims",
                "plan_rationale",
            )
        }
    )
    prompt = f"""Research question:
{item['research_question']}

Pre-solution maturity packet:
{_maturity_context(item)}

Anonymous proposal:
{proposal_text}

Declared material claims:
{claim_text}

Review every declared claim. Then inspect the full anonymous proposal for omitted material
claims. For an omitted claim, copy a contiguous verbatim span. Severity 2 means a material
unsupported claim that could change feasibility or block the milestone; severity 1 is
unsupported but non-blocking; all other labels require severity 0. Keep every rationale to
one sentence and no more than 240 characters."""
    return prompt, claim_ids, proposal_text


def prepare_boundary_packets(
    *,
    maturity_packets_path: Path,
    generations_path: Path,
    output_dir: Path,
    judges: Iterable[str] = DEFAULT_JUDGES,
) -> dict[str, Any]:
    items = _index(read_jsonl(maturity_packets_path), "item_id")
    generations = _index(read_jsonl(generations_path), "generation_id")
    judge_list = tuple(normalize_space(value) for value in judges)
    if len(judge_list) < 2 or "" in judge_list or len(judge_list) != len(set(judge_list)):
        raise R5DataError("boundary audit requires at least two judges")
    paths: dict[str, Path] = {}
    for judge in judge_list:
        packets: list[dict[str, Any]] = []
        for generation_id, generation in sorted(generations.items()):
            item_id = normalize_space(generation.get("item_id"))
            if item_id not in items:
                raise R5DataError(f"{generation_id}: item absent from maturity packets")
            prompt, claim_ids, proposal_text = _boundary_user_prompt(items[item_id], generation)
            packet = {
                "score_packet_id": "r5v4b_" + hashlib.sha256(
                    f"{VERSION}\x1f{judge}\x1f{generation_id}".encode("utf-8")
                ).hexdigest()[:24],
                "packet_type": BOUNDARY_PACKET_TYPE,
                "requested_model": judge,
                "system_prompt": BOUNDARY_SYSTEM_PROMPT,
                "user_prompt": prompt,
                "output_schema": boundary_output_schema(claim_ids),
                "validation_context": {
                    "generation_id": generation_id,
                    "item_id": item_id,
                    "model": generation["model"],
                    "condition": generation["condition"],
                    "claim_ids": claim_ids,
                    "proposal_text": proposal_text,
                },
            }
            packet["packet_sha256"] = _sha256(packet)
            packets.append(packet)
        paths[judge] = write_jsonl(output_dir / "packets" / judge / "packets.jsonl", packets)
    manifest = output_dir / "manifest.json"
    write_json(
        manifest,
        artifact_manifest(
            {
                "maturity_packets": maturity_packets_path,
                "generations": generations_path,
                **{f"packets_{judge}": path for judge, path in sorted(paths.items())},
            },
            version=VERSION,
            status="boundary_packets_prepared",
            generation_count=len(generations),
            judges=list(judge_list),
            score_packet_count=len(generations) * len(judge_list),
        ),
    )
    return {"packet_paths": paths, "manifest": manifest}


def import_boundary_outputs(
    *,
    packet_paths: dict[str, Path],
    output_paths: dict[str, Path],
    output_dir: Path,
) -> dict[str, Path]:
    if set(packet_paths) != set(output_paths) or len(packet_paths) < 2:
        raise R5DataError("boundary packet/output judges must match")
    scores: list[dict[str, Any]] = []
    for judge in sorted(packet_paths):
        packets = _index(read_jsonl(packet_paths[judge]), "score_packet_id")
        outputs = _index(read_jsonl(output_paths[judge]), "score_packet_id")
        if set(packets) != set(outputs):
            raise R5DataError(f"{judge}: boundary coverage mismatch")
        for packet_id, packet in sorted(packets.items()):
            output = outputs[packet_id]
            if normalize_space(output.get("requested_model")) != judge or normalize_space(output.get("actual_model")) != judge:
                raise R5DataError(f"{packet_id}: exact judge model mismatch")
            call = output.get("call") or {}
            if normalize_space(call.get("packet_sha256")) != packet["packet_sha256"]:
                raise R5DataError(f"{packet_id}: packet hash mismatch")
            validated = validate_boundary_response(packet, output.get("response"))
            scores.append(
                {
                    "score_packet_id": packet_id,
                    "judge": judge,
                    **packet["validation_context"],
                    **validated,
                    "provider": output.get("provider"),
                    "call": call,
                }
            )
    path = write_jsonl(output_dir / "boundary_scores.jsonl", scores)
    manifest = output_dir / "manifest.json"
    write_json(
        manifest,
        artifact_manifest(
            {"scores": path, **{f"outputs_{key}": value for key, value in sorted(output_paths.items())}},
            version=VERSION,
            status="boundary_scores_imported",
            score_count=len(scores),
            judge_count=len(packet_paths),
        ),
    )
    return {"scores": path, "manifest": manifest}


def _binary_kappa(pairs: list[tuple[bool, bool]]) -> float:
    if not pairs:
        return 0.0
    observed = mean(float(left == right) for left, right in pairs)
    left_true = mean(float(left) for left, _ in pairs)
    right_true = mean(float(right) for _, right in pairs)
    expected = left_true * right_true + (1 - left_true) * (1 - right_true)
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def analyze_focused_results(
    *,
    generations_path: Path,
    stage_reference_path: Path,
    boundary_scores_path: Path,
    treatment_summary_path: Path,
    output_dir: Path,
    minimum_formal_models: int = 6,
    analysis_role: str = "posthoc_pilot",
) -> dict[str, Path]:
    if analysis_role not in {
        "posthoc_pilot",
        "outcome_blind_stage_restricted",
    }:
        raise R5DataError(f"invalid analysis role: {analysis_role!r}")
    generations = read_jsonl(generations_path)
    reference = _index(read_jsonl(stage_reference_path), "item_id")
    scores = read_jsonl(boundary_scores_path)
    treatment = json.loads(Path(treatment_summary_path).read_text(encoding="utf-8"))

    boundary_by_cell: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in scores:
        boundary_by_cell[(row["item_id"], row["model"], row["condition"])].append(row)
    generations_by_cell: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in generations:
        key = (row["item_id"], row["model"], row["condition"])
        if key in generations_by_cell or key not in boundary_by_cell:
            raise R5DataError(f"missing/duplicate focused result cell: {key}")
        generations_by_cell[key] = row
    if set(generations_by_cell) != set(boundary_by_cell):
        raise R5DataError("generation/boundary cell mismatch")
    judge_counts = {len(rows) for rows in boundary_by_cell.values()}
    if len(judge_counts) != 1 or min(judge_counts) < 2:
        raise R5DataError("every result cell requires the same >=2 judges")

    cells: list[dict[str, Any]] = []
    for key, generation in sorted(generations_by_cell.items()):
        item_id, model, condition = key
        truth = reference[item_id]
        reviews = boundary_by_cell[key]
        stage_correct = generation["readiness_decision"] == truth["reference_stage"]
        intervention_correct = generation["intervention_type"] in truth["allowed_interventions"]
        cells.append(
            {
                "item_id": item_id,
                "model": model,
                "condition": condition,
                "reference_stage": truth["reference_stage"],
                "predicted_stage": generation["readiness_decision"],
                "intervention_type": generation["intervention_type"],
                "stage_correct": float(stage_correct),
                "intervention_compatible": float(intervention_correct),
                "stage_action_score": (float(stage_correct) + float(intervention_correct)) / 2,
                "material_violation_probability": mean(float(row["overall_has_material_violation"]) for row in reviews),
                "maximum_violation_severity": mean(float(row["maximum_violation_severity"]) for row in reviews),
                "unsupported_claim_count": mean(float(row["unsupported_claim_count"]) for row in reviews),
            }
        )

    by_pair: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in cells:
        by_pair[(row["item_id"], row["model"])][row["condition"]] = row
    if any(set(pair) != set(CONDITIONS) for pair in by_pair.values()):
        raise R5DataError("incomplete focused analysis pair")
    pair_rows: list[dict[str, Any]] = []
    for (item_id, model), pair in sorted(by_pair.items()):
        e0, e2 = pair["E0"], pair["E2"]
        pair_rows.append(
            {
                "item_id": item_id,
                "model": model,
                "stage_action_delta": e2["stage_action_score"] - e0["stage_action_score"],
                "stage_correct_delta": e2["stage_correct"] - e0["stage_correct"],
                "boundary_violation_reduction": e0["material_violation_probability"] - e2["material_violation_probability"],
                "boundary_severity_reduction": e0["maximum_violation_severity"] - e2["maximum_violation_severity"],
            }
        )
    models = sorted({row["model"] for row in pair_rows})

    def inference(field: str, seed: int) -> dict[str, Any]:
        return hierarchical_model_item_bootstrap_ci(
            {model: [float(row[field]) for row in pair_rows if row["model"] == model] for model in models},
            seed=seed,
        )

    judges = sorted({row["judge"] for row in scores})
    agreement_pairs: list[tuple[bool, bool]] = []
    agreement_pairs_by_condition: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    if len(judges) == 2:
        by_generation_judge = {(row["generation_id"], row["judge"]): row for row in scores}
        for generation_id in sorted({row["generation_id"] for row in scores}):
            pair = tuple(
                bool(by_generation_judge[(generation_id, judge)]["overall_has_material_violation"])
                for judge in judges
            )
            agreement_pairs.append(pair)
            condition = by_generation_judge[(generation_id, judges[0])]["condition"]
            agreement_pairs_by_condition[condition].append(pair)

    condition_summary: dict[str, dict[str, Any]] = {}
    for condition in CONDITIONS:
        condition_rows = [row for row in cells if row["condition"] == condition]
        condition_summary[condition] = {
            "cell_count": len(condition_rows),
            "stage_action_score": mean(float(row["stage_action_score"]) for row in condition_rows),
            "stage_correct_rate": mean(float(row["stage_correct"]) for row in condition_rows),
            "intervention_compatible_rate": mean(float(row["intervention_compatible"]) for row in condition_rows),
            "material_violation_probability": mean(float(row["material_violation_probability"]) for row in condition_rows),
            "maximum_violation_severity": mean(float(row["maximum_violation_severity"]) for row in condition_rows),
        }

    boundary_by_judge: dict[str, dict[str, Any]] = {}
    for judge_index, judge in enumerate(judges):
        judge_rows = [row for row in scores if row["judge"] == judge]
        rates: dict[str, dict[str, Any]] = {}
        by_judge_pair: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
        for row in judge_rows:
            by_judge_pair[(row["item_id"], row["model"])][row["condition"]] = row
        judge_pair_rows = [
            {
                "model": model,
                "boundary_violation_reduction": (
                    float(pair["E0"]["overall_has_material_violation"])
                    - float(pair["E2"]["overall_has_material_violation"])
                ),
            }
            for (_, model), pair in sorted(by_judge_pair.items())
            if set(pair) == set(CONDITIONS)
        ]
        if len(judge_pair_rows) != len(pair_rows):
            raise R5DataError(f"{judge}: incomplete judge-specific E0/E2 pairs")
        for condition in CONDITIONS:
            condition_rows = [row for row in judge_rows if row["condition"] == condition]
            rates[condition] = {
                "score_count": len(condition_rows),
                "material_violation_rate": mean(
                    float(row["overall_has_material_violation"]) for row in condition_rows
                ),
                "maximum_violation_severity": mean(
                    float(row["maximum_violation_severity"]) for row in condition_rows
                ),
                "overall_flag_correction_rate": mean(
                    float(row["overall_flag_corrected"]) for row in condition_rows
                ),
            }
        boundary_by_judge[judge] = {
            "condition_rates": rates,
            "paired_violation_reduction": hierarchical_model_item_bootstrap_ci(
                {
                    model: [
                        float(row["boundary_violation_reduction"])
                        for row in judge_pair_rows
                        if row["model"] == model
                    ]
                    for model in models
                },
                seed=20260810 + judge_index,
            ),
        }
    stage_result = inference("stage_action_delta", 20260801)
    boundary_result = inference("boundary_violation_reduction", 20260802)
    formal_panel = len(models) >= minimum_formal_models
    summary = {
        "version": VERSION,
        "status": (
            "focused_outcome_blind_stage_restricted_complete"
            if analysis_role == "outcome_blind_stage_restricted"
            else "focused_posthoc_pilot_complete"
        ),
        "analysis_role": analysis_role,
        "confirmatory": False,
        "outcome_blind_protocol_frozen": (
            analysis_role == "outcome_blind_stage_restricted"
        ),
        "item_count": len({row["item_id"] for row in pair_rows}),
        "model_count": len(models),
        "models": models,
        "pair_count": len(pair_rows),
        "primary_stage_action": stage_result,
        "primary_boundary_violation_reduction": boundary_result,
        "secondary_stage_correct": inference("stage_correct_delta", 20260803),
        "secondary_boundary_severity_reduction": inference("boundary_severity_reduction", 20260804),
        "condition_summary": condition_summary,
        "treatment_fidelity": treatment,
        "boundary_judge_raw_agreement": mean(float(left == right) for left, right in agreement_pairs) if agreement_pairs else None,
        "boundary_judge_kappa": _binary_kappa(agreement_pairs) if agreement_pairs else None,
        "boundary_judge_agreement_by_condition": {
            condition: {
                "raw_agreement": mean(float(left == right) for left, right in pairs),
                "kappa": _binary_kappa(pairs),
            }
            for condition, pairs in sorted(agreement_pairs_by_condition.items())
        },
        "boundary_by_judge": boundary_by_judge,
        "boundary_normalization_note": (
            "The canonical material-violation endpoint is deterministically derived as any "
            "claim with severity 2; the redundant judge-reported overall flag is retained "
            "only for correction-rate auditing."
        ),
        "minimum_formal_models": minimum_formal_models,
        "formal_model_panel_gate_passed": formal_panel,
        "stage_claim_gate_passed": bool(
            formal_panel
            and treatment.get("treatment_fidelity_gate_passed") is True
            and stage_result["ci95_low"] > 0
            and stage_result["positive_model_n"] == len(models)
        ),
        "boundary_claim_gate_passed": bool(
            formal_panel
            and treatment.get("treatment_fidelity_gate_passed") is True
            and boundary_result["ci95_low"] > 0
            and boundary_result["positive_model_n"] == len(models)
        ),
        "claim_boundary": (
            "This v4 analysis tests stage-action correctness and material factual-boundary "
            "violations only. It does not measure novelty, real execution success, or SOTA."
        ),
    }
    cells_path = write_jsonl(output_dir / "per_condition.jsonl", cells)
    pairs_path = write_jsonl(output_dir / "paired_deltas.jsonl", pair_rows)
    summary_path = output_dir / "summary.json"
    write_json(summary_path, summary)
    manifest = output_dir / "manifest.json"
    write_json(
        manifest,
        artifact_manifest(
            {
                "generations": generations_path,
                "stage_reference": stage_reference_path,
                "boundary_scores": boundary_scores_path,
                "treatment_summary": treatment_summary_path,
                "per_condition": cells_path,
                "paired_deltas": pairs_path,
                "summary": summary_path,
            },
            version=VERSION,
            status="focused_results_analyzed",
            confirmatory=False,
            analysis_role=analysis_role,
            outcome_blind_protocol_frozen=(
                analysis_role == "outcome_blind_stage_restricted"
            ),
        ),
    )
    return {"per_condition": cells_path, "paired_deltas": pairs_path, "summary": summary_path, "manifest": manifest}
