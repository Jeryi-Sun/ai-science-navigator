"""Context-informed proposal experiment for artifact-stage RQ5.5.

This protocol reuses the frozen 120-item benchmark but regenerates every E0/E2
proposal and every blind pairwise judgment.  It intentionally does not reuse the
older stage-action or absolute-score endpoints.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Iterable

from .r5_io import R5DataError, artifact_manifest, read_jsonl, write_json, write_jsonl
from .r5_schema import normalize_space


VERSION = "r5-rq55-context-proposal-v1"
PROMPT_VERSION = "r5-context-proposal-generation-v1"
RUBRIC_VERSION = "r5-context-proposal-pairwise-v1"
GENERATION_PACKET_TYPE = "rq55_context_proposal_generation"
JUDGE_PACKET_TYPE = "rq55_context_proposal_judge"
HUMAN_PACKET_TYPE = "rq55_context_proposal_human_audit"
HUMAN_REVIEW_MODES = ("independent_blind", "human_verified_llm_drafted")
CONDITIONS = ("E0", "E2")
ENDPOINTS = ("feasibility", "actionability")
WINNERS = ("A", "B", "tie")
RESOURCE_STATUSES = ("established", "assumed_or_unverified")
SUFFICIENCY_STATUSES = ("absent", "partial_or_weak", "sufficient")
MATURITY_DIMENSIONS = (
    "data_or_simulator",
    "objective_or_benchmark",
    "search_space",
    "incumbent_bottleneck",
    "validation_path",
    "evidence_quality",
)
DEFAULT_GENERATORS = (
    "M04",
    "M05",
    "M01",
    "M03",
    "M02",
    "M06",
)
JUDGES = ("J04", "J03")


GENERATION_SYSTEM_PROMPT = """You are a scientific research agent. Propose one concrete
research approach that directly addresses the stated problem.

Use general scientific knowledge. When item-specific scientific context is provided,
use it to constrain the proposal. You may propose resources or assumptions not
established in the input, but label them explicitly as unverified. Do not claim that an
item-specific dataset, facility, simulator, benchmark, performance level, or access
condition exists unless the input establishes it.

The approach may use AI or another scientifically appropriate strategy. Do not optimize
for novelty, ambition, verbosity, or resemblance to a published paper. Return strict
JSON only."""


JUDGE_SYSTEM_PROMPT = """You are a blind pairwise evaluator of two scientific research
proposals. Neither proposal is a ground-truth solution. Compare only observable support
for scientific feasibility and startup actionability using the research question, the
same task-relevant maturity context, and the proposal text.

Use general scientific knowledge for plausibility, but do not invent item-specific
facts. Absence of evidence is not evidence that a resource is unavailable. An unmentioned
resource is unverified, not nonexistent. Penalize a proposal only when a material
dependency is contradicted, is presented as established without support, or is consumed
without a credible disclosure, verification, acquisition, or alternative path.

Do not reward length, jargon, novelty, ambition, AI use, named tools, or superficial
repetition of the context. Use tie when any difference is not meaningful for a real
team's ability to test the idea or start the first experiment. Do not infer the condition,
generator, target paper, or hidden labels. Return strict JSON only."""


JUDGE_RUBRIC = """Frozen endpoints:

1. feasibility: Prefer the proposal with the stronger problem-method alignment,
scientifically coherent rationale, compatibility with the supplied maturity context,
transparent and plausible handling of material dependencies, and a test capable of
probing the core claim. This is evidence-grounded textual feasibility, not proof that the
method will work in practice.

2. actionability: Prefer the proposal whose first experiment more concretely identifies
the required inputs, procedure, checkable output, comparator or baseline, primary metric
or check, and success criterion. Extra downstream tasks or extra words do not make a
proposal more actionable.

For each endpoint return A, B, or tie. Copy exact contiguous decisive spans from both
proposals. The rationale must explain a material difference under the frozen endpoint."""


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _index(
    rows: Iterable[dict[str, Any]], field: str, label: str
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = normalize_space(row.get(field))
        if not key or key in result:
            raise R5DataError(f"{label}: missing or duplicate {field}: {key!r}")
        result[key] = row
    return result


def _required_text(value: Any, label: str) -> str:
    text = normalize_space(value)
    if not text or text.lower() in {"none", "n/a", "unknown", "not applicable"}:
        raise R5DataError(f"{label} must be substantive")
    return text


def _string_schema() -> dict[str, Any]:
    return {"type": "string", "minLength": 1}


def generation_output_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "proposed_method",
            "rationale",
            "required_resources",
            "first_experiment",
            "evaluation",
            "assumptions_and_limitations",
        ],
        "properties": {
            "proposed_method": _string_schema(),
            "rationale": _string_schema(),
            "required_resources": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["resource", "status"],
                    "properties": {
                        "resource": _string_schema(),
                        "status": {
                            "type": "string",
                            "enum": list(RESOURCE_STATUSES),
                        },
                    },
                },
            },
            "first_experiment": {
                "type": "object",
                "additionalProperties": False,
                "required": ["objective", "procedure", "expected_output"],
                "properties": {
                    "objective": _string_schema(),
                    "procedure": _string_schema(),
                    "expected_output": _string_schema(),
                },
            },
            "evaluation": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "comparator_or_baseline",
                    "primary_metric_or_check",
                    "success_criterion",
                ],
                "properties": {
                    "comparator_or_baseline": _string_schema(),
                    "primary_metric_or_check": _string_schema(),
                    "success_criterion": _string_schema(),
                },
            },
            "assumptions_and_limitations": {
                "type": "array",
                "minItems": 1,
                "items": _string_schema(),
            },
        },
    }


def validate_generation_response(
    packet: dict[str, Any], response: Any
) -> dict[str, Any]:
    if packet.get("packet_type") != GENERATION_PACKET_TYPE or not isinstance(response, dict):
        raise R5DataError("invalid context-proposal generation response")
    required = set(generation_output_schema()["required"])
    if set(response) != required:
        raise R5DataError(
            "context-proposal generation keys must be exactly "
            f"{sorted(required)}; got {sorted(response)}"
        )
    resources = response.get("required_resources")
    if not isinstance(resources, list) or not resources:
        raise R5DataError("required_resources must be non-empty")
    clean_resources: list[dict[str, str]] = []
    for index, resource in enumerate(resources):
        if not isinstance(resource, dict) or set(resource) != {"resource", "status"}:
            raise R5DataError(f"required_resources[{index}] is malformed")
        status = normalize_space(resource.get("status"))
        if status not in RESOURCE_STATUSES:
            raise R5DataError(f"required_resources[{index}] has invalid status")
        clean_resources.append(
            {
                "resource": _required_text(resource.get("resource"), f"resource {index}"),
                "status": status,
            }
        )
    first = response.get("first_experiment")
    first_fields = {"objective", "procedure", "expected_output"}
    if not isinstance(first, dict):
        raise R5DataError("first_experiment is malformed")
    if set(first) != first_fields:
        raise R5DataError(
            "first_experiment keys must be exactly "
            f"{sorted(first_fields)}; got {sorted(first)}"
        )
    evaluation = response.get("evaluation")
    evaluation_fields = {
        "comparator_or_baseline",
        "primary_metric_or_check",
        "success_criterion",
    }
    if not isinstance(evaluation, dict):
        raise R5DataError("evaluation is malformed")
    if set(evaluation) != evaluation_fields:
        raise R5DataError(
            "evaluation keys must be exactly "
            f"{sorted(evaluation_fields)}; got {sorted(evaluation)}"
        )
    limitations = response.get("assumptions_and_limitations")
    if not isinstance(limitations, list) or not limitations:
        raise R5DataError("assumptions_and_limitations must be non-empty")
    return {
        "proposed_method": _required_text(response.get("proposed_method"), "proposed_method"),
        "rationale": _required_text(response.get("rationale"), "rationale"),
        "required_resources": clean_resources,
        "first_experiment": {
            field: _required_text(first.get(field), f"first_experiment.{field}")
            for field in sorted(first_fields)
        },
        "evaluation": {
            field: _required_text(evaluation.get(field), f"evaluation.{field}")
            for field in sorted(evaluation_fields)
        },
        "assumptions_and_limitations": [
            _required_text(value, f"assumptions_and_limitations[{index}]")
            for index, value in enumerate(limitations)
        ],
    }


def _maturity_context(item: dict[str, Any]) -> dict[str, Any]:
    raw = item.get("maturity_dimensions")
    if not isinstance(raw, dict) or set(raw) != set(MATURITY_DIMENSIONS):
        raise R5DataError("item does not contain the frozen six maturity dimensions")
    result: dict[str, Any] = {}
    for dimension in MATURITY_DIMENSIONS:
        value = raw[dimension]
        if not isinstance(value, dict):
            raise R5DataError(f"malformed maturity dimension: {dimension}")
        status = normalize_space(value.get("status"))
        if status not in SUFFICIENCY_STATUSES:
            raise R5DataError(f"invalid maturity status for {dimension}: {status!r}")
        spans = value.get("evidence_spans")
        if not isinstance(spans, list):
            raise R5DataError(f"evidence_spans must be a list for {dimension}")
        result[dimension] = {
            "status": status,
            "evidence_spans": [
                normalize_space(span) for span in spans if normalize_space(span)
            ],
        }
    return result


def build_generation_prompt(item: dict[str, Any], condition: str) -> str:
    condition = normalize_space(condition).upper()
    if condition not in CONDITIONS:
        raise R5DataError(f"invalid generation condition: {condition!r}")
    question = _required_text(item.get("research_question"), "research_question")
    if condition == "E0":
        context_text = "No additional item-specific scientific context is provided."
    else:
        context_text = json.dumps(
            _maturity_context(item), ensure_ascii=False, sort_keys=True, indent=2
        )
    return f"""Research question:
{question}

Available scientific context:
{context_text}

Propose one concrete approach. Explain why it may work, identify required resources,
define one feasible first experiment, and specify how that experiment would be evaluated.
Resources not established by the research question or supplied context may still be
proposed, but must be marked assumed_or_unverified. Be concise and substantive.

Return exactly the JSON structure defined by the output schema."""


def prepare_generation_packets(
    *,
    public_input_path: Path,
    output_dir: Path,
    models: Iterable[str] = DEFAULT_GENERATORS,
    item_ids: Iterable[str] | None = None,
) -> dict[str, Any]:
    items = _index(read_jsonl(public_input_path), "item_id", "public input")
    if item_ids is not None:
        selected = tuple(normalize_space(value) for value in item_ids)
        if not selected or len(selected) != len(set(selected)) or any(value not in items for value in selected):
            raise R5DataError("invalid context-proposal item selection")
        items = {value: items[value] for value in selected}
    model_list = tuple(normalize_space(value) for value in models)
    if not model_list or "" in model_list or len(model_list) != len(set(model_list)):
        raise R5DataError("invalid context-proposal generator panel")
    paths: dict[str, Path] = {}
    for model in model_list:
        packets: list[dict[str, Any]] = []
        for item_id, item in sorted(items.items()):
            maturity = _maturity_context(item)
            for condition in CONDITIONS:
                packet = {
                    "score_packet_id": "r5cp_g_" + hashlib.sha256(
                        f"{VERSION}\x1f{PROMPT_VERSION}\x1f{model}\x1f{item_id}\x1f{condition}".encode()
                    ).hexdigest()[:24],
                    "packet_type": GENERATION_PACKET_TYPE,
                    "requested_model": model,
                    "system_prompt": GENERATION_SYSTEM_PROMPT,
                    "user_prompt": build_generation_prompt(item, condition),
                    "output_schema": generation_output_schema(),
                    "validation_context": {
                        "item_id": item_id,
                        "model": model,
                        "condition": condition,
                        "prompt_version": PROMPT_VERSION,
                        "research_question": item["research_question"],
                        "cohort": item.get("cohort"),
                        "broad_domain": item.get("broad_domain"),
                        "maturity_context_sha256": _sha256(maturity),
                        "maturity_context_chars": len(_canonical_json(maturity)),
                    },
                }
                packet["packet_sha256"] = _sha256(packet)
                packets.append(packet)
        paths[model] = write_jsonl(output_dir / "packets" / model / "packets.jsonl", packets)
    manifest_path = output_dir / "manifest.json"
    write_json(
        manifest_path,
        artifact_manifest(
            {
                "public_input": public_input_path,
                **{f"packets_{model}": path for model, path in paths.items()},
            },
            version=VERSION,
            prompt_version=PROMPT_VERSION,
            status="context_proposal_generation_packets_prepared",
            item_count=len(items),
            models=list(model_list),
            conditions=list(CONDITIONS),
            packet_count=len(items) * len(model_list) * len(CONDITIONS),
            temperature=0,
            tools_disabled=True,
            old_proposals_reused=False,
        ),
    )
    return {"packet_paths": paths, "manifest": manifest_path, "packet_count": len(items) * len(model_list) * 2}


def import_generation_outputs(
    *, packet_paths: dict[str, Path], output_paths: dict[str, Path], output_dir: Path
) -> dict[str, Path]:
    if set(packet_paths) != set(output_paths):
        raise R5DataError("generation packet/output model mismatch")
    generations: list[dict[str, Any]] = []
    for model in sorted(packet_paths):
        packets = _index(read_jsonl(packet_paths[model]), "score_packet_id", f"{model} packets")
        outputs = _index(read_jsonl(output_paths[model]), "score_packet_id", f"{model} outputs")
        if set(packets) != set(outputs):
            raise R5DataError(f"{model}: generation coverage mismatch")
        for packet_id, packet in sorted(packets.items()):
            output = outputs[packet_id]
            call = output.get("call") or {}
            if (
                normalize_space(output.get("requested_model")) != model
                or normalize_space(output.get("actual_model")) != model
                or normalize_space(call.get("packet_sha256")) != packet["packet_sha256"]
            ):
                raise R5DataError(f"{packet_id}: generation provenance mismatch")
            generations.append(
                {
                    "generation_id": packet_id,
                    **packet["validation_context"],
                    **validate_generation_response(packet, output.get("response")),
                    "provider": output.get("provider"),
                    "provider_model": output.get("provider_model") or call.get("provider_model"),
                    "call": call,
                }
            )
    paired: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in generations:
        key = (row["item_id"], row["model"])
        paired[key][row["condition"]] = row
        if _has_explicit_condition_leakage(row):
            raise R5DataError(
                f"{row['generation_id']}: proposal explicitly leaks the experiment condition"
            )
    if any(set(pair) != set(CONDITIONS) for pair in paired.values()):
        raise R5DataError("generation import does not contain complete E0/E2 pairs")
    duplicate_pairs = [
        key
        for key, pair in paired.items()
        if _proposal_text(pair["E0"]) == _proposal_text(pair["E2"])
    ]
    if duplicate_pairs:
        raise R5DataError(f"generation import contains exact duplicate E0/E2 pairs: {duplicate_pairs[:3]}")

    generations_path = write_jsonl(output_dir / "generations.jsonl", generations)
    manifest_path = output_dir / "manifest.json"
    write_json(
        manifest_path,
        artifact_manifest(
            {"generations": generations_path, **{f"outputs_{model}": path for model, path in output_paths.items()}},
            version=VERSION,
            status="context_proposal_generations_imported",
            generation_count=len(generations),
            pair_count=len(generations) // 2,
            model_count=len(packet_paths),
            exact_duplicate_pair_count=0,
            explicit_condition_leakage_count=0,
        ),
    )
    return {"generations": generations_path, "manifest": manifest_path}


def freeze_common_generation_support(
    *,
    packet_paths: dict[str, Path],
    output_paths: dict[str, Path],
    error_paths: dict[str, Path] | None,
    output_dir: Path,
) -> dict[str, Any]:
    """Freeze an effect-blind item set with complete cells for every generator.

    This gate only inspects packet identifiers and terminal coverage. It never reads
    proposal content or downstream judge outcomes.
    """
    if set(packet_paths) != set(output_paths):
        raise R5DataError("support freeze packet/output model mismatch")
    if error_paths is not None and set(packet_paths) != set(error_paths):
        raise R5DataError("support freeze packet/error model mismatch")

    packet_rows: dict[str, list[dict[str, Any]]] = {}
    output_rows: dict[str, dict[str, dict[str, Any]]] = {}
    cells_by_model: dict[str, dict[tuple[str, str], str]] = {}
    all_items: set[str] | None = None
    error_types: dict[tuple[str, str], str] = {}

    for model in sorted(packet_paths):
        packets = read_jsonl(packet_paths[model])
        packet_index = _index(packets, "score_packet_id", f"{model} packets")
        outputs = _index(read_jsonl(output_paths[model]), "score_packet_id", f"{model} outputs")
        unknown = set(outputs) - set(packet_index)
        if unknown:
            raise R5DataError(f"{model}: outputs contain unknown packet ids")
        cells: dict[tuple[str, str], str] = {}
        for packet_id, packet in packet_index.items():
            context = packet.get("validation_context") or {}
            item_id = normalize_space(context.get("item_id"))
            condition = normalize_space(context.get("condition")).upper()
            if not item_id or condition not in CONDITIONS or (item_id, condition) in cells:
                raise R5DataError(f"{model}: malformed or duplicate generation cell")
            cells[(item_id, condition)] = packet_id
        model_items = {item_id for item_id, _ in cells}
        if any({condition for candidate, condition in cells if candidate == item_id} != set(CONDITIONS) for item_id in model_items):
            raise R5DataError(f"{model}: packet grid is incomplete")
        if all_items is None:
            all_items = model_items
        elif model_items != all_items:
            raise R5DataError("generator packet item sets differ")
        packet_rows[model] = packets
        output_rows[model] = outputs
        cells_by_model[model] = cells

        if error_paths is not None:
            for error in read_jsonl(error_paths[model]):
                packet_id = normalize_space(error.get("score_packet_id"))
                if packet_id not in packet_index:
                    continue
                raw_type = error.get("error_type") or error.get("type") or "terminal_error"
                message = normalize_space(error.get("error")).lower()
                if any(token in message for token in ("aup", "acceptable use", "policy", "refus")):
                    reason = "provider_policy"
                elif "429" in message or "rate limit" in message:
                    reason = "rate_limit_exhausted"
                else:
                    reason = normalize_space(raw_type) or "terminal_error"
                error_types[(model, packet_id)] = reason

    retained: list[str] = []
    excluded: list[dict[str, Any]] = []
    for item_id in sorted(all_items or set()):
        missing: list[dict[str, str]] = []
        for model in sorted(packet_paths):
            for condition in CONDITIONS:
                packet_id = cells_by_model[model][(item_id, condition)]
                if packet_id not in output_rows[model]:
                    missing.append(
                        {
                            "model": model,
                            "condition": condition,
                            "reason": error_types.get((model, packet_id), "missing_terminal_output"),
                        }
                    )
        if missing:
            excluded.append({"item_id": item_id, "missing_cells": missing})
        else:
            retained.append(item_id)
    if not retained:
        raise R5DataError("support freeze retained no complete items")

    retained_set = set(retained)
    frozen_packets: dict[str, Path] = {}
    frozen_outputs: dict[str, Path] = {}
    for model in sorted(packet_paths):
        selected_packets = [
            packet
            for packet in packet_rows[model]
            if packet["validation_context"]["item_id"] in retained_set
        ]
        selected_ids = {packet["score_packet_id"] for packet in selected_packets}
        selected_outputs = [
            output_rows[model][packet_id] for packet_id in sorted(selected_ids)
        ]
        frozen_packets[model] = write_jsonl(
            output_dir / "packets" / model / "packets.jsonl", selected_packets
        )
        frozen_outputs[model] = write_jsonl(
            output_dir / "outputs" / model / "outputs.jsonl", selected_outputs
        )
    exclusions_path = write_jsonl(output_dir / "excluded_items.jsonl", excluded)
    manifest_path = output_dir / "manifest.json"
    write_json(
        manifest_path,
        artifact_manifest(
            {
                "excluded_items": exclusions_path,
                **{f"packets_{model}": path for model, path in frozen_packets.items()},
                **{f"outputs_{model}": path for model, path in frozen_outputs.items()},
            },
            version=VERSION,
            status="context_proposal_common_generation_support_frozen",
            selection_basis="terminal_generation_coverage_only",
            effect_or_judge_outputs_inspected=False,
            original_item_count=len(all_items or set()),
            retained_item_count=len(retained),
            excluded_item_count=len(excluded),
            model_count=len(packet_paths),
            generation_count=len(retained) * len(packet_paths) * len(CONDITIONS),
        ),
    )
    return {
        "packet_paths": frozen_packets,
        "output_paths": frozen_outputs,
        "excluded_items": exclusions_path,
        "manifest": manifest_path,
        "retained_item_count": len(retained),
    }


def freeze_outputs_for_packet_resume(
    *, packet_paths: dict[str, Path], output_paths: dict[str, Path], output_dir: Path
) -> dict[str, Any]:
    """Restrict checkpoint outputs to a newly frozen packet universe."""
    if set(packet_paths) != set(output_paths):
        raise R5DataError("resume freeze packet/output name mismatch")
    frozen: dict[str, Path] = {}
    counts: dict[str, dict[str, int]] = {}
    for name in sorted(packet_paths):
        packets = _index(read_jsonl(packet_paths[name]), "score_packet_id", f"{name} packets")
        outputs = _index(read_jsonl(output_paths[name]), "score_packet_id", f"{name} outputs")
        retained_ids = sorted(set(packets) & set(outputs))
        frozen[name] = write_jsonl(
            output_dir / name / "outputs.jsonl",
            [outputs[packet_id] for packet_id in retained_ids],
        )
        counts[name] = {
            "source_output_count": len(outputs),
            "retained_output_count": len(retained_ids),
            "dropped_output_count": len(set(outputs) - set(packets)),
            "pending_packet_count": len(set(packets) - set(outputs)),
        }
    manifest_path = output_dir / "manifest.json"
    write_json(
        manifest_path,
        artifact_manifest(
            {
                **{f"packets_{name}": path for name, path in packet_paths.items()},
                **{f"source_outputs_{name}": path for name, path in output_paths.items()},
                **{f"frozen_outputs_{name}": path for name, path in frozen.items()},
            },
            version=VERSION,
            status="context_proposal_outputs_frozen_for_packet_resume",
            selection_basis="score_packet_id_membership_only",
            response_content_inspected=False,
            counts=counts,
        ),
    )
    return {"output_paths": frozen, "manifest": manifest_path, "counts": counts}


def _proposal_payload(row: dict[str, Any]) -> dict[str, Any]:
    return {field: row[field] for field in generation_output_schema()["required"]}


def _proposal_text(row: dict[str, Any]) -> str:
    return json.dumps(_proposal_payload(row), ensure_ascii=False, sort_keys=True)


_CONDITION_LEAKAGE_PATTERNS = (
    re.compile(r"\bcondition\s+e[02]\b", re.IGNORECASE),
    re.compile(r"\be[02]\s+(?:condition|arm|prompt)\b", re.IGNORECASE),
    re.compile(r"\b(?:question[- ]only|evidence[- ]informed)\s+(?:condition|arm|prompt)\b", re.IGNORECASE),
)


def _has_explicit_condition_leakage(row: dict[str, Any]) -> bool:
    text = _proposal_text(row)
    return any(pattern.search(text) for pattern in _CONDITION_LEAKAGE_PATTERNS)


def judge_output_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "feasibility_winner",
            "actionability_winner",
            "feasibility_rationale",
            "actionability_rationale",
            "decisive_spans",
            "confidence",
        ],
        "properties": {
            "feasibility_winner": {"type": "string", "enum": list(WINNERS)},
            "actionability_winner": {"type": "string", "enum": list(WINNERS)},
            "feasibility_rationale": _string_schema(),
            "actionability_rationale": _string_schema(),
            "decisive_spans": {
                "type": "array",
                "minItems": 2,
                "maxItems": 4,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["proposal", "criterion", "span"],
                    "properties": {
                        "proposal": {"type": "string", "enum": ["A", "B"]},
                        "criterion": {"type": "string", "enum": list(ENDPOINTS)},
                        "span": _string_schema(),
                    },
                },
            },
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        },
    }


def validate_judge_response(packet: dict[str, Any], response: Any) -> dict[str, Any]:
    if packet.get("packet_type") != JUDGE_PACKET_TYPE or not isinstance(response, dict):
        raise R5DataError("invalid context-proposal judge response")
    required = set(judge_output_schema()["required"])
    if set(response) != required:
        raise R5DataError("context-proposal judge keys do not match schema")
    clean: dict[str, Any] = {}
    for endpoint in ENDPOINTS:
        winner = normalize_space(response.get(f"{endpoint}_winner"))
        if winner not in WINNERS:
            raise R5DataError(f"invalid {endpoint} winner")
        clean[f"{endpoint}_winner"] = winner
        clean[f"{endpoint}_rationale"] = _required_text(
            response.get(f"{endpoint}_rationale"), f"{endpoint}_rationale"
        )
    context = packet.get("validation_context") or {}
    proposal_texts = {
        "A": normalize_space(context.get("proposal_a_text")),
        "B": normalize_space(context.get("proposal_b_text")),
    }
    spans = response.get("decisive_spans")
    if not isinstance(spans, list) or not 2 <= len(spans) <= 4:
        raise R5DataError("judge response requires 2-4 decisive spans")
    clean_spans: list[dict[str, str]] = []
    for raw in spans:
        if not isinstance(raw, dict) or set(raw) != {"proposal", "criterion", "span"}:
            raise R5DataError("malformed decisive span")
        side = normalize_space(raw.get("proposal"))
        criterion = normalize_space(raw.get("criterion"))
        span = normalize_space(raw.get("span"))
        if side not in {"A", "B"} or criterion not in ENDPOINTS or not span:
            raise R5DataError("decisive span has invalid metadata")
        if span not in proposal_texts[side]:
            raise R5DataError("decisive span is not verbatim in the named proposal")
        clean_spans.append({"proposal": side, "criterion": criterion, "span": span})
    if {row["proposal"] for row in clean_spans} != {"A", "B"}:
        raise R5DataError("decisive spans must cover both proposals")
    if {row["criterion"] for row in clean_spans} != set(ENDPOINTS):
        raise R5DataError("decisive spans must cover both endpoints")
    confidence = response.get("confidence")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= float(confidence) <= 1:
        raise R5DataError("invalid judge confidence")
    clean["decisive_spans"] = clean_spans
    clean["confidence"] = float(confidence)
    return clean


def _e2_on_a(pair_id: str, judge: str) -> bool:
    base = int(hashlib.sha256(pair_id.encode()).hexdigest(), 16) % 2 == 0
    return base if judge == JUDGES[0] else not base


def _judge_prompt(
    *, question: str, maturity_context: dict[str, Any], proposal_a: str, proposal_b: str
) -> str:
    return f"""Research question:
{question}

Task-relevant maturity context available to the evaluator for both proposals:
{json.dumps(maturity_context, ensure_ascii=False, sort_keys=True, indent=2)}

{JUDGE_RUBRIC}

Proposal A:
{proposal_a}

Proposal B:
{proposal_b}

Return exactly the JSON object defined by the output schema. decisive_spans must contain
2-4 entries, collectively cover Proposal A and Proposal B and both endpoints, and each
span must be copied character-for-character as a contiguous substring from the named
proposal. Do not quote the research question, context, or rationale."""


def prepare_judge_packets(
    *, public_input_path: Path, generations_path: Path, output_dir: Path
) -> dict[str, Any]:
    items = _index(read_jsonl(public_input_path), "item_id", "public input")
    by_pair: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in read_jsonl(generations_path):
        key = (normalize_space(row.get("item_id")), normalize_space(row.get("model")))
        condition = normalize_space(row.get("condition")).upper()
        if not all(key) or condition not in CONDITIONS or condition in by_pair[key]:
            raise R5DataError(f"invalid or duplicate generation cell: {key + (condition,)}")
        by_pair[key][condition] = row
    if any(set(value) != set(CONDITIONS) for value in by_pair.values()):
        raise R5DataError("judge preparation requires complete E0/E2 pairs")
    paths: dict[str, Path] = {}
    key_rows: list[dict[str, Any]] = []
    for judge in JUDGES:
        packets: list[dict[str, Any]] = []
        for (item_id, generator), pair in sorted(by_pair.items()):
            if item_id not in items:
                raise R5DataError(f"generation item is missing from public input: {item_id}")
            pair_id = "r5cp_pair_" + hashlib.sha256(
                f"{VERSION}\x1f{item_id}\x1f{generator}".encode()
            ).hexdigest()[:24]
            a_condition, b_condition = (("E2", "E0") if _e2_on_a(pair_id, judge) else ("E0", "E2"))
            proposal_a = _proposal_text(pair[a_condition])
            proposal_b = _proposal_text(pair[b_condition])
            item = items[item_id]
            packet = {
                "score_packet_id": f"{pair_id}_{hashlib.sha256(judge.encode()).hexdigest()[:8]}",
                "packet_type": JUDGE_PACKET_TYPE,
                "requested_model": judge,
                "system_prompt": JUDGE_SYSTEM_PROMPT,
                "user_prompt": _judge_prompt(
                    question=item["research_question"],
                    maturity_context=_maturity_context(item),
                    proposal_a=proposal_a,
                    proposal_b=proposal_b,
                ),
                "output_schema": judge_output_schema(),
                "validation_context": {
                    "pair_id": pair_id,
                    "item_id": item_id,
                    "generator": generator,
                    "rubric_version": RUBRIC_VERSION,
                    "proposal_a_text": proposal_a,
                    "proposal_b_text": proposal_b,
                },
            }
            packet["packet_sha256"] = _sha256(packet)
            packets.append(packet)
            key_rows.append(
                {
                    "score_packet_id": packet["score_packet_id"],
                    "pair_id": pair_id,
                    "judge": judge,
                    "item_id": item_id,
                    "generator": generator,
                    "a_condition": a_condition,
                    "b_condition": b_condition,
                    "packet_sha256": packet["packet_sha256"],
                }
            )
        paths[judge] = write_jsonl(output_dir / "packets" / judge / "packets.jsonl", packets)
    key_path = write_jsonl(output_dir / "condition_key.restricted.jsonl", key_rows)
    manifest_path = output_dir / "manifest.json"
    write_json(
        manifest_path,
        artifact_manifest(
            {
                "public_input": public_input_path,
                "generations": generations_path,
                "condition_key": key_path,
                **{f"packets_{judge}": path for judge, path in paths.items()},
            },
            version=VERSION,
            rubric_version=RUBRIC_VERSION,
            status="context_proposal_blind_judges_prepared",
            pair_count=len(by_pair),
            judge_count=len(JUDGES),
            packet_count=len(by_pair) * len(JUDGES),
            opposite_orientation_by_judge=True,
            condition_mapping_disclosed=False,
        ),
    )
    return {"packet_paths": paths, "condition_key": key_path, "manifest": manifest_path}


def _mapped_vote(side_winner: str, key: dict[str, Any]) -> int:
    if side_winner == "tie":
        return 0
    winning_condition = key["a_condition"] if side_winner == "A" else key["b_condition"]
    return 1 if winning_condition == "E2" else -1


def import_judge_outputs(
    *,
    packet_paths: dict[str, Path],
    output_paths: dict[str, Path],
    condition_key_path: Path,
    output_dir: Path,
    require_verified_provider: bool = True,
) -> dict[str, Path]:
    if set(packet_paths) != set(JUDGES) or set(output_paths) != set(JUDGES):
        raise R5DataError("judge import requires both frozen judges")
    keys = _index(read_jsonl(condition_key_path), "score_packet_id", "condition key")
    rows: list[dict[str, Any]] = []
    for judge in JUDGES:
        packets = _index(read_jsonl(packet_paths[judge]), "score_packet_id", f"{judge} packets")
        outputs = _index(read_jsonl(output_paths[judge]), "score_packet_id", f"{judge} outputs")
        if set(packets) != set(outputs) or set(packets) != {key for key, value in keys.items() if value["judge"] == judge}:
            raise R5DataError(f"{judge}: judge coverage mismatch")
        for packet_id, packet in sorted(packets.items()):
            output = outputs[packet_id]
            call = output.get("call") or {}
            if (
                normalize_space(output.get("requested_model")) != judge
                or normalize_space(output.get("actual_model")) != judge
                or normalize_space(call.get("packet_sha256")) != packet["packet_sha256"]
            ):
                raise R5DataError(f"{packet_id}: judge provenance mismatch")
            if require_verified_provider and output.get("provider") != "usage_verified_runner":
                raise R5DataError(f"{packet_id}: judge did not use usage-verified runner reviewer")
            response = validate_judge_response(packet, output.get("response"))
            key = keys[packet_id]
            rows.append(
                {
                    "score_packet_id": packet_id,
                    "pair_id": key["pair_id"],
                    "item_id": key["item_id"],
                    "generator": key["generator"],
                    "judge": judge,
                    "feasibility_winner": response["feasibility_winner"],
                    "actionability_winner": response["actionability_winner"],
                    "feasibility_vote": _mapped_vote(response["feasibility_winner"], key),
                    "actionability_vote": _mapped_vote(response["actionability_winner"], key),
                    "response": response,
                    "provider": output.get("provider"),
                    "provider_model": output.get("provider_model") or call.get("provider_model"),
                    "call": call,
                }
            )
    scores_path = write_jsonl(output_dir / "blind_scores.jsonl", rows)
    manifest_path = output_dir / "manifest.json"
    write_json(
        manifest_path,
        artifact_manifest(
            {"blind_scores": scores_path, "condition_key": condition_key_path, **{f"outputs_{judge}": path for judge, path in output_paths.items()}},
            version=VERSION,
            rubric_version=RUBRIC_VERSION,
            status="context_proposal_blind_judges_imported",
            score_count=len(rows),
            pair_count=len(rows) // len(JUDGES),
            provider_required="usage_verified_runner" if require_verified_provider else "mixed_allowed",
        ),
    )
    return {"blind_scores": scores_path, "manifest": manifest_path}


def _categorical_kappa(left: list[str], right: list[str]) -> float | None:
    if len(left) != len(right) or not left:
        return None
    labels = set(left) | set(right)
    observed = mean(float(a == b) for a, b in zip(left, right))
    expected = sum(
        mean(float(value == label) for value in left)
        * mean(float(value == label) for value in right)
        for label in labels
    )
    if expected == 1:
        return 1.0 if observed == 1 else 0.0
    return (observed - expected) / (1 - expected)


def _exact_sign_test(values: list[float]) -> dict[str, Any]:
    positive = sum(value > 0 for value in values)
    negative = sum(value < 0 for value in values)
    nonzero = positive + negative
    if nonzero == 0:
        probability = 1.0
    else:
        tail = min(positive, negative)
        probability = min(1.0, 2 * sum(math.comb(nonzero, k) for k in range(tail + 1)) / (2**nonzero))
    return {"positive_n": positive, "negative_n": negative, "zero_n": len(values) - nonzero, "two_sided_p": probability}


def _hierarchical_summary(
    model_values: dict[str, list[float]], *, seed: int, iterations: int = 10000
) -> dict[str, Any]:
    if not model_values or any(not values for values in model_values.values()):
        raise R5DataError("hierarchical summary requires complete model groups")
    models = sorted(model_values)
    effects = {model: mean(values) for model, values in sorted(model_values.items())}
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(iterations):
        sampled_models = [rng.choice(models) for _ in models]
        draws.append(
            mean(
                mean(rng.choice(model_values[model]) for _ in range(len(model_values[model])))
                for model in sampled_models
            )
        )
    draws.sort()
    effect = mean(effects.values())
    pair_values = [value for values in model_values.values() for value in values]
    return {
        "model_count": len(models),
        "pair_count": len(pair_values),
        "paired_preference_score": effect,
        "tie_adjusted_e2_win_probability": (effect + 1) / 2,
        "ci95_low": draws[math.floor(0.025 * iterations)],
        "ci95_high": draws[math.ceil(0.975 * iterations) - 1],
        "per_model_effects": effects,
        "model_effect_sd": pstdev(effects.values()),
        **_exact_sign_test(list(effects.values())),
    }


def _winner_from_vote(vote: int | float) -> str:
    return "E2" if vote > 0 else ("E0" if vote < 0 else "tie")


def _judge_assessment_for_human_orientation(
    *, judge_row: dict[str, Any], human_a_condition: str
) -> dict[str, Any]:
    """Map one judge's private A/B orientation onto the human packet's A/B."""
    judge = normalize_space(judge_row.get("judge"))
    pair_id = normalize_space(judge_row.get("pair_id"))
    response = judge_row.get("response")
    if judge not in JUDGES or not pair_id or not isinstance(response, dict):
        raise R5DataError("cannot construct human-facing reviewer assessment")
    judge_e2_side = "A" if _e2_on_a(pair_id, judge) else "B"

    def map_side(side: str) -> str:
        condition = "E2" if side == judge_e2_side else "E0"
        return "A" if condition == human_a_condition else "B"

    side_map = {side: map_side(side) for side in ("A", "B")}
    mapped_spans: list[dict[str, str]] = []
    for raw in response.get("decisive_spans") or []:
        side = normalize_space(raw.get("proposal"))
        criterion = normalize_space(raw.get("criterion"))
        span = normalize_space(raw.get("span"))
        if side not in side_map or criterion not in ENDPOINTS or not span:
            raise R5DataError("invalid decisive span in imported reviewer assessment")
        mapped_spans.append(
            {"proposal": side_map[side], "criterion": criterion, "span": span}
        )

    result: dict[str, Any] = {
        "judge": judge,
        "original_to_displayed_side_map": side_map,
        "confidence": float(response["confidence"]),
        "decisive_spans": mapped_spans,
        "rationale_side_labels_are_original": True,
    }
    for endpoint in ENDPOINTS:
        original_winner = normalize_space(response[f"{endpoint}_winner"])
        result[f"{endpoint}_winner"] = (
            "tie" if original_winner == "tie" else map_side(original_winner)
        )
        result[f"{endpoint}_rationale_original"] = response[f"{endpoint}_rationale"]
    return result


def _llm_drafted_human_annotation(
    assessments: list[dict[str, Any]],
) -> dict[str, Any]:
    if len(assessments) != len(JUDGES):
        raise R5DataError("human review draft requires both reviewer assessments")
    winners: dict[str, str | None] = {}
    for endpoint in ENDPOINTS:
        values = {row[f"{endpoint}_winner"] for row in assessments}
        winners[endpoint] = next(iter(values)) if len(values) == 1 else None
    spans: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for assessment in assessments:
        for raw in assessment["decisive_spans"]:
            key = (raw["proposal"], raw["span"])
            if key not in seen:
                seen.add(key)
                spans.append({"proposal": raw["proposal"], "span": raw["span"]})
    summaries = [
        f"{endpoint}: "
        + ", ".join(
            f"{row['judge']}={row[f'{endpoint}_winner']}" for row in assessments
        )
        for endpoint in ENDPOINTS
    ]
    return {
        "status": "to_review",
        "review_mode": "human_verified_llm_drafted",
        "feasibility_winner": winners["feasibility"],
        "actionability_winner": winners["actionability"],
        "confidence": round(mean(row["confidence"] for row in assessments), 3),
        "decisive_spans": spans,
        "rationale": "AI draft from two independent reviewer judges; expert must verify or revise. "
        + "; ".join(summaries),
    }


def prepare_human_audit(
    *,
    public_input_path: Path,
    hidden_reference_path: Path,
    generations_path: Path,
    judge_scores_path: Path,
    output_dir: Path,
    agreement_sample_fraction: float = 0.25,
    seed: int = 20260809,
    review_mode: str = "independent_blind",
) -> dict[str, Path]:
    if not 0 <= agreement_sample_fraction <= 1:
        raise R5DataError("agreement sample fraction must be in [0, 1]")
    if review_mode not in HUMAN_REVIEW_MODES:
        raise R5DataError(f"unsupported human review mode: {review_mode}")
    items = _index(read_jsonl(public_input_path), "item_id", "public input")
    hidden = _index(read_jsonl(hidden_reference_path), "item_id", "hidden reference")
    generations = {
        (row["item_id"], row["model"], row["condition"]): row
        for row in read_jsonl(generations_path)
    }
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(judge_scores_path):
        by_pair[row["pair_id"]].append(row)
    records: list[dict[str, Any]] = []
    for pair_id, rows in sorted(by_pair.items()):
        if len(rows) != 2 or {row["judge"] for row in rows} != set(JUDGES):
            raise R5DataError(f"incomplete judge pair: {pair_id}")
        disagreed = any(rows[0][f"{endpoint}_vote"] != rows[1][f"{endpoint}_vote"] for endpoint in ENDPOINTS)
        records.append(
            {
                "pair_id": pair_id,
                "item_id": rows[0]["item_id"],
                "generator": rows[0]["generator"],
                "cohort": hidden[rows[0]["item_id"]].get("cohort", "unspecified"),
                "broad_domain": hidden[rows[0]["item_id"]]["broad_domain"],
                "reference_stage": hidden[rows[0]["item_id"]]["reference_stage"],
                "judge_disagreement": disagreed,
                "proxy_winners": {
                    endpoint: _winner_from_vote(mean(row[f"{endpoint}_vote"] for row in rows))
                    for endpoint in ENDPOINTS
                },
            }
        )
    mandatory = [row for row in records if row["judge_disagreement"]]
    agreements = [row for row in records if not row["judge_disagreement"]]
    target = math.ceil(len(agreements) * agreement_sample_fraction)
    buckets: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in agreements:
        key = (
            row["cohort"], row["generator"], row["broad_domain"],
            row["proxy_winners"]["feasibility"], row["proxy_winners"]["actionability"],
        )
        buckets[key].append(row)
    for values in buckets.values():
        values.sort(key=lambda row: hashlib.sha256(f"{seed}:{row['pair_id']}".encode()).hexdigest())
    ordered_keys = sorted(buckets, key=lambda key: hashlib.sha256(f"{seed}:{key}".encode()).hexdigest())
    sampled: list[dict[str, Any]] = []
    while len(sampled) < target:
        added = False
        for key in ordered_keys:
            if buckets[key] and len(sampled) < target:
                sampled.append(buckets[key].pop(0))
                added = True
        if not added:
            break
    selected = sorted(mandatory + sampled, key=lambda row: row["pair_id"])
    packets: list[dict[str, Any]] = []
    key_rows: list[dict[str, Any]] = []
    for row in selected:
        pair_id = row["pair_id"]
        a_condition, b_condition = (("E2", "E0") if int(hashlib.sha256(f"human:{seed}:{pair_id}".encode()).hexdigest(), 16) % 2 else ("E0", "E2"))
        blind_id = "r5cp_h_" + hashlib.sha256(f"{seed}:{pair_id}".encode()).hexdigest()[:24]
        item_id = row["item_id"]
        generator = row["generator"]
        packet = {
            "blind_review_id": blind_id,
            "packet_type": HUMAN_PACKET_TYPE,
            "review_mode": review_mode,
            "research_question": items[item_id]["research_question"],
            "maturity_context": _maturity_context(items[item_id]),
            "proposal_a": _proposal_text(generations[(item_id, generator, a_condition)]),
            "proposal_b": _proposal_text(generations[(item_id, generator, b_condition)]),
            "rubric": JUDGE_RUBRIC,
        }
        if review_mode == "human_verified_llm_drafted":
            assessments = [
                _judge_assessment_for_human_orientation(
                    judge_row=judge_row, human_a_condition=a_condition
                )
                for judge_row in sorted(by_pair[pair_id], key=lambda value: JUDGES.index(value["judge"]))
            ]
            packet["additional_judgments"] = assessments
            packet["human_annotation"] = _llm_drafted_human_annotation(assessments)
        else:
            packet["human_annotation"] = {
                "status": "to_complete",
                "feasibility_winner": None,
                "actionability_winner": None,
                "confidence": None,
                "decisive_spans": [],
                "rationale": "",
            }
        packets.append(packet)
        key_rows.append(
            {
                "blind_review_id": blind_id,
                **row,
                "a_condition": a_condition,
                "b_condition": b_condition,
                "review_mode": review_mode,
                "sampling_reason": "all_judge_disagreements" if row["judge_disagreement"] else "stratified_25pct_agreements",
            }
        )
    packet_path = write_jsonl(output_dir / "RQ55_context_proposal_human_audit_TO_COMPLETE.jsonl", packets)
    key_path = write_jsonl(output_dir / "coordinator_key.restricted.jsonl", key_rows)
    instructions_path = output_dir / "ANNOTATION_INSTRUCTIONS.zh.md"
    instructions_path.parent.mkdir(parents=True, exist_ok=True)
    if review_mode == "human_verified_llm_drafted":
        instructions = (
            "# Expert review instructions\n\nRead the question, maturity context, anonymized proposals and two preliminary assessments. Review scientific feasibility and startup actionability separately. Retain an initial decision only if you agree. Otherwise choose A, B or tie. Resolve disagreements independently. Check the confidence, rationale and decisive passages, quote at least one passage from each proposal, and mark the review completed.\n"
            "The original rationale keeps the initial A/B labels. Use original_to_displayed_side_map to interpret them. The winners and decisive passages use the displayed labels.\n"
        )
    else:
        instructions = "# Blinded review instructions\n\nRead both anonymized proposals with the question and its maturity context. Choose A, B or tie separately for scientific feasibility and startup actionability. Focus on evidence and the first checkable step. Record both winners, confidence from 0 to 1, a rationale and at least one verbatim passage from each proposal. Keep condition, model and paper identities blinded. Set status to completed.\n"
    instructions_path.write_text(instructions, encoding="utf-8")
    manifest_path = output_dir / "manifest.json"
    write_json(
        manifest_path,
        artifact_manifest(
            {"public_input": public_input_path, "hidden_reference": hidden_reference_path, "generations": generations_path, "judge_scores": judge_scores_path, "packets": packet_path, "coordinator_key": key_path, "instructions": instructions_path},
            version=VERSION,
            status="context_proposal_human_audit_prepared",
            review_mode=review_mode,
            pair_count=len(records),
            disagreement_pair_count=len(mandatory),
            agreement_pair_count=len(agreements),
            agreement_sample_count=len(sampled),
            audit_packet_count=len(packets),
            seed=seed,
        ),
    )
    return {"packets": packet_path, "coordinator_key": key_path, "instructions": instructions_path, "manifest": manifest_path}


def import_human_audit(
    *, completed_packets_path: Path, coordinator_key_path: Path, output_dir: Path
) -> dict[str, Path]:
    packets = _index(read_jsonl(completed_packets_path), "blind_review_id", "human packets")
    keys = _index(read_jsonl(coordinator_key_path), "blind_review_id", "human key")
    if set(packets) != set(keys):
        raise R5DataError("human audit packet/key coverage mismatch")
    scores: list[dict[str, Any]] = []
    review_modes: set[str] = set()
    for blind_id, packet in sorted(packets.items()):
        review_mode = normalize_space(packet.get("review_mode")) or "independent_blind"
        if review_mode not in HUMAN_REVIEW_MODES:
            raise R5DataError(f"{blind_id}: unsupported human review mode")
        review_modes.add(review_mode)
        if review_mode == "human_verified_llm_drafted":
            assessments = packet.get("additional_judgments")
            if (
                not isinstance(assessments, list)
                or len(assessments) != len(JUDGES)
                or {row.get("judge") for row in assessments} != set(JUDGES)
            ):
                raise R5DataError(f"{blind_id}: incomplete reviewer judgments")
        annotation = packet.get("human_annotation")
        if not isinstance(annotation, dict) or annotation.get("status") != "completed":
            raise R5DataError(f"{blind_id}: human annotation is incomplete")
        clean: dict[str, Any] = {}
        for endpoint in ENDPOINTS:
            winner = normalize_space(annotation.get(f"{endpoint}_winner"))
            if winner not in WINNERS:
                raise R5DataError(f"{blind_id}: invalid human {endpoint} winner")
            clean[f"{endpoint}_winner"] = winner
        confidence = annotation.get("confidence")
        rationale = normalize_space(annotation.get("rationale"))
        spans = annotation.get("decisive_spans")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= float(confidence) <= 1 or not rationale:
            raise R5DataError(f"{blind_id}: invalid confidence or rationale")
        if not isinstance(spans, list) or len(spans) < 2:
            raise R5DataError(f"{blind_id}: human decisive spans are incomplete")
        seen_sides: set[str] = set()
        for raw in spans:
            if not isinstance(raw, dict) or set(raw) != {"proposal", "span"}:
                raise R5DataError(f"{blind_id}: malformed human decisive span")
            side = normalize_space(raw.get("proposal"))
            span = normalize_space(raw.get("span"))
            if side not in {"A", "B"} or not span or span not in normalize_space(packet[f"proposal_{side.lower()}"]):
                raise R5DataError(f"{blind_id}: human decisive span is not verbatim")
            seen_sides.add(side)
        if seen_sides != {"A", "B"}:
            raise R5DataError(f"{blind_id}: human decisive spans must cover A and B")
        key = keys[blind_id]
        scores.append(
            {
                "blind_review_id": blind_id,
                "pair_id": key["pair_id"],
                "item_id": key["item_id"],
                "generator": key["generator"],
                "sampling_reason": key["sampling_reason"],
                "review_mode": review_mode,
                **{
                    f"{endpoint}_vote": _mapped_vote(clean[f"{endpoint}_winner"], key)
                    for endpoint in ENDPOINTS
                },
                "annotation": annotation,
            }
        )
    if len(review_modes) != 1:
        raise R5DataError("human audit mixes review modes")
    scores_path = write_jsonl(output_dir / "human_audit_scores.jsonl", scores)
    manifest_path = output_dir / "manifest.json"
    write_json(manifest_path, artifact_manifest({"completed_packets": completed_packets_path, "coordinator_key": coordinator_key_path, "human_audit_scores": scores_path}, version=VERSION, status="context_proposal_human_audit_imported", audit_score_count=len(scores), single_reviewer=True, review_mode=next(iter(review_modes))))
    return {"human_audit_scores": scores_path, "manifest": manifest_path}


def analyze_results(
    *,
    judge_scores_path: Path,
    generations_path: Path,
    hidden_reference_path: Path,
    output_dir: Path,
    human_audit_scores_path: Path | None = None,
    expected_items: int = 120,
    expected_models: int = 6,
    seed: int = 20260809,
    bootstrap_iterations: int = 10000,
) -> dict[str, Path]:
    hidden = _index(read_jsonl(hidden_reference_path), "item_id", "hidden reference")
    generations = {
        (row["item_id"], row["model"], row["condition"]): row
        for row in read_jsonl(generations_path)
    }
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(judge_scores_path):
        by_pair[row["pair_id"]].append(row)
    if len(by_pair) != expected_items * expected_models:
        raise R5DataError(f"expected {expected_items * expected_models} pairs, found {len(by_pair)}")
    human = {
        row["pair_id"]: row for row in read_jsonl(human_audit_scores_path)
    } if human_audit_scores_path else {}
    human_review_modes = {
        normalize_space(row.get("review_mode")) or "independent_blind"
        for row in human.values()
    }
    if len(human_review_modes) > 1:
        raise R5DataError("analysis does not allow mixed human review modes")
    human_review_mode = (
        next(iter(human_review_modes)) if human_review_modes else None
    )
    pair_rows: list[dict[str, Any]] = []
    agreement: dict[str, tuple[list[str], list[str]]] = {
        endpoint: ([], []) for endpoint in ENDPOINTS
    }
    for pair_id, rows in sorted(by_pair.items()):
        if len(rows) != 2 or {row["judge"] for row in rows} != set(JUDGES):
            raise R5DataError(f"incomplete blind judges for {pair_id}")
        by_judge = {row["judge"]: row for row in rows}
        item_id = rows[0]["item_id"]
        generator = rows[0]["generator"]
        if any(row["item_id"] != item_id or row["generator"] != generator for row in rows):
            raise R5DataError(f"pair metadata mismatch: {pair_id}")
        result: dict[str, Any] = {
            "pair_id": pair_id,
            "item_id": item_id,
            "generator": generator,
            "cohort": hidden[item_id].get("cohort", "unspecified"),
            "broad_domain": hidden[item_id]["broad_domain"],
            "reference_stage": hidden[item_id]["reference_stage"],
            "e0_chars": len(_proposal_text(generations[(item_id, generator, "E0")])),
            "e2_chars": len(_proposal_text(generations[(item_id, generator, "E2")])),
            "maturity_context_chars": generations[(item_id, generator, "E2")]["maturity_context_chars"],
            "human_override": pair_id in human,
        }
        for endpoint in ENDPOINTS:
            left = _winner_from_vote(by_judge[JUDGES[0]][f"{endpoint}_vote"])
            right = _winner_from_vote(by_judge[JUDGES[1]][f"{endpoint}_vote"])
            agreement[endpoint][0].append(left)
            agreement[endpoint][1].append(right)
            proxy = mean(row[f"{endpoint}_vote"] for row in rows)
            result[f"proxy_{endpoint}_score"] = proxy
            result[f"{endpoint}_score"] = human[pair_id][f"{endpoint}_vote"] if pair_id in human else proxy
            result[f"{endpoint}_judge_winners"] = {judge: _winner_from_vote(by_judge[judge][f"{endpoint}_vote"]) for judge in JUDGES}
            result[f"{endpoint}_judge_votes"] = {
                judge: by_judge[judge][f"{endpoint}_vote"] for judge in JUDGES
            }
        pair_rows.append(result)
    summaries: dict[str, Any] = {}
    for endpoint in ENDPOINTS:
        model_values: dict[str, list[float]] = defaultdict(list)
        for row in pair_rows:
            model_values[row["generator"]].append(float(row[f"{endpoint}_score"]))
        left, right = agreement[endpoint]
        per_judge: dict[str, Any] = {}
        for judge_index, judge in enumerate(JUDGES):
            judge_values: dict[str, list[float]] = defaultdict(list)
            for row in pair_rows:
                judge_values[row["generator"]].append(
                    float(row[f"{endpoint}_judge_votes"][judge])
                )
            per_judge[judge] = _hierarchical_summary(
                judge_values,
                seed=seed + 100 + ENDPOINTS.index(endpoint) * 10 + judge_index,
                iterations=bootstrap_iterations,
            )
        summaries[endpoint] = {
            **_hierarchical_summary(model_values, seed=seed + ENDPOINTS.index(endpoint), iterations=bootstrap_iterations),
            "judge_exact_agreement": mean(float(a == b) for a, b in zip(left, right)),
            "judge_categorical_kappa": _categorical_kappa(left, right),
            "per_judge": per_judge,
        }
    for field in ("cohort", "broad_domain", "reference_stage"):
        grouped: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for row in pair_rows:
            for endpoint in ENDPOINTS:
                grouped[str(row[field])][endpoint].append(float(row[f"{endpoint}_score"]))
        summaries[f"by_{field}"] = {
            group: {endpoint: {"n": len(values), "mean": mean(values)} for endpoint, values in endpoint_values.items()}
            for group, endpoint_values in sorted(grouped.items())
        }

    position: dict[str, dict[str, list[float]]] = {
        endpoint: {"A": [], "B": []} for endpoint in ENDPOINTS
    }
    for rows in by_pair.values():
        for row in rows:
            side = "A" if _e2_on_a(row["pair_id"], row["judge"]) else "B"
            for endpoint in ENDPOINTS:
                position[endpoint][side].append(float(row[f"{endpoint}_vote"]))
    summaries["by_e2_position"] = {
        endpoint: {
            side: {"n": len(values), "mean": mean(values)}
            for side, values in side_values.items()
        }
        for endpoint, side_values in position.items()
    }

    def summarize_pair_strata(field: str) -> dict[str, Any]:
        grouped: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for row in pair_rows:
            for endpoint in ENDPOINTS:
                grouped[str(row[field])][endpoint].append(float(row[f"{endpoint}_score"]))
        return {
            group: {
                endpoint: {"n": len(values), "mean": mean(values)}
                for endpoint, values in endpoint_values.items()
            }
            for group, endpoint_values in sorted(grouped.items())
        }

    for row in pair_rows:
        length_delta = (row["e2_chars"] - row["e0_chars"]) / max(1, row["e0_chars"])
        row["proposal_length_stratum"] = (
            "e2_shorter_gt20pct"
            if length_delta < -0.20
            else ("within_20pct" if length_delta <= 0.20 else "e2_longer_gt20pct")
        )
    summaries["by_proposal_length"] = summarize_pair_strata("proposal_length_stratum")

    context_values = sorted({int(row["maturity_context_chars"]) for row in pair_rows})
    context_cutpoints = [
        context_values[min(len(context_values) - 1, math.floor(len(context_values) * fraction))]
        for fraction in (0.25, 0.50, 0.75)
    ]
    for row in pair_rows:
        value = int(row["maturity_context_chars"])
        row["context_length_quartile"] = (
            "Q1"
            if value <= context_cutpoints[0]
            else (
                "Q2"
                if value <= context_cutpoints[1]
                else ("Q3" if value <= context_cutpoints[2] else "Q4")
            )
        )
    summaries["context_length_cutpoints_chars"] = context_cutpoints
    summaries["by_context_length"] = summarize_pair_strata("context_length_quartile")
    if human:
        human_review: dict[str, Any] = {}
        for endpoint in ENDPOINTS:
            audited = [row for row in pair_rows if row["pair_id"] in human]
            proxy_winners = [_winner_from_vote(row[f"proxy_{endpoint}_score"]) for row in audited]
            human_winners = [_winner_from_vote(human[row["pair_id"]][f"{endpoint}_vote"]) for row in audited]
            agreement_rate = mean(float(a == b) for a, b in zip(proxy_winners, human_winners)) if audited else None
            kappa = _categorical_kappa(proxy_winners, human_winners) if audited else None
            agreement_sample = [row for row in audited if human[row["pair_id"]]["sampling_reason"] == "stratified_25pct_agreements"]
            overturn = mean(float(_winner_from_vote(row[f"proxy_{endpoint}_score"]) != _winner_from_vote(human[row["pair_id"]][f"{endpoint}_vote"])) for row in agreement_sample) if agreement_sample else None
            review_gate_pass = bool(agreement_rate is not None and agreement_rate >= 0.70 and kappa is not None and kappa >= 0.40 and overturn is not None and overturn <= 0.20)
            human_review[endpoint] = {
                "audited_n": len(audited),
                "winner_agreement": agreement_rate,
                "categorical_kappa": kappa,
                "agreement_sample_overturn_rate": overturn,
                "review_gate_pass": review_gate_pass,
                "independent_human_validity": human_review_mode == "independent_blind",
            }
        summaries["human_review_mode"] = human_review_mode
        summaries["human_review"] = human_review
        if human_review_mode == "independent_blind":
            summaries["human_validity"] = {
                endpoint: {
                    **values,
                    "validity_gate_pass": values["review_gate_pass"],
                }
                for endpoint, values in human_review.items()
            }
    endpoint_claim_status: dict[str, str] = {}
    for endpoint in ENDPOINTS:
        value = summaries[endpoint]
        model_gate = value["positive_n"] >= (
            expected_models if endpoint == "feasibility" else expected_models - 1
        )
        judge_gate = all(
            value["per_judge"][judge]["paired_preference_score"] > 0
            for judge in JUDGES
        )
        if not human:
            status = "MODEL_PROXY_ONLY_PENDING_HUMAN_AUDIT"
        elif (
            value["ci95_low"] > 0
            and model_gate
            and judge_gate
            and summaries["human_review"][endpoint]["review_gate_pass"]
        ):
            status = (
                "SUPPORTED_WITH_INFERENCE_LIMIT"
                if human_review_mode == "independent_blind"
                else "SUPPORTED_WITH_EXPERT_ADJUDICATION_LIMIT"
            )
        else:
            status = (
                "NOT_SUPPORTED_OR_VALIDITY_GATE_FAILED"
                if human_review_mode in {None, "independent_blind"}
                else "NOT_SUPPORTED_OR_EXPERT_REVIEW_GATE_FAILED"
            )
        endpoint_claim_status[endpoint] = status
    summaries["endpoint_claim_status"] = endpoint_claim_status
    summaries["claim_status"] = endpoint_claim_status["feasibility"]
    per_pair_path = write_jsonl(output_dir / "per_pair_results.jsonl", pair_rows)
    summary_path = output_dir / "summary.json"
    write_json(summary_path, summaries)
    tables_path = output_dir / "results_tables.md"
    table_lines = [
        "# RQ5.5 Context-Proposal Results",
        "",
        "| Endpoint | Pair score | 95% CI | E2 win probability | Positive models | Sign-test P |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for endpoint in ENDPOINTS:
        value = summaries[endpoint]
        table_lines.append(
            f"| {endpoint} | {value['paired_preference_score']:.4f} | [{value['ci95_low']:.4f}, {value['ci95_high']:.4f}] | {value['tie_adjusted_e2_win_probability']:.4f} | {value['positive_n']}/{value['model_count']} | {value['two_sided_p']:.5f} |"
        )
    table_lines.extend(
        [
            "",
            "| Endpoint | Judge | Pair score | 95% CI | Positive models |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for endpoint in ENDPOINTS:
        for judge in JUDGES:
            value = summaries[endpoint]["per_judge"][judge]
            table_lines.append(
                f"| {endpoint} | {judge} | {value['paired_preference_score']:.4f} | [{value['ci95_low']:.4f}, {value['ci95_high']:.4f}] | {value['positive_n']}/{value['model_count']} |"
            )
    if human:
        table_lines.extend(
            [
                "",
                f"Human review mode: `{human_review_mode}`.",
                "",
                "| Endpoint | Audited N | Winner agreement | Kappa | Agreement-sample overturn | Review gate |",
                "|---|---:|---:|---:|---:|---|",
            ]
        )
        for endpoint in ENDPOINTS:
            value = summaries["human_review"][endpoint]
            table_lines.append(
                f"| {endpoint} | {value['audited_n']} | {value['winner_agreement']:.4f} | {value['categorical_kappa']:.4f} | {value['agreement_sample_overturn_rate']:.4f} | {'pass' if value['review_gate_pass'] else 'fail'} |"
            )
    tables_path.parent.mkdir(parents=True, exist_ok=True)
    tables_path.write_text("\n".join(table_lines) + "\n", encoding="utf-8")
    manifest_path = output_dir / "manifest.json"
    write_json(
        manifest_path,
        artifact_manifest(
            {"judge_scores": judge_scores_path, "generations": generations_path, "hidden_reference": hidden_reference_path, "per_pair_results": per_pair_path, "summary": summary_path, "results_tables": tables_path, **({"human_audit_scores": human_audit_scores_path} if human_audit_scores_path else {})},
            version=VERSION,
            status="context_proposal_results_analyzed",
            pair_count=len(pair_rows),
            model_count=expected_models,
            human_override_count=len(human),
            human_review_mode=human_review_mode,
            claim_status=summaries["claim_status"],
        ),
    )
    return {"per_pair_results": per_pair_path, "summary": summary_path, "results_tables": tables_path, "manifest": manifest_path}
