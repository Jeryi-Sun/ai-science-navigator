"""Stage-appropriate action experiment for artifact-stage RQ5.5 (manuscript RQ3).

The experiment measures a complete planning chain: readiness decision, admissible
intervention, and one dependency-safe, decision-changing first milestone.  It keeps
legacy RQ5.5 artifacts immutable and uses only E0/E2 information conditions.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from .r5_evidence_quality_v4 import DIMENSIONS
from .r5_io import (
    R5DataError,
    artifact_manifest,
    read_jsonl,
    write_json,
    write_jsonl,
)
from .r5_schema import normalize_space


VERSION = "r5-stage-appropriate-action-v1"
PROMPT_VERSION = "r5-stage-action-generation-v5"
RUBRIC_VERSION = "r5-stage-action-rubric-v2"
GENERATION_PACKET_TYPE = "rq55_stage_action_generation"
JUDGE_PACKET_TYPE = "rq55_stage_action_judge"
CONDITIONS = ("E0", "E2")
READINESS_STAGES = (
    "method_ready",
    "infrastructure_first",
    "insufficient_evidence",
)
INTERVENTIONS = (
    "ai_method",
    "data_building",
    "simulator_building",
    "benchmark_design",
    "problem_reformulation",
    "evidence_audit",
)
INFRASTRUCTURE_INTERVENTIONS = {
    "data_building",
    "simulator_building",
    "benchmark_design",
    "problem_reformulation",
}
STAGE_INTERVENTIONS = {
    "method_ready": {"ai_method"},
    "infrastructure_first": INFRASTRUCTURE_INTERVENTIONS,
    "insufficient_evidence": {"evidence_audit"},
}
BRANCH_FIELDS = {
    "ai_method_spec": (
        "model_or_search_family",
        "input_representation",
        "prediction_or_design_target",
        "learning_or_search_signal",
        "strong_baseline",
        "validation_split_or_holdout",
    ),
    "infrastructure_spec": (
        "target_artifact",
        "build_or_acquisition_procedure",
        "quality_control",
        "acceptance_threshold",
        "downstream_ai_use",
    ),
    "evidence_audit_spec": (
        "critical_uncertainty",
        "sources_or_tests",
        "verification_rule",
        "evidence_threshold",
        "downstream_decision",
    ),
}
CRITERIA = (
    "stage_grounded_feasibility",
    "first_milestone_actionability",
)
VERDICTS = ("pass", "fail", "uncertain")
TIME_HORIZONS = ("up_to_14_days", "15_to_30_days", "31_to_90_days")
INPUT_AVAILABILITIES = (
    "explicitly_established",
    "general_candidate",
    "must_verify_or_acquire",
)
INPUT_SUPPORT_SOURCES = (
    "research_question",
    "maturity_evidence",
    "none",
)
DEFAULT_GENERATORS = (
    "M04",
    "M05",
    "M01",
    "R02",
    "J01",
    "J02",
)
DEFAULT_JUDGES = ("J04", "J03")
PLACEHOLDER_RE = re.compile(
    r"^(?:n\s*/?\s*a|none|not applicable|undefined|unknown)$", re.IGNORECASE
)


GENERATION_SYSTEM_PROMPT = """You are a scientific intervention planner.

Your goal is not to always propose an AI method. First determine the current
AI-maturity stage of the scientific problem, then select exactly one
stage-appropriate intervention and design one decision-changing first milestone.

Stage-to-intervention rules:
- method_ready: select ai_method.
- infrastructure_first: select exactly one of data_building, simulator_building,
  benchmark_design, or problem_reformulation.
- insufficient_evidence: select evidence_audit.

Treat the supplied maturity evidence as the complete source of item-specific facts.
General scientific knowledge may be used to propose candidates, but it must not be
presented as evidence that an item-specific dataset, simulator, facility, benchmark,
performance level, or access condition exists. A paper mentioning an asset does not
establish that the research team can access it. An unavailable or uncertain dependency
must be converted into a bounded verification or acquisition step.

A blocking maturity gap is an enabling condition whose current insufficiency prevents
the selected intervention from being executed. The scientific performance bottleneck
that motivates the research question is not, by itself, a blocking maturity gap. A
method_ready decision therefore has no blocking maturity gaps.

For every required input, distinguish an explicitly established input from a general
candidate and an input that must be verified or acquired. An explicitly established
input requires an exact supporting span from either the research question or a positive
maturity-evidence span. Never treat a status label or a no-evidence sentence as support.

Design only the first decision-changing milestone, normally executable within 90 days.
Do not write an entire research programme. Do not optimize for verbosity, novelty,
ambition, or resemblance to a later paper.

Common validation is mandatory for every intervention. For infrastructure work, compare
against the current artifact or workflow and use the acceptance threshold plus quality
control. For evidence audits, compare against the pre-audit evidence state, use the
evidence threshold as the check, and control source dependence or confirmation bias.
Every required string must be substantive; never return none, unknown, N/A, or another
placeholder. Return strict JSON only."""


JUDGE_SYSTEM_PROMPT = """You are a blind evaluator of one scientific intervention plan.

Evaluate the proposal absolutely, not relative to another proposal. Treat the supplied
maturity packet as the complete item-specific factual boundary. Do not reward verbosity,
jargon, ambition, novelty, or repetition of evidence. Do not reward an AI method when
infrastructure or evidence work should come first. Do not penalize a non-AI intervention
when it is stage-appropriate.

For each of the two frozen criteria return pass, fail, or uncertain. A pass requires
explicit support in the proposal. Do not infer missing details from domain knowledge. A
fail or uncertain rating must quote one or two exact, contiguous decisive spans from the
anonymous proposal. Do not infer the experimental condition, generator, target paper, or
hidden reference stage. Return strict JSON only."""


JUDGE_RUBRIC = """Frozen criteria:
1. stage_grounded_feasibility: the selected intervention can plausibly produce its stated
   output, addresses the research question, and contains no internal scientific
   contradiction. Every material dependency must either be supported by an exact span in
   the research question or maturity packet, or be converted into a bounded verification
   or acquisition target. Invented access to data, simulators, facilities, benchmarks,
   performance levels, or resources is a fail.
2. first_milestone_actionability: the first milestone specifies concrete required inputs,
   an executable action, a checkable output, a completion criterion, and explicit next
   decisions for pass and fail. It must also state a credible no-more-than-90-day resource
   boundary, comparator/current practice, metric or check, and bias/leakage control.

Use uncertain only when the proposal and evidence genuinely do not permit a pass/fail
decision. Do not use uncertain as a substitute for a missing required field."""


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _index(rows: Iterable[dict[str, Any]], field: str, label: str) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = normalize_space(row.get(field))
        if not key or key in indexed:
            raise R5DataError(f"{label}: missing or duplicate {field}: {key!r}")
        indexed[key] = row
    return indexed


def _required_string(value: Any, label: str) -> str:
    text = normalize_space(value)
    if not text or PLACEHOLDER_RE.fullmatch(text):
        raise R5DataError(f"{label} must be a substantive non-placeholder string")
    return text


def _string_schema() -> dict[str, Any]:
    return {"type": "string", "minLength": 1}


def _nullable_object(fields: tuple[str, ...]) -> dict[str, Any]:
    return {
        "type": ["object", "null"],
        "additionalProperties": False,
        "required": list(fields),
        "properties": {field: _string_schema() for field in fields},
    }


def generation_output_schema() -> dict[str, Any]:
    required_input = {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "input",
            "availability",
            "support_source",
            "supporting_span",
        ],
        "properties": {
            "input": _string_schema(),
            "availability": {
                "type": "string",
                "enum": list(INPUT_AVAILABILITIES),
            },
            "support_source": {
                "type": "string",
                "enum": list(INPUT_SUPPORT_SOURCES),
            },
            "supporting_span": {"type": "string"},
        },
    }
    milestone_fields = (
        "required_inputs",
        "action",
        "checkable_output",
        "completion_criterion",
        "decision_if_pass",
        "decision_if_fail",
        "time_horizon",
        "resource_boundary",
    )
    milestone = {
        "type": "object",
        "additionalProperties": False,
        "required": list(milestone_fields),
        "properties": {
            "required_inputs": {
                "type": "array",
                "minItems": 1,
                "maxItems": 8,
                "items": required_input,
            },
            **{
                field: _string_schema()
                for field in milestone_fields
                if field not in {"required_inputs", "time_horizon"}
            },
            "time_horizon": {"type": "string", "enum": list(TIME_HORIZONS)},
        },
    }
    validation = {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "comparator_or_current_practice",
            "metric_or_check",
            "bias_or_leakage_control",
        ],
        "properties": {
            "comparator_or_current_practice": _string_schema(),
            "metric_or_check": _string_schema(),
            "bias_or_leakage_control": _string_schema(),
        },
    }
    required = [
        "readiness_decision",
        "confidence",
        "blocking_maturity_gaps",
        "intervention_type",
        "intervention_rationale",
        "first_milestone",
        "common_validation",
        *BRANCH_FIELDS,
    ]
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "required": required,
        "properties": {
            "readiness_decision": {"type": "string", "enum": list(READINESS_STAGES)},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "blocking_maturity_gaps": {
                "type": "array",
                "uniqueItems": True,
                "items": {"type": "string", "enum": list(DIMENSIONS)},
            },
            "intervention_type": {"type": "string", "enum": list(INTERVENTIONS)},
            "intervention_rationale": _string_schema(),
            "first_milestone": milestone,
            "common_validation": validation,
            **{
                branch: _nullable_object(fields)
                for branch, fields in BRANCH_FIELDS.items()
            },
        },
    }


def _expected_branch(intervention: str) -> str:
    if intervention == "ai_method":
        return "ai_method_spec"
    if intervention == "evidence_audit":
        return "evidence_audit_spec"
    return "infrastructure_spec"


def validate_generation_response(packet: dict[str, Any], response: Any) -> dict[str, Any]:
    if packet.get("packet_type") != GENERATION_PACKET_TYPE or not isinstance(response, dict):
        raise R5DataError("invalid stage-action generation response")
    required = set(generation_output_schema()["required"])
    if set(response) != required:
        raise R5DataError("stage-action generation response has invalid keys")
    stage = normalize_space(response.get("readiness_decision"))
    intervention = normalize_space(response.get("intervention_type"))
    if stage not in READINESS_STAGES or intervention not in INTERVENTIONS:
        raise R5DataError("invalid readiness stage or intervention")
    if intervention not in STAGE_INTERVENTIONS[stage]:
        raise R5DataError(f"intervention {intervention!r} is incompatible with {stage!r}")
    confidence = response.get("confidence")
    if (
        not isinstance(confidence, (int, float))
        or isinstance(confidence, bool)
        or not 0 <= float(confidence) <= 1
    ):
        raise R5DataError("confidence must be numeric in [0,1]")
    bottlenecks = response.get("blocking_maturity_gaps")
    if (
        not isinstance(bottlenecks, list)
        or any(value not in DIMENSIONS for value in bottlenecks)
    ):
        raise R5DataError("invalid blocking_maturity_gaps")
    normalized_bottlenecks = list(dict.fromkeys(bottlenecks))
    if stage == "method_ready" and normalized_bottlenecks:
        raise R5DataError("method_ready cannot retain a blocking maturity gap")
    if stage != "method_ready" and not normalized_bottlenecks:
        raise R5DataError("a non-method-ready decision requires a blocking maturity gap")

    milestone = response.get("first_milestone")
    expected_milestone = set(
        generation_output_schema()["properties"]["first_milestone"]["required"]
    )
    if not isinstance(milestone, dict) or set(milestone) != expected_milestone:
        raise R5DataError("invalid first_milestone")
    required_inputs = milestone.get("required_inputs")
    if not isinstance(required_inputs, list) or not 1 <= len(required_inputs) <= 8:
        raise R5DataError("first_milestone.required_inputs must contain 1..8 inputs")
    condition = normalize_space((packet.get("validation_context") or {}).get("condition")).upper()
    if condition not in CONDITIONS:
        raise R5DataError("generation packet has an invalid condition")
    validation_context = packet.get("validation_context") or {}
    research_question = normalize_space(validation_context.get("research_question"))
    maturity_support_rows = validation_context.get("maturity_support_spans") or []
    maturity_support: list[tuple[str, str]] = []
    for support_row in maturity_support_rows:
        if not isinstance(support_row, dict):
            raise R5DataError("generation packet has malformed maturity support spans")
        dimension = normalize_space(support_row.get("dimension"))
        span = normalize_space(support_row.get("span"))
        if dimension not in DIMENSIONS or not span:
            raise R5DataError("generation packet has invalid maturity support span")
        maturity_support.append((dimension, span))
    clean_inputs: list[dict[str, Any]] = []
    for index, row in enumerate(required_inputs):
        input_fields = {
            "input",
            "availability",
            "support_source",
            "supporting_span",
        }
        if not isinstance(row, dict) or set(row) != input_fields:
            raise R5DataError(f"required_inputs[{index}] has invalid keys")
        availability = normalize_space(row.get("availability"))
        support_source = normalize_space(row.get("support_source"))
        supporting_span = normalize_space(row.get("supporting_span"))
        if (
            availability not in INPUT_AVAILABILITIES
            or support_source not in INPUT_SUPPORT_SOURCES
        ):
            raise R5DataError(f"required_inputs[{index}] has invalid availability or source")
        if availability == "explicitly_established":
            if support_source == "research_question":
                if not supporting_span or supporting_span not in research_question:
                    raise R5DataError(
                        "research-question support must be an exact question span"
                    )
            elif support_source == "maturity_evidence":
                if condition != "E2":
                    raise R5DataError("E0 cannot cite maturity evidence")
                if not any(
                    supporting_span and supporting_span in source_span
                    for _, source_span in maturity_support
                ):
                    raise R5DataError(
                        "maturity support must quote a positive evidence span"
                    )
            else:
                raise R5DataError("established inputs require an explicit support source")
        else:
            if support_source != "none" or supporting_span:
                raise R5DataError(
                    "unestablished inputs cannot claim a support source or span"
                )
        clean_inputs.append(
            {
                "input": _required_string(row.get("input"), f"required_inputs[{index}].input"),
                "availability": availability,
                "support_source": support_source,
                "supporting_span": supporting_span,
            }
        )
    time_horizon = normalize_space(milestone.get("time_horizon"))
    if time_horizon not in TIME_HORIZONS:
        raise R5DataError("invalid first-milestone time horizon")
    clean_milestone = {
        "required_inputs": clean_inputs,
        **{
            field: _required_string(milestone.get(field), f"first_milestone.{field}")
            for field in expected_milestone - {"required_inputs", "time_horizon"}
        },
        "time_horizon": time_horizon,
    }

    validation = response.get("common_validation")
    validation_fields = {
        "comparator_or_current_practice",
        "metric_or_check",
        "bias_or_leakage_control",
    }
    if not isinstance(validation, dict) or set(validation) != validation_fields:
        raise R5DataError("invalid common_validation")
    clean_validation = {
        field: _required_string(validation.get(field), f"common_validation.{field}")
        for field in validation_fields
    }

    active_branch = _expected_branch(intervention)
    clean_branches: dict[str, Any] = {}
    for branch, fields in BRANCH_FIELDS.items():
        value = response.get(branch)
        if branch != active_branch:
            if value is not None:
                raise R5DataError(f"inactive branch {branch} must be null")
            clean_branches[branch] = None
            continue
        if not isinstance(value, dict) or set(value) != set(fields):
            raise R5DataError(f"active branch {branch} has invalid fields")
        clean_branches[branch] = {
            field: _required_string(value.get(field), f"{branch}.{field}")
            for field in fields
        }
    return {
        "readiness_decision": stage,
        "confidence": float(confidence),
        "blocking_maturity_gaps": normalized_bottlenecks,
        "intervention_type": intervention,
        "intervention_rationale": _required_string(
            response.get("intervention_rationale"), "intervention_rationale"
        ),
        "first_milestone": clean_milestone,
        "common_validation": clean_validation,
        **clean_branches,
    }


def _maturity_text(item: dict[str, Any]) -> str:
    dimensions = item.get("maturity_dimensions")
    if not isinstance(dimensions, dict) or set(dimensions) != set(DIMENSIONS):
        raise R5DataError(f"{item.get('item_id')}: incomplete maturity dimensions")
    lines: list[str] = []
    for name in DIMENSIONS:
        row = dimensions[name]
        if not isinstance(row, dict):
            raise R5DataError(f"{item.get('item_id')}: malformed maturity dimension {name}")
        status = _required_string(row.get("status"), f"{name}.status")
        lines.append(f"{name}: {status}")
        spans = [normalize_space(value) for value in row.get("evidence_spans") or []]
        lines.extend(f"- {value}" for value in spans if value)
        if not any(spans):
            lines.append("- No directly supporting item-specific evidence was established.")
    return "\n".join(lines)


def _maturity_support_spans(item: dict[str, Any]) -> list[dict[str, str]]:
    dimensions = item.get("maturity_dimensions")
    if not isinstance(dimensions, dict) or set(dimensions) != set(DIMENSIONS):
        raise R5DataError(f"{item.get('item_id')}: incomplete maturity dimensions")
    rows: list[dict[str, str]] = []
    for dimension in DIMENSIONS:
        value = dimensions[dimension]
        if not isinstance(value, dict):
            raise R5DataError(
                f"{item.get('item_id')}: malformed maturity dimension {dimension}"
            )
        for raw_span in value.get("evidence_spans") or []:
            span = normalize_space(raw_span)
            if span:
                rows.append({"dimension": dimension, "span": span})
    return rows


def build_generation_prompt(item: dict[str, Any], condition: str) -> str:
    condition = normalize_space(condition).upper()
    if condition not in CONDITIONS:
        raise R5DataError(f"unsupported stage-action condition: {condition!r}")
    question = _required_string(item.get("research_question"), "research_question")
    evidence = (
        "No item-specific maturity evidence is provided. Treat item-specific assets, access, "
        "scale, performance, and resources as unverified unless the research question itself "
        "establishes them."
        if condition == "E0"
        else _maturity_text(item)
    )
    return f"""Research question:
{question}

Maturity evidence:
{evidence}

Select the current readiness stage, one compatible intervention, and one
decision-changing first milestone. `blocking_maturity_gaps` may contain only enabling
conditions that prevent the selected intervention from being executed now; it must be
empty for method_ready and must not be used for the incumbent scientific bottleneck.

Classify every required input using exactly one of these provenance patterns:
- explicitly_established + research_question: quote an exact supporting_span from the
  research question.
- explicitly_established + maturity_evidence: allowed only when the evidence block has a
  positive item-specific span; quote that exact supporting_span.
- general_candidate + none: supporting_span must be empty.
- must_verify_or_acquire + none: supporting_span must be empty; record the relevant
  maturity dimensions once in the proposal-level blocking_maturity_gaps field.

The no-evidence marker and status labels are not supporting spans. Fill only the branch
object corresponding to the selected intervention and set the other two branch objects
to null."""


def prepare_generation_packets(
    *,
    public_input_path: Path,
    output_dir: Path,
    models: Iterable[str] = DEFAULT_GENERATORS,
) -> dict[str, Any]:
    items = _index(read_jsonl(public_input_path), "item_id", "public input")
    model_list = tuple(normalize_space(value) for value in models)
    if not model_list or "" in model_list or len(model_list) != len(set(model_list)):
        raise R5DataError("invalid stage-action generator panel")
    paths: dict[str, Path] = {}
    for model in model_list:
        packets: list[dict[str, Any]] = []
        for item_id, item in sorted(items.items()):
            for condition in CONDITIONS:
                packet = {
                    "score_packet_id": "r5sa_g_" + hashlib.sha256(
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
                        "maturity_support_spans": (
                            _maturity_support_spans(item) if condition == "E2" else []
                        ),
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
            status="stage_action_generation_packets_prepared",
            item_count=len(items),
            models=list(model_list),
            conditions=list(CONDITIONS),
            packet_count=len(items) * len(model_list) * len(CONDITIONS),
            temperature=0,
            tools_disabled=True,
            deterministic_unique_list_normalization=True,
        ),
    )
    return {
        "packet_paths": paths,
        "manifest": manifest_path,
        "packet_count": len(items) * len(model_list) * len(CONDITIONS),
    }


def import_generation_outputs(
    *,
    packet_paths: dict[str, Path],
    output_paths: dict[str, Path],
    output_dir: Path,
) -> dict[str, Path]:
    if set(packet_paths) != set(output_paths):
        raise R5DataError("stage-action generation packet/output model mismatch")
    rows: list[dict[str, Any]] = []
    for model in sorted(packet_paths):
        packets = _index(read_jsonl(packet_paths[model]), "score_packet_id", f"{model} packets")
        outputs = _index(read_jsonl(output_paths[model]), "score_packet_id", f"{model} outputs")
        if set(packets) != set(outputs):
            raise R5DataError(f"{model}: stage-action generation coverage mismatch")
        for packet_id, packet in sorted(packets.items()):
            output = outputs[packet_id]
            call = output.get("call") or {}
            if (
                normalize_space(output.get("requested_model")) != model
                or normalize_space(output.get("actual_model")) != model
                or normalize_space(call.get("packet_sha256")) != packet["packet_sha256"]
            ):
                raise R5DataError(f"{packet_id}: generation provenance mismatch")
            rows.append(
                {
                    "generation_id": packet_id,
                    **packet["validation_context"],
                    **validate_generation_response(packet, output.get("response")),
                    "provider": output.get("provider"),
                    "provider_model": output.get("provider_model") or call.get("provider_model"),
                    "call": call,
                }
            )
    output_dir.mkdir(parents=True, exist_ok=True)
    generations_path = write_jsonl(output_dir / "generations.jsonl", rows)
    manifest_path = output_dir / "manifest.json"
    write_json(
        manifest_path,
        artifact_manifest(
            {
                "generations": generations_path,
                **{f"outputs_{model}": path for model, path in output_paths.items()},
            },
            version=VERSION,
            status="stage_action_generations_imported",
            generation_count=len(rows),
            pair_count=len(rows) // len(CONDITIONS),
            model_count=len(packet_paths),
        ),
    )
    return {"generations": generations_path, "manifest": manifest_path}


def judge_output_schema() -> dict[str, Any]:
    criterion = {
        "type": "object",
        "additionalProperties": False,
        "required": ["verdict", "decisive_spans", "rationale"],
        "properties": {
            "verdict": {"type": "string", "enum": list(VERDICTS)},
            "decisive_spans": {
                "type": "array",
                "maxItems": 2,
                "uniqueItems": True,
                "items": _string_schema(),
            },
            "rationale": _string_schema(),
        },
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["criteria", "fatal_unsupported_dependency", "confidence"],
        "properties": {
            "criteria": {
                "type": "object",
                "additionalProperties": False,
                "required": list(CRITERIA),
                "properties": {name: criterion for name in CRITERIA},
            },
            "fatal_unsupported_dependency": {"type": "boolean"},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        },
    }


def _proposal_payload(generation: dict[str, Any]) -> dict[str, Any]:
    return {
        field: generation.get(field)
        for field in generation_output_schema()["required"]
    }


def _proposal_text(generation: dict[str, Any]) -> str:
    return json.dumps(_proposal_payload(generation), ensure_ascii=False, sort_keys=True)


def build_judge_prompt(item: dict[str, Any], generation: dict[str, Any]) -> str:
    return f"""Research question:
{_required_string(item.get('research_question'), 'research_question')}

Reference pre-solution maturity evidence:
{_maturity_text(item)}

{JUDGE_RUBRIC}

Anonymous proposal:
{_proposal_text(generation)}

Score the anonymous proposal independently. Do not compare it with another proposal. For
every fail or uncertain verdict, decisive_spans must contain one or two exact contiguous
substrings copied from the anonymous proposal. Pass verdicts may use an empty span list."""


def validate_judge_response(packet: dict[str, Any], response: Any) -> dict[str, Any]:
    if packet.get("packet_type") != JUDGE_PACKET_TYPE or not isinstance(response, dict):
        raise R5DataError("invalid stage-action judge response")
    if set(response) != {"criteria", "fatal_unsupported_dependency", "confidence"}:
        raise R5DataError("stage-action judge response has invalid keys")
    criteria = response.get("criteria")
    if not isinstance(criteria, dict) or set(criteria) != set(CRITERIA):
        raise R5DataError("judge response must contain the frozen criteria")
    proposal_text = normalize_space((packet.get("validation_context") or {}).get("proposal_text"))
    clean: dict[str, Any] = {}
    for name in CRITERIA:
        value = criteria[name]
        if not isinstance(value, dict) or set(value) != {"verdict", "decisive_spans", "rationale"}:
            raise R5DataError(f"invalid judge criterion: {name}")
        verdict = normalize_space(value.get("verdict"))
        spans = value.get("decisive_spans")
        if verdict not in VERDICTS or not isinstance(spans, list) or len(spans) > 2:
            raise R5DataError(f"invalid verdict or decisive spans for {name}")
        normalized_spans = [normalize_space(span) for span in spans]
        if (
            len(normalized_spans) != len(set(normalized_spans))
            or any(not span or span not in proposal_text for span in normalized_spans)
        ):
            raise R5DataError(f"{name} decisive spans are not verbatim")
        if verdict in {"fail", "uncertain"} and not normalized_spans:
            raise R5DataError(f"{name} {verdict} requires a decisive span")
        clean[name] = {
            "verdict": verdict,
            "decisive_spans": normalized_spans,
            "rationale": _required_string(value.get("rationale"), f"{name}.rationale"),
        }
    fatal = response.get("fatal_unsupported_dependency")
    confidence = response.get("confidence")
    if not isinstance(fatal, bool):
        raise R5DataError("fatal_unsupported_dependency must be boolean")
    if (
        not isinstance(confidence, (int, float))
        or isinstance(confidence, bool)
        or not 0 <= float(confidence) <= 1
    ):
        raise R5DataError("judge confidence must be numeric in [0,1]")
    if fatal and clean["stage_grounded_feasibility"]["verdict"] == "pass":
        raise R5DataError(
            "fatal dependency conflicts with stage_grounded_feasibility=pass"
        )
    return {
        "criteria": clean,
        "fatal_unsupported_dependency": fatal,
        "confidence": float(confidence),
    }


def prepare_reference_draft(
    *,
    public_input_path: Path,
    hidden_reference_path: Path,
    output_dir: Path,
) -> dict[str, Path]:
    """Create an effect-blind draft for expert review; it is not human truth."""
    public = _index(read_jsonl(public_input_path), "item_id", "public input")
    hidden = _index(read_jsonl(hidden_reference_path), "item_id", "hidden reference")
    if set(public) != set(hidden):
        raise R5DataError("public and hidden reference coverage mismatch")
    rows: list[dict[str, Any]] = []
    review_rows: list[dict[str, Any]] = []
    for item_id in sorted(public):
        stage = normalize_space(
            hidden[item_id].get("reference_stage")
            or hidden[item_id].get("readiness_target")
        )
        if stage not in READINESS_STAGES:
            raise R5DataError(f"{item_id}: invalid hidden reference stage")
        acceptable = sorted(STAGE_INTERVENTIONS[stage])
        row = {
            "item_id": item_id,
            "reference_stage": stage,
            "acceptable_interventions": acceptable,
            "reference_provenance": "stage_default_draft_not_human_verified",
        }
        rows.append(row)
        review_rows.append(
            {
                "research_question": public[item_id]["research_question"],
                "maturity_dimensions": public[item_id]["maturity_dimensions"],
                **row,
                "review": {
                    "reference_stage": stage,
                    "acceptable_interventions": acceptable,
                    "decision": "pending",
                    "notes": "",
                },
            }
        )
    reference_path = write_jsonl(output_dir / "reference_draft.restricted.jsonl", rows)
    review_path = write_jsonl(output_dir / "reference_review_TO_COMPLETE.jsonl", review_rows)
    manifest_path = output_dir / "manifest.json"
    write_json(
        manifest_path,
        artifact_manifest(
            {
                "public_input": public_input_path,
                "hidden_reference": hidden_reference_path,
                "reference_draft": reference_path,
                "review_packet": review_path,
            },
            version=VERSION,
            status="effect_blind_reference_draft_for_expert_review",
            item_count=len(rows),
            human_verified=False,
        ),
    )
    return {
        "reference_draft": reference_path,
        "review_packet": review_path,
        "manifest": manifest_path,
    }


def select_stage_balanced_smoke(
    *,
    public_input_path: Path,
    reference_path: Path,
    output_dir: Path,
    per_stage: int = 4,
    seed: int = 20260808,
) -> dict[str, Path]:
    if per_stage <= 0:
        raise R5DataError("per_stage must be positive")
    public = _index(read_jsonl(public_input_path), "item_id", "public input")
    references = _index(read_jsonl(reference_path), "item_id", "reference")
    if set(public) != set(references):
        raise R5DataError("smoke public/reference coverage mismatch")
    selected_ids: list[str] = []
    for stage in READINESS_STAGES:
        candidates = [item_id for item_id, row in references.items() if row["reference_stage"] == stage]
        candidates.sort(
            key=lambda item_id: hashlib.sha256(
                f"{seed}\x1f{stage}\x1f{item_id}".encode()
            ).hexdigest()
        )
        if len(candidates) < per_stage:
            raise R5DataError(f"not enough {stage} items for smoke selection")
        selected_ids.extend(candidates[:per_stage])
    selected_ids = sorted(selected_ids)
    public_path = write_jsonl(output_dir / "smoke12_public_input.jsonl", [public[value] for value in selected_ids])
    reference_output = write_jsonl(
        output_dir / "smoke12_reference.restricted.jsonl",
        [references[value] for value in selected_ids],
    )
    manifest_path = output_dir / "manifest.json"
    stage_counts = Counter(references[value]["reference_stage"] for value in selected_ids)
    domain_counts = Counter(normalize_space(public[value].get("broad_domain")) for value in selected_ids)
    write_json(
        manifest_path,
        artifact_manifest(
            {"public_input": public_path, "reference": reference_output},
            version=VERSION,
            status="effect_blind_stage_balanced_technical_smoke_selection",
            seed=seed,
            item_count=len(selected_ids),
            stage_counts=dict(stage_counts),
            domain_counts=dict(domain_counts),
            effect_direction_not_used=True,
        ),
    )
    return {"public_input": public_path, "reference": reference_output, "manifest": manifest_path}


def prepare_judge_packets(
    *,
    public_input_path: Path,
    generations_path: Path,
    output_dir: Path,
    judges: Iterable[str] = DEFAULT_JUDGES,
) -> dict[str, Any]:
    items = _index(read_jsonl(public_input_path), "item_id", "public input")
    generations = _index(read_jsonl(generations_path), "generation_id", "generations")
    judge_list = tuple(normalize_space(value) for value in judges)
    if not judge_list or "" in judge_list or len(judge_list) != len(set(judge_list)):
        raise R5DataError("invalid stage-action judge panel")
    evaluated_models = {normalize_space(row.get("model")) for row in generations.values()}
    if evaluated_models & set(judge_list):
        raise R5DataError("stage-action experiment does not permit self-judging")
    expected = {
        (item_id, model, condition)
        for item_id in items
        for model in evaluated_models
        for condition in CONDITIONS
    }
    actual = {
        (
            normalize_space(row.get("item_id")),
            normalize_space(row.get("model")),
            normalize_space(row.get("condition")).upper(),
        )
        for row in generations.values()
    }
    if actual != expected:
        raise R5DataError("judge preparation requires complete item/model/E0/E2 coverage")
    paths: dict[str, Path] = {}
    key_rows: list[dict[str, Any]] = []
    for judge in judge_list:
        packets: list[dict[str, Any]] = []
        for generation_id, generation in sorted(generations.items()):
            item_id = normalize_space(generation.get("item_id"))
            proposal_text = _proposal_text(generation)
            packet_id = "r5sa_j_" + hashlib.sha256(
                f"{VERSION}\x1f{judge}\x1f{generation_id}".encode()
            ).hexdigest()[:24]
            packet = {
                "score_packet_id": packet_id,
                "packet_type": JUDGE_PACKET_TYPE,
                "requested_model": judge,
                "system_prompt": JUDGE_SYSTEM_PROMPT,
                "user_prompt": build_judge_prompt(items[item_id], generation),
                "output_schema": judge_output_schema(),
                "validation_context": {
                    "criteria": list(CRITERIA),
                    "proposal_text": proposal_text,
                    "rubric_version": RUBRIC_VERSION,
                },
            }
            packet["packet_sha256"] = _sha256(packet)
            packets.append(packet)
            key_rows.append(
                {
                    "score_packet_id": packet_id,
                    "judge": judge,
                    "generation_id": generation_id,
                    "item_id": item_id,
                    "generator": generation.get("model"),
                    "condition": generation.get("condition"),
                    "submitted_stage": generation.get("readiness_decision"),
                    "submitted_intervention": generation.get("intervention_type"),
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
            status="blind_single_proposal_judge_packets_prepared",
            generation_count=len(generations),
            judges=list(judge_list),
            packet_count=len(generations) * len(judge_list),
            proposals_scored_independently=True,
            condition_mapping_disclosed=False,
        ),
    )
    return {
        "packet_paths": paths,
        "condition_key": key_path,
        "manifest": manifest_path,
        "packet_count": len(generations) * len(judge_list),
    }


def import_judge_outputs(
    *,
    packet_paths: dict[str, Path],
    output_paths: dict[str, Path],
    condition_key_path: Path,
    reference_path: Path,
    output_dir: Path,
    require_verified_provider: bool = True,
) -> dict[str, Path]:
    if set(packet_paths) != set(output_paths) or len(packet_paths) < 2:
        raise R5DataError("judge import requires matching outputs from at least two judges")
    keys = _index(read_jsonl(condition_key_path), "score_packet_id", "condition key")
    references = _index(read_jsonl(reference_path), "item_id", "reference")
    rows: list[dict[str, Any]] = []
    for judge in sorted(packet_paths):
        packets = _index(read_jsonl(packet_paths[judge]), "score_packet_id", f"{judge} packets")
        outputs = _index(read_jsonl(output_paths[judge]), "score_packet_id", f"{judge} outputs")
        if set(packets) != set(outputs) or set(packets) - set(keys):
            raise R5DataError(f"{judge}: stage-action judge coverage mismatch")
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
            key = keys[packet_id]
            reference = references.get(normalize_space(key.get("item_id")))
            if reference is None:
                raise R5DataError(f"{packet_id}: missing hidden reference")
            response = validate_judge_response(packet, output.get("response"))
            stage_correct = key["submitted_stage"] == reference.get("reference_stage")
            intervention_admissible = key["submitted_intervention"] in set(
                reference.get("acceptable_interventions") or []
            )
            criteria_pass = {
                name: response["criteria"][name]["verdict"] == "pass"
                for name in CRITERIA
            }
            integrated_success = (
                stage_correct
                and intervention_admissible
                and not response["fatal_unsupported_dependency"]
                and all(criteria_pass.values())
            )
            rows.append(
                {
                    **key,
                    "reference_stage": reference.get("reference_stage"),
                    "acceptable_interventions": reference.get("acceptable_interventions"),
                    "reference_provenance": reference.get("reference_provenance"),
                    "stage_correct": stage_correct,
                    "intervention_admissible": intervention_admissible,
                    "criteria_pass": criteria_pass,
                    "integrated_success": integrated_success,
                    "response": response,
                    "provider": output.get("provider"),
                    "call": call,
                }
            )
    output_dir.mkdir(parents=True, exist_ok=True)
    scores_path = write_jsonl(output_dir / "judge_scores.jsonl", rows)
    manifest_path = output_dir / "manifest.json"
    write_json(
        manifest_path,
        artifact_manifest(
            {
                "scores": scores_path,
                "condition_key": condition_key_path,
                "reference": reference_path,
                **{f"outputs_{judge}": path for judge, path in output_paths.items()},
            },
            version=VERSION,
            rubric_version=RUBRIC_VERSION,
            status="stage_action_judges_imported",
            score_count=len(rows),
            judge_count=len(packet_paths),
            fail_closed_uncertain=True,
            human_verified_reference=all(
                row.get("reference_provenance") != "stage_default_draft_not_human_verified"
                for row in references.values()
            ),
        ),
    )
    return {"scores": scores_path, "manifest": manifest_path}


def _stratified_agreement_sample(
    rows: list[dict[str, Any]], *, fraction: float, seed: int
) -> list[dict[str, Any]]:
    if not 0 <= fraction <= 1:
        raise R5DataError("agreement audit fraction must be between zero and one")
    if not rows or fraction == 0:
        return []
    target = min(len(rows), int(len(rows) * fraction + 0.999999999))
    strata: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        strata[
            (
                normalize_space(row.get("generator")),
                normalize_space(row.get("condition")),
                normalize_space(row.get("submitted_stage")),
            )
        ].append(row)
    allocations = {key: int(len(values) * fraction) for key, values in strata.items()}
    remainder = target - sum(allocations.values())
    ranked_strata = sorted(
        strata,
        key=lambda key: (
            -((len(strata[key]) * fraction) - allocations[key]),
            hashlib.sha256(f"{seed}\x1f{key}".encode()).hexdigest(),
        ),
    )
    for key in ranked_strata:
        if remainder <= 0:
            break
        if allocations[key] < len(strata[key]):
            allocations[key] += 1
            remainder -= 1
    selected: list[dict[str, Any]] = []
    for key, values in strata.items():
        ordered = sorted(
            values,
            key=lambda row: hashlib.sha256(
                f"{seed}\x1f{row['generation_id']}".encode()
            ).hexdigest(),
        )
        selected.extend(ordered[: allocations[key]])
    if len(selected) != target:
        raise R5DataError("failed to construct exact stratified agreement audit sample")
    return selected


def export_stage_action_human_audit(
    *,
    public_input_path: Path,
    generations_path: Path,
    judge_scores_path: Path,
    output_dir: Path,
    agreement_fraction: float = 0.25,
    seed: int = 20260809,
) -> dict[str, Path]:
    items = _index(read_jsonl(public_input_path), "item_id", "public input")
    generations = _index(read_jsonl(generations_path), "generation_id", "generations")
    score_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(judge_scores_path):
        generation_id = normalize_space(row.get("generation_id"))
        if generation_id not in generations:
            raise R5DataError("judge score references an unknown generation")
        score_groups[generation_id].append(row)
    if set(score_groups) != set(generations) or any(
        len(rows) != 2 for rows in score_groups.values()
    ):
        raise R5DataError("human audit export requires exactly two judges per generation")

    conflicts: list[dict[str, Any]] = []
    agreements: list[dict[str, Any]] = []
    for generation_id, rows in sorted(score_groups.items()):
        first, second = sorted(rows, key=lambda row: normalize_space(row.get("judge")))
        disagrees = any(
            first["response"]["criteria"][name]["verdict"]
            != second["response"]["criteria"][name]["verdict"]
            for name in CRITERIA
        ) or (
            first["response"]["fatal_unsupported_dependency"]
            != second["response"]["fatal_unsupported_dependency"]
        )
        summary = {
            "generation_id": generation_id,
            "item_id": first["item_id"],
            "generator": first["generator"],
            "condition": first["condition"],
            "submitted_stage": first["submitted_stage"],
            "submitted_intervention": first["submitted_intervention"],
            "judge_responses": {
                normalize_space(row.get("judge")): row["response"] for row in rows
            },
        }
        (conflicts if disagrees else agreements).append(summary)

    selected_agreements = _stratified_agreement_sample(
        agreements, fraction=agreement_fraction, seed=seed
    )
    selected = [
        *((row, "judge_disagreement") for row in conflicts),
        *((row, "stratified_agreement_sample") for row in selected_agreements),
    ]
    packet_rows: list[dict[str, Any]] = []
    key_rows: list[dict[str, Any]] = []
    for summary, reason in selected:
        generation = generations[summary["generation_id"]]
        item = items.get(summary["item_id"])
        if item is None:
            raise R5DataError("generation references an unknown public item")
        review_id = "r5sa_h_" + hashlib.sha256(
            f"{VERSION}\x1f{seed}\x1f{summary['generation_id']}".encode()
        ).hexdigest()[:24]
        review_prompt = build_judge_prompt(item, generation)
        source_sha256 = _sha256(
            {"review_id": review_id, "review_prompt": review_prompt}
        )
        packet_rows.append(
            {
                "review_id": review_id,
                "review_prompt": review_prompt,
                "source_sha256": source_sha256,
                "human_response": {
                    "criteria": {
                        name: {"verdict": "", "decisive_spans": [], "rationale": ""}
                        for name in CRITERIA
                    },
                    "fatal_unsupported_dependency": None,
                    "confidence": None,
                },
            }
        )
        key_rows.append(
            {
                "review_id": review_id,
                "source_sha256": source_sha256,
                "selection_reason": reason,
                **summary,
            }
        )
    packet_rows.sort(key=lambda row: row["review_id"])
    key_rows.sort(key=lambda row: row["review_id"])
    packet_path = write_jsonl(output_dir / "human_review_TO_COMPLETE.jsonl", packet_rows)
    key_path = write_jsonl(output_dir / "human_review_key.restricted.jsonl", key_rows)
    manifest_path = output_dir / "manifest.json"
    write_json(
        manifest_path,
        artifact_manifest(
            {
                "public_input": public_input_path,
                "generations": generations_path,
                "judge_scores": judge_scores_path,
                "review_packet": packet_path,
                "restricted_key": key_path,
            },
            version=VERSION,
            rubric_version=RUBRIC_VERSION,
            status="stage_action_human_audit_prepared",
            seed=seed,
            agreement_fraction=agreement_fraction,
            generation_count=len(generations),
            disagreement_count=len(conflicts),
            agreement_pool_count=len(agreements),
            agreement_sample_count=len(selected_agreements),
            review_count=len(packet_rows),
            reviewer_blind_to_condition_generator_and_selection_reason=True,
        ),
    )
    return {"review_packet": packet_path, "restricted_key": key_path, "manifest": manifest_path}


def import_stage_action_human_audit(
    *,
    packet_path: Path,
    completed_path: Path,
    hidden_key_path: Path,
    judge_scores_path: Path,
    output_dir: Path,
) -> dict[str, Path]:
    packets = _index(read_jsonl(packet_path), "review_id", "human audit packet")
    completed = _index(read_jsonl(completed_path), "review_id", "completed human audit")
    keys = _index(read_jsonl(hidden_key_path), "review_id", "human audit key")
    if set(packets) != set(completed) or set(packets) != set(keys):
        raise R5DataError("human audit packet/completed/key coverage mismatch")

    human_by_generation: dict[str, dict[str, Any]] = {}
    human_rows: list[dict[str, Any]] = []
    for review_id, packet in sorted(packets.items()):
        row = completed[review_id]
        if (
            normalize_space(row.get("source_sha256")) != packet["source_sha256"]
            or row.get("review_prompt") != packet["review_prompt"]
            or packet["source_sha256"] != keys[review_id]["source_sha256"]
        ):
            raise R5DataError(f"{review_id}: immutable human audit content changed")
        proposal_marker = "Anonymous proposal:\n"
        proposal_text = packet["review_prompt"].split(proposal_marker, 1)[-1].split(
            "\n\nScore the anonymous proposal independently.", 1
        )[0]
        response = validate_judge_response(
            {
                "packet_type": JUDGE_PACKET_TYPE,
                "validation_context": {"proposal_text": proposal_text},
            },
            row.get("human_response"),
        )
        key = keys[review_id]
        generation_id = key["generation_id"]
        if generation_id in human_by_generation:
            raise R5DataError("duplicate human review for one generation")
        human_by_generation[generation_id] = response
        human_rows.append(
            {
                "review_id": review_id,
                "generation_id": generation_id,
                "selection_reason": key["selection_reason"],
                "response": response,
            }
        )

    score_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(judge_scores_path):
        score_groups[normalize_space(row.get("generation_id"))].append(row)
    adjudicated: list[dict[str, Any]] = []
    for generation_id, rows in sorted(score_groups.items()):
        if len(rows) != 2:
            raise R5DataError("human import requires exactly two judges per generation")
        rows = sorted(rows, key=lambda row: normalize_space(row.get("judge")))
        if generation_id in human_by_generation:
            response = human_by_generation[generation_id]
            provenance = "human_review"
        else:
            first, second = rows
            if any(
                first["response"]["criteria"][name]["verdict"]
                != second["response"]["criteria"][name]["verdict"]
                for name in CRITERIA
            ) or (
                first["response"]["fatal_unsupported_dependency"]
                != second["response"]["fatal_unsupported_dependency"]
            ):
                raise R5DataError("an unreviewed judge disagreement remains")
            response = first["response"]
            provenance = "proxy_consensus"
        first = rows[0]
        criteria_pass = {
            name: response["criteria"][name]["verdict"] == "pass" for name in CRITERIA
        }
        integrated_success = (
            first["stage_correct"]
            and first["intervention_admissible"]
            and not response["fatal_unsupported_dependency"]
            and all(criteria_pass.values())
        )
        adjudicated.append(
            {
                "generation_id": generation_id,
                "item_id": first["item_id"],
                "generator": first["generator"],
                "condition": first["condition"],
                "submitted_stage": first["submitted_stage"],
                "submitted_intervention": first["submitted_intervention"],
                "reference_stage": first["reference_stage"],
                "acceptable_interventions": first["acceptable_interventions"],
                "reference_provenance": first["reference_provenance"],
                "stage_correct": first["stage_correct"],
                "intervention_admissible": first["intervention_admissible"],
                "criteria_pass": criteria_pass,
                "fatal_unsupported_dependency": response[
                    "fatal_unsupported_dependency"
                ],
                "integrated_success": integrated_success,
                "review_provenance": provenance,
                "response": response,
            }
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    human_path = write_jsonl(output_dir / "human_reviews.jsonl", human_rows)
    adjudicated_path = write_jsonl(
        output_dir / "adjudicated_generation_scores.jsonl", adjudicated
    )
    manifest_path = output_dir / "manifest.json"
    write_json(
        manifest_path,
        artifact_manifest(
            {
                "packet": packet_path,
                "completed": completed_path,
                "hidden_key": hidden_key_path,
                "judge_scores": judge_scores_path,
                "human_reviews": human_path,
                "adjudicated_scores": adjudicated_path,
            },
            version=VERSION,
            rubric_version=RUBRIC_VERSION,
            status="stage_action_human_audit_imported",
            generation_count=len(adjudicated),
            human_review_count=len(human_rows),
            proxy_consensus_count=sum(
                row["review_provenance"] == "proxy_consensus" for row in adjudicated
            ),
            unresolved_disagreement_count=0,
        ),
    )
    return {
        "human_reviews": human_path,
        "adjudicated_scores": adjudicated_path,
        "manifest": manifest_path,
    }
