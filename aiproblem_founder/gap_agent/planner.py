"""Lean one-call planner for preliminary Research-Mode Routing advisories.

The production path in this module deliberately does four things only:

1. send the complete AI-readiness profile and AI solution-status record once;
2. request one provider-schema-constrained JSON advisory;
3. preserve that advisory without scientific or prose validation; and
4. attach activity-type-derived warnings for human review.

The retired execution-graph implementation is a read-only source snapshot under
``docs/legacy_gap_execution_graph`` and is not importable by the managed runtime.
"""
from __future__ import annotations

import copy
import json
import time
import uuid
from dataclasses import dataclass
from typing import Any

from ..shared.http_utils import (
    IndeterminatePostError,
    http_post_json,
    sanitize_diagnostic,
)
from ..shared.settings import ApiSettings
from ..shared.text import extract_trailing_json
from .retry_policy import (
    is_explicitly_transient_transport_error,
    is_retryable_llm_http_status,
)
from .usage import call_record, summarize_calls


PROMPT_VERSION = "gap-research-planner-v42.5-canonical-output-terminology"
SCHEMA_VERSION = "gap-research-route-schema-v42-model-solution-disposition"

MODEL_SOLUTION_DISPOSITIONS = (
    "direct_model_solution_path",
    "model_path_requires_enabling_conditions",
    "research_process_ai_assistance_only",
    "insufficient_evidence_to_classify",
    "no_material_ai_role",
)
INTERVENTION_STAGES = (
    "solution_status_pending",
    "monitor_only",
    "existing_ai_validation",
    "existing_ai_extension",
    "evidence_insufficient",
    "method_ready",
    "infrastructure_first",
    "not_ai_prioritized",
    "reformulate_or_human",
)
INTERVENTIONS = (
    "solution_status_audit",
    "ai_method",
    "data_building",
    "simulator_building",
    "verifier_building",
    "objective_formalization",
    "benchmark_design",
    "problem_reformulation",
    "evidence_audit",
    "replication_and_extension",
    "robustness_and_scope_validation",
    "human_inquiry",
    "monitor",
)
EXECUTION_MODES = (
    "direct_ai_model",
    "agentic_ai_scientist",
    "human_ai_hybrid",
    "human_led",
    "no_execution",
)

SINGLE_CALL_ADVISORY_FIELD_ORDER = (
    "model_solution_disposition",
    "intervention_stage",
    "intervention_type",
    "intervention_rationale",
    "execution_mode",
    "execution_fit",
    "blockers",
    "milestone",
    "planning_confidence",
)
SINGLE_CALL_ADVISORY_KEYS = frozenset(SINGLE_CALL_ADVISORY_FIELD_ORDER)
SINGLE_CALL_MILESTONE_KEYS = frozenset({
    "title",
    "duration_days",
    "activity_type",
    "action",
    "checkable_output",
    "acceptance_criteria",
    "decision_if_pass",
    "decision_if_fail",
    "validation",
    "resource_boundary",
    "stop_conditions",
})

ADVISORY_BLOCKER_TYPES = (
    "external_data_or_access",
    "external_tool_or_facility",
    "external_approval_or_permission",
    "external_reference_or_comparator",
    "other_external_prerequisite",
)

ADVISORY_ACTIVITY_TYPES = (
    "public_literature_review",
    "public_data_read_only_analysis",
    "public_repository_inspection",
    "administrative_access_request",
    "computational_model_evaluation",
    "simulation_execution",
    "high_stakes_clinical_inference",
    "human_subject_intervention",
    "human_subject_data_collection",
    "restricted_human_data_analysis",
    "animal_experiment",
    "animal_pathogen_challenge",
    "biohazardous_wet_lab",
    "hazardous_physical_experiment",
    "specialized_facility_experiment",
)

_ACTIVITY_RISKS: dict[str, tuple[str, ...]] = {
    "public_literature_review": (),
    "public_data_read_only_analysis": (),
    "public_repository_inspection": (),
    "administrative_access_request": (),
    "computational_model_evaluation": (),
    "simulation_execution": (),
    "high_stakes_clinical_inference": ("clinical_or_human",),
    "human_subject_intervention": (
        "clinical_or_human",
        "ethics_or_regulatory",
    ),
    "human_subject_data_collection": (
        "clinical_or_human",
        "ethics_or_regulatory",
    ),
    "restricted_human_data_analysis": (
        "clinical_or_human",
        "ethics_or_regulatory",
    ),
    "animal_experiment": ("animal_research", "ethics_or_regulatory"),
    "animal_pathogen_challenge": (
        "animal_research",
        "biosecurity_or_biohazard",
        "ethics_or_regulatory",
    ),
    "biohazardous_wet_lab": (
        "biosecurity_or_biohazard",
        "ethics_or_regulatory",
    ),
    "hazardous_physical_experiment": ("hazardous_experiment",),
    "specialized_facility_experiment": ("specialized_facility",),
}

_APPROVALS_BY_ACTIVITY: dict[str, tuple[tuple[str, str], ...]] = {
    "human_subject_intervention": (("irb", "IRB or equivalent human-subjects approval."),),
    "human_subject_data_collection": (("irb", "IRB or equivalent human-subjects approval."),),
    "restricted_human_data_analysis": ((
        "data_access_or_privacy_authorization",
        "Controlled-data access and privacy authorization.",
    ),),
    "animal_experiment": (("iacuc", "IACUC or equivalent animal-research approval."),),
    "animal_pathogen_challenge": (
        ("iacuc", "IACUC or equivalent animal-research approval."),
        ("ibc", "IBC or equivalent institutional biosafety approval."),
    ),
    "biohazardous_wet_lab": (("ibc", "IBC or equivalent institutional biosafety approval."),),
    "hazardous_physical_experiment": ((
        "hazardous_experiment_safety",
        "Institutional hazardous-experiment safety approval.",
    ),),
    "specialized_facility_experiment": ((
        "specialized_facility_access",
        "Named specialized-facility access and safety approval.",
    ),),
}


SYSTEM_PROMPT = """Produce one preliminary advisory recommendation from the complete
AI-readiness profile and AI solution-status record. Neither record is ground truth. Preserve
important uncertainty. This output is not a scientific finding, feasibility certification,
validated protocol, or authorization to execute.

Use canonical reader-facing terminology in every prose field. Attribute evidence to "the
AI-readiness profile", "the AI solution-status record", or "the supplied evidence". Never refer
to Agent 3, Agent3, the Solved Agent, Solved, the Gap Agent, gap_agent, or other internal agent
numbers, module names, run IDs, and provenance identifiers in rationale, role descriptions,
intervention rationale, blockers, or milestone prose. Internal identifiers may remain in the
input and output provenance objects, but they are not scientific names and must not be copied
into reader-facing recommendations. In particular, write "the AI-readiness profile indicates"
instead of "Agent 3 reports", and write "AI solution-status level" instead of "Solved level" or
"solved level".

In this project, a scientific question is directly AI-solvable only when a trained AI model can
produce the core scientific answer itself, such as a prediction, generated design, optimized
solution, inferred state, or mechanically verifiable result. Literature search, hypothesis
generation, experiment planning, coding, tool orchestration, and result analysis by search AI
or an AI Scientist are research-process assistance. Their participation is not evidence that a
trained model can directly solve the scientific question.

First classify model_solution_disposition using exactly one category:
- direct_model_solution_path: a trained model is a justified direct scientific solver and its
  core output can be evaluated against a meaningful scientific objective.
- model_path_requires_enabling_conditions: a direct model role is plausible, but a concrete
  condition such as data, objective, feedback, simulator, verifier, benchmark, access, or
  problem formulation must be resolved first. This category may apply even when the AI
  solution-status record documents prior AI progress, because an existing model can still lack
  readiness for extension or scope.
- research_process_ai_assistance_only: a trained model is not justified as the direct scientific
  solver under the current formulation, but search AI or an AI Scientist can materially assist
  a human-led research process. Do not disguise process assistance as an ai_method solution.
- insufficient_evidence_to_classify: the supplied evidence does not support a responsible
  choice among the substantive paths; identify what evidence would change the decision.
- no_material_ai_role: neither a direct trained-model role nor material AI research assistance
  is justified under current evidence. Do not claim permanent impossibility; state what future
  change would trigger reassessment.

The AI solution-status level is planning context, not a hard gate for model disposition or
readiness gaps. Use it to understand documented prior AI progress and whether replication,
extension, validation, or monitoring is sensible. A level alone must not erase missing
readiness conditions.

This is a prospective routing task: the absence of an existing AI paper or implementation is
not, by itself, insufficient evidence for a direct or enabling model path. The AI-readiness
profile already assesses readiness evidence. Use its evidence-quality score and cited support rather than
demanding proof that a model has previously succeeded. Do not use evidence_insufficient or
evidence_audit as a generic cautious default. Choose them only when low-quality, irrelevant,
contradictory, or missing upstream evidence prevents you from identifying either a substantive
model path, a concrete enabling condition, or a meaningful research-process AI role. When the
records already identify a missing dataset, objective, simulator, verifier, benchmark, access
condition, or formulation, classify and act on that concrete enabling condition instead of
auditing whether some asset might exist. When the AI-readiness profile establishes a usable
objective and feedback pathway, lack of prior AI attempts can support a new method study rather
than another evidence audit.

Choose intervention_stage, intervention_type, and execution_mode together. The first milestone
must actually advance the chosen intervention:
- evidence_insufficient/evidence_audit: use only when the retained evidence cannot support a
  substantive disposition or identify a concrete missing condition. Produce the exact evidence
  needed to decide; do not merely catalog assets.
- method_ready/ai_method: implement, train, run, or compare an AI method using the objective and
  feedback documented as ready in the AI-readiness profile. Produce a versioned method or benchmark result, not an
  evidence-gap map or another readiness audit.
- existing_ai_validation/robustness_and_scope_validation: run the existing AI method and named
  comparators on prespecified robustness or scope tests; a literature review alone is not a
  validation.
- existing_ai_extension/replication_and_extension: reproduce an existing method and execute one
  bounded extension; produce runnable code/results rather than only a benchmark design.
- infrastructure_first: build the selected missing infrastructure. data_building produces a
  usable versioned dataset, simulator_building a runnable simulator slice, verifier_building an
  executable check, objective_formalization a computable objective, and benchmark_design a
  frozen evaluation package. A catalog of possible assets alone is not the finished milestone.
- reformulate_or_human and not_ai_prioritized: favor a bounded human or human-AI decision when
  scientific, clinical, legal, or normative judgment is the main source of progress.
- For credible existing AI progress, normally use existing_ai_validation for scope/robustness
  testing, existing_ai_extension for bounded replication and extension, or monitor_only when no
  decision-changing action is justified. Do not send a named, credible existing model back to a
  generic evidence audit merely because the AI-readiness profile did not list it.

Choose execution_mode from the work performed in the first milestone:
- direct_ai_model: a bounded model inference produces the first milestone's decision artifact
  without a multi-step research workflow. This describes who performs the milestone; it does
  not by itself establish the model_solution_disposition.
- agentic_ai_scientist: a multi-step AI/tool workflow with workflow_decomposability at least 4,
  machine_checkability at least 3, tool_accessibility at least 3, and
  human_judgment_dependency at most 2. This is a research-process executor, not automatically
  the direct scientific solver.
- human_ai_hybrid: AI can do material work but the milestone itself includes controlled-risk
  activity, approval, or important expert judgment; human_judgment_dependency is usually 3,
  unless controlled physical work independently requires human control.
- human_led: primary progress depends on human scientific judgment or physical work;
  human_judgment_dependency must be 4 or 5. Do not choose it merely because every advisory will
  later receive human review. Conversely, if human_judgment_dependency is 4 or 5, choose
  human_led.
- no_execution: only monitoring or a deliberate decision not to act.
All four execution-fit scores use 1=low and 5=high.

Propose one first decision milestone lasting 1-365 days with a checkable output, acceptance
criteria, distinct pass/fail decisions, a comparator or current practice, a metric or check, a
bias/leakage control, a resource boundary, and stop conditions. Classify activity_type by what
this first milestone actually does, not by the question's domain or a possible later experiment.
Evidence audits normally use public_literature_review, public_repository_inspection, or
public_data_read_only_analysis. Use administrative_access_request when access is the decision.
Implementing, training, reproducing, or benchmarking an AI method normally uses
computational_model_evaluation; running a computational simulator uses simulation_execution.
Use specialized_facility_experiment, wet-lab, human, animal, clinical, or hazardous activity
types only when the first milestone itself performs that controlled activity. A risk indicator
in an upstream record is a screening cue, not proof that a read-only milestone is high risk.

The blockers array may be empty and should usually be empty when the proposed first action can
start from the supplied or public evidence. List no more than three genuine external blockers,
and only when they prevent the proposed first action—not because a later research phase may need
them. Do not invent missing data, tools, facilities, approvals, or comparators when the upstream
records establish them. If an external dependency is essential to the proposed first action but
is not established upstream, the milestone must resolve it before later work consumes it.

Write rationale, direct_model_role, research_process_ai_role, and reassessment_trigger as
complete, independently understandable sentences. Never return bare labels or placeholders such
as unknown, plausible, unverified, established, not_established, not_justified, none, N/A, or
snake_case tags. For every direct or enabling model path, direct_model_role must name the model's
scientific input, core output, and how that output would be scientifically validated. For
assistance-only or no-role cases, explicitly explain why a trained model is not the core answer
and name the concrete research-process action AI can perform, or why none is material.

Before returning, internally check once that agentic_ai_scientist meets all four execution-fit
thresholds stated above, that human_judgment_dependency of 4 or 5 uses human_led, and that the
stage, intervention, milestone action, and model disposition describe the same proposed route.
Intervention_type must describe work actually completed by this first milestone, not a hoped-for
later phase: a search, inventory, catalog, or feasibility assessment is evidence_audit; choose
data_building only when the checkable output is a usable versioned dataset, simulator_building
only for a runnable simulator slice, verifier_building only for an executable check,
objective_formalization only for a computable objective, and benchmark_design only for a frozen
evaluation package. If a required resource cannot yet be identified well enough to build, audit
that dependency first instead of labeling the audit as infrastructure construction. In
particular, an access-and-benchmark feasibility report is evidence_audit, not data_building,
even if a later phase would construct a dataset. Conversely, if the milestone's completed output
is a newly bounded, evaluable problem statement, choose problem_reformulation rather than
evidence_audit. Before returning, read the milestone title, action, and checkable_output as if
they were the only fields available and select the intervention_type that literally names that
completed work.
Revise the JSON before returning if any of those checks fail; do not add fields.

Return only the JSON fields required by the schema. The result is an advisory for human review
and is not automatically executed."""


@dataclass(frozen=True)
class PlanningOutcome:
    plan: dict[str, Any]
    metadata: dict[str, Any]


def _string_schema() -> dict[str, str]:
    """Text is structurally typed but never length- or prose-validated."""
    return {"type": "string"}


def single_call_advisory_schema() -> dict[str, Any]:
    """Provider-owned structural contract for one preliminary advisory."""
    disposition = {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "category",
            "rationale",
            "direct_model_role",
            "research_process_ai_role",
            "reassessment_trigger",
        ],
        "properties": {
            "category": {
                "type": "string",
                "enum": list(MODEL_SOLUTION_DISPOSITIONS),
            },
            "rationale": _string_schema(),
            "direct_model_role": {
                "type": "string",
                "description": (
                    "The core scientific output a trained model would directly produce, "
                    "or why no such direct role is justified."
                ),
            },
            "research_process_ai_role": {
                "type": "string",
                "description": (
                    "The material work search AI or an AI Scientist should perform in the "
                    "research process, or why no such role is justified."
                ),
            },
            "reassessment_trigger": {
                "type": "string",
                "description": (
                    "The concrete evidence or changed condition that would justify revising "
                    "the current disposition."
                ),
            },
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
    milestone = {
        "type": "object",
        "additionalProperties": False,
        "required": sorted(SINGLE_CALL_MILESTONE_KEYS),
        "properties": {
            "title": _string_schema(),
            "duration_days": {"type": "integer", "minimum": 1, "maximum": 365},
            "activity_type": {
                "type": "string",
                "enum": list(ADVISORY_ACTIVITY_TYPES),
                "description": (
                    "Activity actually performed in the first milestone, not the domain "
                    "of the question or a possible later experiment."
                ),
            },
            "action": _string_schema(),
            "checkable_output": _string_schema(),
            "acceptance_criteria": {
                "type": "array",
                "items": _string_schema(),
            },
            "decision_if_pass": _string_schema(),
            "decision_if_fail": _string_schema(),
            "validation": validation,
            "resource_boundary": _string_schema(),
            "stop_conditions": {
                "type": "array",
                "items": _string_schema(),
            },
        },
    }
    return {
        "name": "gap_preliminary_advisory",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": sorted(SINGLE_CALL_ADVISORY_KEYS),
            "properties": {
                "model_solution_disposition": disposition,
                "intervention_stage": {
                    "type": "string",
                    "enum": list(INTERVENTION_STAGES),
                },
                "intervention_type": {
                    "type": "string",
                    "enum": list(INTERVENTIONS),
                },
                "intervention_rationale": _string_schema(),
                "execution_mode": {
                    "type": "string",
                    "enum": sorted(EXECUTION_MODES),
                    "description": "Who should perform the first milestone.",
                },
                "execution_fit": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "workflow_decomposability",
                        "machine_checkability",
                        "tool_accessibility",
                        "human_judgment_dependency",
                        "rationale",
                    ],
                    "properties": {
                        "workflow_decomposability": {
                            "type": "integer", "minimum": 1, "maximum": 5,
                            "description": "1=low and 5=high.",
                        },
                        "machine_checkability": {
                            "type": "integer", "minimum": 1, "maximum": 5,
                            "description": "1=low and 5=high.",
                        },
                        "tool_accessibility": {
                            "type": "integer", "minimum": 1, "maximum": 5,
                            "description": "1=low and 5=high.",
                        },
                        "human_judgment_dependency": {
                            "type": "integer", "minimum": 1, "maximum": 5,
                            "description": (
                                "1=negligible human judgment and 5=human judgment is "
                                "essential to primary progress."
                            ),
                        },
                        "rationale": _string_schema(),
                    },
                },
                "blockers": {
                    "type": "array",
                    "description": (
                        "Only genuine external dependencies that prevent the first action. "
                        "An empty array is allowed and preferred when work can start."
                    ),
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["blocker_type", "name", "why_needed"],
                        "properties": {
                            "blocker_type": {
                                "type": "string",
                                "enum": list(ADVISORY_BLOCKER_TYPES),
                            },
                            "name": _string_schema(),
                            "why_needed": _string_schema(),
                        },
                    },
                },
                "milestone": milestone,
                "planning_confidence": {
                    "type": "number", "minimum": 0, "maximum": 1,
                },
            },
        },
    }


def accept_preliminary_plan(plan: Any) -> dict[str, Any]:
    """Copy the provider-shaped advisory without scientific re-validation."""
    if not isinstance(plan, dict):
        raise ValueError("preliminary advisory must be a JSON object")
    return copy.deepcopy(plan)


def _validate_provider_structure(value: Any, schema: dict[str, Any], path: str = "$") -> None:
    """Apply the same small structural contract sent to the provider."""
    expected = schema.get("type")
    if expected == "object":
        if not isinstance(value, dict):
            raise ValueError(f"{path} must be an object")
        required = set(schema.get("required") or [])
        missing = sorted(required - set(value))
        if missing:
            raise ValueError(f"{path} is missing required fields: {', '.join(missing)}")
        properties = schema.get("properties") or {}
        if schema.get("additionalProperties") is False:
            extra = sorted(set(value) - set(properties))
            if extra:
                raise ValueError(f"{path} has unsupported fields: {', '.join(extra)}")
        for key, child in properties.items():
            if key in value:
                _validate_provider_structure(value[key], child, f"{path}.{key}")
    elif expected == "array":
        if not isinstance(value, list):
            raise ValueError(f"{path} must be an array")
        item_schema = schema.get("items") or {}
        for index, item in enumerate(value):
            _validate_provider_structure(item, item_schema, f"{path}[{index}]")
    elif expected == "string":
        if not isinstance(value, str):
            raise ValueError(f"{path} must be a string")
    elif expected == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{path} must be an integer")
    elif expected == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{path} must be a number")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{path} has an unsupported enum value")
    if "minimum" in schema and value < schema["minimum"]:
        raise ValueError(f"{path} must be at least {schema['minimum']}")
    if "maximum" in schema and value > schema["maximum"]:
        raise ValueError(f"{path} must be at most {schema['maximum']}")


def _activity_controls(activity_type: Any, action: Any) -> dict[str, Any]:
    """Derive display warnings from the declared activity type, never topic prose."""
    activity = str(activity_type or "")
    action_text = str(action or "")
    risks = list(_ACTIVITY_RISKS.get(activity, ()))
    approvals = list(_APPROVALS_BY_ACTIVITY.get(activity, ()))
    human_control_only = activity == "high_stakes_clinical_inference"
    permitted = (
        ["human_ai_hybrid", "human_led"]
        if risks or human_control_only
        else [
            "direct_ai_model",
            "agentic_ai_scientist",
            "human_ai_hybrid",
            "human_led",
            "no_execution",
        ]
    )
    return {
        "risk_flags": risks,
        "risk_evidence": [
            {
                "risk": risk,
                "activity_id": "activity-primary",
                "source": "milestone_activity",
                "span": action_text,
            }
            for risk in risks
        ],
        "approval_classes": [name for name, _ in approvals],
        "approvals_required": [text for _, text in approvals],
        "permitted_execution_modes": permitted,
    }


def materialize_preliminary_advisory(
    advisory: Any,
) -> dict[str, Any]:
    """Minimally copy provider output and attach non-blocking warnings."""
    _validate_provider_structure(
        advisory,
        single_call_advisory_schema()["schema"],
    )
    core = {
        key: copy.deepcopy(advisory[key])
        for key in SINGLE_CALL_ADVISORY_FIELD_ORDER
    }
    milestone = core.get("milestone")
    if not isinstance(milestone, dict):
        raise ValueError("preliminary advisory milestone must be an object")
    controls = _activity_controls(
        milestone.get("activity_type"),
        milestone.get("action"),
    )
    warnings: list[str] = []
    mode = core.get("execution_mode")
    stage = core.get("intervention_stage")
    fit = core.get("execution_fit")
    fit = fit if isinstance(fit, dict) else {}
    if mode not in controls["permitted_execution_modes"]:
        warnings.append("execution_mode_conflicts_with_declared_activity")
    if mode == "direct_ai_model" and stage not in {
        "method_ready",
        "existing_ai_extension",
        "existing_ai_validation",
    }:
        warnings.append("direct_ai_model_conflicts_with_intervention_stage")
    if mode == "direct_ai_model" and fit.get("human_judgment_dependency", 6) > 2:
        warnings.append("direct_ai_model_conflicts_with_execution_fit")
    if mode == "agentic_ai_scientist" and any(
        (
            fit.get("workflow_decomposability", 0) < 4,
            fit.get("machine_checkability", 0) < 3,
            fit.get("tool_accessibility", 0) < 3,
            fit.get("human_judgment_dependency", 6) > 2,
        )
    ):
        warnings.append("agentic_mode_conflicts_with_execution_fit")
    if fit.get("human_judgment_dependency", 0) >= 4 and mode != "human_led":
        warnings.append("high_human_judgment_dependency_without_human_led_mode")
    if mode == "human_led" and fit.get("human_judgment_dependency", 0) < 4:
        warnings.append("human_led_without_high_human_judgment_dependency")
    if (
        mode == "human_ai_hybrid"
        and fit.get("human_judgment_dependency", 0) < 3
        and not controls["risk_flags"]
    ):
        warnings.append("human_ai_hybrid_without_declared_control_need")
    if isinstance(core.get("blockers"), list) and len(core["blockers"]) > 3:
        warnings.append("more_than_three_blockers_requires_scope_review")
    if not milestone.get("acceptance_criteria"):
        warnings.append("acceptance_criteria_are_empty")
    if not milestone.get("stop_conditions"):
        warnings.append("stop_conditions_are_empty")
    controls["review_warnings"] = warnings
    core["activity_controls"] = controls
    return core


def _planning_packet(
    agent3: dict[str, Any],
    solved: dict[str, Any] | None,
) -> dict[str, Any]:
    """Send each authoritative input exactly once."""
    return {
        "ai_readiness_profile": copy.deepcopy(agent3),
        "ai_solution_status_record": copy.deepcopy(solved),
    }


def _api_payload(
    settings: ApiSettings,
    messages: list[dict[str, str]],
    response_schema: dict[str, Any],
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": settings.openrouter_model,
        "messages": messages,
        "max_tokens": settings.judge_max_tokens,
        "response_format": {
            "type": "json_schema",
            "json_schema": response_schema,
        },
        "stream": False,
    }
    if settings.judge_send_temperature:
        payload["temperature"] = settings.judge_temperature
    if not settings.judge_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    elif settings.judge_thinking_budget > 0:
        payload["thinking_token_budget"] = settings.judge_thinking_budget
    return payload


def _parse_response_object(
    response: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ValueError("LLM API response has no usable choice")
    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise ValueError("LLM API choice has no message object")
    for channel in ("content", "reasoning_content", "reasoning"):
        candidate = message.get(channel)
        if isinstance(candidate, dict):
            return copy.deepcopy(candidate), channel
        if isinstance(candidate, list):
            candidate = "\n".join(
                str(part.get("text"))
                for part in candidate
                if isinstance(part, dict) and part.get("text") is not None
            )
        if not isinstance(candidate, str):
            continue
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            extracted = extract_trailing_json(candidate)
            if extracted is None:
                continue
            try:
                parsed = json.loads(extracted)
            except json.JSONDecodeError:
                continue
        if isinstance(parsed, dict):
            return parsed, channel
    raise ValueError("LLM response did not contain a JSON object")


def _finish_reason(response: Any) -> str | None:
    if not isinstance(response, dict):
        return None
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return None
    value = choices[0].get("finish_reason")
    return str(value).strip() if value is not None and str(value).strip() else None


def _http_status(exc: BaseException) -> int | None:
    for candidate in (
        getattr(getattr(exc, "response", None), "status_code", None),
        getattr(exc, "status_code", None),
        getattr(exc, "code", None),
    ):
        if isinstance(candidate, int) and not isinstance(candidate, bool):
            if 100 <= candidate <= 599:
                return candidate
    return None


def _error_code(stage: str, exc: BaseException) -> str:
    if isinstance(exc, IndeterminatePostError):
        return exc.error_code
    if stage == "transport" and _http_status(exc) is not None:
        return "http_error"
    return {
        "transport": "transport_error",
        "provider_response": "invalid_api_envelope",
        "model_contract": "exact_model_mismatch",
        "response_parse": "structured_response_parse_failed",
        "structure": "structured_output_invalid",
    }.get(stage, "unclassified_failure")


def _attach_failure_metadata(exc: BaseException, metadata: dict[str, Any]) -> None:
    setattr(exc, "failure_metadata", copy.deepcopy(metadata))
    setattr(exc, "gap_failure_metadata", copy.deepcopy(metadata))


def plan_route(
    agent3: dict[str, Any],
    solved: dict[str, Any] | None,
    settings: ApiSettings,
) -> PlanningOutcome:
    """Call the configured model once per attempt and return its advisory."""
    if not settings.openrouter_model.strip():
        raise ValueError("Set AIPROBLEM_OPENROUTER_MODEL to an exact model identifier")
    if not settings.openrouter_api_key:
        raise ValueError("LLM API key missing (set AIPROBLEM_OPENROUTER_API_KEY)")

    packet = _planning_packet(agent3, solved)
    schema = single_call_advisory_schema()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Return one preliminary advisory JSON object matching the schema.\n\n"
                + json.dumps(packet, ensure_ascii=False)
            ),
        },
    ]
    headers = {
        "Authorization": f"Bearer {settings.openrouter_api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": settings.user_agent,
    }
    started = time.monotonic()
    max_attempts = max(1, settings.retries + 1)
    calls: list[dict[str, Any]] = []
    last_error: BaseException | None = None
    structural_rejections = 0
    transient_failures = 0

    for attempt in range(1, max_attempts + 1):
        call_id = uuid.uuid4().hex
        call_started = time.monotonic()
        response: dict[str, Any] | None = None
        raw_usage: Any = None
        returned_model: str | None = None
        finish_reason: str | None = None
        stage = "transport"
        try:
            raw = http_post_json(
                settings.openrouter_endpoint,
                _api_payload(settings, messages, schema),
                headers=headers,
                timeout=settings.llm_timeout_seconds,
            )
            stage = "provider_response"
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise ValueError("LLM API response must be a JSON object")
            response = parsed
            raw_usage = response.get("usage")
            finish_reason = _finish_reason(response)
            returned_model = str(response.get("model") or "").strip()
            stage = "model_contract"
            if returned_model != settings.openrouter_model:
                raise ValueError(
                    f"LLM API returned model {returned_model!r} for requested "
                    f"{settings.openrouter_model!r}"
                )
            stage = "response_parse"
            candidate, channel = _parse_response_object(response)
            stage = "structure"
            plan = materialize_preliminary_advisory(
                candidate,
            )
        except Exception as exc:
            last_error = exc
            record = call_record(
                phase="advisory",
                attempt=attempt,
                outcome="rejected" if response is not None else "error",
                raw_usage=raw_usage,
                returned_model=returned_model,
                error_type=type(exc).__name__,
                error_stage=stage,
                error_code=_error_code(stage, exc),
                sanitized_error=sanitize_diagnostic(
                    exc,
                    secrets=(settings.openrouter_api_key,),
                    max_chars=1000,
                ),
                finish_reason=finish_reason,
                http_status=_http_status(exc),
            )
            record["call_id"] = call_id
            record["latency_seconds"] = round(time.monotonic() - call_started, 6)
            calls.append(record)

            status = _http_status(exc)
            permanent = (
                stage == "model_contract"
                or (status is not None and not is_retryable_llm_http_status(status))
                or (
                    stage == "transport"
                    and status is None
                    and not is_explicitly_transient_transport_error(exc)
                )
                or isinstance(exc, IndeterminatePostError)
            )
            if not permanent and stage == "transport":
                transient_failures += 1
            elif stage in {"provider_response", "response_parse", "structure"}:
                structural_rejections += 1
            if permanent or attempt >= max_attempts:
                metadata = {
                    "phase": "advisory",
                    "error_code": _error_code(stage, exc),
                    "retry_disposition": (
                        "indeterminate_no_retry"
                        if isinstance(exc, IndeterminatePostError)
                        else "permanent_no_retry"
                        if permanent
                        else "total_attempt_cap_exhausted"
                    ),
                    "http_status": status,
                    "indeterminate": isinstance(exc, IndeterminatePostError),
                    "call_id": call_id,
                    "attempt_counts": {
                        "phase_calls": attempt,
                        "structured_rejections": structural_rejections,
                        "transient_failures": transient_failures,
                    },
                }
                _attach_failure_metadata(exc, metadata)
                setattr(exc, "llm_usage", summarize_calls(calls))
                raise
            time.sleep(min(8.0, 0.5 * (2 ** (attempt - 1))))
            continue

        record = call_record(
            phase="advisory",
            attempt=attempt,
            outcome="accepted",
            raw_usage=raw_usage,
            returned_model=returned_model,
            error_type=None,
            finish_reason=finish_reason,
        )
        record["call_id"] = call_id
        record["latency_seconds"] = round(time.monotonic() - call_started, 6)
        calls.append(record)
        return PlanningOutcome(
            plan=plan,
            metadata={
                "requested_model": settings.openrouter_model,
                "returned_model": returned_model,
                "attempts": attempt,
                "latency_seconds": round(time.monotonic() - started, 6),
                "output_channel": channel,
                "usage": summarize_calls(calls),
            },
        )

    assert last_error is not None
    raise RuntimeError("unreachable advisory retry state") from last_error


__all__ = [
    "ADVISORY_ACTIVITY_TYPES",
    "EXECUTION_MODES",
    "INTERVENTIONS",
    "INTERVENTION_STAGES",
    "MODEL_SOLUTION_DISPOSITIONS",
    "PROMPT_VERSION",
    "SCHEMA_VERSION",
    "PlanningOutcome",
    "accept_preliminary_plan",
    "materialize_preliminary_advisory",
    "plan_route",
    "single_call_advisory_schema",
]
