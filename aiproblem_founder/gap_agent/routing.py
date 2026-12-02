"""Legacy deterministic routing used only by frozen input preparation/audits.

The v42 managed production route does not import this module. Its LLM planner
owns model disposition, stage, intervention and execution-mode advice.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .inputs import _score, validate_agent3_record, validate_solved_record


ROUTER_VERSION = "gap-research-routing-v1"
CORE_FIELDS = {
    "search_space": "search_space_score",
    "objective": "objective_clarity_score",
    "feedback": "data_or_simulator_score",
}

INTERVENTION_STAGES = {
    "solution_status_pending",
    "monitor_only",
    "existing_ai_validation",
    "existing_ai_extension",
    "evidence_insufficient",
    "method_ready",
    "infrastructure_first",
    "not_ai_prioritized",
    "reformulate_or_human",
}
INTERVENTIONS = {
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
}
EXECUTION_MODES = {
    "direct_ai_model",
    "agentic_ai_scientist",
    "human_ai_hybrid",
    "human_led",
    "no_execution",
}
RISK_FLAGS = {
    "clinical_or_human",
    "animal_research",
    "ethics_or_regulatory",
    "biosecurity_or_biohazard",
    "hazardous_experiment",
    "specialized_facility",
}

_RISK_PATTERNS: dict[str, re.Pattern[str]] = {
    "clinical_or_human": re.compile(
        r"\b(clinical|patient|human subjects?|human participants?|clinical trials?|"
        r"randomi[sz]ed trials?|controlled trials?|diagnos(?:is|tic)|therapy)\b",
        re.IGNORECASE,
    ),
    "animal_research": re.compile(
        r"\b(animal|murine|mice|mouse|rat|in vivo|veterinary)\b", re.IGNORECASE
    ),
    "ethics_or_regulatory": re.compile(
        r"\b(ethics?|ethical|IRB|regulatory|informed consent|approval)\b", re.IGNORECASE
    ),
    "biosecurity_or_biohazard": re.compile(
        r"\b(pathogen|virus|viral|bacteri(?:a|al)|biohazard|gain.of.function|gene drive|pandemic)\b",
        re.IGNORECASE,
    ),
    "hazardous_experiment": re.compile(
        r"\b(explosive|toxic|radiation|radioactive|high.pressure|combustion|flammable|hazardous)\b",
        re.IGNORECASE,
    ),
    "specialized_facility": re.compile(
        r"\b(synchrotron|cleanroom|reactor|telescope|beamline|speciali[sz]ed facilit|wet.lab|pilot plant)\b",
        re.IGNORECASE,
    ),
}


@dataclass(frozen=True)
class RoutingDecision:
    intervention_stage: str
    allowed_interventions: tuple[str, ...]
    satisfied_core: tuple[str, ...]
    readiness_gaps: tuple[str, ...]
    deterministic_risk_flags: tuple[str, ...]
    rationale: str

    @property
    def risk_context_indicators(self) -> tuple[str, ...]:
        """Legacy topic indicators retained only for provenance and smoke sampling.

        These indicators never determine execution mode, public risk controls, or
        approvals.  The planner derives those from frozen milestone activities.
        """
        return self.deterministic_risk_flags

    def to_dict(self) -> dict[str, Any]:
        return {
            "intervention_stage": self.intervention_stage,
            "allowed_interventions": list(self.allowed_interventions),
            "satisfied_core": list(self.satisfied_core),
            "readiness_gaps": list(self.readiness_gaps),
            "risk_context_indicators": list(self.risk_context_indicators),
            # Compatibility alias for existing frozen bundles and consumers.
            "deterministic_risk_flags": list(self.deterministic_risk_flags),
            "routing_rationale": self.rationale,
        }


def detect_controlled_risks(record: dict[str, Any]) -> tuple[str, ...]:
    """Return non-controlling topic indicators for provenance/sampling only."""
    text = "\n".join(
        str(record.get(field) or "")
        for field in (
            "problem_name",
            "domain",
            "problem_description",
            "search_space_evidence",
            "objective_function_evidence",
            "data_or_simulator_evidence",
            "current_bottlenecks",
            "validation_path",
        )
    )
    return tuple(name for name, pattern in _RISK_PATTERNS.items() if pattern.search(text))


def controlled_risk_evidence(record: dict[str, Any]) -> tuple[dict[str, str], ...]:
    """Return legacy topic-indicator spans for provenance/sampling only."""
    source_fields = {
        "research_question": ("problem_name",),
        "problem_context": ("domain", "problem_description"),
        "readiness_evidence": (
            "search_space_evidence",
            "objective_function_evidence",
            "data_or_simulator_evidence",
            "current_bottlenecks",
            "validation_path",
        ),
    }
    evidence: list[dict[str, str]] = []
    for risk, pattern in _RISK_PATTERNS.items():
        matched = False
        for source, fields in source_fields.items():
            for field in fields:
                value = str(record.get(field) or "")
                match = pattern.search(value)
                if match:
                    evidence.append({"risk": risk, "source": source, "span": match.group(0)})
                    matched = True
                    break
            if matched:
                break
    return tuple(evidence)


def _core_profile(record: dict[str, Any]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    satisfied = tuple(name for name, field in CORE_FIELDS.items() if _score(record, field) >= 4)
    gaps = tuple(name for name, field in CORE_FIELDS.items() if _score(record, field) < 4)
    return satisfied, gaps


def _infrastructure_interventions(gaps: tuple[str, ...]) -> tuple[str, ...]:
    allowed: list[str] = []
    if "feedback" in gaps:
        allowed.extend(("data_building", "simulator_building", "verifier_building"))
    if "objective" in gaps:
        allowed.extend(("objective_formalization", "benchmark_design"))
    if "search_space" in gaps:
        allowed.append("problem_reformulation")
    return tuple(allowed)


def route_record(agent3: dict[str, Any], solved: dict[str, Any] | None) -> RoutingDecision:
    """Derive the immutable stage and allowed intervention set."""
    validate_agent3_record(agent3)
    satisfied, gaps = _core_profile(agent3)
    risks = detect_controlled_risks(agent3)

    if solved is None:
        return RoutingDecision(
            "solution_status_pending",
            ("solution_status_audit",),
            satisfied,
            gaps,
            risks,
            "No matched AI solution-status record; review prior AI progress before execution.",
        )

    validate_solved_record(solved)
    level = int(solved["solved_level"])
    if level == 5:
        return RoutingDecision(
            "monitor_only", ("monitor",), satisfied, gaps, risks,
            "The stated task is already at solution-status level 5; monitor rather than start a new mainline.",
        )
    if level == 4:
        return RoutingDecision(
            "existing_ai_validation", ("robustness_and_scope_validation",), satisfied, gaps, risks,
            "Major prior AI progress exists; validate robustness and remaining scope.",
        )
    if level == 3:
        return RoutingDecision(
            "existing_ai_extension", ("replication_and_extension",), satisfied, gaps, risks,
            "Active AI progress exists without a decisive breakthrough; reproduce and extend it.",
        )

    evidence_quality = _score(agent3, "evidence_quality_score")
    incumbent = _score(agent3, "incumbent_bottleneck_score")
    overall = str(agent3["overall_class"])
    if evidence_quality <= 2:
        return RoutingDecision(
            "evidence_insufficient", ("evidence_audit",), satisfied, gaps, risks,
            "Readiness evidence is too weak for a downstream scientific intervention.",
        )
    if overall in {"A", "B"}:
        return RoutingDecision(
            "method_ready", ("ai_method",), satisfied, gaps, risks,
            "The prespecified readiness criteria are met and solution status remains low.",
        )
    if len(satisfied) in (1, 2):
        allowed = _infrastructure_interventions(gaps)
        if not allowed:
            raise ValueError("infrastructure_first has no allowed intervention")
        return RoutingDecision(
            "infrastructure_first", allowed, satisfied, gaps, risks,
            "One or two core readiness conditions are present; resolve an enabling condition first.",
        )
    if len(satisfied) == 3 and incumbent < 3:
        return RoutingDecision(
            "not_ai_prioritized", ("human_inquiry", "monitor"), satisfied, gaps, risks,
            "Core readiness is present but the evidence does not support a compelling non-incremental AI lever.",
        )
    return RoutingDecision(
        "reformulate_or_human",
        ("problem_reformulation", "human_inquiry", "evidence_audit"),
        satisfied,
        gaps,
        risks,
        "The question is not sufficiently shaped for direct AI work; reformulate it or keep humans in the lead.",
    )


def deterministic_advisory(
    agent3: dict[str, Any],
    solved: dict[str, Any] | None,
    decision: RoutingDecision,
) -> dict[str, Any] | None:
    """Return the rule-owned pending/monitor recommendation, if applicable."""
    del agent3, solved
    stage = decision.intervention_stage
    if stage not in {"solution_status_pending", "monitor_only"}:
        return None
    if stage == "solution_status_pending":
        intervention = "solution_status_audit"
        mode = "agentic_ai_scientist"
        rationale = (
            "No matching Solved record is available, so the first recommendation is to "
            "establish AI solution status before any downstream research route."
        )
        title = "Audit the current AI solution status"
        duration = 30
        action = (
            "Run a scope-matched AI solution-status search and adjudicate retained papers "
            "against the five-level rubric for the frozen question."
        )
        output = (
            "A dated solution-status record with level, confidence, reasoning, search "
            "provenance, and any retained key paper."
        )
        pass_decision = "Return the verified Solved record to deterministic Gap routing."
        fail_decision = "Keep downstream planning paused and repair the search or scope match."
    else:
        intervention = "monitor"
        mode = "no_execution"
        rationale = (
            "The matched Solved assessment is Level 5, so no new execution is recommended "
            "unless monitoring identifies a material change."
        )
        title = "Monitor the solution frontier"
        duration = 365
        action = (
            "At the monitoring date, repeat the scope-matched solution-status search and "
            "compare it with the retained Level 5 record."
        )
        output = "A dated change record for scope, evidence, robustness, or benchmark status."
        pass_decision = "Keep the question in monitor-only status."
        fail_decision = (
            "Re-open deterministic routing when the retained Level 5 scope no longer holds."
        )

    return {
        "intervention_type": intervention,
        "intervention_rationale": rationale,
        "execution_mode": mode,
        "execution_fit": {
            "workflow_decomposability": 5,
            "machine_checkability": 4,
            "tool_accessibility": 4,
            "human_judgment_dependency": 2,
            "rationale": (
                "The search and record are structured, while final scope adjudication "
                "remains reviewable by a human."
            ),
        },
        "blockers": [],
        "milestone": {
            "title": title,
            "duration_days": duration,
            "activity_type": "public_literature_review",
            "action": action,
            "checkable_output": output,
            "acceptance_criteria": [
                "The frozen question, search provenance, retained records, exclusions, and final level are all recorded."
            ],
            "decision_if_pass": pass_decision,
            "decision_if_fail": fail_decision,
            "validation": {
                "comparator_or_current_practice": (
                    "The absent prior record."
                    if stage == "solution_status_pending"
                    else "The retained Level 5 solution-status record."
                ),
                "metric_or_check": "Scope coverage and five-level rubric agreement.",
                "bias_or_leakage_control": (
                    "Retain queries, candidates, exclusions, and adjudication provenance."
                ),
            },
            "resource_boundary": (
                "One bounded public search-and-review cycle; no research execution."
            ),
            "stop_conditions": [
                "Stop if the frozen scope cannot be searched or adjudicated with traceable evidence."
            ],
        },
        "planning_confidence": 0.95,
    }


def is_enabling_gap(decision: RoutingDecision, solved: dict[str, Any] | None) -> bool:
    if len(decision.satisfied_core) not in (1, 2):
        return False
    return solved is None or int(solved.get("solved_level") or 0) in (1, 2)
