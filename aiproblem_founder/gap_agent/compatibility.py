"""Read-only presentation and Gap-Mapping projections for compact routes."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _list(value: Any) -> list[Any]:
    return list(value) if isinstance(value, (list, tuple)) else []


def _first(route: Mapping[str, Any], *values: Any) -> Any:
    for value in values:
        if value is not None:
            return value
    return None


def core_route_view(route: Mapping[str, Any]) -> dict[str, Any]:
    """Return the small, presentation-oriented view shared by exporters.

    This is an accessor, not a validator and not a materializer.  It never
    invents dependency IDs, handoffs, decisions, activities, or procedure
    steps.  v39 may nest the model output under ``advisory``; a lean advisory
    merged directly into the route is also accepted during migration.
    """
    problem = _mapping(route.get("problem"))
    readiness = _mapping(route.get("readiness"))
    solution = _mapping(route.get("solution_status"))
    routing = _mapping(route.get("routing"))
    advisory = _mapping(route.get("advisory"))
    if not advisory and "milestone" in route:
        advisory = route
    controls = _mapping(route.get("activity_controls"))
    provenance = _mapping(route.get("provenance"))

    milestone = _mapping(advisory.get("milestone"))
    if not milestone:
        milestone = _mapping(route.get("first_milestone"))

    risk_flags = _first(
        route,
        controls.get("risk_flags"),
        advisory.get("risk_flags"),
        route.get("risk_flags"),
    )
    approvals = _first(
        route,
        controls.get("approvals_required"),
        milestone.get("approvals_required"),
    )
    target_executor = _first(
        route,
        controls.get("target_executor"),
        milestone.get("target_executor"),
    )
    blockers = _list(advisory.get("blockers"))
    if not blockers:
        # v38 did not retain the model's blocker objects.  Keep only the
        # human-readable unresolved prerequisites needed by compatibility
        # displays; do not recreate the old execution graph.
        blockers = [
            {
                "name": item.get("name"),
                "why_needed": item.get("necessity_span"),
            }
            for item in _list(milestone.get("required_inputs"))
            if isinstance(item, Mapping)
            and item.get("availability") == "must_verify_or_acquire"
        ]

    stop_conditions = _first(
        route,
        milestone.get("stop_conditions"),
        route.get("stop_conditions"),
    )
    planner = _mapping(route.get("planner"))

    return {
        "route_schema_version": route.get("route_schema_version"),
        "advisory_status": route.get("advisory_status"),
        "problem_id": _first(route, problem.get("problem_id"), route.get("problem_id")),
        "item_id": _first(route, problem.get("item_id"), route.get("item_id")),
        "canonical_problem": _first(
            route,
            problem.get("canonical_problem"),
            route.get("canonical_problem"),
        ),
        "domain": _first(route, problem.get("domain"), route.get("domain")),
        "topic_id": _first(route, problem.get("topic_id"), route.get("topic_id")),
        "topic_display_name": _first(
            route,
            problem.get("topic_display_name"),
            route.get("topic_display_name"),
        ),
        "field": _first(route, problem.get("field"), route.get("field")),
        "subfield": _first(route, problem.get("subfield"), route.get("subfield")),
        "overall_class": _first(
            route,
            readiness.get("overall_class"),
            route.get("overall_class"),
        ),
        "search_space_score": _first(
            route,
            readiness.get("search_space_score"),
            route.get("search_space_score"),
        ),
        "objective_clarity_score": _first(
            route,
            readiness.get("objective_clarity_score"),
            route.get("objective_clarity_score"),
        ),
        "data_or_simulator_score": _first(
            route,
            readiness.get("data_or_simulator_score"),
            route.get("data_or_simulator_score"),
        ),
        "incumbent_bottleneck_score": _first(
            route,
            readiness.get("incumbent_bottleneck_score"),
            route.get("incumbent_bottleneck_score"),
        ),
        "evidence_quality_score": _first(
            route,
            readiness.get("evidence_quality_score"),
            route.get("evidence_quality_score"),
        ),
        "ai_advance_mode": _first(
            route,
            readiness.get("ai_advance_mode"),
            route.get("ai_advance_mode"),
        ),
        "search_space_evidence": _first(
            route,
            readiness.get("search_space_evidence"),
            route.get("search_space_evidence"),
        ),
        "objective_function_evidence": _first(
            route,
            readiness.get("objective_function_evidence"),
            route.get("objective_function_evidence"),
        ),
        "data_or_simulator_evidence": _first(
            route,
            readiness.get("data_or_simulator_evidence"),
            route.get("data_or_simulator_evidence"),
        ),
        "agent3_run_id": _first(
            route,
            readiness.get("agent3_run_id"),
            route.get("agent3_run_id"),
        ),
        "solved_level": _first(
            route,
            solution.get("level"),
            route.get("solved_level"),
        ),
        "solved_label": _first(
            route,
            solution.get("label"),
            route.get("solved_label"),
        ),
        "solved_key_paper": _first(
            route,
            solution.get("key_paper"),
            route.get("solved_key_paper"),
        ),
        "match_method": _first(
            route,
            provenance.get("match_method"),
            route.get("match_method"),
        ),
        "model_solution_disposition": dict(
            _mapping(
                advisory.get("model_solution_disposition")
                or route.get("model_solution_disposition")
            )
        ),
        "intervention_stage": _first(
            route,
            advisory.get("intervention_stage"),
            routing.get("intervention_stage"),
            route.get("intervention_stage"),
        ),
        "intervention_type": _first(
            route,
            advisory.get("intervention_type"),
            route.get("intervention_type"),
        ),
        "intervention_rationale": _first(
            route,
            advisory.get("intervention_rationale"),
            route.get("intervention_rationale"),
        ),
        "execution_mode": _first(
            route,
            advisory.get("execution_mode"),
            route.get("execution_mode"),
        ),
        "execution_fit": _first(
            route,
            advisory.get("execution_fit"),
            route.get("execution_fit"),
        ),
        "blockers": blockers,
        "risk_flags": _list(risk_flags),
        "review_warnings": _list(controls.get("review_warnings")),
        "approvals_required": _list(approvals),
        "target_executor": target_executor,
        "milestone": dict(milestone),
        "entry_gate": route.get("entry_gate"),
        "stop_conditions": _list(stop_conditions),
        "planning_confidence": _first(
            route,
            advisory.get("planning_confidence"),
            route.get("planning_confidence"),
        ),
        "planner": dict(planner),
        "provenance": dict(provenance),
    }


def _legacy_entry_gate(view: Mapping[str, Any]) -> str:
    if view.get("blockers"):
        return (
            "Human review must verify every listed blocker before any downstream "
            "milestone consumes that resource."
        )
    return (
        "The frozen Agent3/Solved inputs and preliminary route are available; "
        "the advisory remains pending human review."
    )


def route_card_from_core_route(route: Mapping[str, Any]) -> dict[str, Any]:
    """Project one core route into the existing read-only `/routes` card shape.

    This adapter is used only when the caller explicitly publishes a routes-app
    mirror.  It does not add a decision graph, procedure, dependency record, or
    handoff to the canonical research route.
    """
    view = core_route_view(route)
    milestone = dict(_mapping(view.get("milestone")))
    milestone["target_executor"] = view.get("target_executor")
    return {
        key: value
        for key, value in {
            **view,
            "first_milestone": milestone,
            "entry_gate": view.get("entry_gate") or _legacy_entry_gate(view),
            "stop_conditions": list(view.get("stop_conditions") or []),
            "match_method": view.get("match_method"),
        }.items()
        if key != "milestone"
    }


def gap_row_from_core_route(
    route: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Project routes that require enabling conditions into Gap Mapping v2."""
    view = core_route_view(route)
    disposition = _mapping(view.get("model_solution_disposition"))
    if disposition.get("category") != "model_path_requires_enabling_conditions":
        return None
    milestone = _mapping(view.get("milestone"))
    return {
        "gap_report_schema_version": "ai-readiness-gap-report-v2",
        "problem_id": view["problem_id"],
        "canonical_problem": view["canonical_problem"],
        "domain": view.get("domain"),
        "topic_id": view.get("topic_id"),
        "topic_display_name": view.get("topic_display_name"),
        "field": view.get("field"),
        "subfield": view.get("subfield"),
        "overall_class": view.get("overall_class"),
        "search_space_score": view.get("search_space_score"),
        "objective_clarity_score": view.get("objective_clarity_score"),
        "data_or_simulator_score": view.get("data_or_simulator_score"),
        "incumbent_bottleneck_score": view.get("incumbent_bottleneck_score"),
        "evidence_quality_score": view.get("evidence_quality_score"),
        "ai_advance_mode": view.get("ai_advance_mode"),
        "search_space_evidence": view.get("search_space_evidence"),
        "objective_function_evidence": view.get("objective_function_evidence"),
        "data_or_simulator_evidence": view.get("data_or_simulator_evidence"),
        "solved_level": view.get("solved_level"),
        "solved_label": view.get("solved_label"),
        "agent3_run_id": view.get("agent3_run_id"),
        "solved_key_paper": view.get("solved_key_paper"),
        "model_solution_disposition": dict(disposition),
        "intervention_stage": view["intervention_stage"],
        "intervention_type": view["intervention_type"],
        "intervention_rationale": view.get("intervention_rationale"),
        "execution_mode": view["execution_mode"],
        "target_executor": view.get("target_executor"),
        "first_milestone": dict(milestone),
        "entry_gate": view.get("entry_gate") or _legacy_entry_gate(view),
        "stop_conditions": list(view.get("stop_conditions") or []),
        "planning_confidence": view.get("planning_confidence"),
        "advisory_status": view.get("advisory_status"),
    }


def derive_gap_rows(
    routes: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Derive and sort the complete disposition-owned enabling-gap view."""
    rows = [
        row
        for route in routes
        if (row := gap_row_from_core_route(route)) is not None
    ]
    rows.sort(key=lambda row: (
        str(row.get("intervention_type") or ""),
        0 if row.get("solved_level") is None else int(row["solved_level"]),
        row["canonical_problem"],
    ))
    return rows
