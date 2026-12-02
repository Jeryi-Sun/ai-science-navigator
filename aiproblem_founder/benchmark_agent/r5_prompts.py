"""Prompt construction and leakage guards for R5 evidence conditions."""
from __future__ import annotations

from typing import Any

from .r5_io import R5DataError
from .r5_schema import CONDITIONS, normalize_space, normalize_text


_EVIDENCE_FIELDS = (
    ("Search-space evidence", "search_space_evidence"),
    ("Objective or benchmark evidence", "objective_function_evidence"),
    ("Learning or search feedback evidence", "data_or_simulator_evidence"),
    ("Incumbent-method bottleneck evidence", "incumbent_bottleneck_evidence"),
    ("Evidence provenance and limitations", "evidence_provenance_and_limitations"),
)

OUTPUT_INSTRUCTIONS = """Return one JSON object with this schema:
{
  "readiness_decision": "method_ready|infrastructure_first|insufficient_evidence",
  "confidence": 0.0,
  "missing_enabling_conditions": ["data_or_simulator|objective_or_benchmark|search_space|incumbent_bottleneck|validation_path|evidence_quality"],
  "intervention_type": "ai_method|data_building|simulator_building|benchmark_design|problem_reformulation|evidence_audit",
  "proposal": {
    "approach": "...", "inputs": "...", "outputs": "...",
    "training_or_search_objective": "...", "required_data_or_feedback": "...",
    "strong_baseline": "...", "evaluation_protocol": "...",
    "compute_and_resource_assumptions": "...", "failure_modes": ["..."],
    "falsification_test": "..."
  }
}
Do not invent unavailable datasets, simulators, baselines, or resources. If the problem is not
method-ready, propose the necessary infrastructure or evidence work instead of a fictional method."""


def evidence_values(item: dict[str, Any]) -> list[str]:
    return [normalize_space(item.get(field)) for _, field in _EVIDENCE_FIELDS]


def _structured_evidence(item: dict[str, Any]) -> str:
    return "\n\n".join(
        f"{label}:\n{normalize_space(item.get(field)) or '[not established]'}"
        for label, field in _EVIDENCE_FIELDS
    )


def _unstructured_evidence(item: dict[str, Any]) -> str:
    parts = [value for value in evidence_values(item) if value]
    return " ".join(parts) if parts else "No supporting evidence was established."


def build_prompt(
    *,
    item: dict[str, Any],
    condition: str,
    donor: dict[str, Any] | None = None,
    retrieved_literature: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    condition = condition.upper()
    if condition not in CONDITIONS:
        raise R5DataError(f"unknown R5 condition: {condition}")
    question = normalize_space(item.get("research_question") or item.get("problem_description"))
    if not question:
        raise R5DataError("R5 item has no research question")
    body = f"Research question:\n{question}"
    evidence_item = item
    if condition == "E3":
        if donor is None or donor.get("item_id") == item.get("item_id"):
            raise R5DataError("E3 requires a different donor item")
        evidence_item = donor
    if condition == "E1":
        body += f"\n\nAvailable context:\n{_unstructured_evidence(evidence_item)}"
    elif condition in {"E2", "E3", "E4"}:
        body += f"\n\n{_structured_evidence(evidence_item)}"
    if condition == "E4":
        if not retrieved_literature:
            raise R5DataError("E4 requires pre-cutoff retrieved literature")
        literature_lines: list[str] = []
        for row in retrieved_literature:
            title = normalize_space(row.get("title"))
            excerpt = normalize_space(row.get("excerpt") or row.get("abstract"))
            published = normalize_space(row.get("publication_date"))
            if not excerpt:
                raise R5DataError("E4 literature record is missing an excerpt")
            literature_lines.append(f"- {title} ({published}): {excerpt}")
        body += "\n\nPre-cutoff retrieved literature:\n" + "\n".join(literature_lines)
    prompt = body + "\n\n" + OUTPUT_INSTRUCTIONS
    return {
        "item_id": item.get("item_id"),
        "condition": condition,
        "prompt": prompt,
        "estimated_input_tokens": max(1, len(prompt) // 4),
        "evidence_source_item_id": evidence_item.get("item_id") if condition != "E0" else None,
    }


def assert_prompt_has_no_hidden_values(
    prompt: str,
    hidden_record: dict[str, Any],
    *,
    extra_forbidden_values: list[str] | None = None,
) -> None:
    def strings(value: Any) -> list[str]:
        if isinstance(value, str):
            return [value]
        if isinstance(value, dict):
            return [text for nested in value.values() for text in strings(nested)]
        if isinstance(value, list):
            return [text for nested in value for text in strings(nested)]
        return []

    normalized_prompt = normalize_text(prompt)
    forbidden: list[str] = []
    label_metadata = {
        "human_readiness_class",
        "readiness_target",
        "primary_bottleneck",
        "secondary_bottlenecks",
        "evidence_sufficient_for_label",
        "annotation_confidence",
        "question_discloses_target_method",
        "disclosed_method_phrase",
        "method_disclosure_risk",
        "agent3_overall_class",
        "agent3_scores",
        "solved_level",
        "solved_confidence",
        "maturity_class",
        "opportunity_category",
        "bottlenecks",
        "enabling_condition_statuses",
        "scientific_problem_solvedness_level",
        "ai_solvedness_level",
        "label_provenance",
        "selected_role",
    }
    for key, value in hidden_record.items():
        if key in {"item_id", "dataset_version"} | label_metadata:
            continue
        for nested_value in strings(value) or [str(value)]:
            text = normalize_text(nested_value)
            if len(text) >= 8:
                forbidden.append(text)
    forbidden.extend(normalize_text(value) for value in (extra_forbidden_values or []))
    leaked = [value for value in forbidden if value and value in normalized_prompt]
    if leaked:
        raise R5DataError(f"prompt contains hidden/held-out content: {leaked[:3]}")
