"""Evidence validation for Agent 2.

Cross-checks evidence fragments for consistency across sources and
identifies conflicting or missing evidence before dossier assembly.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .extractor import EvidenceFragment


@dataclass
class ValidationReport:
    """Summary of validation results for one problem's evidence."""
    problem_name: str
    missing_criteria: list[str] = field(default_factory=list)
    conflicting_criteria: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _fragments_for(criterion: str, fragments: list[EvidenceFragment]) -> list[EvidenceFragment]:
    return [f for f in fragments if f.criterion == criterion]


def _check_availability_conflict(data_fragments: list[EvidenceFragment]) -> bool:
    """Return True if some sources say 'public' and others say 'proprietary'."""
    availabilities = {f.availability for f in data_fragments if f.availability}
    return "public" in availabilities and "proprietary" in availabilities


def validate_evidence(
    problem_name: str,
    fragments: list[EvidenceFragment],
) -> ValidationReport:
    """Check completeness and consistency of the collected evidence fragments."""
    report = ValidationReport(problem_name=problem_name)
    required_criteria = ["search_space", "objective", "data"]

    for criterion in required_criteria:
        group = _fragments_for(criterion, fragments)
        if not group:
            report.missing_criteria.append(criterion)
            report.notes.append(f"No evidence found for criterion '{criterion}'.")

    # Check objective metric consistency
    obj_fragments = _fragments_for("objective", fragments)
    if obj_fragments:
        metrics = {f.metric_name for f in obj_fragments if f.metric_name}
        if len(metrics) > 3:
            report.conflicting_criteria.append("objective")
            report.notes.append(
                f"Multiple conflicting metrics found: {', '.join(sorted(metrics))}. "
                "Consider keeping only the most widely cited one."
            )

    # Check data availability consistency
    data_fragments = _fragments_for("data", fragments)
    if data_fragments and _check_availability_conflict(data_fragments):
        report.conflicting_criteria.append("data")
        report.notes.append(
            "Conflicting data availability: some sources claim 'public' and others 'proprietary'."
        )

    return report
