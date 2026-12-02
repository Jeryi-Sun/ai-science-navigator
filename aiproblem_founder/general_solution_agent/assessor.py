"""Method-agnostic General Solution rubric and deterministic guardrails."""
from __future__ import annotations

import math
from typing import Any

from ..shared.models import GeneralSolutionAssessment, GeneralSolutionKeyPaper


LEVEL_LABELS = {
    1: "Untouched",
    2: "Initial Attempts",
    3: "Partial Progress",
    4: "Major Progress",
    5: "Broadly Solved",
}

RELEVANCE_VALUES = {"exact", "core_subproblem", "narrow_ingredient", "adjacent", "off_topic"}
METHOD_VALUES = {"experimental", "theoretical", "computational", "engineering", "AI", "hybrid"}
EVIDENCE_VALUES = {"primary_study", "review", "benchmark", "commentary"}
SCOPE_VALUES = {"none", "narrow_ingredient", "core_subproblem", "full_named_scope"}
EVIDENCE_STATUS_VALUES = {"fulltext", "abstract_only", "metadata_only"}
_SCOPE_ORDER = {"none": 0, "narrow_ingredient": 1, "core_subproblem": 2, "full_named_scope": 3}


def validate_recovered_evidence(candidates: list[dict[str, Any]], proposal: dict[str, Any]) -> None:
    """An inaccessible paper is unknown, not evidence that a task is unsolved."""
    unavailable = [row for row in candidates if row.get("evidence_unavailable")]
    if not unavailable:
        return
    available = [row for row in candidates if row.get("evidence_status") != "metadata_only"]
    credible_progress = any(
        row.get("produced_solution_result")
        and row.get("relevance") in {"exact", "core_subproblem", "narrow_ingredient"}
        for row in available
    )
    unknown_on_topic = any(
        row.get("relevance") in {"exact", "core_subproblem", "narrow_ingredient"}
        for row in unavailable
    )
    if not available or (unknown_on_topic and (
        not credible_progress or proposal.get("general_solution_level") == 1
    )):
        raise ValueError("insufficient recovered evidence: inaccessible on-topic paper requires review")


def _required_text(value: Any, name: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"{name} is required")
    return text


def _validated_candidate(raw: dict[str, Any], index: int) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"candidate {index} must be an object")
    value = dict(raw)
    value["title"] = _required_text(value.get("title"), f"candidate {index} title")
    for field, allowed in (
        ("relevance", RELEVANCE_VALUES),
        ("method_type", METHOD_VALUES),
        ("evidence_type", EVIDENCE_VALUES),
        ("scope_coverage", SCOPE_VALUES),
        ("evidence_status", EVIDENCE_STATUS_VALUES),
    ):
        if value.get(field) not in allowed:
            raise ValueError(f"candidate {index} has invalid {field}")
    if not isinstance(value.get("produced_solution_result"), bool):
        raise ValueError(f"candidate {index} produced_solution_result must be boolean")
    if not isinstance(value.get("independent_validation"), bool):
        raise ValueError(f"candidate {index} independent_validation must be boolean")
    for field in ("is_framework_only", "is_phenomenon_only", "is_future_proposal"):
        value.setdefault(field, False)
        if not isinstance(value[field], bool):
            raise ValueError(f"candidate {index} {field} must be boolean")
    validation_types = value.get("validation_types")
    if not isinstance(validation_types, list) or not all(
        isinstance(item, str) and item.strip() for item in validation_types
    ):
        raise ValueError(f"candidate {index} validation_types must be a string array")
    return value


def _validate_identity(identity: dict[str, str]) -> dict[str, str]:
    return {
        field: _required_text(identity.get(field), field)
        for field in ("item_id", "canonical_problem", "domain", "topic_id")
    }


def _text_list(value: Any, name: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{name} must be a string array")
    return [item.strip() for item in value if item.strip()]


def _guarded_level(
    proposed_level: int,
    proposed_scope: str,
    proposed_confidence: float,
    remaining_named_scope: list[str],
    candidates: list[dict[str, Any]],
    selected_candidates: list[dict[str, Any]],
) -> tuple[int, str, float, list[str]]:
    notes: list[str] = []
    on_topic = [
        item for item in candidates
        if item["relevance"] in {"exact", "core_subproblem", "narrow_ingredient"}
    ]
    solution_results = [
        item for item in on_topic
        if item["produced_solution_result"]
        and not item["is_framework_only"]
        and not item["is_phenomenon_only"]
        and not item["is_future_proposal"]
    ]
    exact_or_core = [
        item for item in solution_results
        if item["relevance"] in {"exact", "core_subproblem"}
        and item["scope_coverage"] in {"core_subproblem", "full_named_scope"}
    ]
    if not on_topic:
        return 1, "none", min(proposed_confidence, 0.8), [
            "Adjacent and off-topic papers cannot support solution progress."
        ]

    max_scope = max(
        (item["scope_coverage"] for item in on_topic),
        key=_SCOPE_ORDER.__getitem__,
    )
    scope = min((proposed_scope, max_scope), key=_SCOPE_ORDER.__getitem__)
    level = proposed_level
    documented_attempts = [
        item for item in on_topic
        if item["relevance"] in {"exact", "core_subproblem"}
        and item["evidence_status"] != "metadata_only"
        and item["evidence_type"] in {"primary_study", "review"}
        and not item["is_future_proposal"]
        and not item["is_framework_only"]
    ]
    if documented_attempts and level == 1:
        level = 2
        notes.append("Documented exact/core investigations rule out Untouched even without a decisive or original primary result.")
    if not solution_results:
        level = min(level, 2)
        notes.append("No retained paper reports a real solution result.")
    if solution_results and not exact_or_core:
        level = min(level, 2)
        notes.append("Reported solution results do not cover an exact task or essential core subproblem.")

    primary = [item for item in exact_or_core if item["evidence_type"] == "primary_study"]
    validated_primary = [item for item in primary if item["validation_types"]]
    if solution_results and level < 2:
        level = 2
        notes.append("A retained paper reports a real on-topic solution result.")
    credible_primary = [
        item for item in validated_primary if item["evidence_status"] != "metadata_only"
    ]
    if credible_primary and scope in {"core_subproblem", "full_named_scope"} and level < 3:
        level = 3
        notes.append("Validated exact/core primary evidence rules out Untouched or Initial Attempts.")
    if level >= 4 and not validated_primary:
        level = 3
        notes.append("Level 4-5 requires a validated exact/core primary study.")

    if exact_or_core and not primary:
        level = min(level, 3)
        notes.append("Review, benchmark, or commentary evidence alone cannot support Level 4-5.")

    if any(item["evidence_status"] == "metadata_only" for item in primary):
        metadata_primary = [item for item in primary if item["evidence_status"] == "metadata_only"]
        if len(metadata_primary) == len(primary):
            level = min(level, 2)
            notes.append("Metadata-only primary evidence cannot establish a high level.")

    if scope in {"none", "narrow_ingredient"} and level > 2:
        level = 2
        notes.append("None or narrow-ingredient scope cannot establish Level 3-5 core progress.")

    if level >= 5:
        independent_primaries = [item for item in primary if item["independent_validation"]]
        fulltext_primaries = [item for item in primary if item["evidence_status"] == "fulltext"]
        if (
            scope != "full_named_scope"
            or len(primary) < 2
            or not independent_primaries
            or not fulltext_primaries
            or bool(remaining_named_scope)
        ):
            level = 4
            notes.append(
                "Level 5 requires full named scope, multiple primary studies, independent "
                "validation, full-text support, and no important remaining named scope."
            )

    if level >= 5 and any(item["evidence_status"] == "abstract_only" for item in primary):
        level = 4
        notes.append("Abstract-only evidence cannot support Level 5.")
    confidence = max(0.0, min(1.0, proposed_confidence))
    selected_high_primary = [
        item for item in selected_candidates
        if item["relevance"] in {"exact", "core_subproblem"}
        and item["scope_coverage"] in {"core_subproblem", "full_named_scope"}
        and item["evidence_type"] == "primary_study"
        and item["produced_solution_result"]
        and item["validation_types"]
        and not item["is_framework_only"]
        and not item["is_phenomenon_only"]
        and not item["is_future_proposal"]
    ]
    if level >= 4 and selected_high_primary and all(
        item["evidence_status"] != "fulltext" for item in selected_high_primary
    ):
        confidence = min(confidence, 0.8)
        notes.append("Abstract-only selected primary evidence caps confidence at 0.8.")
    if level >= 4 and validated_primary and all(
        item["evidence_status"] != "fulltext" for item in validated_primary
    ):
        level = min(level, 4)
        confidence = min(confidence, 0.8)
        notes.append("Abstract-only high-level evidence caps confidence at 0.8.")
    return level, scope, confidence, notes


def assess_from_evidence(
    *,
    identity: dict[str, str],
    candidates: list[dict[str, Any]],
    proposal: dict[str, Any] | None = None,
    retrieval_success: bool,
    retrieval_cutoff: str,
    retrieved_at: str,
) -> GeneralSolutionAssessment:
    """Return the only valid assessment for a successfully empty retrieval."""

    if not retrieval_success:
        raise RuntimeError("general-solution retrieval did not complete successfully")
    clean_identity = _validate_identity(identity)
    if candidates:
        if not isinstance(proposal, dict):
            raise ValueError("non-empty evidence requires a structured assessor proposal")
        clean_candidates = [
            _validated_candidate(candidate, index)
            for index, candidate in enumerate(candidates)
        ]
        raw_level = proposal.get("general_solution_level")
        if isinstance(raw_level, bool) or not isinstance(raw_level, int) or raw_level not in LEVEL_LABELS:
            raise ValueError("general_solution_level must be an integer from 1 through 5")
        scope = proposal.get("scope_coverage")
        method = proposal.get("dominant_solution_method")
        if scope not in SCOPE_VALUES:
            raise ValueError("proposal has invalid scope_coverage")
        if method not in METHOD_VALUES | {"none"}:
            raise ValueError("proposal has invalid dominant_solution_method")
        if not isinstance(proposal.get("independent_validation"), bool):
            raise ValueError("proposal independent_validation must be boolean")
        indices = proposal.get("key_paper_indices")
        if not isinstance(indices, list) or any(
            isinstance(index, bool) or not isinstance(index, int)
            or index < 0 or index >= len(clean_candidates)
            for index in indices
        ):
            raise ValueError("proposal key_paper_indices are invalid")
        unique_indices = list(dict.fromkeys(indices))
        selected = [clean_candidates[index] for index in unique_indices]
        confidence_raw = proposal.get("confidence", 0.0)
        if isinstance(confidence_raw, bool) or not isinstance(confidence_raw, (int, float)):
            raise ValueError("proposal confidence must be numeric")
        if not math.isfinite(float(confidence_raw)):
            raise ValueError("proposal confidence must be finite")
        solved_components = _text_list(proposal.get("solved_components"), "solved_components")
        remaining_named_scope = _text_list(
            proposal.get("remaining_named_scope"), "remaining_named_scope"
        )
        level, scope, confidence, guardrail_notes = _guarded_level(
            raw_level,
            scope,
            float(confidence_raw),
            remaining_named_scope,
            clean_candidates,
            selected,
        )
        selected = [
            candidate for candidate in selected
            if candidate["relevance"] in {"exact", "core_subproblem", "narrow_ingredient"}
        ]
        key_papers = [
            GeneralSolutionKeyPaper(
                title=candidate["title"],
                doi=str(candidate.get("doi") or "").strip(),
                url=str(candidate.get("url") or "").strip(),
                method_type=candidate["method_type"],
                relevance=candidate["relevance"],
                evidence_summary=_required_text(
                    candidate.get("evidence_summary"),
                    f"candidate {index} evidence_summary",
                ),
            )
            for index, candidate in enumerate(selected)
        ]
        reasoning = _required_text(proposal.get("reasoning"), "proposal reasoning")
        if guardrail_notes:
            reasoning += " Guardrails: " + " ".join(guardrail_notes)
        return GeneralSolutionAssessment(
            **clean_identity,
            general_solution_level=level,
            general_solution_label=LEVEL_LABELS[level],
            scope_coverage=scope,
            dominant_solution_method=method if level > 1 else "none",
            independent_validation=(
                bool(proposal["independent_validation"])
                and any(
                    candidate["independent_validation"]
                    and candidate["relevance"] in {"exact", "core_subproblem"}
                    and candidate["evidence_type"] in {"primary_study", "benchmark"}
                    and candidate["produced_solution_result"]
                    and candidate["evidence_status"] != "metadata_only"
                    for candidate in clean_candidates
                )
                if level > 1 else False
            ),
            key_papers=key_papers,
            solved_components=solved_components,
            remaining_named_scope=remaining_named_scope,
            reasoning=reasoning,
            confidence=confidence,
            retrieved_at=retrieved_at,
            retrieval_cutoff=retrieval_cutoff,
        )
    return GeneralSolutionAssessment(
        **clean_identity,
        general_solution_level=1,
        general_solution_label=LEVEL_LABELS[1],
        scope_coverage="none",
        dominant_solution_method="none",
        independent_validation=False,
        reasoning=(
            "All required retrieval intents completed successfully, but no credible "
            "on-topic solution or core-subproblem result was found."
        ),
        confidence=0.8,
        retrieved_at=retrieved_at,
        retrieval_cutoff=retrieval_cutoff,
    )
