"""LLM-based 1-5 level assessor for the solved_agent.

Given a scientific problem and a list of (VenueHit, fulltext_excerpt) pairs from
the searcher+fulltext pipelines, decide how thoroughly AI has solved the problem
on a 5-level rubric and emit a structured SolvedAssessment.

Rule-based fallback (no LLM key)
--------------------------------
- ≥1 Tier1 hit, top citation ≥ 500 → level 4 (we cannot prove level 5 without
  reading the paper)
- ≥1 Tier1 hit                     → level 3
- ≥1 Tier2 hit                     → level 2
- no hits                          → level 1
"""
from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timezone
from typing import Any

from ..shared.http_utils import http_post_json
from ..shared.models import SolvedAssessment
from ..shared.settings import ApiSettings
from ..shared.text import extract_trailing_json, strip_markdown_fence
from ._llm_retry import LLMOutputSchemaError, call_with_retry
from .runtime_audit import record_llm_call
from .searcher import VenueHit

logger = logging.getLogger(__name__)


class EvidenceContractError(RuntimeError):
    """Raised when an assessment cites evidence outside its retained candidates."""


# ---------------------------------------------------------------------------
# Rubric (kept here, included in both prompt and assessment metadata)
# ---------------------------------------------------------------------------

RUBRIC_LEVELS: dict[int, str] = {
    5: "Solved & SOTA — AI has decisively solved the stated task and become the field's benchmark. Top-venue evidence shows human-expert, experimental-ceiling, or otherwise definitive performance across the stated scope; no major part of that scope remains excluded. Recent definitive work does not need an arbitrary citation threshold.",
    4: "Major Progress — AI delivers a clear breakthrough on the full problem or an essential core subproblem, but important scope, robustness, deployment, or remaining subproblems prevent calling the complete stated task solved.",
    3: "Active SOTA Effort — credible top-venue AI progress exists, but evidence is limited to partial results or competing approaches without a decisive breakthrough.",
    2: "Initial Attempts — Only sporadic AI work, no top-tier endorsement. AI methods appear in secondary journals or preprints only.",
    1: "Untouched by AI — No detectable AI solution. Neither OpenAlex nor LLM evidence shows a credible AI approach to this exact problem.",
}

RUBRIC_LABELS: dict[int, str] = {
    5: "Solved & SOTA",
    4: "Major Progress",
    3: "Active SOTA Effort",
    2: "Initial Attempts",
    1: "Untouched by AI",
}

_RUBRIC_TEXT = "\n".join(f"  Level {lvl}: {desc}" for lvl, desc in sorted(RUBRIC_LEVELS.items(), reverse=True))

_SCOPE_COVERAGE_VALUES = [
    "none",
    "narrow_ingredient",
    "core_subproblem",
    "full_named_scope",
]

_BREAKTHROUGH_SIGNAL_VALUES = [
    "human_expert_performance",
    "leading_operational_benchmark",
    "experimental_ceiling",
    "previously_unattainable_result",
    "production_accomplishment",
    "experimentally_validated_discovery",
    "broad_cross_scope_outperformance",
    "atlas_or_production_scale_enablement",
    "meaningful_human_decision_support_gain",
]

_HARD_CAP_VALUES = [
    "none",
    "tier2_only",
    "all_other",
    "generic_scope_mismatch",
    "historical_enabling_only",
]

# ---------------------------------------------------------------------------
# LLM schema
# ---------------------------------------------------------------------------

_ASSESS_SCHEMA: dict[str, Any] = {
    "name": "solved_assessment",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "solved_level": {"type": "integer", "minimum": 1, "maximum": 5},
            "key_paper_index": {"type": "integer", "minimum": 0},
            "scope_coverage": {
                "type": "string", "enum": _SCOPE_COVERAGE_VALUES,
            },
            "independent_validation": {"type": "boolean"},
            "material_named_scope_limitation": {"type": "boolean"},
            "breakthrough_evidence": {
                "type": "array",
                "maxItems": len(_BREAKTHROUGH_SIGNAL_VALUES),
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "candidate_index": {"type": "integer", "minimum": 0},
                        "signal": {
                            "type": "string", "enum": _BREAKTHROUGH_SIGNAL_VALUES,
                        },
                    },
                    "required": ["candidate_index", "signal"],
                },
            },
            "hard_cap": {"type": "string", "enum": _HARD_CAP_VALUES},
            "reasoning": {"type": "string"},
            "missing_evidence": {"type": "array", "items": {"type": "string"}},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        },
        "required": [
            "solved_level", "key_paper_index", "scope_coverage",
            "independent_validation", "material_named_scope_limitation",
            "breakthrough_evidence", "hard_cap", "reasoning", "missing_evidence",
            "confidence",
        ],
    },
}


def _assess_schema(candidate_count: int) -> dict[str, Any]:
    """Constrain the evidence index to a valid non-negative candidate index."""
    breakthrough_evidence = {
        **_ASSESS_SCHEMA["schema"]["properties"]["breakthrough_evidence"],
        "items": {
            **_ASSESS_SCHEMA["schema"]["properties"]["breakthrough_evidence"]["items"],
            "properties": {
                **_ASSESS_SCHEMA["schema"]["properties"]["breakthrough_evidence"]["items"]["properties"],
                "candidate_index": {
                    "type": "integer", "minimum": 0, "maximum": candidate_count - 1,
                },
            },
        },
    }
    return {
        **_ASSESS_SCHEMA,
        "schema": {
            **_ASSESS_SCHEMA["schema"],
            "properties": {
                **_ASSESS_SCHEMA["schema"]["properties"],
                "key_paper_index": {
                    "type": "integer", "minimum": 0,
                    "maximum": candidate_count - 1,
                },
                "breakthrough_evidence": breakthrough_evidence,
            },
        },
    }

_NO_CANDIDATE_ASSESS_SCHEMA: dict[str, Any] = {
    "name": "solved_assessment_no_candidates",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "solved_level": {"type": "integer", "const": 1},
            "reasoning": {"type": "string"},
            "missing_evidence": {"type": "array", "items": {"type": "string"}},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        },
        "required": [
            "solved_level", "reasoning", "missing_evidence", "confidence",
        ],
    },
}


def _validate_structured_evidence(
    content: dict[str, Any], candidate_count: int,
) -> None:
    """Fail closed when the structured adjudication evidence is incomplete."""
    scope = content.get("scope_coverage")
    if scope not in _SCOPE_COVERAGE_VALUES:
        raise LLMOutputSchemaError("assessor scope_coverage is invalid")
    if type(content.get("independent_validation")) is not bool:
        raise LLMOutputSchemaError("assessor independent_validation must be boolean")
    if type(content.get("material_named_scope_limitation")) is not bool:
        raise LLMOutputSchemaError(
            "assessor material_named_scope_limitation must be boolean"
        )
    hard_cap = content.get("hard_cap")
    if hard_cap not in _HARD_CAP_VALUES:
        raise LLMOutputSchemaError("assessor hard_cap is invalid")
    evidence = content.get("breakthrough_evidence")
    if not isinstance(evidence, list):
        raise LLMOutputSchemaError("assessor breakthrough_evidence must be an array")
    for item in evidence:
        if not isinstance(item, dict) or set(item) != {"candidate_index", "signal"}:
            raise LLMOutputSchemaError(
                "each breakthrough_evidence item must contain candidate_index and signal"
            )
        index = item.get("candidate_index")
        if type(index) is not int or index < 0 or index >= candidate_count:
            raise LLMOutputSchemaError(
                "breakthrough_evidence candidate_index is outside retained candidates"
            )
        if item.get("signal") not in _BREAKTHROUGH_SIGNAL_VALUES:
            raise LLMOutputSchemaError("breakthrough_evidence signal is invalid")


_COMPARISON_PATTERN = (
    r"(?:outperform(?:s|ed|ing)?|surpass(?:es|ed|ing)?|"
    r"better.{0,40}?than|match(?:es|ed|ing)?|comparable|similar)"
)
_OPERATIONAL_PATTERN = r"(?:operational|world(?:'s|’s) best)"
_EXPERT_PATTERN = r"(?:human experts?|experts?|specialists?|dermatologists?|clinicians?)"


def _has_nearby_comparison(text: str, target_pattern: str) -> bool:
    return bool(re.search(
        rf"(?:{_COMPARISON_PATTERN}.{{0,180}}{target_pattern}|"
        rf"{target_pattern}.{{0,180}}{_COMPARISON_PATTERN})",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    ))


def _is_explicit_expert_level_goal(problem_name: str) -> bool:
    lowered = problem_name.lower()
    return any(marker in lowered for marker in (
        "specialist level", "specialist-level",
        "expert level", "expert-level",
        "dermatologist level", "dermatologist-level",
        "clinician level", "clinician-level",
        "human level", "human-level", "human expert",
    ))


def _is_broad_historical_or_causal_problem(problem_name: str) -> bool:
    lowered = problem_name.lower()
    return any(marker in lowered for marker in (
        "gave rise", "origin of", "historical pathway", "historical causal",
        "causal discovery", "causal identification",
    ))


def _signal_supported_by_text(signal: str, text: str) -> bool:
    """Conservatively verify that a model-selected signal exists in its paper."""
    lowered = text.lower()
    if signal == "human_expert_performance":
        return _has_nearby_comparison(text, _EXPERT_PATTERN)
    if signal == "leading_operational_benchmark":
        return _has_nearby_comparison(text, _OPERATIONAL_PATTERN)
    if signal == "experimental_ceiling":
        return any(marker in lowered for marker in (
            "experimental ceiling", "near-experimental", "experimental accuracy",
            "atomic accuracy", "experimental limit",
        ))
    if signal == "previously_unattainable_result":
        return any(marker in lowered for marker in (
            "previously unattainable", "previously impossible", "for the first time",
            "first demonstration", "first direct evidence", "first achieved",
        ))
    if signal == "production_accomplishment":
        return any(marker in lowered for marker in (
            "production-scale", "in production", "deployed", "industrial-scale",
            "operational use", "used operationally",
        ))
    if signal == "experimentally_validated_discovery":
        return any(marker in lowered for marker in (
            "experimentally validated", "experimental validation",
            "validated experimentally", "experimentally confirmed",
            "experimental confirmation", "synthesized", "synthesised",
            "in vitro", "in vivo",
        ))
    if signal == "broad_cross_scope_outperformance":
        has_cross_scope = any(marker in lowered for marker in (
            "cross-family", "across families", "cross-study", "across studies",
            "multiple independent", "independent datasets", "across datasets",
            "across cohorts",
        ))
        return has_cross_scope and bool(re.search(
            _COMPARISON_PATTERN, text, flags=re.IGNORECASE | re.DOTALL,
        ))
    if signal == "atlas_or_production_scale_enablement":
        return any(marker in lowered for marker in (
            "atlas-scale", "reference atlas", "reference atlases",
            "production-scale", "proteome-scale", "at scale", "large-scale",
        ))
    if signal == "meaningful_human_decision_support_gain":
        return (
            "decision support" in lowered
            and bool(re.search(_EXPERT_PATTERN, text, flags=re.IGNORECASE))
            and any(marker in lowered for marker in (
                "improv", "increase", "gain", "benefit", "higher accuracy",
            ))
        )
    return False


def _adjudicate_structured_level(
    llm_result: dict[str, Any],
    candidates: list[tuple[VenueHit, str]],
    problem_name: str,
) -> tuple[int, dict[str, Any]]:
    """Apply stable rubric invariants to the model's structured evidence facts.

    The model still performs the scientific reading.  Code only enforces routes
    that are explicit in the rubric and objectively auditable from the returned
    profile plus retained-paper metadata.
    """
    proposed = max(1, min(5, int(llm_result.get("solved_level") or 1)))
    hits = [hit for hit, _ in candidates]
    if not candidates:
        return 1, {
            "model_proposed_level": proposed,
            "final_level": 1,
            "rule": "no_retained_candidate_level_1",
        }
    required = {
        "scope_coverage",
        "independent_validation",
        "material_named_scope_limitation",
        "breakthrough_evidence",
        "hard_cap",
    }
    if not required.issubset(llm_result):
        # Compatibility for the explicit --no-LLM/test seams. Real LLM output
        # is checked by _validate_structured_evidence before reaching here.
        return proposed, {
            "model_proposed_level": proposed,
            "final_level": proposed,
            "rule": "legacy_unstructured_result",
        }

    scope = str(llm_result["scope_coverage"])
    independent = bool(llm_result["independent_validation"])
    named_limitation = bool(llm_result["material_named_scope_limitation"])
    hard_cap = str(llm_result["hard_cap"])
    evidence = list(llm_result["breakthrough_evidence"] or [])

    qualifying: list[dict[str, Any]] = []
    for item in evidence:
        index = int(item["candidate_index"])
        if index < 0 or index >= len(hits):
            continue
        hit = hits[index]
        if (
            hit.venue_tier in {"tier1", "tier2"}
            and hit.relation_to_problem in {"exact", "core_subproblem"}
        ):
            qualifying.append({
                "candidate_index": index,
                "signal": str(item["signal"]),
                "venue_tier": hit.venue_tier,
                "relation_to_problem": hit.relation_to_problem,
            })

    verified_breakthrough: list[dict[str, Any]] = []
    for item in qualifying:
        index = int(item["candidate_index"])
        hit, excerpt = candidates[index]
        candidate_text = "\n".join((hit.title, hit.abstract, excerpt or ""))
        if _signal_supported_by_text(str(item["signal"]), candidate_text):
            verified_breakthrough.append(item)

    level = proposed
    applied_rules: list[str] = []
    if proposed >= 3 and any(
        item["relation_to_problem"] == "exact" for item in verified_breakthrough
    ):
        level = max(level, 4)
        applied_rules.append("documented_task_breakthrough_floor_4")

    evidence_text = "\n".join(
        "\n".join((hit.title, hit.abstract, excerpt or ""))
        for index, (hit, excerpt) in enumerate(candidates)
        if (
            hit.venue_tier in {"tier1", "tier2"}
            and hit.relation_to_problem in {"exact", "core_subproblem"}
        )
    )
    operational_route = bool(
        scope == "full_named_scope"
        and _has_nearby_comparison(evidence_text, _OPERATIONAL_PATTERN)
    )
    expert_route = bool(
        scope == "full_named_scope"
        and independent
        and _is_explicit_expert_level_goal(problem_name)
        and _has_nearby_comparison(evidence_text, _EXPERT_PATTERN)
    )
    ceiling_route = bool(
        proposed == 5
        and scope == "full_named_scope"
        and not named_limitation
        and any(
            item["signal"] == "experimental_ceiling"
            for item in verified_breakthrough
        )
    )
    definitive_route = operational_route or expert_route or ceiling_route
    if definitive_route:
        level = 5
        if operational_route:
            applied_rules.append("text_verified_operational_route_5")
        elif expert_route:
            applied_rules.append("named_expert_goal_with_direct_comparison_route_5")
        else:
            applied_rules.append("model_level_5_with_experimental_ceiling_route_5")
    elif level == 5:
        level = 4
        applied_rules.append("unverified_level_5_demoted_to_4")

    has_exact_candidate = any(
        hit.relation_to_problem == "exact" for hit in hits
    )
    objective_historical_cap = bool(
        not has_exact_candidate
        and _is_broad_historical_or_causal_problem(problem_name)
    )
    if objective_historical_cap:
        level = min(level, 2)
        applied_rules.append("objective_historical_or_causal_enabling_cap_2")
    elif (
        hard_cap in {"generic_scope_mismatch", "historical_enabling_only"}
        and not has_exact_candidate
    ):
        level = min(level, 2)
        applied_rules.append(f"{hard_cap}_cap_2")
    elif hits and all(
        hit.venue_tier == "other" for hit in hits
    ):
        level = min(level, 2)
        applied_rules.append("objective_all_other_cap_2")
    elif hits and all(
        hit.venue_tier == "tier2" for hit in hits
    ) and not verified_breakthrough:
        level = min(level, 2)
        applied_rules.append("objective_tier2_only_without_verified_breakthrough_cap_2")

    # Level 4 denotes major progress on the stated task, not only on adjacent
    # ingredients.  A frozen candidate set containing no paper classified as
    # directly addressing the problem therefore cannot cross the 3/4 boundary,
    # regardless of small model-to-model variation in the provisional level.
    if not has_exact_candidate and level > 3:
        level = 3
        applied_rules.append("objective_no_exact_candidate_cap_3")

    level = max(1, min(5, level))
    return level, {
        "model_proposed_level": proposed,
        "final_level": level,
        "scope_coverage": scope,
        "independent_validation": independent,
        "material_named_scope_limitation": named_limitation,
        "hard_cap": hard_cap,
        "qualifying_breakthrough_evidence": qualifying,
        "text_verified_breakthrough_evidence": verified_breakthrough,
        "text_verified_operational_comparison": operational_route,
        "text_verified_named_expert_comparison": expert_route,
        "model_level_5_experimental_ceiling": ceiling_route,
        "applied_rules": applied_rules,
    }


# ---------------------------------------------------------------------------
# LLM call
# ---------------------------------------------------------------------------

def _build_user_prompt(
    problem_name: str,
    domain: str,
    candidates: list[tuple[VenueHit, str]],
) -> str:
    if not candidates:
        cand_block = "(no credible AI paper survived the all-venue relevance search)"
    else:
        lines = []
        for i, (h, excerpt) in enumerate(candidates):
            lines.append(
                f"--- Candidate {i} ---\n"
                f"Title: {h.title}\n"
                f"Venue: {h.venue} ({h.year}) — {h.venue_tier}\n"
                f"URL: {h.url}\n"
                f"Citations: {h.cited_by_count}\n"
                f"Relevance screening: {h.relation_to_problem}\n"
                f"Content excerpt:\n{excerpt or h.abstract[:800]}"
            )
        cand_block = "\n\n".join(lines)
    key_paper_instruction = (
        " - For levels 2-5, key_paper_index MUST be the zero-based index of the single most "
        "representative on-topic candidate above. For Level 1, use 0 as a required "
        "placeholder; the evidence harness ignores it.\n"
        if candidates else
        " - No candidate survived the relevance screen: solved_level MUST be 1. "
        "OMIT key_paper_index entirely; the evidence harness supplies the fixed -1 index.\n"
    )
    level_one_instruction = (
        " - Level 1: no credible on-topic AI paper in the all-venue search. If every supplied candidate is "
        "off-topic, use Level 1 and key_paper_index=0 as a placeholder.\n"
        if candidates else
        " - Level 1: no credible on-topic AI paper survived the all-venue search, so use "
        "Level 1 and omit key_paper_index from the JSON.\n"
    )
    return (
        f"Scientific problem: {problem_name}\n"
        f"Domain: {domain or '(unknown)'}\n\n"
        f"Five-level rubric:\n{_RUBRIC_TEXT}\n\n"
        f"Candidate published AI papers from Tier1/Tier2 and other venues (pre-filtered to confirm "
        f"they use AI/ML as their primary method — but topical relevance to the "
        f"queried problem is YOUR job to assess from the title + excerpt):\n\n"
        f"{cand_block}\n\n"
        "Decide the solved_level (1-5) and explain. Apply these rules strictly:\n"
        " - STRUCTURED EVIDENCE CONTRACT: solved_level is your provisional rubric choice. "
        "Also classify scope_coverage as none, narrow_ingredient, core_subproblem, or "
        "full_named_scope. independent_validation is true only when the supplied content "
        "shows validation on multiple independent datasets, cohorts, field settings, "
        "experiments, or an equivalent genuinely independent test. "
        "material_named_scope_limitation is true only for a major limitation inside the "
        "problem's explicitly named input, population, output, or horizon; deployment, "
        "regulation, or unstated modalities do not count. List every demonstrated "
        "breakthrough_evidence item using its candidate_index and one of the schema signals; "
        "use an empty list if none is demonstrated. hard_cap must be one of: none, "
        "tier2_only, all_other, generic_scope_mismatch, historical_enabling_only. "
        "Do not declare tier2_only when any retained Tier1 evidence exists or when a Tier2 "
        "paper itself demonstrates a task-level breakthrough. The evidence harness applies "
        "these objective fields deterministically, so they must agree with the reasoning.\n"
        " - First, IGNORE any candidate whose stated method does not actually "
        "address the queried problem (e.g. an AI paper on melanoma when the "
        "problem is lung cancer). Do not let off-topic candidates inflate the level.\n"
        " - Treat the stated scope literally. Do not expand an 'including' clause "
        "to every conceivable case beyond the named task and examples. The relevance "
        "screening label is a useful prior, but verify it against the title and excerpt.\n"
        " - HARD CAPS (apply before choosing a level): after ignoring off-topic papers, "
        "apply the Tier2 cap only if EVERY retained on-topic candidate, without exception, "
        "is tier2 and none demonstrates a Level 4/5 task outcome; then the maximum is Level 2. "
        "Do not apply this cap when any Tier1 exact or core_subproblem candidate remains. If every "
        "Tier1 candidate covers only a generic method but misses a critical named domain, "
        "population, or constraint in the problem, the maximum is also Level 2. Do not "
        "override these caps merely by calling generic work 'top-venue progress'.\n"
        " - OTHER-VENUE CAP: if every retained candidate has venue_tier=other, "
        "the maximum is Level 2. Such papers can establish an initial attempt and "
        "therefore distinguish Level 2 from Level 1, but cannot establish active "
        "top-venue progress.\n"
        " - Level 5: requires top-venue evidence that the FULL STATED TASK is "
        "decisively solved at human-expert, experimental-ceiling, or otherwise "
        "definitive performance across its stated scope. A landmark exact-task result "
        "plus corroborating top-venue evidence can qualify. A top clinical/domain "
        "venue can qualify; do not impose a fixed citation threshold on recent work. "
        "Human-expert performance, experimental-ceiling performance, and becoming the "
        "definitive field benchmark are alternative routes to Level 5, not cumulative "
        "requirements. If exact evidence directly covers the named scope and establishes "
        "one of those routes, use Level 5 unless the evidence shows a major NAMED part of "
        "the task remains unsolved. Complementary papers may establish different named "
        "parts; they need not be one unified system. "
        "The route must be demonstrated by the supplied title plus content excerpt: do not "
        "infer definitive-benchmark status from venue prestige, citation count, a relevance "
        "label, or your outside knowledge. A self-reported improvement over prior specialized tools "
        "alone is a Level-4 breakthrough; direct evidence of outperforming the leading operational "
        "system across the full named task and horizon is the Level-5 benchmark route. If the "
        "supplied content does not verify a critical named input "
        "modality, population, or output scope, Level 5 is unavailable. "
        "Do not downgrade solely because of routine edge cases, absent regulatory approval, "
        "lack of universal deployment, or hypothetical scope not stated in the task.\n"
        " - NAMED-SCOPE INVARIANT: judge only the capability and scope stated in the problem. "
        "Do not invent an extra requirement such as prospective deployment, regulatory approval, "
        "every possible output variable, every recording modality, or every downstream outcome. "
        "For a stated diagnostic classification task, exact evidence of specialist-level performance "
        "on independent validation datasets satisfies the Level-5 expert-performance route even if "
        "prospective clinical deployment remains. For a stated forecasting task, exact evidence of "
        "outperforming the leading operational baseline across the named global horizon satisfies the "
        "Level-5 definitive-performance route. This is the explicit exception to the general warning "
        "about self-reported improvement over a specialized tool: the leading operational system is the "
        "task benchmark, not merely a specialized prior tool. Limitations outside the named scope do not negate it.\n"
        " - Level 4: use for a clear task-level top-venue breakthrough on the full "
        "problem or an essential core subproblem when material scope or robustness "
        "limitations remain. A single landmark paper can be sufficient for Level 4 "
        "when its evidence demonstrates a field-changing task result such as expert-level "
        "performance, production accomplishment, a previously unattainable result, or an "
        "experimentally validated discovery; multiple papers are not required.\n"
        "Explicit wording that the broad scientific problem remains unsolved does not by itself "
        "bar Level 4. Exact Tier1 evidence that beats human experts or prior methods across a "
        "named cross-domain or cross-family scope is major progress even when important "
        "limitations correctly prevent Level 5.\n"
        "A generalizable quantitative indicator validated across multiple distinct states, cohorts, "
        "or independent datasets is a Level-4 task-level advance when the stated problem asks for "
        "generalizable measurement, even if accuracy is imperfect or not every possible modality was tested.\n"
        "Level 4 does NOT require one singular definitive benchmark or the absence of competing methods; "
        "those are Level-5 considerations. A top-venue system that enables a previously impractical "
        "atlas-scale, production-scale, or broad multi-study integration or transfer task is major progress "
        "even when later methods have trade-offs or improve individual benchmarks.\n"
        " - Level 3: credible top-venue progress exists, but there is no clear "
        "field-changing task-level result; popularity, citation count, adoption, scale, or the existence of multiple tools alone "
        "is not a Level-4 breakthrough. The existence of competing methods does not force Level 3: "
        "use Level 4 when at least one supplied top-venue method clearly enables the named task at "
        "atlas, production, broad cross-study, or equivalent task-changing scope. Use Level 3 when "
        "the supplied results are incremental benchmark improvements and no method demonstrates a "
        "Level-4 task outcome. The statement that no method dominates is not, by itself, a reason "
        "to downgrade an otherwise documented Level-4 task outcome.\n"
        " - Level 2: only Tier2 evidence without a task-level breakthrough, or the "
        "Tier1 evidence covers only a generic method while missing a critical named domain "
        "or population in the problem. Tier2-only evaluation or benchmark papers that "
        "measure a phenomenon but do not introduce a reliable solution remain Level 2.\n"
        "For a broad historical-origin or causal-identification question, AI tools that only simulate, "
        "screen, or explore narrow ingredients without inferring the requested pathway or causal answer "
        "are enabling initial attempts capped at Level 2, even when the tool paper appears in a Tier1 venue.\n"
        f"{level_one_instruction}"
        f"{key_paper_instruction}"
        " - confidence ∈ [0,1]: lower it when full-text excerpts were not available "
        "(only abstract present), or when off-topic candidates dominated the pool."
    )


def _llm_assess(
    problem_name: str,
    domain: str,
    candidates: list[tuple[VenueHit, str]],
    settings: ApiSettings,
) -> dict[str, Any] | None:
    if not settings.openrouter_api_key:
        return None
    output_keys = (
        "solved_level (int 1-5), key_paper_index (integer), scope_coverage "
        "(enum string), independent_validation (boolean), "
        "material_named_scope_limitation (boolean), breakthrough_evidence "
        "(array of candidate_index/signal objects), hard_cap (enum string), "
        "reasoning (string), missing_evidence (string array), confidence (number 0-1)"
        if candidates else
        "solved_level (the integer 1), reasoning (string), missing_evidence "
        "(string array), confidence (number 0-1); do NOT output key_paper_index"
    )
    response_schema = _assess_schema(len(candidates)) if candidates else _NO_CANDIDATE_ASSESS_SCHEMA
    system_prompt = (
        "You are a strict scientific reviewer. Given a problem and Tier1/Tier2 "
        "venue AI papers, output a JSON assessment of how thoroughly AI has "
        "solved the problem, following the 5-level rubric exactly. Be conservative: "
        "do not award levels 4-5 unless the paper evidence clearly supports them."
        "\n\nOUTPUT FORMAT — CRITICAL:"
        "\n  * Reply with ONE JSON object and NOTHING ELSE."
        "\n  * Do NOT include any prose, analysis, headings, or markdown before "
        "or after the JSON."
        "\n  * Do NOT wrap the JSON in ``` code fences."
        f"\n  * The JSON must contain exactly these keys: {output_keys}."
        "\n  * Put all your reasoning into the `reasoning` string field — do not "
        "write reasoning outside the JSON."
    )
    payload = {
        "model": settings.openrouter_review_model or settings.openrouter_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": _build_user_prompt(problem_name, domain, candidates)},
        ],
        "temperature": 0.0,
        "max_tokens": settings.judge_max_tokens,
        "response_format": {"type": "json_schema", "json_schema": response_schema},
        "stream": False,
    }
    if settings.solved_seed > 0:
        payload["seed"] = int(settings.solved_seed)
    if not settings.judge_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    elif settings.judge_thinking_budget > 0:
        payload["thinking_token_budget"] = int(settings.judge_thinking_budget)
    headers = {
        "Authorization": f"Bearer {settings.openrouter_api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": settings.user_agent,
    }
    def _do_call() -> dict[str, Any] | None:
        started = time.monotonic()
        try:
            raw = http_post_json(
                settings.openrouter_endpoint, payload, headers=headers,
                timeout=settings.llm_timeout_seconds,
            )
        except Exception:
            record_llm_call(
                stage="assessor",
                latency_seconds=time.monotonic() - started,
                success=False,
            )
            raise
        if not raw:
            logger.warning("assessor: HTTP returned empty body (timeout or relay drop)")
            raise json.JSONDecodeError("empty body", "", 0)
        try:
            resp = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning(
                "assessor: non-JSON HTTP body  raw[:300]=%r",
                (raw[:300] if isinstance(raw, (bytes, str)) else str(raw)[:300]),
            )
            raise
        returned_model = str(resp.get("model") or "").strip()
        requested_model = settings.openrouter_review_model or settings.openrouter_model
        record_llm_call(
            stage="assessor",
            returned_model=returned_model,
            usage=resp.get("usage") if isinstance(resp.get("usage"), dict) else {},
            latency_seconds=time.monotonic() - started,
        )
        if returned_model != requested_model:
            raise ValueError(
                f"LLM API returned model {returned_model!r} for requested {requested_model!r}"
            )
        choices = resp.get("choices") or []
        if not choices:
            logger.warning("assessor: empty choices  resp[:400]=%r", str(resp)[:400])
            raise LLMOutputSchemaError("assessor response has no choices")
        msg = choices[0].get("message") or {}
        content = msg.get("content") or ""
        finish_reason = choices[0].get("finish_reason")
        if not content:
            logger.warning(
                "assessor: empty content  finish_reason=%s  usage=%r",
                finish_reason, resp.get("usage"),
            )
            raise LLMOutputSchemaError(
                f"assessor response content is empty (finish_reason={finish_reason})"
            )
        if isinstance(content, str):
            # Try strict parse first (incl. fence stripping); if that fails
            # the model probably emitted prose + JSON — try to recover.
            stripped = strip_markdown_fence(content)
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                recovered = extract_trailing_json(content)
                if recovered is None:
                    logger.warning(
                        "assessor: content not parseable as JSON  "
                        "finish_reason=%s  len=%d  content[:600]=%r",
                        finish_reason, len(content), content[:600],
                    )
                    raise
                logger.info(
                    "assessor: recovered JSON from mixed-prose response "
                    "(content len=%d)", len(content),
                )
                parsed = json.loads(recovered)
            content = parsed
        if not isinstance(content, dict):
            raise LLMOutputSchemaError("assessor response must be a JSON object")
        level = content.get("solved_level")
        if type(level) is not int or not 1 <= level <= 5:
            raise LLMOutputSchemaError("assessor solved_level must be an integer from 1 to 5")
        if not candidates:
            if level != 1:
                raise LLMOutputSchemaError(
                    "no-candidate assessor response must use solved_level=1"
                )
            if "key_paper_index" in content:
                raise LLMOutputSchemaError(
                    "no-candidate assessor response must omit key_paper_index"
                )
            key_url = ""
        else:
            key_index = content.get("key_paper_index")
            if type(key_index) is not int:
                raise LLMOutputSchemaError("assessor key_paper_index must be an integer")
            if level == 1:
                if key_index != 0:
                    raise LLMOutputSchemaError(
                        "Level 1 assessor response must use placeholder key_paper_index=0"
                    )
                key_url = ""
            elif key_index < 0 or key_index >= len(candidates):
                raise LLMOutputSchemaError(
                    "assessor key_paper_index is outside the retained candidates"
                )
            else:
                key_url = candidates[key_index][0].url
            _validate_structured_evidence(content, len(candidates))
        normalized = dict(content)
        normalized.pop("key_paper_index", None)
        normalized["key_paper_url"] = key_url
        return normalized
    # Bounded transient retries; exhaustion propagates to the fail-closed run.
    return call_with_retry(
        _do_call,
        label=f"5-level assessor [{problem_name[:40]}]",
        subfield=problem_name[:80],
        max_retries=settings.retries,
    )


# ---------------------------------------------------------------------------
# Rule-based fallback
# ---------------------------------------------------------------------------

def _rule_based_level(hits: list[VenueHit]) -> tuple[int, str]:
    tier1 = [h for h in hits if h.venue_tier == "tier1"]
    tier2 = [h for h in hits if h.venue_tier == "tier2"]
    other = [h for h in hits if h.venue_tier == "other"]
    if tier1:
        top = max(h.cited_by_count for h in tier1)
        if top >= 500:
            return 4, f"rule-based: tier1 hit with {top} citations"
        return 3, f"rule-based: tier1 hit ({top} cites), no full-text evidence"
    if tier2:
        return 2, f"rule-based: only tier2 hits ({len(tier2)} papers)"
    if other:
        return 2, f"rule-based: initial AI evidence in other venues ({len(other)} papers)"
    return 1, "rule-based: no credible AI papers found"


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def assess_problem(
    *,
    cluster_rank: int,
    canonical_problem: str,
    domain: str,
    hits: list[VenueHit],
    excerpts: dict[str, str],     # source_id -> fulltext excerpt
    settings: ApiSettings,
    use_llm: bool = True,
    source_run_id: str = "",
    item_id: str = "",
    topic_id: str = "",
    runtime_metrics: dict[str, Any] | None = None,
) -> SolvedAssessment:
    """Run the assessment for a single cluster."""
    tier1_hits = [h for h in hits if h.venue_tier == "tier1"]
    tier2_hits = [h for h in hits if h.venue_tier == "tier2"]
    other_hits = [h for h in hits if h.venue_tier == "other"]
    candidates: list[tuple[VenueHit, str]] = [
        (h, excerpts.get(h.evidence_key()) or excerpts.get(h.url) or "")
        for h in hits
    ]

    llm_result: dict[str, Any] | None = None
    if use_llm:
        # use_llm=True is the contract that the caller wants a real LLM verdict.
        # If the key is missing or _llm_assess returns None (non-transient
        # parse failure, schema mismatch), raise — never silently degrade to
        # _rule_based_level. The pipeline-level handler marks the cluster as
        # failed instead of polluting jsonl with low-confidence placeholders.
        if not settings.openrouter_api_key:
            raise RuntimeError(
                "assess_problem(use_llm=True) but AIPROBLEM_OPENROUTER_API_KEY is not set; "
                "pass --no-llm to opt out explicitly."
            )
        llm_result = _llm_assess(canonical_problem, domain, candidates, settings)
        if llm_result is None:
            raise RuntimeError(
                f"LLM assessment returned None for {canonical_problem[:80]!r} "
                "(non-transient parse failure or schema mismatch). "
                "This cluster will be marked failed; investigate the prompt / model output."
            )

    if llm_result:
        level, adjudication = _adjudicate_structured_level(
            llm_result, candidates, canonical_problem,
        )
        reasoning = str(llm_result.get("reasoning") or "")
        key_url = str(llm_result.get("key_paper_url") or "")
        missing = list(llm_result.get("missing_evidence") or [])
        confidence = float(llm_result.get("confidence") or 0.0)
        candidate_urls = {h.url.rstrip("/") for h in hits if h.url}
        normalized_key_url = key_url.rstrip("/")
        if level == 1 and key_url:
            raise EvidenceContractError(
                "Level 1 assessment must not provide a key_paper_url"
            )
        if level >= 2 and normalized_key_url not in candidate_urls:
            raise EvidenceContractError(
                f"Level {level} key_paper_url is not a retained candidate URL"
            )
    else:
        # Explicit --no-llm path: caller opted in to rule-based assessment.
        level, reasoning = _rule_based_level(hits)
        # Pick the best-cited Tier1, else Tier2, else "" as key paper.
        key_url = ""
        if tier1_hits:
            key_url = max(tier1_hits, key=lambda h: h.cited_by_count).url
        elif tier2_hits:
            key_url = max(tier2_hits, key=lambda h: h.cited_by_count).url
        missing = [] if hits else ["no candidate AI papers were retrievable"]
        confidence = 0.4 if hits else 0.2
        adjudication = {
            "model_proposed_level": None,
            "final_level": level,
            "rule": "explicit_no_llm_rule_based",
        }

    return SolvedAssessment(
        cluster_rank=cluster_rank,
        canonical_problem=canonical_problem,
        domain=domain,
        solved_level=level,
        solved_label=RUBRIC_LABELS[level],
        tier1_hits=[h.to_dict() for h in tier1_hits],
        tier2_hits=[h.to_dict() for h in tier2_hits],
        other_hits=[h.to_dict() for h in other_hits],
        key_paper_url=key_url,
        reasoning=reasoning,
        missing_evidence=missing,
        confidence=confidence,
        assessed_at=datetime.now(timezone.utc).isoformat(),
        source_run_id=source_run_id,
        item_id=item_id,
        topic_id=topic_id,
        runtime_metrics=dict(runtime_metrics or {}),
        adjudication=adjudication,
    )
