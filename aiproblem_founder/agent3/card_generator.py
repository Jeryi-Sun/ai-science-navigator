"""Research Question Card generator for Agent 3.

For each A/B-class problem, produces a structured card that researchers
can use directly as a starting point for writing a research proposal.
D-class problems are skipped (only the score record is kept).
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from ..shared.models import EvidenceDossier, JudgeResult
from ..shared.text import shorten


@dataclass
class HassabisAssessment:
    score: int
    summary: str
    key_evidence: str
    metric_name: str = ""
    benchmark_name: str = ""
    resource_name: str = ""
    resource_url: str = ""


@dataclass
class ResearchQuestionCard:
    card_id: str
    overall_class: str
    rank: int
    scientific_question: str
    domain: str
    background: str
    why_it_matters: str
    search_space: HassabisAssessment
    objective_function: HassabisAssessment
    data_or_simulator: HassabisAssessment
    existing_ai_attempts: str
    current_bottleneck: str
    recommended_approach: str
    missing_evidence: list[str] = field(default_factory=list)
    supporting_references: list[dict[str, Any]] = field(default_factory=list)
    # Incumbent-method bottleneck (1-5): "is AI needed", not just "can AI
    # enter" — see scorer._overall_class. Defaults keep old cards loadable.
    incumbent_bottleneck_score: int = 0
    # Expected mode of AI advance: acceleration / accuracy_or_scale_jump /
    # novel_solutions / incremental / unclear.
    ai_advance_mode: str = ""
    generated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"))

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict
        return asdict(self)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_scientific_question(dossier: EvidenceDossier) -> str:
    """Derive a research-question framing from the dossier."""
    name = dossier.problem_name
    desc = shorten(dossier.problem_description, 120)
    # Try to form a "How / Why / Can AI…" style question
    if dossier.objective_function_evidence:
        metric_hint = ""
        for kw in ["predict", "optimize", "classify", "design", "discover", "control"]:
            if kw in dossier.objective_function_evidence.lower():
                metric_hint = kw
                break
        if metric_hint:
            return f"Can AI {metric_hint} {name} more effectively than current methods?"
    return f"How can AI methods advance progress on: {name}?"


def _recommended_approach(dossier: EvidenceDossier, judge: JudgeResult) -> str:
    parts = []
    if judge.search_space_score >= 4:
        parts.append("leverage the large combinatorial space through learned search or generative models")
    if judge.objective_clarity_score >= 4:
        parts.append("optimise directly against the available benchmark metric")
    if judge.data_or_simulator_score >= 4:
        parts.append("train on the existing public dataset or simulator with RL / supervised learning")
    if judge.incumbent_bottleneck_score >= 4:
        parts.append("target the quantified speed/cost/accuracy/scale wall of the incumbent non-AI method")
    if parts:
        return "Recommended direction: " + "; ".join(parts) + "."
    return judge.recommended_next_step or "Collect more evidence before committing to a direction."


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def generate_card(rank: int, dossier: EvidenceDossier, judge: JudgeResult) -> ResearchQuestionCard | None:
    """Generate a card for A/B problems; return None for C/D."""
    if judge.overall_class not in {"A", "B"}:
        return None

    real_missing = [m for m in dossier.missing_evidence if not m.startswith("CONFLICTING:")]

    refs = [
        {"title": r.get("title", ""), "url": r.get("url", ""), "relevance": r.get("relevance", "")}
        for r in dossier.references[:8]
    ]

    return ResearchQuestionCard(
        card_id=uuid.uuid4().hex[:12],
        overall_class=judge.overall_class,
        rank=rank,
        scientific_question=_make_scientific_question(dossier),
        domain=dossier.domain,
        background=shorten(dossier.problem_description, 300),
        why_it_matters=shorten(dossier.existing_ai_attempts, 240),
        search_space=HassabisAssessment(
            score=judge.search_space_score,
            summary=shorten(dossier.search_space_evidence, 160) or "Not described.",
            key_evidence=shorten(dossier.search_space_evidence, 240),
        ),
        objective_function=HassabisAssessment(
            score=judge.objective_clarity_score,
            summary=shorten(dossier.objective_function_evidence, 160) or "Not described.",
            key_evidence=shorten(dossier.objective_function_evidence, 240),
        ),
        data_or_simulator=HassabisAssessment(
            score=judge.data_or_simulator_score,
            summary=shorten(dossier.data_or_simulator_evidence, 160) or "Not described.",
            key_evidence=shorten(dossier.data_or_simulator_evidence, 240),
        ),
        existing_ai_attempts=shorten(dossier.existing_ai_attempts, 300),
        current_bottleneck=shorten(dossier.current_bottlenecks, 400),
        recommended_approach=_recommended_approach(dossier, judge),
        missing_evidence=real_missing,
        supporting_references=refs,
        incumbent_bottleneck_score=judge.incumbent_bottleneck_score,
        ai_advance_mode=judge.ai_advance_mode,
    )
