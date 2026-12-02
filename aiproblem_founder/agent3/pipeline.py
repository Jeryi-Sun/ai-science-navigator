"""End-to-end pipeline for Agent 3 (Scoring & Ranking).

Reads EvidenceDossier records from Agent 2 (in-memory or from JSONL),
scores each dossier, ranks results, generates Research Question Cards
for A/B problems, and exports review-ready artifacts.
"""
from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..shared.models import EvidenceDossier, JudgeResult, RankedProblem, dataclass_to_dict
from ..shared.settings import ApiSettings
from ..shared.storage import write_csv, write_jsonl
from .card_generator import ResearchQuestionCard, generate_card
from .ranker import rank_problems
from .scorer import score_dossier

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# CSV export field list (for human review)
# ---------------------------------------------------------------------------

_REVIEW_CSV_FIELDNAMES = [
    "run_id", "rank", "item_id", "judge_provider", "judge_model",
    "domain", "topic_id", "problem_name",
    "overall_class", "total_score", "confidence",
    "search_space_score", "objective_clarity_score",
    "data_or_simulator_score", "incumbent_bottleneck_score",
    "evidence_quality_score", "ai_advance_mode",
    "reasoning", "missing_evidence", "recommended_next_step",
    "problem_description", "search_space_evidence",
    "objective_function_evidence", "data_or_simulator_evidence",
    "existing_ai_attempts", "current_bottlenecks", "validation_path",
    "references",
    # human review fields (left blank)
    "human_label", "agreement", "corrections", "evidence_errors", "final_notes",
]


@dataclass
class ScoringOptions:
    env_file: str | None = None
    output_csv: str | None = None
    output_jsonl: str | None = None
    cards_dir: str | None = None
    allow_partial: bool = False


def _make_run_id() -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{ts}-{uuid.uuid4().hex[:8]}"


def _load_dossiers_from_jsonl(path: str | Path) -> list[EvidenceDossier]:
    dossiers: list[EvidenceDossier] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            dossiers.append(_dossier_from_dict(data))
    return dossiers


def _dossier_from_dict(data: dict[str, Any]) -> EvidenceDossier:
    r5_web = data.get("_r5_web_evidence") or {}
    return EvidenceDossier(
        problem_name=data.get("problem_name", ""),
        domain=data.get("domain", ""),
        problem_description=data.get("problem_description", ""),
        search_space_evidence=data.get("search_space_evidence", ""),
        objective_function_evidence=data.get("objective_function_evidence", ""),
        data_or_simulator_evidence=data.get("data_or_simulator_evidence", ""),
        existing_ai_attempts=data.get("existing_ai_attempts", ""),
        current_bottlenecks=data.get("current_bottlenecks", ""),
        validation_path=data.get("validation_path", ""),
        missing_evidence=data.get("missing_evidence", []),
        references=data.get("references", []),
        search_trace=data.get("search_trace", []),
        topic_id=data.get("topic_id", ""),
        item_id=data.get("item_id", "") or r5_web.get("item_id", ""),
    )


def _total_score(judge: JudgeResult) -> int:
    return (
        judge.search_space_score
        + judge.objective_clarity_score
        + judge.data_or_simulator_score
        + judge.evidence_quality_score
        + judge.incumbent_bottleneck_score
    )


def run_pipeline(
    dossiers: list[EvidenceDossier] | None = None,
    input_jsonl: str | None = None,
    options: ScoringOptions | None = None,
) -> tuple[list[tuple[int, EvidenceDossier, JudgeResult]], list[ResearchQuestionCard]]:
    """Run Agent 3 on a list of EvidenceDossiers.

    Returns
    -------
    ranked_triples:
        List of (rank, dossier, judge) sorted best-first.
    cards:
        ResearchQuestionCard for each A/B-class problem.
    """
    opts = options or ScoringOptions()
    settings = ApiSettings.from_env(env_file=opts.env_file)
    run_id = _make_run_id()
    run_dir = Path("runs") / "agent3" / run_id

    if dossiers is None:
        if input_jsonl is None:
            raise ValueError("Either 'dossiers' or 'input_jsonl' must be provided.")
        dossiers = _load_dossiers_from_jsonl(input_jsonl)

    # Score — LLM judge failures raise instead of silently falling back to
    # the rule-based judge (see scorer.score_dossier docstring). We catch
    # here so one bad dossier doesn't kill the whole batch, but the skipped
    # dossier is logged + counted so a quiet degradation can't sneak through.
    pairs: list[tuple[EvidenceDossier, JudgeResult]] = []
    skipped_judge: list[tuple[str, str]] = []  # (problem_name, error_msg)
    for dossier in dossiers:
        try:
            judge = score_dossier(dossier, settings)
        except Exception as exc:
            logger.warning(
                "score_dossier failed for %r: %s — skipping",
                dossier.problem_name[:80], exc,
            )
            skipped_judge.append((dossier.problem_name, str(exc)[:200]))
            continue
        pairs.append((dossier, judge))
    if skipped_judge:
        logger.warning(
            "agent3 skipped %d / %d dossiers due to scorer failures",
            len(skipped_judge), len(dossiers),
        )
        if not opts.allow_partial:
            samples = "; ".join(
                f"{name[:80]!r}: {error}" for name, error in skipped_judge[:3]
            )
            raise RuntimeError(
                "Agent3 scoring failed for "
                f"{len(skipped_judge)} / {len(dossiers)} dossiers; "
                "rerun after fixing the provider response or pass "
                f"--allow-partial explicitly. Examples: {samples}"
            )

    # Rank
    ranked_triples = rank_problems(pairs)

    # Generate cards
    cards: list[ResearchQuestionCard] = []
    for rank, dossier, judge in ranked_triples:
        card = generate_card(rank, dossier, judge)
        if card is not None:
            cards.append(card)

    # ---- Export CSV review queue ----
    csv_rows = [
        {
            "run_id": run_id,
            "rank": rank,
            "item_id": dossier.item_id,
            "judge_provider": settings.judge_provider,
            "judge_model": (
                settings.openrouter_model if settings.judge_provider == "openrouter" else "rules"
            ),
            "domain": dossier.domain,
            "topic_id": dossier.topic_id,
            "problem_name": dossier.problem_name,
            "overall_class": judge.overall_class,
            "total_score": _total_score(judge),
            "confidence": judge.confidence,
            "search_space_score": judge.search_space_score,
            "objective_clarity_score": judge.objective_clarity_score,
            "data_or_simulator_score": judge.data_or_simulator_score,
            "incumbent_bottleneck_score": judge.incumbent_bottleneck_score,
            "evidence_quality_score": judge.evidence_quality_score,
            "ai_advance_mode": judge.ai_advance_mode,
            "reasoning": judge.reasoning,
            "missing_evidence": judge.missing_evidence,
            "recommended_next_step": judge.recommended_next_step,
            "problem_description": dossier.problem_description,
            "search_space_evidence": dossier.search_space_evidence,
            "objective_function_evidence": dossier.objective_function_evidence,
            "data_or_simulator_evidence": dossier.data_or_simulator_evidence,
            "existing_ai_attempts": dossier.existing_ai_attempts,
            "current_bottlenecks": dossier.current_bottlenecks,
            "validation_path": dossier.validation_path,
            "references": dossier.references,
            "human_label": "",
            "agreement": "",
            "corrections": "",
            "evidence_errors": "",
            "final_notes": "",
        }
        for rank, dossier, judge in ranked_triples
    ]

    csv_out = Path(opts.output_csv) if opts.output_csv else run_dir / "ranked.csv"
    jsonl_out = Path(opts.output_jsonl) if opts.output_jsonl else run_dir / "ranked.jsonl"
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(csv_out, csv_rows, fieldnames=_REVIEW_CSV_FIELDNAMES)
    write_jsonl(jsonl_out, csv_rows)

    cards_path = Path(opts.cards_dir) if opts.cards_dir else run_dir / "cards"
    cards_path.mkdir(parents=True, exist_ok=True)
    for card in cards:
        card_file = cards_path / f"rank{card.rank:03d}_{card.card_id}.json"
        card_file.write_text(
            json.dumps(card.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    return ranked_triples, cards
