"""Problem ranker for Agent 3.

Sorts JudgeResult-annotated problems by class → total score → confidence,
and returns an ordered list of (EvidenceDossier, JudgeResult) pairs.
"""
from __future__ import annotations

from ..shared.models import EvidenceDossier, JudgeResult


def _total_score(judge: JudgeResult) -> int:
    return (
        judge.search_space_score
        + judge.objective_clarity_score
        + judge.data_or_simulator_score
        + judge.evidence_quality_score
        + judge.incumbent_bottleneck_score
    )


_CLASS_ORDER = {"A": 4, "B": 3, "C": 2, "D": 1}


def rank_problems(
    pairs: list[tuple[EvidenceDossier, JudgeResult]],
) -> list[tuple[int, EvidenceDossier, JudgeResult]]:
    """Return (rank_index, dossier, judge) triples sorted by quality descending.

    Ranking key (descending): overall_class → total_score → confidence
    """
    # Establish a deterministic identity order first; Python's stable sort
    # preserves it when all score/rank keys tie.  This prevents concurrent
    # checkpoint completion order from changing final ranks across resumes.
    identity_sorted = sorted(
        pairs,
        key=lambda item: (
            item[0].item_id,
            item[0].domain.casefold(),
            item[0].problem_name.casefold(),
        ),
    )
    sorted_pairs = sorted(
        identity_sorted,
        key=lambda item: (
            _CLASS_ORDER.get(item[1].overall_class, 0),
            _total_score(item[1]),
            item[1].confidence,
        ),
        reverse=True,
    )
    return [(rank, dossier, judge) for rank, (dossier, judge) in enumerate(sorted_pairs, start=1)]
