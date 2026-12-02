"""Gap-slice logic — the single source of truth for "almost-tractable, not-yet-solved" problems.

A problem is in the gap report when it satisfies only 1-2 of Demis Hassabis's
3 AI-tractability criteria (search_space / objective / data) AND has not yet
been attacked by AI. The *missing* criterion — usually a dataset/benchmark or a
formalized objective — is exactly the gap the community could fill to unlock
AI tractability.

This module operates on plain dicts (joined Agent3 + Solved records), so it has
no dependency on the observatory web app or its sqlite. The gap_agent owns this
logic; the app only renders the agent's pre-generated artifact.

Definitions:
  - A criterion is *satisfied* when its Agent 3 score >= SATISFIED (4 = the
    A-class per-criterion bar). 3 counts as not-satisfied (borderline); <= 2 is
    a clear gap.
  - satisfied_count = # of the three criterion scores >= SATISFIED.
  - Target = satisfied_count in {1, 2} AND all three criteria were scored.
  - solved bucket: solved_level in {1,2} -> "primary" (confirmed not-yet-solved);
    solved_level is None -> "pending" (Solved Agent hasn't run); 3-5 excluded.
"""
from __future__ import annotations

from typing import Any

SATISFIED = 4  # Agent3 score >= 4 == criterion satisfied (matches A-class bar)

# (criterion key, Agent3 score field, Agent3 evidence field)
CRITERIA: list[tuple[str, str, str]] = [
    ("search_space", "search_space_score", "search_space_evidence"),
    ("objective", "objective_clarity_score", "objective_function_evidence"),
    ("data", "data_or_simulator_score", "data_or_simulator_evidence"),
]

# Community "ask" per missing criterion (mirrors agent3 scorer._recommended_next_step).
RECOMMENDATION: dict[str, str] = {
    "data": "Build or release a public dataset / benchmark / simulator — the single biggest unlock for this problem.",
    "objective": "Formalize a computable success metric / leaderboard so AI systems can learn from feedback.",
    "search_space": "Clarify the search space and decision variables. NOTE: if the space isn't large/combinatorial, this may not be an AI-shaped problem.",
}

_CLASS_ORDER = {"A": 0, "B": 1, "C": 2, "D": 3}


def _to_int(v: Any) -> int | None:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def classify(record: dict[str, Any]) -> dict[str, Any] | None:
    """Return gap info for a joined record, or None if not in the 1-2-satisfied band.

    Expects Agent3 score fields (search_space_score / objective_clarity_score /
    data_or_simulator_score). Returns {scores, satisfied, gaps, satisfied_count,
    primary_gap} or None.
    """
    scores = {key: _to_int(record.get(col)) for key, col, _ in CRITERIA}
    if any(scores[k] is None for k in scores):
        return None  # Agent 3 hasn't scored all three criteria
    satisfied = [k for k in scores if scores[k] >= SATISFIED]
    gaps = [k for k in scores if scores[k] < SATISFIED]
    if len(satisfied) not in (1, 2):
        return None
    primary_gap = min(gaps, key=lambda k: scores[k])  # clearest (lowest-scoring) gap
    return {"scores": scores, "satisfied": satisfied, "gaps": gaps,
            "satisfied_count": len(satisfied), "primary_gap": primary_gap}


def bucket(solved_level: int | None) -> str | None:
    """primary = confirmed unsolved (Lv1-2); pending = not assessed; None = excluded (Lv3-5)."""
    lvl = _to_int(solved_level)
    if lvl in (1, 2):
        return "primary"
    if lvl is None:
        return "pending"
    return None


def class_order(overall_class: str | None) -> int:
    return _CLASS_ORDER.get(overall_class or "D", 3)


def group_by_gap(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group rows by their primary missing criterion (for the markdown report)."""
    groups: dict[str, list[dict[str, Any]]] = {"data": [], "objective": [], "search_space": []}
    for g in rows:
        groups.setdefault(g["primary_gap"], []).append(g)
    return groups
