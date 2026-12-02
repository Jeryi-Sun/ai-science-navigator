"""Targeted query expansion for Agent 2.

For each candidate problem, generates three groups of focused search
queries — one group per Hassabis criterion — so that downstream retrieval
is directed at exactly the evidence that the Judge needs.
"""
from __future__ import annotations

from ..shared.models import CandidateProblem


# ---------------------------------------------------------------------------
# Query templates – each group is oriented at a single Hassabis criterion.
# ---------------------------------------------------------------------------

_SEARCH_SPACE_PATTERNS = [
    '"{problem}" search space combinatorial complexity',
    '"{problem}" exponential design space',
    '"{problem}" high-dimensional optimization state space',
    '"{problem}" why brute force fails intractable',
    '"{problem}" parameter space size dimensionality',
]

_OBJECTIVE_PATTERNS = [
    '"{problem}" evaluation metric benchmark leaderboard',
    '"{problem}" success criterion measurable quantitative',
    '"{problem}" performance metric score',
    '"{problem}" benchmark dataset evaluation protocol',
    '"{problem}" objective function loss criterion',
]

_DATA_PATTERNS = [
    '"{problem}" public dataset open benchmark',
    '"{problem}" simulator environment training data',
    '"{problem}" open-source dataset huggingface',
    '"{problem}" site:paperswithcode.com',
    '"{problem}" large-scale dataset corpus repository',
]


def _fill(patterns: list[str], problem: str) -> list[str]:
    return [p.format(problem=problem) for p in patterns]


class QuerySet:
    """Three groups of queries for a single candidate problem."""

    def __init__(self, problem_name: str, search_space: list[str], objective: list[str], data: list[str]) -> None:
        self.problem_name = problem_name
        self.search_space = search_space
        self.objective = objective
        self.data = data

    def all_queries(self) -> list[tuple[str, str]]:
        """Return (criterion_label, query) pairs."""
        pairs: list[tuple[str, str]] = []
        for q in self.search_space:
            pairs.append(("search_space", q))
        for q in self.objective:
            pairs.append(("objective", q))
        for q in self.data:
            pairs.append(("data", q))
        return pairs


def expand_queries(candidate: CandidateProblem, max_per_criterion: int = 3) -> QuerySet:
    """Generate targeted search queries for a single candidate problem."""
    name = candidate.candidate_problem
    return QuerySet(
        problem_name=name,
        search_space=_fill(_SEARCH_SPACE_PATTERNS[:max_per_criterion], name),
        objective=_fill(_OBJECTIVE_PATTERNS[:max_per_criterion], name),
        data=_fill(_DATA_PATTERNS[:max_per_criterion], name),
    )
