"""Search-query generation for Agent 1.

Produces three sets of queries per domain, one for each paper category:

  A. Highly-cited classics  – broad domain + benchmark/challenge keywords
  B. Recent papers          – same queries, time-filtered by the retriever
  C. Survey / Review papers – survey-oriented keywords

Each query is returned as a (category, query_string) pair so the pipeline
can route each one to the correct retriever method.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..shared.models import DomainConfig
from ..shared.text import normalize_whitespace


# ---------------------------------------------------------------------------
# Query category constants
# ---------------------------------------------------------------------------

CATEGORY_HIGHLY_CITED = "highly_cited"   # A: classic high-impact papers
CATEGORY_RECENT = "recent"               # B: last 1-2 years frontier papers
CATEGORY_SURVEY = "survey"              # C: survey / review / perspective


@dataclass(frozen=True)
class TaggedQuery:
    """A search query annotated with its paper category."""
    category: str    # one of the CATEGORY_* constants above
    query: str


# ---------------------------------------------------------------------------
# Category-specific query suffix templates
# ---------------------------------------------------------------------------

# Category A: broad benchmark / challenge patterns (same as existing patterns)
_CATEGORY_A_PATTERNS: list[str] = [
    "{domain} open problem benchmark",
    "{domain} grand challenge artificial intelligence",
    "{domain} inverse design dataset",
    "{domain} optimization simulator",
    "{domain} prediction task machine learning",
]

# Category B: recent/frontier papers – emphasise "new", "state-of-the-art"
_CATEGORY_B_PATTERNS: list[str] = [
    "{domain} recent advances machine learning",
    "{domain} new benchmark state of the art",
    "{domain} frontier open problem deep learning",
    "{domain} emerging challenge artificial intelligence",
    "{domain} novel approach benchmark dataset",
]

# Category C: surveys and review papers
_CATEGORY_C_PATTERNS: list[str] = [
    "{domain} survey review artificial intelligence",
    "{domain} systematic review open problem",
    "{domain} perspective future research machine learning",
    "{domain} review benchmark dataset challenges",
    "{domain} survey deep learning applications",
]


def _fill_patterns(patterns: list[str], domain_name: str, limit: int | None) -> list[str]:
    queries: list[str] = []
    for pattern in patterns:
        q = normalize_whitespace(pattern.format(domain=domain_name))
        if q not in queries:
            queries.append(q)
        if limit is not None and len(queries) >= limit:
            break
    return queries


def generate_queries(domain: DomainConfig, limit: int | None = None) -> list[str]:
    """Backward-compatible interface: returns plain query strings (category A only).

    Use ``generate_tagged_queries`` for full three-category support.
    """
    # Prefer domain's own query_patterns; fall back to category-A defaults
    patterns = domain.query_patterns if domain.query_patterns else _CATEGORY_A_PATTERNS
    queries: list[str] = []
    for pattern in patterns:
        q = normalize_whitespace(pattern.format(domain=domain.name))
        if q not in queries:
            queries.append(q)
        if limit is not None and len(queries) >= limit:
            break
    return queries


def generate_tagged_queries(
    domain: DomainConfig,
    limit_per_category: int = 3,
) -> list[TaggedQuery]:
    """Return tagged (category, query) pairs for all three paper categories.

    Parameters
    ----------
    domain:
        DomainConfig for the target research domain.
    limit_per_category:
        Maximum number of queries per category (default 3).

    Returns
    -------
    List of TaggedQuery objects.  Order: A → B → C.
    """
    tagged: list[TaggedQuery] = []

    # ---- Category A: highly-cited classics ----
    # Use domain's own query_patterns if available (they're already well-tuned)
    category_a_patterns = domain.query_patterns if domain.query_patterns else _CATEGORY_A_PATTERNS
    for q in _fill_patterns(category_a_patterns, domain.name, limit_per_category):
        tagged.append(TaggedQuery(category=CATEGORY_HIGHLY_CITED, query=q))

    # ---- Category B: recent frontier papers ----
    for q in _fill_patterns(_CATEGORY_B_PATTERNS, domain.name, limit_per_category):
        tagged.append(TaggedQuery(category=CATEGORY_RECENT, query=q))

    # ---- Category C: surveys and reviews ----
    for q in _fill_patterns(_CATEGORY_C_PATTERNS, domain.name, limit_per_category):
        tagged.append(TaggedQuery(category=CATEGORY_SURVEY, query=q))

    return tagged
