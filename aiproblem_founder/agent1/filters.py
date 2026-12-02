"""Record filters for Agent 1.

Applies conservative filters (abstract length, domain keywords, AI-signal
keywords) so that only relevant source records proceed to extraction.

Topic-aware filtering
---------------------
When a domain carries ``topic_ids`` (populated via
``tools/fetch_openalex_topics.py``), papers retrieved through the
``filter=topics.id:TXXXXX`` OpenAlex endpoint are already semantically
validated by OpenAlex.  Such records are stamped with a ``_paper_category``
in their ``raw`` dict and additionally carry ``_topic_id``.

To avoid double-filtering these records away (the 60-70 % recall drop
observed previously), ``record_passes_filters`` relaxes the domain-keyword
check for records that originated from a topic-filtered retrieval:

  * If ``record.raw.get("_topic_sourced")`` is True  →  skip domain keyword check.
  * Otherwise fall back to the normal ``focus_terms`` keyword check.

This flag is set by ``OpenAlexRetriever.search_topic_stratified`` via the
``search_by_topic`` method (the ``paper_category`` field only labels
A/B/C but the ``_topic_sourced`` field unambiguously marks topic-origin).
"""
from __future__ import annotations

from dataclasses import dataclass

from ..shared.models import DomainConfig, SourceRecord
from ..shared.text import normalize_phrase, normalize_whitespace


_GENERIC_SIGNAL_TERMS = [
    "artificial intelligence",
    "machine learning",
    "deep learning",
    "benchmark",
    "dataset",
    "simulator",
    "simulation",
    "optimization",
    "prediction",
    "screening",
    "inverse design",
    "automated discovery",
    "high-throughput",
    "combinatorial",
]


@dataclass(frozen=True)
class RetrievalFilterOptions:
    require_abstract: bool = True
    min_abstract_chars: int = 80
    require_domain_keyword: bool = True
    require_signal_keyword: bool = True


def _contains_term(text: str, terms: list[str]) -> bool:
    normalized_text = normalize_phrase(text)
    return any(normalize_phrase(term) in normalized_text for term in terms if term.strip())


def record_passes_filters(record: SourceRecord, domain: DomainConfig, options: RetrievalFilterOptions) -> bool:
    abstract = normalize_whitespace(record.abstract)
    combined = normalize_whitespace(f"{record.title} {record.abstract}")

    if options.require_abstract and len(abstract) < options.min_abstract_chars:
        return False

    if options.require_domain_keyword:
        # Records that came from a topic-filtered OpenAlex query are already
        # semantically validated — skip the keyword gate to preserve recall.
        is_topic_sourced: bool = bool(record.raw.get("_topic_sourced", False))
        if not is_topic_sourced:
            # Use focus_terms for the domain keyword check.
            # focus_terms may include both manually set terms and keywords
            # injected from OpenAlex Topics by tools/fetch_openalex_topics.py.
            if domain.focus_terms and not _contains_term(combined, domain.focus_terms):
                return False

    signal_terms = domain.search_terms + domain.objective_terms + domain.data_terms + _GENERIC_SIGNAL_TERMS
    if options.require_signal_keyword and not _contains_term(combined, signal_terms):
        return False

    return True


def filter_records(
    records: list[SourceRecord],
    domain: DomainConfig,
    options: RetrievalFilterOptions,
) -> list[SourceRecord]:
    return [record for record in records if record_passes_filters(record, domain, options)]
