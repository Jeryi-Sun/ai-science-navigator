"""Dossier assembly for Agent 2 (new pipeline).

Takes the three Hassabis-criterion evidence strings produced by
``extractor.extract_all_for_cluster`` plus a list of paper references and
builds the ``EvidenceDossier`` that Agent 3 will judge.

The legacy fragment-based assembler (``build_dossier_from_fragments``) lives
in ``pipeline_legacy.py`` so the old AlphaEvolve test path still works.
"""
from __future__ import annotations

import re
from typing import Any

from ..shared.models import EvidenceDossier
from ..shared.text import find_first_sentence, normalize_whitespace, shorten


_AI_TERMS = [
    "machine learning", "deep learning", "neural network", "neural networks",
    "transformer", "foundation model", "large language model", "llm",
    "reinforcement learning", "graph neural network", "diffusion model",
    "convolutional", "embedding", "self-supervised", "pretrained",
]

_BOTTLENECK_TERMS = [
    "challenge", "remains open", "limitation", "limited", "bottleneck",
    "unclear", "remains unknown", "unsolved", "lack of", "is needed",
    "remains a", "remains an", "however,",
]


def _confidence_for_tier(tier: str) -> str:
    if tier == "tier1":
        return "high"
    if tier == "tier2":
        return "medium"
    # A public dataset hit (Hugging Face / data-descriptor journal) is concrete
    # 'data exists' evidence, stronger than a generic 'other'-venue paper.
    if tier == "dataset":
        return "medium"
    return "low"


def _find_in_packets(packets: list[dict[str, Any]], terms: list[str],
                     *, max_chars: int = 260) -> str:
    """Scan abstract+intro of each packet for the first sentence containing
    any of ``terms``. Returns the shortened sentence, or empty if nothing
    matches.
    """
    for p in packets or []:
        body = " ".join([
            p.get("abstract", "") or "",
            p.get("intro", "") or "",
        ])
        if not body:
            continue
        sentence = find_first_sentence(normalize_whitespace(body), terms)
        if sentence:
            return shorten(sentence, max_chars)
    return ""


def extract_existing_ai_attempts(packets: list[dict[str, Any]]) -> str:
    """Heuristic: find the first sentence in any packet mentioning a concrete
    AI/ML method. Cheap (no LLM); good signal for Agent 3's RQ card."""
    return _find_in_packets(packets, _AI_TERMS, max_chars=260)


def extract_current_bottlenecks(packets: list[dict[str, Any]]) -> str:
    """Heuristic: find the first sentence in any packet describing an open
    challenge or limitation."""
    return _find_in_packets(packets, _BOTTLENECK_TERMS, max_chars=240)


def build_references(
    buckets: dict[str, Any],
) -> list[dict[str, Any]]:
    """Flatten the per-criterion VenueHit buckets into a deduped reference list.

    Each entry: {source_id, title, url, venue, venue_tier, published_year,
                 relevance, confidence}. Dedup key = source_id.
    """
    seen: set[str] = set()
    refs: list[dict[str, Any]] = []
    for criterion in ("search_space", "objective", "data"):
        for hit in buckets.get(criterion, []):
            if hit.source_id in seen:
                continue
            seen.add(hit.source_id)
            refs.append({
                "source_id": hit.source_id,
                "title": hit.title,
                "url": hit.url,
                "venue": hit.venue,
                "venue_tier": hit.venue_tier,
                "published_year": hit.year,
                "relevance": criterion,
                "confidence": _confidence_for_tier(hit.venue_tier),
            })
    # Append any merged_top entries that aren't yet in seen (low-criterion
    # general sweep hits would land here).
    for hit in buckets.get("merged_top", []):
        if hit.source_id in seen:
            continue
        seen.add(hit.source_id)
        refs.append({
            "source_id": hit.source_id,
            "title": hit.title,
            "url": hit.url,
            "venue": hit.venue,
            "venue_tier": hit.venue_tier,
            "published_year": hit.year,
            "relevance": "general",
            "confidence": _confidence_for_tier(hit.venue_tier),
        })
    return refs


_SOURCE_CITATION = re.compile(r"\[SRC:([^\]\s]+)\]")


def filter_references_to_citations(
    references: list[dict[str, Any]],
    evidence: dict[str, str],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Keep exact source-ID citations and report labels absent from refs."""
    cited: list[str] = []
    seen: set[str] = set()
    for field in (
        "search_space_evidence",
        "objective_function_evidence",
        "data_or_simulator_evidence",
        "current_bottlenecks",
    ):
        for source_id in _SOURCE_CITATION.findall(str(evidence.get(field) or "")):
            if source_id not in seen:
                seen.add(source_id)
                cited.append(source_id)
    by_source = {
        str(reference.get("source_id") or ""): reference for reference in references
    }
    filtered = [by_source[source_id] for source_id in cited if source_id in by_source]
    dangling = [source_id for source_id in cited if source_id not in by_source]
    return filtered, dangling


def build_dossier(
    *,
    canonical_problem: str,
    domain: str,
    evidence: dict[str, str],
    references: list[dict[str, Any]],
    topic_id: str = "",
    problem_description: str = "",
    existing_ai_attempts: str = "",
    current_bottlenecks: str = "",
    validation_path: str = "",
    search_trace: list[dict[str, Any]] | None = None,
) -> EvidenceDossier:
    # current_bottlenecks: prefer the LLM-extracted incumbent-bottleneck
    # evidence (evidence dict, new pipeline); the keyword-heuristic value
    # passed via the ``current_bottlenecks`` param only serves legacy callers.
    bottlenecks = evidence.get("current_bottlenecks") or current_bottlenecks

    missing: list[str] = []
    if not evidence.get("search_space_evidence"):
        missing.append("search_space")
    if not evidence.get("objective_function_evidence"):
        missing.append("objective")
    if not evidence.get("data_or_simulator_evidence"):
        missing.append("data")
    if not bottlenecks:
        missing.append("incumbent_bottleneck")

    if not validation_path:
        if evidence.get("data_or_simulator_evidence"):
            validation_path = (
                "Use the public benchmark / dataset for offline evaluation "
                "and compare against existing baselines."
            )
        else:
            validation_path = (
                "Collect or build a usable benchmark or simulator before "
                "this problem can be rated as a strong AI candidate."
            )

    return EvidenceDossier(
        problem_name=canonical_problem,
        domain=domain,
        problem_description=problem_description or canonical_problem,
        search_space_evidence=evidence.get("search_space_evidence", ""),
        objective_function_evidence=evidence.get("objective_function_evidence", ""),
        data_or_simulator_evidence=evidence.get("data_or_simulator_evidence", ""),
        existing_ai_attempts=existing_ai_attempts,
        current_bottlenecks=bottlenecks,
        validation_path=validation_path,
        missing_evidence=missing,
        references=references,
        search_trace=search_trace or [],
        topic_id=topic_id,
    )
