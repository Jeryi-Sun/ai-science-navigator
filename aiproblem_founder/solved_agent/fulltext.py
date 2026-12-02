"""Full-text excerpt fetcher for solved_agent.

Given a `VenueHit`, try to fetch the Introduction + Results/Discussion/Conclusion
sections of the paper so the LLM assessor sees more than a 200-word abstract.

Strategy
--------
1. Reuse `benchmark_agent.fulltext.fetch_paper_sections`, whose PDF conversion
   runs in a child process with a hard timeout and page-limited fallback.
2. Keep the Introduction and Results / Discussion excerpts needed by the
   solved-level assessor.
3. Concatenate Intro + Results, capped at `max_chars`.
4. Fall back to the OpenAlex abstract if nothing else was retrievable.
"""
from __future__ import annotations

import io
import logging
import re

from ..agent1.intro_fetcher import fetch_introduction
from ..agent1.pdf_fetcher import _extract_intro_from_markdown  # reused below
from ..shared.http_utils import http_get
from ..shared.models import SourceRecord
from ..shared.text import normalize_whitespace
from .searcher import VenueHit

logger = logging.getLogger(__name__)

# Matches Results/Discussion/Conclusion headings in pymupdf4llm output.
_RESULTS_HEADING_RE = re.compile(
    r"^(#{1,4})\s+\*{0,2}\d*\.?\s*\*{0,2}(results|discussion|conclusions?)\b",
    re.IGNORECASE | re.MULTILINE,
)


def _vh_to_source_record(hit: VenueHit) -> SourceRecord:
    """Wrap a VenueHit as a SourceRecord so we can reuse agent1 fetchers."""
    return SourceRecord(
        source="openalex",
        source_id=hit.doi or hit.url,
        title=hit.title,
        abstract=hit.abstract,
        url=hit.url,
        published_year=hit.year,
        raw=hit.raw,
    )


def _extract_results_from_markdown(md: str, max_chars: int) -> str:
    """Mirror of _extract_intro_from_markdown but for Results/Discussion/Conclusion."""
    m = _RESULTS_HEADING_RE.search(md)
    if not m:
        return ""
    section_start = m.end()
    heading_level = len(m.group(1))
    end_pattern = re.compile(
        r"^#{1," + str(heading_level) + r"}\s+\S",
        re.MULTILINE,
    )
    end_match = end_pattern.search(md, section_start)
    section_text = md[section_start: end_match.start() if end_match else section_start + max_chars * 2]
    section_text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", section_text)
    section_text = re.sub(r"[*_`]{1,2}([^*_`]+)[*_`]{1,2}", r"\1", section_text)
    section_text = re.sub(r"!?\[.*?\]", "", section_text)
    section_text = re.sub(r"\s{2,}", " ", section_text)
    return normalize_whitespace(section_text)[:max_chars]


def _pdf_results_excerpt(pdf_url: str, max_chars: int, timeout: float) -> str:
    """Download a PDF and extract the Results/Discussion/Conclusion section."""
    if not pdf_url:
        return ""
    try:
        import pymupdf  # type: ignore
        import pymupdf4llm  # type: ignore
    except ImportError:
        return ""
    try:
        pdf_bytes = http_get(pdf_url, timeout=timeout)
    except Exception:
        return ""
    try:
        doc = pymupdf.open(stream=io.BytesIO(pdf_bytes), filetype="pdf")
        md = pymupdf4llm.to_markdown(doc)
    except Exception:
        return ""
    return _extract_results_from_markdown(md, max_chars)


def _collect_pdf_urls(hit: VenueHit) -> list[str]:
    urls: list[str] = []
    raw = hit.raw or {}
    oa_url = (raw.get("open_access") or {}).get("oa_url", "")
    if oa_url:
        urls.append(oa_url)
    for loc in raw.get("locations") or []:
        pdf_url = loc.get("pdf_url", "")
        if pdf_url and pdf_url not in urls:
            urls.append(pdf_url)
    if hit.url.lower().endswith(".pdf") and hit.url not in urls:
        urls.append(hit.url)
    return urls


def fetch_paper_excerpt(
    hit: VenueHit,
    *,
    max_chars: int = 6000,
    timeout: float = 25.0,
    settings=None,
) -> str:
    """Return Intro + Results excerpt (best effort).

    Falls back to abstract when neither HTML nor PDF can be fetched.
    """
    intro_budget = max(1200, max_chars * 2 // 3)
    results_budget = max(800, max_chars - intro_budget)

    intro = results = ""
    try:
        # Imported lazily to avoid a module cycle: benchmark fulltext uses the
        # solved-agent VenueHit schema.
        from ..benchmark_agent.fulltext import fetch_paper_sections

        sections = fetch_paper_sections(
            hit,
            intro_max=intro_budget,
            methods_max=1,
            results_max=results_budget,
            timeout=timeout,
            settings=settings,
        )
        intro = sections.get("intro", "")
        results = sections.get("results", "")
    except Exception as exc:
        logger.debug("fulltext section fetch failed for %r: %s", hit.title[:60], exc)

    chunks: list[str] = []
    if intro:
        chunks.append(f"[INTRODUCTION]\n{intro.strip()}")
    if results:
        chunks.append(f"[RESULTS/DISCUSSION]\n{results.strip()}")
    if chunks:
        return "\n\n".join(chunks)[:max_chars]

    # Final fallback: OpenAlex abstract
    if hit.abstract:
        return f"[ABSTRACT]\n{hit.abstract.strip()}"[:max_chars]
    return ""


def enrich_hits_with_fulltext(
    hits: list[VenueHit],
    *,
    max_chars: int = 6000,
    timeout: float = 25.0,
    settings=None,
) -> list[tuple[VenueHit, str]]:
    """Return (hit, excerpt) pairs for each VenueHit."""
    out: list[tuple[VenueHit, str]] = []
    for h in hits:
        excerpt = fetch_paper_excerpt(
            h,
            max_chars=max_chars,
            timeout=timeout,
            settings=settings,
        )
        out.append((h, excerpt))
    return out
