"""Find candidate papers with a citation-enabled search model and verify their venue and identity through OpenAlex."""
from __future__ import annotations

import json
import logging
import re
import urllib.parse
from typing import Any

from ..shared.http_utils import http_get, http_post_json
from ..shared.settings import ApiSettings
from ._llm_retry import call_with_retry
from .openalex_client import OpenAlexClient, OpenAlexQuotaExhausted
from .searcher import VenueHit, _reconstruct_abstract
from .venues import classify_venue, venue_name

logger = logging.getLogger(__name__)


# Recognise DOIs embedded in URLs (e.g. doi.org/..., nature.com/articles/..., journal URLs)
_DOI_PATTERNS = (
    re.compile(r"10\.\d{4,9}/[-._;()/:A-Z0-9]+", re.IGNORECASE),
)


def _extract_doi(url: str) -> str:
    if not url:
        return ""
    for pat in _DOI_PATTERNS:
        m = pat.search(url)
        if m:
            return m.group(0).rstrip(").,;")
    return ""


# Map a few publisher URL patterns → reconstructed DOI when the URL doesn't
# contain a literal DOI string (some sites use opaque article IDs).
_PUBLISHER_PATTERNS = (
    # nature.com/articles/s41586-021-03819-2 → 10.1038/s41586-021-03819-2
    (re.compile(r"nature\.com/articles/(s\d{5}-\d{3}-\d{5}-\d)", re.I),
     "10.1038/{0}"),
    (re.compile(r"nature\.com/articles/(nature\d+)", re.I),
     "10.1038/{0}"),
    # science.org/doi/10.1126/...
    (re.compile(r"science\.org/doi/(10\.\d+/[^\s?#]+)", re.I), "{0}"),
    # cell.com/<journal>/fulltext/S0092-8674(20)30102-1 → 10.1016/...
    # (publisher-side mapping needed; we just give up here and rely on title)
)


def _doi_from_publisher_url(url: str) -> str:
    if not url:
        return ""
    for pattern, template in _PUBLISHER_PATTERNS:
        m = pattern.search(url)
        if m:
            return template.format(*m.groups())
    return ""


def _search_for_papers(
    problem_name: str,
    settings: ApiSettings,
    *,
    limit: int = 12,
) -> list[dict[str, str]]:
    """Find Tier1/Tier2 AI papers for the problem.

    Returns a list of ``{"url": ..., "title": ..., "content": ...}`` dicts
    extracted from the response's url_citation annotations.
    """
    api_key = settings.web_search_api_key
    if not api_key:
        return []
    if not settings.web_search_endpoint or not settings.web_search_model:
        raise ValueError("Web search requires AIPROBLEM_WEB_SEARCH_ENDPOINT and AIPROBLEM_WEB_SEARCH_MODEL")

    user_prompt = (
        f"Scientific problem: {problem_name}\n\n"
        "Find up to 8 of the most representative research papers that **apply AI / "
        "machine learning / deep learning / neural networks / LLMs / AI agents** as "
        "the primary methodology to address this exact problem (or a clearly named "
        "sub-problem of it). **Do NOT cite** clinical trials, epidemiology studies, "
        "biology mechanism papers, narrative reviews, commentaries, or guidelines "
        "that merely discuss the problem without using AI/ML methods.\n\n"
        "Each paper must satisfy ALL of:\n"
        "  1. Method = deep learning / ML / neural net / transformer / diffusion / "
        "RL / LLM / AI agent / foundation model (NOT statistical regression alone, "
        "NOT bioinformatics pipelines without a learned model).\n"
        "  2. The paper directly addresses the queried problem (an exact AI-paper "
        "for a clear sub-problem also counts).\n"
        "  3. Published in: Nature (incl. Nature Medicine, Methods, Communications, "
        "Machine Intelligence, Biotechnology, Genetics, Neuroscience), Cell (incl. "
        "Cell Reports Medicine, Cancer Cell, Cell Systems), Science, NEJM, JAMA, "
        "Lancet, PNAS, Physical Review Letters, JACS, NeurIPS, ICML, ICLR, CVPR, "
        "Nature Reviews series.\n\n"
        "**Cite only the canonical DOI URL (doi.org/10.x/y) or the publisher's "
        "landing page on nature.com / cell.com / science.org / pnas.org / nejm.org / "
        "thelancet.com / jamanetwork.com / journals.aps.org / pubs.acs.org / "
        "proceedings.mlr.press / proceedings.neurips.cc**. Do NOT cite PMC, "
        "ResearchGate, news articles, blog posts, github, social media, or preprint "
        "servers as the citation URL.\n\n"
        "Prefer the seminal / highest-impact paper for each sub-aspect over multiple "
        "incremental papers. For each paper return: the canonical URL, the title, "
        "and a short (<=2 sentences) summary of the AI method and main result."
    )
    payload = {
        "model": settings.web_search_model,
        "messages": [{"role": "user", "content": user_prompt}],
        "max_tokens": 2048,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    def _do_call() -> dict:
        raw = http_post_json(
            settings.web_search_endpoint, payload, headers=headers,
            timeout=settings.llm_timeout_seconds,
        )
        return json.loads(raw)

    # Transient (timeout, 5xx) retry forever; non-transient (4xx, schema)
    # propagate so the cluster fails loud instead of returning an empty
    # candidate set that masks an outage.
    data = call_with_retry(
        _do_call,
        label="literature web search",
        subfield=problem_name[:80],
    )

    annotations = (
        data.get("choices", [{}])[0]
        .get("message", {})
        .get("annotations", [])
    )
    papers: list[dict[str, str]] = []
    for ann in annotations:
        if ann.get("type") != "url_citation":
            continue
        cite = ann.get("url_citation", {})
        url = cite.get("url", "")
        if not url:
            continue
        papers.append({
            "url": url,
            "title": cite.get("title", "") or url,
            "content": cite.get("content", "") or "",
        })
        if len(papers) >= limit:
            break
    return papers


# ---------------------------------------------------------------------------
# Resolve a URL/DOI → OpenAlex Work record
# ---------------------------------------------------------------------------

def _openalex_lookup(
    query: str,
    settings: ApiSettings,
    openalex_client: OpenAlexClient | None = None,
) -> dict | None:
    """Fetch a single OpenAlex work record. ``query`` may be a DOI ("10.x/y")
    or a free-form query string."""
    if not query:
        return None
    try:
        client = openalex_client or OpenAlexClient(settings)
        if query.startswith("10."):
            payload = client.get_json(
                f"/works/doi:{urllib.parse.quote(query, safe='/')}", {}
            )
        else:
            payload = client.get_json("/works", {"search": query, "per-page": "1"})
    except OpenAlexQuotaExhausted:
        raise
    except Exception as exc:
        logger.debug("openalex lookup failed for %r: %s", query[:80], exc)
        return None

    if isinstance(payload, dict) and payload.get("id"):
        return payload
    results = payload.get("results") if isinstance(payload, dict) else None
    if results:
        return results[0]
    return None


def _work_to_venue_hit(work: dict) -> VenueHit | None:
    loc = work.get("primary_location") or {}
    source = loc.get("source") or {}
    sid_full = source.get("id") or ""
    sid = sid_full.rsplit("/", 1)[-1].upper() if sid_full else ""
    tier = classify_venue(sid)
    if not tier:
        return None
    abstract = _reconstruct_abstract(work.get("abstract_inverted_index"))
    if not abstract:
        abstract = ""
    return VenueHit(
        title=work.get("display_name", ""),
        url=loc.get("landing_page_url") or work.get("id", ""),
        year=work.get("publication_year"),
        venue=source.get("display_name") or venue_name(sid),
        venue_tier=tier,
        source_id=sid,
        cited_by_count=int(work.get("cited_by_count") or 0),
        abstract=abstract,
        doi=work.get("doi") or "",
        raw=work,
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def search_via_web(
    problem_name: str,
    settings: ApiSettings,
    *,
    limit: int = 12,
    openalex_client: OpenAlexClient | None = None,
) -> list[VenueHit]:
    """Use the configured search model to suggest papers, then validate each via OpenAlex.

    Only papers whose OpenAlex source_id falls in our Tier1/Tier2 whitelist are
    returned. Empty list if no web-search key is set.
    """
    suggestions = _search_for_papers(problem_name, settings, limit=limit)
    if not suggestions:
        return []

    hits: list[VenueHit] = []
    seen_sids: set[str] = set()
    for s in suggestions:
        doi = _extract_doi(s["url"]) or _doi_from_publisher_url(s["url"])
        work: dict | None = None
        if doi:
            work = _openalex_lookup(doi, settings, openalex_client)
        if work is None and s["title"]:
            work = _openalex_lookup(s["title"], settings, openalex_client)
        if not work:
            continue
        hit = _work_to_venue_hit(work)
        if not hit:
            continue
        key = hit.source_id + (hit.doi or hit.url)
        if key in seen_sids:
            continue
        seen_sids.add(key)
        hits.append(hit)
    return hits


def merge_hits(
    *hit_lists: list[VenueHit],
) -> list[VenueHit]:
    """De-duplicate hits across multiple sources by DOI then title."""
    seen: set[str] = set()
    merged: list[VenueHit] = []
    for hits in hit_lists:
        for h in hits:
            key = (h.doi or "").lower() or h.url.lower() or h.title.lower()
            if key and key in seen:
                continue
            if key:
                seen.add(key)
            merged.append(h)
    return merged
