"""OpenAlex venue-enumeration searcher for the benchmark_agent.

Differs from ``solved_agent.searcher`` in that we don't search by a problem
statement; instead we enumerate all AI-flavoured papers in the Tier1/Tier2
venue whitelist published within a given time window, then optionally apply
the same ``is_ai_paper`` LLM filter.

The intent is to build a held-out ground-truth dataset: papers recent enough
to (likely) post-date current LLM training cutoffs, and clearly using AI as
the primary methodology.
"""
from __future__ import annotations

import json
import logging
import urllib.parse
from datetime import date, timedelta
from typing import Any, Iterator

from ..shared.http_utils import http_get, http_post_json
from ..shared.settings import ApiSettings
from ..solved_agent.searcher import (
    VenueHit,
    _AI_TITLE_ABSTRACT_FILTER,
    _reconstruct_abstract,
)
from ..solved_agent.venues import (
    TIER1_SOURCE_IDS as _SOLVED_TIER1,
    TIER2_SOURCE_IDS as _SOLVED_TIER2,
    classify_venue as _solved_classify_venue,
    venue_name as _solved_venue_name,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Benchmark venue whitelist
# ---------------------------------------------------------------------------
#
# We benchmark LLM ability to design AI methods for *non-AI* scientific
# problems (AI4Science / AI4Medicine / AI4Chemistry / …). Pure-AI venues
# like NeurIPS, ICML, ICLR, CVPR, JMLR, TPAMI, ACM Computing Surveys publish
# work *inside* the AI field itself (new architectures, new training methods,
# pure ML theory). Those don't help the benchmark — when LLMs reproduce method
# descriptions of ML papers, that's just literature recall, not the
# AI4Science capability we want to measure.
#
# So benchmark_agent uses Tier1 (Nature/Cell/Science families) plus a
# curated subset of Tier2 (domain journals only — medical / multidisciplinary
# / physics / chemistry / Nature Machine Intelligence stays because it is
# explicitly AI-for-science).

_AI_NATIVE_VENUE_IDS: set[str] = {
    "S199944782",   # TPAMI
    "S118988714",   # JMLR
    "S4306419727",  # NeurIPS
    "S4306419644",  # ICML
    "S4306419637",  # ICLR
    "S4306417987",  # CVPR
    "S157921468",   # ACM Computing Surveys
}

BENCH_TIER1_SOURCE_IDS: dict[str, str] = dict(_SOLVED_TIER1)
BENCH_TIER2_SOURCE_IDS: dict[str, str] = {
    sid: name for sid, name in _SOLVED_TIER2.items() if sid not in _AI_NATIVE_VENUE_IDS
}


def _bench_normalize(source_id: str) -> str:
    if not source_id:
        return ""
    sid = source_id.strip()
    if sid.startswith("http"):
        sid = sid.rstrip("/").rsplit("/", 1)[-1]
    return sid.upper() if sid.startswith("S") else sid


def classify_venue(source_id: str) -> str:
    """Benchmark-specific classifier: drops AI-native venues like NeurIPS/ICML."""
    sid = _bench_normalize(source_id)
    if not sid:
        return ""
    if sid in BENCH_TIER1_SOURCE_IDS:
        return "tier1"
    if sid in BENCH_TIER2_SOURCE_IDS:
        return "tier2"
    return ""


def venue_name(source_id: str) -> str:
    sid = _bench_normalize(source_id)
    return BENCH_TIER1_SOURCE_IDS.get(sid) or BENCH_TIER2_SOURCE_IDS.get(sid) or ""


def tier_source_filter(include_tier2: bool = True) -> str:
    ids = list(BENCH_TIER1_SOURCE_IDS.keys())
    if include_tier2:
        for sid in BENCH_TIER2_SOURCE_IDS.keys():
            if sid not in ids:
                ids.append(sid)
    return "|".join(ids)


# Stricter than solved_agent's is_ai_paper: we require AI/ML to be the *core
# method* the paper proposes, not just a downstream analysis tool. This drops
# papers like "X-ray crystallography with deep-learning denoising" or
# "geological feature importance via Random Forest" — they use ML but the
# scientific contribution is not the AI method itself.
_AI_CORE_FILTER_SCHEMA: dict[str, Any] = {
    "name": "ai_core_method_filter",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "ai_is_core_method": {"type": "boolean"},
            "ai_role": {
                "type": "string",
                "enum": ["core_method", "auxiliary_tool", "not_present"],
            },
            "reason": {"type": "string"},
        },
        "required": ["ai_is_core_method", "ai_role", "reason"],
    },
}


def _is_ai_core_method(
    hit: VenueHit, settings: ApiSettings,
) -> tuple[bool, str, str]:
    """Returns (is_core, role, reason). True only when AI is the core method
    AND it is applied to a NON-AI domain (AI4Science/AI4Medicine/etc).

    On any LLM error returns (True, "core_method", "filter_failed: ...") so a
    transient outage degrades to accepting borderline papers rather than
    dropping the whole batch.
    """
    if not settings.openrouter_api_key:
        return True, "core_method", "no_llm"
    system_prompt = (
        "You are a strict scientific reviewer screening papers for an "
        "AI4Science benchmark. We want papers where AI / ML is the central "
        "method applied to a problem in a NON-AI scientific or applied "
        "domain (biology, chemistry, physics, medicine, materials, climate, "
        "neuroscience, mathematics, engineering, etc.).\n\n"
        "Classify the role of AI in the paper:\n"
        "  core_method     — AI / ML is the paper's central contribution AND "
        "the paper applies AI to a NON-AI domain problem. Examples: "
        "AlphaFold for protein structure, CLIP for cardiac MR diagnosis, "
        "Neural operator for PDEs, ProteomeLM for proteomics.\n"
        "  auxiliary_tool  — AI / ML is used as a downstream tool, but the "
        "paper's contribution is the domain finding, not the AI method. "
        "Examples: 'feature importance via Random Forest reveals X', "
        "'deep-learning segmentation enables us to measure Y', "
        "'we used chat assistant to extract Z from literature'.\n"
        "  not_present     — no actual AI / ML method, despite AI keywords "
        "in the abstract.\n\n"
        "CRITICAL: papers that propose a new AI / ML method for AI itself "
        "(language modeling, video understanding, image generation, RL "
        "theory, new transformer architectures, ML systems / efficiency, "
        "AI safety, AI alignment, code generation by LLMs, multi-agent "
        "research with no domain application, benchmark / dataset papers "
        "for AI, etc.) are NOT core_method for this benchmark — they belong "
        "in AI venues, not AI4Science. Return ai_is_core_method=false with "
        "ai_role=\"not_present\" and reason starting with 'pure-AI:' for "
        "those.\n\n"
        "Examples of pure-AI papers to REJECT:\n"
        "  - 'Parse, Align and Aggregate: Compositional Reasoning for Video QA'\n"
        "  - 'Scaling Laws for Sparse Mixture-of-Experts'\n"
        "  - 'A Survey of Hallucination in Large Language Models'\n"
        "  - 'Constitutional AI: Harmlessness from AI Feedback'\n\n"
        "Return ai_is_core_method=true ONLY for AI applied to NON-AI domains."
    )
    user_prompt = (
        f"Paper title: {hit.title}\n"
        f"Venue: {hit.venue} ({hit.year})\n"
        f"Abstract: {hit.abstract[:1500]}\n\n"
        "Classify the role of AI/ML in this paper and return JSON."
    )
    payload = {
        "model": settings.openrouter_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": settings.benchmark_max_tokens,
        "response_format": {"type": "json_schema", "json_schema": _AI_CORE_FILTER_SCHEMA},
        "stream": False,
    }
    headers = {
        "Authorization": f"Bearer {settings.openrouter_api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": settings.user_agent,
    }
    try:
        raw = http_post_json(
            settings.openrouter_endpoint, payload, headers=headers,
            timeout=settings.llm_timeout_seconds,
        )
        resp = json.loads(raw)
        message = resp.get("choices", [{}])[0].get("message", {}) or {}
        text = message.get("content")
        if not (isinstance(text, str) and text.strip()):
            text = message.get("reasoning_content") or ""
        # Reuse the robust JSON extractor from probes.py
        from .probes import _extract_json_object
        parsed = _extract_json_object(text) if text else None
        if not parsed:
            return True, "core_method", "filter_parse_failed"
        is_core = bool(parsed.get("ai_is_core_method"))
        role = str(parsed.get("ai_role") or ("core_method" if is_core else "auxiliary_tool"))
        reason = str(parsed.get("reason") or "")
        return is_core, role, reason
    except Exception as exc:
        logger.warning("ai_core filter failed for %r: %s", hit.title[:60], exc)
        return True, "core_method", f"filter_failed: {exc}"


def _today_iso() -> str:
    return date.today().isoformat()


def _days_ago_iso(days: int) -> str:
    return (date.today() - timedelta(days=days)).isoformat()


def _build_openalex_url(
    settings: ApiSettings,
    *,
    min_date: str,
    max_date: str | None = None,
    per_page: int = 200,
    cursor: str = "*",
    include_tier2: bool = True,
) -> str:
    """Build a cursor-paginated OpenAlex `/works` URL filtered to:
       - Tier1/Tier2 source IDs
       - AI keywords in title or abstract
       - publication date window
       - has_abstract: true
    """
    source_filter = tier_source_filter(include_tier2=include_tier2)
    # `type:article` excludes review-articles, editorials, letters, etc.;
    # ground-truth methods for evaluation only make sense for primary
    # research, not surveys.
    filter_parts = [
        "has_abstract:true",
        "type:article",
        f"from_publication_date:{min_date}",
        f"primary_location.source.id:{source_filter}",
        f"title_and_abstract.search:{_AI_TITLE_ABSTRACT_FILTER}",
    ]
    if max_date:
        filter_parts.append(f"to_publication_date:{max_date}")
    params = {
        "filter": ",".join(filter_parts),
        "per-page": str(per_page),
        "cursor": cursor,
        # Newest first so partial runs still capture the most-recent papers.
        "sort": "publication_date:desc",
    }
    if settings.openalex_email:
        params["mailto"] = settings.openalex_email
    if settings.openalex_api_key:
        params["api_key"] = settings.openalex_api_key
    return settings.openalex_endpoint.rstrip("/") + "/works?" + urllib.parse.urlencode(params)


def _result_to_hit(item: dict[str, Any]) -> VenueHit | None:
    loc = item.get("primary_location") or {}
    source = loc.get("source") or {}
    sid_full = source.get("id") or ""
    sid = sid_full.rsplit("/", 1)[-1].upper() if sid_full else ""
    tier = classify_venue(sid)
    if not tier:
        return None
    # Title-side belt-and-suspenders: OpenAlex `type:article` already excludes
    # review-articles, but some surveys (esp. ACM Computing Surveys) still come
    # through tagged as 'article'. Drop them by title cue — ground-truth
    # methods for benchmarking only make sense for primary research.
    title_lower = (item.get("display_name") or "").lower()
    if any(kw in title_lower for kw in ("survey", " review", "review:", "review of",
                                         "perspective", "viewpoint", "commentary",
                                         "editorial")):
        return None
    abstract = _reconstruct_abstract(item.get("abstract_inverted_index"))
    if not abstract:
        return None
    return VenueHit(
        title=item.get("display_name", ""),
        url=loc.get("landing_page_url") or item.get("id", ""),
        year=item.get("publication_year"),
        venue=source.get("display_name") or venue_name(sid),
        venue_tier=tier,
        source_id=sid,
        cited_by_count=int(item.get("cited_by_count") or 0),
        abstract=abstract,
        doi=item.get("doi") or "",
        raw=item,
    )


def iter_recent_ai_papers(
    settings: ApiSettings,
    *,
    days: int | None = 365,
    min_date: str | None = None,
    max_date: str | None = None,
    per_page: int = 200,
    include_tier2: bool = True,
    candidate_cap: int | None = None,
    skip_ids: set[str] | None = None,
    on_page: "callable | None" = None,
) -> Iterator[VenueHit]:
    """Yield VenueHits page-by-page via OpenAlex cursor pagination.

    Either ``days`` (relative to today) or an explicit ``min_date`` must be
    provided. When both are set ``min_date`` wins.

    ``candidate_cap`` stops iteration after that many *raw candidates* (post
    venue+survey filter, pre LLM filter) — useful for smoke tests.

    ``skip_ids`` is the set of OpenAlex work IDs (short form, e.g.
    "W4400xxx") already processed in a previous run; matching hits are
    skipped silently so a resumed run does not re-process them.

    ``on_page`` is invoked after every page with the page-number and the
    next cursor so the caller can persist progress for resume.
    """
    if not min_date:
        if days is None:
            raise ValueError("Either days or min_date must be provided")
        min_date = _days_ago_iso(days)

    yielded = 0
    cursor = "*"
    page = 0
    while cursor:
        page += 1
        url = _build_openalex_url(
            settings,
            min_date=min_date, max_date=max_date,
            per_page=per_page, cursor=cursor,
            include_tier2=include_tier2,
        )
        try:
            raw = http_get(url, timeout=settings.timeout_seconds, retries=settings.retries)
            payload = json.loads(raw)
        except Exception as exc:
            logger.warning("OpenAlex page %d failed: %s", page, exc)
            return

        results = payload.get("results") or []
        logger.info("OpenAlex page %d → %d raw results", page, len(results))
        for item in results:
            hit = _result_to_hit(item)
            if hit is None:
                continue
            work_id_full = (item.get("id") or "")
            work_id = work_id_full.rsplit("/", 1)[-1].upper() if work_id_full else ""
            if skip_ids and work_id and work_id in skip_ids:
                continue
            yield hit
            yielded += 1
            if candidate_cap is not None and yielded >= candidate_cap:
                logger.info("candidate_cap=%d reached, stopping iteration", candidate_cap)
                return

        meta = payload.get("meta") or {}
        next_cursor = meta.get("next_cursor")
        if on_page is not None:
            try:
                on_page(page, next_cursor, meta.get("count"))
            except Exception:
                pass
        if not next_cursor or next_cursor == cursor:
            return
        cursor = next_cursor


def iter_filtered_ai_core_papers(
    settings: ApiSettings,
    *,
    days: int | None = 365,
    min_date: str | None = None,
    max_date: str | None = None,
    use_llm_filter: bool = True,
    include_tier2: bool = True,
    candidate_cap: int | None = None,
    skip_ids: set[str] | None = None,
    on_filter: "callable | None" = None,
    on_page: "callable | None" = None,
) -> Iterator[VenueHit]:
    """Yield only candidates that pass the AI-core filter, lazily.

    Differs from ``collect_recent_ai_papers``: this is a generator, so the
    pipeline can stop once it has enough accepted papers without forcing the
    searcher to enumerate every candidate up-front.

    ``on_filter(hit, accepted, role, reason)`` is called once per candidate
    after the LLM filter decision, for progress reporting.
    """
    for hit in iter_recent_ai_papers(
        settings,
        days=days, min_date=min_date, max_date=max_date,
        include_tier2=include_tier2,
        candidate_cap=candidate_cap,
        skip_ids=skip_ids,
        on_page=on_page,
    ):
        if use_llm_filter and settings.openrouter_api_key:
            try:
                is_core, role, reason = _is_ai_core_method(hit, settings)
            except Exception as exc:
                logger.warning("ai_core filter raised: %s", exc)
                is_core, role, reason = True, "core_method", f"filter_failed: {exc}"
            hit.is_ai_paper = is_core
            if on_filter is not None:
                try:
                    on_filter(hit, is_core, role, reason)
                except Exception:
                    pass
            if not is_core:
                logger.info("drop %s paper: %s (role=%s, reason=%s)",
                            role, hit.title[:60], role, reason[:120])
                continue
        else:
            if on_filter is not None:
                try:
                    on_filter(hit, True, "core_method", "no_llm")
                except Exception:
                    pass
        yield hit
