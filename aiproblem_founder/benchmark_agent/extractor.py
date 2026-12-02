"""Ground-truth field extraction for benchmark_agent.

For each paper we make THREE independent LLM calls (each with its own JSON
schema) instead of one big extraction:

  1. ``extract_research_question`` — produces a one-sentence canonical
     research question.
  2. ``extract_hassabis_evidence`` — produces three evidence snippets, one
     for each Hassabis criterion (search space / objective / data-or-sim).
  3. ``extract_method`` — produces a structured method summary that will be
     held out as the ground-truth target during evaluation.

Splitting these keeps the method-extraction prompt's context budget free for
the actual content of the paper, which matters because method descriptions
are the longest field and the most likely to be truncated.

Material fed to the LLM = fulltext.fetch_paper_excerpt(hit) which returns
intro + results when PDF is reachable, otherwise falls back to abstract.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

from ..shared.http_utils import http_post_json
from ..shared.models import BenchmarkPaper
from ..shared.settings import ApiSettings
from ..solved_agent.searcher import VenueHit
from .fulltext import fetch_paper_sections

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Schemas — one per extraction step
# ---------------------------------------------------------------------------

_RQ_SCHEMA: dict[str, Any] = {
    "name": "research_question_extraction",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "research_question": {"type": "string"},
        },
        "required": ["research_question"],
    },
}

_HASSABIS_SCHEMA: dict[str, Any] = {
    "name": "hassabis_evidence_extraction",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "search_space_evidence": {"type": "string"},
            "objective_function_evidence": {"type": "string"},
            "data_or_simulator_evidence": {"type": "string"},
        },
        "required": [
            "search_space_evidence",
            "objective_function_evidence",
            "data_or_simulator_evidence",
        ],
    },
}

_METHOD_SCHEMA: dict[str, Any] = {
    "name": "method_extraction",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "method_summary": {"type": "string"},
        },
        "required": ["method_summary"],
    },
}


# ---------------------------------------------------------------------------
# Internal LLM call helper (mirrors solved_agent/assessor._llm_assess)
# ---------------------------------------------------------------------------

def _llm_extract(
    *,
    system_prompt: str,
    user_prompt: str,
    schema: dict[str, Any],
    settings: ApiSettings,
    retries: int = 2,
) -> dict[str, Any] | None:
    """Run a schema-constrained LLM extraction.

    Default behavior (``settings.benchmark_retry_forever=False``): up to
    ``retries+1`` attempts with no sleep, then give up and return None.

    When ``settings.benchmark_retry_forever=True``: retry indefinitely with
    a 0.5s sleep between attempts. Used by rerun-partial to survive long
    rate-limit bursts on the LLM relay -- the caller is expected to Ctrl-C
    if the relay is wedged. Progress is written atomically per paper so a
    mid-run kill is safe to resume.
    """
    if not settings.openrouter_api_key:
        return None
    import time
    retry_forever = bool(getattr(settings, "benchmark_retry_forever", False))
    max_attempts = max(1, retries + 1) + 1  # only used when not retry_forever
    payload = {
        "model": settings.openrouter_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": settings.benchmark_max_tokens,
        "response_format": {"type": "json_schema", "json_schema": schema},
        "stream": False,
    }
    headers = {
        "Authorization": f"Bearer {settings.openrouter_api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": settings.user_agent,
    }
    from .probes import _extract_json_object
    last_exc: Exception | None = None
    attempt = 0
    while True:
        attempt += 1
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
            if not text:
                logger.warning("LLM extraction (schema=%s, attempt=%d) returned empty",
                               schema["name"], attempt)
            else:
                parsed = _extract_json_object(text)
                if parsed is not None:
                    return parsed
                logger.warning("LLM extraction (schema=%s, attempt=%d) JSON parse failed",
                               schema["name"], attempt)
        except Exception as exc:
            last_exc = exc
            logger.warning("LLM extraction (schema=%s, attempt=%d) failed: %s",
                           schema["name"], attempt, exc)
        # Decide: retry or give up.
        if not retry_forever and attempt >= max_attempts:
            break
        time.sleep(0.5)
    if last_exc is not None:
        logger.warning("LLM extraction (schema=%s) gave up after %d attempts: %s",
                       schema["name"], attempt, last_exc)
    return None


# ---------------------------------------------------------------------------
# Step prompts
# ---------------------------------------------------------------------------

def _excerpt_block(paper: BenchmarkPaper, *, include_methods: bool = True) -> str:
    chunks: list[str] = []
    if paper.abstract:
        chunks.append(f"[ABSTRACT]\n{paper.abstract}")
    if paper.intro_excerpt:
        chunks.append(f"[INTRODUCTION]\n{paper.intro_excerpt}")
    if include_methods and paper.methods_excerpt:
        chunks.append(f"[METHODS]\n{paper.methods_excerpt}")
    if paper.results_excerpt:
        chunks.append(f"[RESULTS]\n{paper.results_excerpt}")
    return "\n\n".join(chunks)


def extract_research_question(paper: BenchmarkPaper, settings: ApiSettings) -> str:
    system = (
        "You are a careful scientific reader. Identify the single core research "
        "question the paper attempts to answer. Phrase it as one sentence."
    )
    user = (
        f"Title: {paper.title}\n"
        f"Venue: {paper.venue} ({paper.publication_date})\n\n"
        # No methods here — RQ is determined from abstract + intro + results,
        # not method details.
        f"{_excerpt_block(paper, include_methods=False)}\n\n"
        "Return JSON with a one-sentence research_question."
    )
    result = _llm_extract(system_prompt=system, user_prompt=user,
                          schema=_RQ_SCHEMA, settings=settings)
    if not result:
        return ""
    return str(result.get("research_question") or "").strip()


def extract_hassabis_evidence(paper: BenchmarkPaper, settings: ApiSettings) -> dict[str, str]:
    system = (
        "You assess scientific problems against Demis Hassabis's three criteria "
        "for AI tractability:\n"
        " (1) a vast search space (combinatorial / high-dimensional / intractable to brute-force)\n"
        " (2) a clear, computable objective function (well-defined success metric)\n"
        " (3) a usable feedback signal: abundant data, a high-fidelity simulator, "
        "OR an automatic verifier (proof checker / formal verification / exact "
        "objective or certificate check / test oracle — the data-equivalent for "
        "theoretical / algorithmic / mathematical problems)\n"
        "For each criterion, extract one short evidence snippet (<=30 words). "
        "The paper rarely uses Hassabis's language directly -- INFER from the "
        "method, dataset, and evaluation details. Examples of valid evidence:\n"
        " - search_space: 'enumerates over 10^9 protein sequences' / 'combinatorial assignment of N qubits'\n"
        " - objective: 'cross-entropy loss on classification labels' / 'minimum RMSD to crystal structure'\n"
        " - data/simulator/verifier: 'trained on 1.2M ImageNet images' / "
        "'molecular dynamics simulator generates trajectories' / 'every candidate "
        "decomposition is checked exactly' / 'Lean proof assistant verifies each step'\n"
        "Only return an empty string for a criterion if there is genuinely NO related "
        "information anywhere in the paper text -- this should be rare for an AI-method paper."
    )
    user = (
        f"Title: {paper.title}\n"
        f"Research question: {paper.research_question or '(not yet extracted)'}\n\n"
        # Include methods here — datasets, search-space size, and metric
        # definitions often only appear in the methods section.
        f"{_excerpt_block(paper, include_methods=True)}\n\n"
        "Return JSON with the three evidence fields."
    )
    result = _llm_extract(system_prompt=system, user_prompt=user,
                          schema=_HASSABIS_SCHEMA, settings=settings)
    if not result:
        return {}
    return {
        "search_space_evidence": str(result.get("search_space_evidence") or "").strip(),
        "objective_function_evidence": str(result.get("objective_function_evidence") or "").strip(),
        "data_or_simulator_evidence": str(result.get("data_or_simulator_evidence") or "").strip(),
    }


def extract_method(paper: BenchmarkPaper, settings: ApiSettings) -> str:
    system = (
        "You summarise the AI / ML method proposed in a paper. Produce a "
        "structured, self-contained description covering: (a) overall approach "
        "and model family, (b) inputs and outputs, (c) training data / objective / "
        "loss, (d) evaluation metrics and key results. Be specific (cite metric "
        "values where available). Aim for 200-500 words. Base your description "
        "primarily on the [METHODS] section when present."
    )
    user = (
        f"Title: {paper.title}\n"
        f"Research question: {paper.research_question or '(unknown)'}\n\n"
        f"{_excerpt_block(paper, include_methods=True)}\n\n"
        "Return JSON with a method_summary field."
    )
    result = _llm_extract(system_prompt=system, user_prompt=user,
                          schema=_METHOD_SCHEMA, settings=settings)
    if not result:
        return ""
    return str(result.get("method_summary") or "").strip()


# ---------------------------------------------------------------------------
# Public orchestrator
# ---------------------------------------------------------------------------

def hit_to_paper(hit: VenueHit) -> BenchmarkPaper:
    """Convert an OpenAlex VenueHit into a fresh BenchmarkPaper shell."""
    raw = hit.raw or {}
    work_id_full = raw.get("id") or ""
    work_id = work_id_full.rsplit("/", 1)[-1].upper() if work_id_full else ""
    return BenchmarkPaper(
        paper_id=work_id,
        title=hit.title,
        doi=hit.doi,
        url=hit.url,
        venue=hit.venue,
        venue_tier=hit.venue_tier,
        source_id=hit.source_id,
        publication_date=str(raw.get("publication_date") or ""),
        publication_year=hit.year,
        cited_by_count=hit.cited_by_count,
        abstract=hit.abstract,
    )


def extract_all(
    paper: BenchmarkPaper,
    hit: VenueHit,
    settings: ApiSettings,
    *,
    intro_max: int = 2500,
    methods_max: int = 4000,
    results_max: int = 1500,
) -> tuple[BenchmarkPaper, dict[str, str]]:
    """Fetch PDF sections + run three LLM extraction steps in sequence.

    Returns ``(paper, raw_sections)``. ``paper`` is mutated in place and stores
    the length-capped section excerpts; ``raw_sections`` carries the
    untruncated cleaned section bodies (keys: ``intro_raw`` / ``methods_raw``
    / ``results_raw``) for callers that want to persist the full content.

    Sets ``extraction_status`` to:
      - "ok"      if research_question + (any Hassabis evidence) + method_summary all non-empty
      - "partial" if at least one but not all of those succeeded
      - "failed"  if none succeeded
    """
    # 1. Fetch intro / methods / results from PDF (best-effort).
    try:
        sections = fetch_paper_sections(
            hit,
            intro_max=intro_max,
            methods_max=methods_max,
            results_max=results_max,
            timeout=settings.timeout_seconds * 3,
            settings=settings,
        )
    except Exception as exc:
        logger.debug("fetch_paper_sections failed for %s: %s", paper.title[:60], exc)
        sections = {
            "intro": "", "methods": "", "results": "",
            "intro_raw": "", "methods_raw": "", "results_raw": "",
        }
    paper.intro_excerpt = sections.get("intro", "")
    paper.methods_excerpt = sections.get("methods", "")
    paper.results_excerpt = sections.get("results", "")
    raw_sections = {
        "intro_raw": sections.get("intro_raw", ""),
        "methods_raw": sections.get("methods_raw", ""),
        "results_raw": sections.get("results_raw", ""),
    }
    logger.info(
        "  fulltext: intro=%d/%d  methods=%d/%d  results=%d/%d  (truncated/raw)",
        len(paper.intro_excerpt), len(raw_sections["intro_raw"]),
        len(paper.methods_excerpt), len(raw_sections["methods_raw"]),
        len(paper.results_excerpt), len(raw_sections["results_raw"]),
    )

    # 2. Three independent extraction calls
    paper.research_question = extract_research_question(paper, settings)
    hassabis = extract_hassabis_evidence(paper, settings)
    paper.search_space_evidence = hassabis.get("search_space_evidence", "")
    paper.objective_function_evidence = hassabis.get("objective_function_evidence", "")
    paper.data_or_simulator_evidence = hassabis.get("data_or_simulator_evidence", "")
    paper.method_summary = extract_method(paper, settings)

    succeeded = sum(bool(v) for v in (
        paper.research_question,
        paper.search_space_evidence or paper.objective_function_evidence or paper.data_or_simulator_evidence,
        paper.method_summary,
    ))
    if succeeded == 3:
        paper.extraction_status = "ok"
    elif succeeded == 0:
        paper.extraction_status = "failed"
    else:
        paper.extraction_status = "partial"
    paper.extracted_at = datetime.now(timezone.utc).isoformat()
    return paper, raw_sections
