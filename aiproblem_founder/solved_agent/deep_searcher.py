"""Fixed-budget query planning and OpenAlex retrieval for the Solved Agent.

One LLM call writes two short AI-focused queries.  Each query is executed in a
top-venue lane and an all-OpenAlex lane.  Results are interleaved by lane rank,
so OpenAlex relevance scores from different queries are never compared as if
they shared a scale.
"""
from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Callable

from ..shared.http_utils import http_post_json
from ..shared.settings import ApiSettings
from ..shared.text import extract_trailing_json, strip_markdown_fence
from ._llm_retry import LLMOutputSchemaError, call_with_retry
from .openalex_client import OpenAlexClient
from .runtime_audit import record_llm_call
from .searcher import VenueHit, _fetch_candidates

logger = logging.getLogger(__name__)

_AI_QUERY_PATTERN = re.compile(
    r"\b(?:ai|artificial intelligence|machine learning|deep learning|neural "
    r"network|transformer|diffusion|reinforcement learning|foundation model|llm)\b",
    flags=re.IGNORECASE,
)


_QUERY_PLAN_SCHEMA: dict[str, Any] = {
    "name": "solved_search_query_plan",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "queries": {
                "type": "array",
                "minItems": 2,
                "maxItems": 2,
                "items": {"type": "string"},
            },
        },
        "required": ["queries"],
    },
}


def _normalize_query_plan(raw_queries: Any) -> list[str]:
    if (
        not isinstance(raw_queries, list)
        or len(raw_queries) != 2
        or any(not isinstance(query, str) for query in raw_queries)
    ):
        raise LLMOutputSchemaError("query planner must return exactly two string queries")
    queries = [" ".join(query.split()).strip() for query in raw_queries]
    queries = [
        query if _AI_QUERY_PATTERN.search(query) else f"{query} machine learning"
        for query in queries
    ]
    if any(not query for query in queries) or len({query.casefold() for query in queries}) != 2:
        raise LLMOutputSchemaError("query planner queries must be non-empty and distinct")
    return queries


def _plan_search_queries(
    problem_name: str,
    settings: ApiSettings,
) -> list[str]:
    """Generate exactly two distinct AI-focused OpenAlex queries in one call."""
    if not settings.openrouter_api_key:
        return []
    system_prompt = (
        "You write concise OpenAlex search queries for published papers that use "
        "AI or machine learning to address a scientific problem. Return exactly "
        "two distinct queries. Each query must contain 4-10 informative terms and "
        "at least one explicit AI-method phrase such as machine learning, deep "
        "learning, neural network, transformer, reinforcement learning, diffusion, "
        "or large language model. Query 1 should use the problem's literal technical "
        "terms. Query 2 should use a useful domain synonym or alternative AI method. "
        "Do not write Boolean syntax, prose, explanations, or speculative paper titles."
    )
    payload: dict[str, Any] = {
        "model": settings.deep_search_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Scientific problem:\n{problem_name}"},
        ],
        "temperature": 0.0,
        "max_tokens": max(600, min(settings.judge_max_tokens, 1600)),
        "response_format": {"type": "json_schema", "json_schema": _QUERY_PLAN_SCHEMA},
        "stream": False,
    }
    if settings.solved_seed > 0:
        payload["seed"] = int(settings.solved_seed)
    if not settings.judge_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    elif settings.judge_thinking_budget > 0:
        payload["thinking_token_budget"] = int(settings.judge_thinking_budget)
    headers = {
        "Authorization": f"Bearer {settings.openrouter_api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": settings.user_agent,
    }

    def _do_call() -> list[str]:
        started = time.monotonic()
        try:
            raw = http_post_json(
                settings.openrouter_endpoint,
                payload,
                headers=headers,
                timeout=settings.llm_timeout_seconds,
            )
        except Exception:
            record_llm_call(
                stage="planner",
                latency_seconds=time.monotonic() - started,
                success=False,
            )
            raise
        if not raw:
            raise LLMOutputSchemaError("query planner returned an empty body")
        response = json.loads(raw)
        returned_model = str(response.get("model") or "").strip()
        record_llm_call(
            stage="planner",
            returned_model=returned_model,
            usage=response.get("usage") if isinstance(response.get("usage"), dict) else {},
            latency_seconds=time.monotonic() - started,
        )
        if returned_model != settings.deep_search_model:
            raise ValueError(
                f"LLM API returned model {returned_model!r} "
                f"for requested {settings.deep_search_model!r}"
            )
        choices = response.get("choices") or []
        if not choices:
            raise LLMOutputSchemaError("query planner response has no choices")
        content: Any = choices[0].get("message", {}).get("content", "")
        if isinstance(content, str):
            stripped = strip_markdown_fence(content)
            try:
                content = json.loads(stripped)
            except json.JSONDecodeError:
                recovered = extract_trailing_json(content)
                if recovered is None:
                    raise
                content = json.loads(recovered)
        if not isinstance(content, dict) or not isinstance(content.get("queries"), list):
            raise LLMOutputSchemaError("query planner response must contain a queries array")
        return _normalize_query_plan(content["queries"])

    return call_with_retry(
        _do_call,
        label="solved two-query planner",
        subfield=problem_name[:80],
        max_retries=settings.retries,
    )


def _lane_candidate_summary(hit: VenueHit, rank: int) -> dict[str, Any]:
    return {
        "rank": rank,
        "work_id": str(hit.raw.get("id") or ""),
        "doi": hit.doi,
        "title": hit.title,
        "venue": hit.venue,
        "venue_tier": hit.venue_tier,
    }


def _stable_interleave(
    lanes: list[tuple[dict[str, Any], list[VenueHit]]],
    *,
    limit: int,
) -> list[VenueHit]:
    """Round-robin lane ranks with deterministic de-duplication."""
    selected: list[VenueHit] = []
    selected_by_key: dict[str, VenueHit] = {}
    positions = [0 for _ in lanes]
    while len(selected) < limit:
        advanced = False
        for lane_index, (lane_meta, hits) in enumerate(lanes):
            while positions[lane_index] < len(hits):
                hit = hits[positions[lane_index]]
                rank = positions[lane_index] + 1
                positions[lane_index] += 1
                advanced = True
                provenance = {
                    "query_index": lane_meta["query_index"],
                    "scope": lane_meta["scope"],
                    "rank": rank,
                }
                key = hit.evidence_key().casefold()
                if key in selected_by_key:
                    existing = selected_by_key[key]
                    existing.raw.setdefault("_solved_retrieval", []).append(provenance)
                    continue
                hit.raw.setdefault("_solved_retrieval", []).append(provenance)
                selected.append(hit)
                selected_by_key[key] = hit
                break
            if len(selected) >= limit:
                break
        if not advanced:
            break
    for rank, hit in enumerate(selected, 1):
        hit.retrieval_rank = rank
    return selected


def run_deep_search(
    problem_name: str,
    settings: ApiSettings,
    *,
    max_rounds: int = 2,
    min_year: int = 2018,
    per_round_per_page: int = 20,
    candidate_limit: int = 20,
    openalex_client: OpenAlexClient | None = None,
    trace: dict[str, Any] | None = None,
    planned_queries: list[str] | None = None,
    on_query_plan: Callable[[list[str]], None] | None = None,
) -> list[VenueHit]:
    """Plan once, run at most two queries, and return a stable candidate pool."""
    if not problem_name.strip() or not settings.openrouter_api_key:
        return []
    planned = (
        _normalize_query_plan(planned_queries)
        if planned_queries is not None
        else _plan_search_queries(problem_name, settings)
    )
    if on_query_plan is not None:
        # Persist before the first OpenAlex request so quota/network failures can
        # resume with the exact same query plan instead of asking LLM again.
        on_query_plan(list(planned))
    query_count = max(1, min(2, int(max_rounds)))
    queries = planned[:query_count]
    lanes: list[tuple[dict[str, Any], list[VenueHit]]] = []
    per_page = max(10, min(50, int(per_round_per_page or candidate_limit)))
    client = openalex_client or OpenAlexClient(settings)
    for query_index, query in enumerate(queries):
        for broad in (False, True):
            scope = "all_openalex" if broad else "tier1_tier2"
            hits = _fetch_candidates(
                query,
                settings,
                min_year=min_year,
                per_page=per_page,
                broad=broad,
                # Flagship records can lack an OpenAlex abstract (for example,
                # the Nature chip-floorplanning paper). Keep them in the
                # venue-gated lane; downstream full-text retrieval supplies
                # the evidence if the title-level batch screen retains them.
                require_abstract=broad,
                openalex_client=client,
            )
            lane_meta = {
                "query_index": query_index,
                "query": query,
                "scope": scope,
            }
            lanes.append((lane_meta, hits))
            logger.info(
                "solved search query=%d scope=%s returned=%d",
                query_index + 1,
                scope,
                len(hits),
            )
    selected = _stable_interleave(lanes, limit=max(1, min(20, candidate_limit)))
    if trace is not None:
        trace.update({
            "version": 1,
            "strategy": "two_query_tier_broad_round_robin",
            "planner_seed": settings.solved_seed,
            "query_plan": queries,
            "lanes": [
                {
                    **lane_meta,
                    "returned": len(hits),
                    "candidates": [
                        _lane_candidate_summary(hit, rank)
                        for rank, hit in enumerate(hits, 1)
                    ],
                }
                for lane_meta, hits in lanes
            ],
        })
    return selected
