"""Top-tier AI-paper searcher for the solved_agent.

Given a scientific problem statement (`problem_name` + `domain`), search OpenAlex
for AI-flavoured papers published in the Tier1/Tier2 venue whitelist, score them
by relevance + citation, and return up to ``top_k`` candidates.

A lightweight LLM filter (`is_ai_paper`) is applied to drop venue hits that
aren't actually about AI/ML applied to the problem (e.g. wet-lab papers that
just mention "neural" in passing).
"""
from __future__ import annotations

import json
import logging
import re
import time
import unicodedata
import urllib.error
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Callable

from ..shared.http_utils import http_get, http_post_json
from ..shared.net_guard import NetworkUnavailableError
from ..shared.settings import ApiSettings
from ..shared.text import extract_trailing_json, strip_markdown_fence
from ._llm_retry import LLMOutputSchemaError, call_with_retry
from .openalex_client import OpenAlexClient, OpenAlexHttpError, OpenAlexQuotaExhausted
from .runtime_audit import record_llm_call, record_relevance_reconciliation
from .venues import (
    TIER1_SOURCE_IDS,
    TIER2_SOURCE_IDS,
    classify_venue,
    tier_source_filter,
    venue_name,
)

logger = logging.getLogger(__name__)

# OpenAlex AI filter — applied via title_and_abstract.search so it filters
# rather than just re-ranks. Without this we drown in clinical trials, reviews,
# and biology papers that happen to be in NCS but use no ML.
_AI_TITLE_ABSTRACT_FILTER = (
    "deep learning|neural network|machine learning|"
    "artificial intelligence|transformer|diffusion model|"
    "reinforcement learning|foundation model|large language model|"
    "LLM|AI agent|self-supervised|graph neural"
)

_RELATION_PRIORITY = {
    "exact": 0,
    "core_subproblem": 1,
    "adjacent": 2,
    "unrelated": 3,
}

_AI_METHOD_PATTERN = re.compile(
    r"(?:artificial intelligence|\bai\b|machine[- ]learning|deep[- ]learning|"
    r"neural[- ]network|graph neural|convolutional|recurrent neural|transformer|"
    r"large language model|foundation model|reinforcement learning|self[- ]supervised|"
    r"supervised learning|unsupervised learning|random forest|support vector|"
    r"gradient boost|xgboost|lightgbm|catboost|gaussian process|bayesian optimization|"
    r"generative adversarial|diffusion model|autoencoder|computer vision|"
    r"natural language processing|data mining|implicit likelihood inference|"
    r"openpose|wav2vec|alphafold|\bbert\b|\bgpt\b|\bu-net\b|\bresnet\b|\bcnn\b)",
    flags=re.IGNORECASE,
)

_NEGATED_AI_ROLE_PATTERN = re.compile(
    r"(?:ai/ml|artificial intelligence|machine learning).{0,30}"
    r"(?:not (?:the )?(?:central|primary)|not essential|only supporting)",
    flags=re.IGNORECASE,
)


@dataclass
class VenueHit:
    """A single paper hit returned by the searcher."""
    title: str
    url: str
    year: int | None
    venue: str
    venue_tier: str            # "tier1" | "tier2" | "other"
    source_id: str             # OpenAlex S-ID
    cited_by_count: int
    abstract: str
    doi: str = ""
    is_ai_paper: bool = True   # set by _filter_ai_papers; default True so rule-mode keeps them
    ai_role: str = "central"
    ai_method_evidence: str = ""
    addresses_problem: bool = True
    relation_to_problem: str = "exact"
    relevance_reason: str = ""
    relevance_score: float = 0.0  # OpenAlex text-match score (0.0 when source has none, e.g. web hits)
    retrieval_rank: int = 0
    raw: dict[str, Any] = field(default_factory=dict)

    def evidence_key(self) -> str:
        """Return a paper-unique key; a venue source ID is not paper-unique."""
        return str(self.doi or self.url or self.raw.get("id") or self.title).strip()

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "url": self.url,
            "year": self.year,
            "venue": self.venue,
            "venue_tier": self.venue_tier,
            "source_id": self.source_id,
            "work_id": str(self.raw.get("id") or ""),
            "cited_by_count": self.cited_by_count,
            "relevance_score": self.relevance_score,
            "retrieval_rank": self.retrieval_rank,
            "doi": self.doi,
            "is_ai_paper": self.is_ai_paper,
            "ai_role": self.ai_role,
            "ai_method_evidence": self.ai_method_evidence,
            "addresses_problem": self.addresses_problem,
            "relation_to_problem": self.relation_to_problem,
            "relevance_reason": self.relevance_reason,
            "abstract_excerpt": self.abstract[:600],
        }


# ---------------------------------------------------------------------------
# OpenAlex abstract reconstruction (from inverted index)
# ---------------------------------------------------------------------------

def _reconstruct_abstract(inverted_index: dict | None) -> str:
    if not inverted_index:
        return ""
    pairs: list[tuple[int, str]] = []
    for word, positions in inverted_index.items():
        for pos in positions:
            pairs.append((pos, word))
    pairs.sort()
    return " ".join(w for _, w in pairs)


def _is_openalex_transport_error(exc: BaseException) -> bool:
    """Return True for OpenAlex failures that must not masquerade as zero hits."""
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code == 429 or 500 <= exc.code < 600
    if isinstance(exc, (TimeoutError, ConnectionError, urllib.error.URLError)):
        return True

    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if isinstance(status, int):
        return status == 429 or 500 <= status < 600
    direct_status = getattr(exc, "status_code", None)
    if isinstance(direct_status, int):
        return direct_status == 429 or 500 <= direct_status < 600

    name = type(exc).__name__
    if name in {
        "ProxyError",
        "ConnectTimeout",
        "ConnectionError",
        "ReadTimeout",
        "ChunkedEncodingError",
        "RemoteDisconnected",
        "ProtocolError",
        "ContentDecodingError",
    }:
        return True

    msg = str(exc).lower()
    return any(
        needle in msg
        for needle in (
            "proxyerror",
            "connection refused",
            "failed to establish a new connection",
            "remote end closed",
            "connection aborted",
            "timed out",
            "too many requests",
            "429",
            "502",
            "503",
            "504",
            "server error",
        )
    )


def _sanitize_openalex_query(query: str) -> str:
    """Normalize query text for OpenAlex's search endpoint.

    OpenAlex intermittently returns 5xx for wildcard-like asterisks in domain
    names such as "Sgr A*" / "Sagittarius A*". The asterisk is notation, not an
    intended wildcard, so stripping it preserves search intent and avoids a
    retry loop on otherwise valid problems.
    """
    cleaned = re.sub(r"\s+", " ", query.replace("*", " ")).strip()
    if len(cleaned) > 80:
        cleaned = cleaned[:80].rsplit(" ", 1)[0].strip()
    return cleaned or query


# ---------------------------------------------------------------------------
# OpenAlex query
# ---------------------------------------------------------------------------

def _fetch_candidates(
    problem_name: str,
    settings: ApiSettings,
    *,
    min_year: int,
    per_page: int,
    source_ids: list[str] | None = None,
    require_ai_terms: bool = True,
    require_abstract: bool = True,
    broad: bool = False,
    openalex_client: OpenAlexClient | None = None,
) -> list[VenueHit]:
    """Run a single OpenAlex query.

    Parameters
    ----------
    source_ids
        Optional explicit list of OpenAlex source IDs (e.g. ["S137773608"] to
        only hit Nature). When None, the full Tier1/Tier2 whitelist is used.
    require_ai_terms
        When True, restrict to papers whose title/abstract contain AI/ML
        keywords. Disable for journal-specific deep dives where you want the
        venue restriction alone.
    require_abstract
        When True, require an OpenAlex abstract. Exact-title rescue disables
        this because known flagship records can lack OpenAlex abstracts and
        are enriched by the downstream full-text fetcher.
    broad
        When True, search ALL of OpenAlex by relevance: NO venue whitelist and
        NO AI-term gate, and hits from non-Tier1/2 venues are KEPT with
        ``venue_tier="other"``. This is the right mode for Agent 2's broad,
        non-AI domain problems (clinical, materials, plasma, ...) that almost
        never appear in the AI-filtered Tier1/2 slice — the gated path
        systematically returns 0 for them. Overrides ``source_ids`` /
        ``require_ai_terms`` (forces both off).
    """
    query = _sanitize_openalex_query(problem_name)
    filter_parts = [f"publication_year:>{min_year - 1}"]
    if require_abstract:
        filter_parts.insert(0, "has_abstract:true")
    if not broad:
        if source_ids:
            source_filter = "|".join(s.upper() for s in source_ids)
        else:
            source_filter = tier_source_filter(include_tier2=True)
        filter_parts.append(f"primary_location.source.id:{source_filter}")
        if require_ai_terms:
            filter_parts.append(f"title_and_abstract.search:{_AI_TITLE_ABSTRACT_FILTER}")
    # Always sort by RELEVANCE — for a full-text `search` query, cited_by_count:desc
    # surfaces famous-but-off-topic papers (e.g. drone-racing RL for an AV-trajectory
    # query) even inside the gated Tier1/2 + AI-keyword slice: the keyword gate is
    # NOT a topical filter, so the most-cited AI papers in those venues float to the
    # top regardless of relevance. The assessor then sees an all-off-topic pool and
    # mislabels the problem Level 1 (Untouched). Citation is kept only as the FINAL
    # tiebreak in search_top_venue_ai_papers, after relevance.
    sort = "relevance_score:desc"
    params = {
        "search": query,
        "filter": ",".join(filter_parts),
        "sort": sort,
        "per-page": str(per_page),
    }
    try:
        client = openalex_client or OpenAlexClient(settings)
        payload = client.get_json("/works", params)
    except OpenAlexQuotaExhausted:
        raise
    except OpenAlexHttpError as exc:
        logger.error("OpenAlex rejected query for %r with HTTP %d",
                     problem_name[:80], exc.status_code)
        raise
    except Exception as exc:
        logger.warning("OpenAlex query failed for %r: %s", problem_name[:80], exc)
        if _is_openalex_transport_error(exc):
            raise NetworkUnavailableError(
                f"OpenAlex unavailable for query {problem_name[:80]!r}: {exc}"
            ) from exc
        raise

    hits: list[VenueHit] = []
    for item in payload.get("results", []):
        title = str(item.get("display_name") or "").strip()
        if re.match(
            r"^(?:author\s+|publisher\s+)?(?:correction|erratum|corrigendum|addendum|retraction)\b",
            title,
            flags=re.IGNORECASE,
        ):
            continue
        loc = item.get("primary_location") or {}
        source = loc.get("source") or {}
        sid_full = source.get("id") or ""
        sid = sid_full.rsplit("/", 1)[-1].upper() if sid_full else ""
        tier = classify_venue(sid)
        if not tier:
            if not broad:
                continue
            tier = "other"  # broad mode keeps non-whitelisted venues
        abstract = _reconstruct_abstract(item.get("abstract_inverted_index"))
        if require_abstract and not abstract:
            continue
        hits.append(
            VenueHit(
                title=title,
                url=loc.get("landing_page_url") or item.get("id", ""),
                year=item.get("publication_year"),
                venue=source.get("display_name") or venue_name(sid),
                venue_tier=tier,
                source_id=sid,
                cited_by_count=int(item.get("cited_by_count") or 0),
                abstract=abstract,
                doi=item.get("doi") or "",
                relevance_score=float(item.get("relevance_score") or 0.0),
                raw=item,
            )
        )
    return hits


# ---------------------------------------------------------------------------
# Lightweight LLM "is this really AI applied to the problem?" filter
# ---------------------------------------------------------------------------

_FILTER_SCHEMA: dict[str, Any] = {
    "name": "ai_relevance_filter",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "is_ai_paper": {"type": "boolean"},
            "addresses_problem": {"type": "boolean"},
            "relation_to_problem": {
                "type": "string",
                "enum": ["exact", "core_subproblem", "adjacent", "unrelated"],
            },
            "reason": {"type": "string"},
        },
        "required": [
            "is_ai_paper", "addresses_problem", "relation_to_problem", "reason",
        ],
    },
}

_BATCH_FILTER_SCHEMA: dict[str, Any] = {
    "name": "ai_relevance_batch_filter",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "results": {
                "type": "array",
                "minItems": 1,
                "maxItems": 20,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "candidate_index": {"type": "integer", "minimum": 0, "maximum": 19},
                        "is_ai_paper": {"type": "boolean"},
                        "ai_role": {
                            "type": "string",
                            "enum": ["central", "supporting", "absent_or_unclear"],
                        },
                        "ai_method_evidence": {"type": "string"},
                        "addresses_problem": {"type": "boolean"},
                        "relation_to_problem": {
                            "type": "string",
                            "enum": ["exact", "core_subproblem", "adjacent", "unrelated"],
                        },
                        "reason": {"type": "string"},
                    },
                    "required": [
                        "candidate_index", "is_ai_paper", "ai_role",
                        "ai_method_evidence", "addresses_problem",
                        "relation_to_problem", "reason",
                    ],
                },
            },
        },
        "required": ["results"],
    },
}


def _batch_filter_schema(candidate_count: int) -> dict[str, Any]:
    """Build an exact-length schema so strict decoding cannot omit a paper."""
    item_schema = _BATCH_FILTER_SCHEMA["schema"]["properties"]["results"]["items"]
    result_schema = {
        **_BATCH_FILTER_SCHEMA["schema"]["properties"]["results"],
        "minItems": candidate_count,
        "maxItems": candidate_count,
        "items": {
            **item_schema,
            "properties": {
                **item_schema["properties"],
                "candidate_index": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": candidate_count - 1,
                },
            },
        },
    }
    return {
        **_BATCH_FILTER_SCHEMA,
        "schema": {
            **_BATCH_FILTER_SCHEMA["schema"],
            "properties": {"results": result_schema},
        },
    }


def _normalise_grounding_text(value: str) -> str:
    without_tags = re.sub(r"<[^>]+>", " ", value)
    return re.sub(r"\s+", " ", without_tags).strip().casefold()


def _resolve_grounded_ai_method(hit: VenueHit, evidence: str) -> str:
    """Return paper-local AI evidence, correcting a batched quote if necessary."""
    source_text = f"{hit.title}\n{hit.abstract}"
    grounded_source = _normalise_grounding_text(source_text)
    grounded_evidence = _normalise_grounding_text(evidence)
    if (
        grounded_evidence
        and grounded_evidence in grounded_source
        and _AI_METHOD_PATTERN.search(grounded_evidence)
    ):
        return evidence.strip()
    source_match = _AI_METHOD_PATTERN.search(source_text)
    return source_match.group(0) if source_match else ""


def _canonical_title_key(title: str) -> str:
    normalised = unicodedata.normalize("NFKD", title).casefold()
    return "".join(character for character in normalised if character.isalnum())


def _filter_ai_papers_batch(
    problem_name: str,
    hits: list[VenueHit],
    settings: ApiSettings,
) -> list[VenueHit]:
    """Judge at most twenty candidate abstracts in one fail-closed LLM call."""
    if not hits:
        return []
    if len(hits) > 20:
        raise ValueError("batch relevance filter accepts at most 20 candidates")
    if not settings.openrouter_api_key:
        return hits

    candidate_block = "\n\n".join(
        f"[{index}] Paper title: {hit.title}\n"
        f"Venue: {hit.venue} ({hit.year})\n"
        f"Abstract: {hit.abstract[:1200]}"
        for index, hit in enumerate(hits)
    )
    system_prompt = (
        "You are a careful scientific reviewer. Judge every numbered candidate. "
        "Set is_ai_paper=true only when AI/ML is the central methodology. "
        "Also classify ai_role as central, supporting, or absent_or_unclear. "
        "is_ai_paper may be true only when ai_role=central. For ai_method_evidence, "
        "copy the shortest exact phrase from the supplied title or abstract that names "
        "the central AI/ML method; otherwise return an empty string. Optimization, "
        "simulation, statistics, or data processing alone are not AI/ML. "
        "Classify relation_to_problem as exact for the full queried problem, "
        "core_subproblem for an essential constituent task, adjacent for a related "
        "but non-essential application, or unrelated. addresses_problem must be true "
        "exactly for exact or core_subproblem. Shared vocabulary, generic AI hardware, "
        "reviews, commentaries, and merely plausible future applications do not qualify. "
        "Return exactly one result for every candidate_index, with no duplicates."
    )
    user_prompt = (
        f"Queried scientific problem: {problem_name}\n\n"
        f"Candidates ({len(hits)}):\n{candidate_block}\n\n"
        "For every candidate return candidate_index, is_ai_paper, ai_role, "
        "ai_method_evidence, addresses_problem, relation_to_problem, and a short reason."
    )
    requested_model = settings.openrouter_review_model or settings.openrouter_model
    payload = {
        "model": requested_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": max(settings.judge_max_tokens, 2400),
        "response_format": {
            "type": "json_schema",
            "json_schema": _batch_filter_schema(len(hits)),
        },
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

    def _do_call() -> list[VenueHit]:
        started = time.monotonic()
        try:
            raw = http_post_json(
                settings.openrouter_endpoint, payload, headers=headers,
                timeout=settings.llm_timeout_seconds,
            )
        except Exception:
            record_llm_call(
                stage="relevance_filter",
                latency_seconds=time.monotonic() - started,
                success=False,
            )
            raise
        resp = json.loads(raw)
        returned_model = str(resp.get("model") or "").strip()
        record_llm_call(
            stage="relevance_filter",
            returned_model=returned_model,
            usage=resp.get("usage") if isinstance(resp.get("usage"), dict) else {},
            latency_seconds=time.monotonic() - started,
        )
        if returned_model != requested_model:
            raise ValueError(
                f"LLM API returned model {returned_model!r} for requested {requested_model!r}"
            )
        content = resp.get("choices", [{}])[0].get("message", {}).get("content", "")
        if isinstance(content, str):
            stripped = strip_markdown_fence(content)
            try:
                content = json.loads(stripped)
            except json.JSONDecodeError:
                recovered = extract_trailing_json(content)
                if recovered is None:
                    raise
                content = json.loads(recovered)
        if not isinstance(content, dict) or not isinstance(content.get("results"), list):
            raise LLMOutputSchemaError(
                "batch relevance filter response must contain a results array"
            )

        by_index: dict[int, dict[str, Any]] = {}
        allowed_relations = {"exact", "core_subproblem", "adjacent", "unrelated"}
        for result in content["results"]:
            if not isinstance(result, dict):
                raise LLMOutputSchemaError(
                    "batch relevance filter result must be an object"
                )
            index = result.get("candidate_index")
            if type(index) is not int or index < 0 or index >= len(hits):
                raise LLMOutputSchemaError(
                    "batch relevance filter candidate_index is invalid"
                )
            if index in by_index:
                raise LLMOutputSchemaError(
                    "batch relevance filter candidate_index is duplicated"
                )
            if type(result.get("is_ai_paper")) is not bool:
                raise LLMOutputSchemaError(
                    "batch relevance filter is_ai_paper must be boolean"
                )
            ai_role = str(result.get("ai_role") or "")
            if ai_role not in {"central", "supporting", "absent_or_unclear"}:
                raise LLMOutputSchemaError(
                    "batch relevance filter ai_role is invalid"
                )
            if not isinstance(result.get("ai_method_evidence"), str):
                raise LLMOutputSchemaError(
                    "batch relevance filter ai_method_evidence must be a string"
                )
            if type(result.get("addresses_problem")) is not bool:
                raise LLMOutputSchemaError(
                    "batch relevance filter addresses_problem must be boolean"
                )
            relation = str(result.get("relation_to_problem") or "")
            if relation not in allowed_relations:
                raise LLMOutputSchemaError(
                    "batch relevance filter relation_to_problem is invalid"
                )
            expected_addresses = relation in {"exact", "core_subproblem"}
            if result["addresses_problem"] is not expected_addresses:
                original_relation = relation
                relation = (
                    "core_subproblem" if result["addresses_problem"] else "adjacent"
                )
                result = dict(result)
                result["relation_to_problem"] = relation
                result["reason"] = (
                    f"[reconciled relation {original_relation}->{relation} to match "
                    f"addresses_problem] {str(result.get('reason') or '')}"
                ).strip()
                record_relevance_reconciliation()
            by_index[index] = result
        if set(by_index) != set(range(len(hits))):
            raise LLMOutputSchemaError(
                "batch relevance filter must return every candidate exactly once"
            )

        kept: list[VenueHit] = []
        for index, hit in enumerate(hits):
            result = by_index[index]
            declared_ai = bool(result["is_ai_paper"])
            ai_role = str(result["ai_role"])
            ai_evidence = str(result["ai_method_evidence"])
            resolved_ai_evidence = _resolve_grounded_ai_method(hit, ai_evidence)
            reason = str(result.get("reason") or "")
            if resolved_ai_evidence and (
                _normalise_grounding_text(resolved_ai_evidence)
                != _normalise_grounding_text(ai_evidence)
            ):
                reason = (
                    "[reconciled ai_method_evidence to a paper-local source phrase] "
                    f"{reason}"
                ).strip()
                record_relevance_reconciliation()
            final_ai = bool(
                declared_ai
                and ai_role == "central"
                and resolved_ai_evidence
                and not _NEGATED_AI_ROLE_PATTERN.search(reason)
            )
            if final_ai is not declared_ai:
                reason = (
                    "[reconciled is_ai_paper true->false: central AI method was not "
                    f"consistently grounded in title/abstract] {reason}"
                ).strip()
                record_relevance_reconciliation()
            hit.is_ai_paper = final_ai
            hit.ai_role = ai_role
            hit.ai_method_evidence = resolved_ai_evidence
            hit.addresses_problem = result["addresses_problem"]
            hit.relation_to_problem = str(result["relation_to_problem"])
            hit.relevance_reason = reason
            if hit.is_ai_paper and hit.addresses_problem:
                kept.append(hit)
        return kept

    return call_with_retry(
        _do_call,
        label=f"AI-relevance batch filter [{len(hits)} papers]",
        subfield=problem_name[:80],
        max_retries=settings.retries,
    )


def _is_ai_paper_llm(
    problem_name: str,
    hit: VenueHit,
    settings: ApiSettings,
) -> tuple[bool, bool, str, str]:
    if not settings.openrouter_api_key:
        return True, True, "exact", "no_llm"
    system_prompt = (
        "You are a careful scientific reviewer. Your ONLY job is to decide "
        "whether a paper's PRIMARY METHODOLOGY is AI / machine learning / deep "
        "learning / neural networks / transformer / diffusion / reinforcement "
        "learning / LLM / AI agent / foundation model.\n\n"
        "Return is_ai_paper=true only when AI/ML is the central method.\n\n"
        "Return is_ai_paper=false ONLY when the paper does not use AI/ML methods "
        "at all (e.g. clinical trials, epidemiology, biological mechanism papers, "
        "narrative reviews, guidelines, commentaries, pure wet-lab studies).\n\n"
        "Classify relation_to_problem as exact when the paper directly studies the "
        "full queried problem; core_subproblem when it directly solves an essential "
        "constituent task whose success materially advances the queried problem; "
        "adjacent for a related application that is not an essential constituent; "
        "or unrelated. Return addresses_problem=true exactly for exact or "
        "core_subproblem. Shared vocabulary, generic AI hardware, or a method that "
        "is merely plausible for the problem is not enough."
    )
    user_prompt = (
        f"Queried scientific problem: {problem_name}\n\n"
        f"Paper title: {hit.title}\n"
        f"Venue: {hit.venue} ({hit.year})\n"
        f"Abstract: {hit.abstract[:1500]}\n\n"
        "Does this paper use AI/ML as its primary method, and does it directly "
        "address the queried problem? Return JSON with is_ai_paper (bool), "
        "addresses_problem (bool), relation_to_problem, and reason (one short sentence)."
    )
    payload = {
        "model": settings.openrouter_review_model or settings.openrouter_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": settings.judge_max_tokens,
        "response_format": {"type": "json_schema", "json_schema": _FILTER_SCHEMA},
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
    def _do_call() -> tuple[bool, bool, str, str]:
        started = time.monotonic()
        try:
            raw = http_post_json(
                settings.openrouter_endpoint, payload, headers=headers,
                timeout=settings.llm_timeout_seconds,
            )
        except Exception:
            record_llm_call(
                stage="relevance_filter",
                latency_seconds=time.monotonic() - started,
                success=False,
            )
            raise
        resp = json.loads(raw)
        returned_model = str(resp.get("model") or "").strip()
        requested_model = settings.openrouter_review_model or settings.openrouter_model
        record_llm_call(
            stage="relevance_filter",
            returned_model=returned_model,
            usage=resp.get("usage") if isinstance(resp.get("usage"), dict) else {},
            latency_seconds=time.monotonic() - started,
        )
        if returned_model != requested_model:
            raise ValueError(
                f"LLM API returned model {returned_model!r} for requested {requested_model!r}"
            )
        content = resp.get("choices", [{}])[0].get("message", {}).get("content", "")
        if isinstance(content, str):
            stripped = strip_markdown_fence(content)
            try:
                content = json.loads(stripped)
            except json.JSONDecodeError:
                recovered = extract_trailing_json(content)
                if recovered is None:
                    raise
                content = json.loads(recovered)
        if not isinstance(content, dict):
            raise ValueError("relevance filter response must be a JSON object")
        if type(content.get("is_ai_paper")) is not bool:
            raise ValueError("relevance filter is_ai_paper must be boolean")
        if type(content.get("addresses_problem")) is not bool:
            raise ValueError("relevance filter addresses_problem must be boolean")
        relation = str(content.get("relation_to_problem") or "")
        allowed_relations = {"exact", "core_subproblem", "adjacent", "unrelated"}
        if relation not in allowed_relations:
            raise ValueError("relevance filter relation_to_problem is invalid")
        expected_addresses = relation in {"exact", "core_subproblem"}
        if content["addresses_problem"] is not expected_addresses:
            raise ValueError(
                "relevance filter addresses_problem is inconsistent with relation_to_problem"
            )
        return (
            content["is_ai_paper"],
            content["addresses_problem"],
            relation,
            str(content.get("reason", "")),
        )
    # No silent fallback: transient errors retry forever inside call_with_retry,
    # non-transient errors propagate to the cluster-level handler in pipeline.py
    # which marks the cluster as failed instead of polluting jsonl with a
    # default-keep decision.
    return call_with_retry(
        _do_call,
        label=f"AI-relevance filter [{hit.title[:40]}]",
        subfield=problem_name[:80],
        max_retries=settings.retries,
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def search_top_venue_ai_papers(
    problem_name: str,
    settings: ApiSettings,
    *,
    top_k: int = 3,
    min_year: int = 2018,
    use_llm_filter: bool = True,
    candidate_pool: int = 20,
    use_web_search: bool = True,
    use_deep_search: bool = True,
    max_rounds: int = 2,
    openalex_client: OpenAlexClient | None = None,
    trace: dict[str, Any] | None = None,
    planned_queries: list[str] | None = None,
    on_query_plan: Callable[[list[str]], None] | None = None,
) -> list[VenueHit]:
    """Search for Tier1/Tier2 AI papers on the given problem.

    Strategy:
      1. If ``use_deep_search`` is True and the LLM key is available, run an
         agentic multi-round search (DeepResearch-style) where the LLM picks
         a tool + query each round.
      2. Otherwise fall back to the one-shot OpenAlex Tier-search + optional
         citation-enabled web search.
      3. Filter at most 20 candidates in one batch for whether AI is the central
         method and whether the paper directly addresses the problem.
      4. Return top_k sorted by problem relation, tier, topical relevance, then
         citation count.
    """
    if not problem_name.strip():
        return []

    hits: list[VenueHit] = []
    deep_search_attempted = bool(use_deep_search and settings.openrouter_api_key)
    if deep_search_attempted:
        from .deep_searcher import run_deep_search
        # Let exceptions propagate — if deep search crashes hard (non-transient
        # planner error, network down past the retry window) we want the
        # cluster to fail and be retried by --resume, not silently downgrade
        # to a one-shot result that may be of much lower quality.
        hits = run_deep_search(
            problem_name, settings,
            max_rounds=max_rounds, min_year=min_year,
            candidate_limit=candidate_pool,
            openalex_client=openalex_client,
            trace=trace,
            planned_queries=planned_queries,
            on_query_plan=on_query_plan,
        )
        logger.info("deep search collected %d candidates", len(hits))

    if not hits and not deep_search_attempted:
        # Explicit one-shot path: only entered when deep_search was disabled
        # or returned 0 candidates (legitimate "no Tier1/Tier2 AI paper on
        # this topic" outcome, not a failure mask).
        openalex_hits = _fetch_candidates(
            problem_name, settings, min_year=min_year, per_page=candidate_pool,
            openalex_client=openalex_client,
        )
        web_hits: list[VenueHit] = []
        if use_web_search and settings.web_search_api_key:
            from .web_searcher import search_via_web
            # Let exceptions propagate; the call_with_retry inside
            # search_via_web has already burned through transient retries.
            web_hits = search_via_web(
                problem_name,
                settings,
                limit=candidate_pool // 2,
                openalex_client=openalex_client,
            )
            logger.info("one-shot web search returned %d papers", len(web_hits))
        from .web_searcher import merge_hits
        hits = merge_hits(openalex_hits, web_hits)

    if not hits:
        return []

    # Fixed-budget deep search has already interleaved query-local ranks.  The
    # explicit one-shot path alone uses its single-query OpenAlex score.
    if not deep_search_attempted:
        hits.sort(
            key=lambda h: (
                -h.relevance_score,
                {"tier1": 0, "tier2": 1, "other": 2}.get(h.venue_tier, 3),
                -h.cited_by_count,
                h.evidence_key().casefold(),
            )
        )
        for rank, hit in enumerate(hits, 1):
            hit.retrieval_rank = rank
    hits = hits[: min(20, max(1, candidate_pool))]
    if trace is not None:
        trace["candidate_pool_before_filter"] = [hit.to_dict() for hit in hits]

    judged_hits = list(hits)
    if use_llm_filter and settings.openrouter_api_key:
        hits = _filter_ai_papers_batch(problem_name, hits, settings)
    if trace is not None:
        trace["candidate_pool_judgments"] = [
            hit.to_dict() for hit in judged_hits
        ]
        trace["candidate_pool_after_filter"] = [hit.to_dict() for hit in hits]

    # The batch judge supplies the strongest comparable semantic signal. An
    # exact Tier2 paper should outrank a Tier1 paper on only a core subproblem;
    # venue, OpenAlex relevance, and citations break ties within that relation.
    tier_priority = {"tier1": 0, "tier2": 1, "other": 2}
    hits.sort(
        key=lambda h: (
            _RELATION_PRIORITY.get(h.relation_to_problem, 4),
            tier_priority.get(h.venue_tier, 3),
            h.retrieval_rank or 10**9,
            -h.cited_by_count,
            h.evidence_key().casefold(),
        )
    )
    selected: list[VenueHit] = []
    seen_titles: set[str] = set()
    duplicate_titles: list[str] = []
    for hit in hits:
        title_key = _canonical_title_key(hit.title)
        if title_key and title_key in seen_titles:
            duplicate_titles.append(hit.title)
            continue
        if title_key:
            seen_titles.add(title_key)
        selected.append(hit)
        if len(selected) >= top_k:
            break
    if trace is not None:
        trace["duplicate_candidates_removed"] = duplicate_titles
        trace["selected_candidates"] = [hit.to_dict() for hit in selected]
    return selected
