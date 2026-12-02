"""Two-intent, all-method OpenAlex retrieval with raw trace preservation."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Any, Callable

from ..solved_agent.openalex_client import OpenAlexClient
from .llm import RETRIEVAL_INTENTS


FulltextFetcher = Callable[[dict[str, Any]], tuple[str, str, list[dict[str, Any]]]]


@dataclass(frozen=True)
class RetrievalPacket:
    identity: dict[str, str]
    retrieval_cutoff: str
    retrieved_at: str
    retrieval_backend: str
    retrieval_success: bool
    search_trace: list[dict[str, Any]]
    candidates: list[dict[str, Any]]


def _abstract(index: Any) -> str:
    if not isinstance(index, dict):
        return ""
    pairs: list[tuple[int, str]] = []
    for word, positions in index.items():
        if not isinstance(positions, list):
            continue
        for position in positions:
            if isinstance(position, int):
                pairs.append((position, str(word)))
    return " ".join(word for _, word in sorted(pairs))


def _doi(value: Any) -> str:
    text = str(value or "").strip()
    return re.sub(r"^https?://(?:dx\.)?doi\.org/", "", text, flags=re.IGNORECASE)


def _candidate(
    item: dict[str, Any], intent: str, variant: str, rank: int,
) -> dict[str, Any] | None:
    title = str(item.get("display_name") or item.get("title") or "").strip()
    if not title:
        return None
    primary = item.get("primary_location")
    primary = primary if isinstance(primary, dict) else {}
    source = primary.get("source")
    source = source if isinstance(source, dict) else {}
    return {
        "work_id": str(item.get("id") or "").strip(),
        "title": title,
        "doi": _doi(item.get("doi")),
        "url": str(primary.get("landing_page_url") or item.get("doi") or item.get("id") or "").strip(),
        "year": item.get("publication_year"),
        "venue": str(source.get("display_name") or "").strip(),
        "source_id": str(source.get("id") or "").rsplit("/", 1)[-1],
        "paper_type": str(item.get("type") or "").strip(),
        "cited_by_count": int(item.get("cited_by_count") or 0),
        "relevance_score": float(item.get("relevance_score") or 0.0),
        "abstract": _abstract(item.get("abstract_inverted_index")),
        "retrieval_intents": [intent],
        "retrieval_ranks": {intent: rank},
        "retrieval_query_ranks": {f"{intent}:{variant}": rank},
        "openalex_raw": item,
    }


def _key(candidate: dict[str, Any]) -> str:
    if candidate.get("doi"):
        return "doi:" + str(candidate["doi"]).casefold()
    if candidate.get("work_id"):
        return "work:" + str(candidate["work_id"]).casefold()
    return "title:" + " ".join(str(candidate["title"]).casefold().split())


def _validate_cutoff(value: str) -> str:
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError as exc:
        raise ValueError("retrieval_cutoff must be YYYY-MM-DD") from exc


def retrieve_candidates(
    *,
    identity: dict[str, str],
    queries: list[dict[str, str]],
    retrieval_cutoff: str,
    openalex_client: OpenAlexClient,
    fulltext_fetcher: FulltextFetcher,
    per_intent: int = 5,
    fulltext_limit: int = 6,
    abstract_recovery: Callable[[dict[str, Any]], list[dict[str, Any]]] | None = None,
) -> RetrievalPacket:
    cutoff = _validate_cutoff(retrieval_cutoff)
    if len(queries) != 2 or {row.get("intent") for row in queries} != set(RETRIEVAL_INTENTS):
        raise ValueError("retrieval requires exactly the two named intents")
    merged: dict[str, dict[str, Any]] = {}
    trace: list[dict[str, Any]] = []
    for row in queries:
        intent = str(row["intent"])
        searches = [("primary", row.get("query"))]
        for variant, raw_query in searches:
            query = " ".join(str(raw_query).replace("*", " ").split()).strip()
            if len(query) < 3:
                raise ValueError(f"empty retrieval query for {intent}/{variant}")
            params = {
                "search": query[:300],
                "filter": f"to_publication_date:{cutoff}",
                "sort": "relevance_score:desc",
                "per-page": str(per_intent),
            }
            started_at = datetime.now(timezone.utc).isoformat()
            payload = openalex_client.get_json("/works", params)
            results = payload.get("results") if isinstance(payload, dict) else None
            if not isinstance(results, list):
                raise RuntimeError(f"OpenAlex returned no results array for {intent}/{variant}")
            trace.append({
                "intent": intent,
                "query_variant": variant,
                "query": query,
                "request": params,
                "status": "success",
                "hit_count": len(results),
                "started_at": started_at,
                "completed_at": datetime.now(timezone.utc).isoformat(),
            })
            for rank, item in enumerate(results, start=1):
                if not isinstance(item, dict):
                    continue
                candidate = _candidate(item, intent, variant, rank)
                if candidate is None:
                    continue
                key = _key(candidate)
                if key not in merged:
                    merged[key] = candidate
                    continue
                existing = merged[key]
                if intent not in existing["retrieval_intents"]:
                    existing["retrieval_intents"].append(intent)
                prior_rank = existing["retrieval_ranks"].get(intent)
                existing["retrieval_ranks"][intent] = min(rank, prior_rank or rank)
                query_key = f"{intent}:{variant}"
                query_ranks = existing.setdefault("retrieval_query_ranks", {})
                prior_query_rank = query_ranks.get(query_key)
                query_ranks[query_key] = min(rank, prior_query_rank or rank)
    candidates = sorted(
        merged.values(),
        key=lambda item: (-len(item["retrieval_intents"]), -item["relevance_score"], -item["cited_by_count"]),
    )
    for index, candidate in enumerate(candidates):
        if index < fulltext_limit:
            status, excerpt, attempts = fulltext_fetcher(candidate)
        else:
            attempts = [{"status": "not_selected_by_fulltext_budget"}]
            if abstract_recovery is not None and not candidate.get("abstract"):
                attempts.extend(abstract_recovery(candidate))
                if not candidate.get("abstract"):
                    candidate["evidence_unavailable"] = True
                    attempts.append({"status": "evidence_unavailable_after_web_recovery"})
            status = "abstract_only" if candidate.get("abstract") else "metadata_only"
            excerpt = ""
        if status not in {"fulltext", "abstract_only", "metadata_only"}:
            raise ValueError("fulltext fetcher returned invalid evidence status")
        candidate["evidence_status"] = status
        candidate["fulltext_excerpt"] = excerpt
        candidate["fulltext_attempts"] = attempts
        # The fresh OpenAlex object is needed only to resolve current PDF locations.
        # Persist the normalized evidence fields above, not large redundant authorship/
        # concept/location payloads repeated across retrieved and screened journal rows.
        candidate.pop("openalex_raw", None)
    return RetrievalPacket(
        identity={key: str(identity[key]) for key in ("item_id", "canonical_problem", "domain", "topic_id")},
        retrieval_cutoff=cutoff,
        retrieved_at=datetime.now(timezone.utc).isoformat(),
        retrieval_backend="openalex",
        retrieval_success=True,
        search_trace=trace,
        candidates=candidates,
    )
