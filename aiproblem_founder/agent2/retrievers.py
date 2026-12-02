"""Multi-source retrieval for Agent 2.

Reuses the same provider classes as Agent 1 but surfaces a
criterion-aware interface: each search call is tagged with the Hassabis
criterion it was issued for so evidence can be bucketed correctly.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from ..agent1.retrievers import (
    ArxivRetriever,
    CombinedRetriever,
    OpenAlexRetriever,
    PubMedRetriever,
    Retriever,
    SemanticScholarRetriever,
    StaticDemoRetriever,
)
from ..shared.models import SourceRecord
from ..shared.settings import ApiSettings


@dataclass
class TaggedRecord:
    """A source record annotated with the criterion it was retrieved for."""
    record: SourceRecord
    criterion: str  # "search_space" | "objective" | "data" | "general"
    query: str = ""
    raw_evidence: dict[str, Any] = field(default_factory=dict)


class WebSearchRetriever(Retriever):
    """Retrieve cited sources using a separately configured search endpoint."""

    def __init__(self, settings: ApiSettings) -> None:
        self._settings = settings

    def search(self, query: str, limit: int = 5) -> list[SourceRecord]:
        api_key = self._settings.web_search_api_key
        if not api_key or not self._settings.web_search_endpoint or not self._settings.web_search_model:
            raise ValueError("Configure the web-search key, endpoint and model before using the web provider")

        payload = {
            "model": self._settings.web_search_model,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"Find scientific evidence for: {query}\n"
                        "Summarize key findings with citations. "
                        "Focus on peer-reviewed research, technical papers, and authoritative sources."
                    ),
                }
            ],
            "max_tokens": 1024,
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        from ..shared.http_utils import http_post_json
        raw = http_post_json(
            self._settings.web_search_endpoint,
            payload,
            headers=headers,
            timeout=self._settings.llm_timeout_seconds,
        )
        data = json.loads(raw)
        records: list[SourceRecord] = []
        annotations = data.get("choices", [{}])[0].get("message", {}).get("annotations", [])
        for ann in annotations[:limit]:
            if ann.get("type") != "url_citation":
                continue
            citation = ann.get("url_citation", {})
            url = citation.get("url", "")
            title = citation.get("title", url)
            content = citation.get("content", "")
            if not url:
                continue
            records.append(SourceRecord(
                source="web",
                source_id=url,
                title=title,
                abstract=content,
                url=url,
            ))
        return records



def build_retriever(settings: ApiSettings, providers: list[str] | None = None) -> CombinedRetriever:
    """Build a CombinedRetriever from the given provider list."""
    provider_names = providers or ["openalex", "arxiv", "semantic_scholar"]
    retrievers: list[Retriever] = []
    for provider in provider_names:
        normalized = provider.strip().lower().replace("-", "_")
        if normalized == "openalex":
            retrievers.append(OpenAlexRetriever(settings))
        elif normalized == "arxiv":
            retrievers.append(ArxivRetriever(settings))
        elif normalized in {"semantic_scholar", "semanticscholar", "s2"}:
            retrievers.append(SemanticScholarRetriever(settings))
        elif normalized in {"web_search", "websearch", "web"}:
            retrievers.append(WebSearchRetriever(settings))
        elif normalized == "pubmed":
            retrievers.append(PubMedRetriever(settings))
        elif normalized == "demo":
            retrievers.append(StaticDemoRetriever.from_path())
        else:
            raise ValueError(f"Unknown provider: {provider}")
    if settings.include_demo_fallback:
        retrievers.append(StaticDemoRetriever.from_path())
    return CombinedRetriever(retrievers)


def retrieve_for_criterion(
    retriever: CombinedRetriever,
    queries: list[str],
    criterion: str,
    limit_per_query: int = 5,
) -> list[TaggedRecord]:
    """Run a list of queries for a single criterion; de-duplicate by source_id."""
    seen: set[str] = set()
    results: list[TaggedRecord] = []
    for query in queries:
        for record in retriever.search(query, limit=limit_per_query):
            key = record.source_id or f"{record.source}:{record.title}"
            if key in seen:
                continue
            seen.add(key)
            results.append(TaggedRecord(record=record, criterion=criterion, query=query))
    return results
