"""Retrieval providers for Agent 1.

Wraps OpenAlex, arXiv, Semantic Scholar and the offline demo corpus.
CombinedRetriever fans out to all configured providers and de-duplicates
results before returning them to the pipeline.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date, timedelta
from pathlib import Path

from ..shared.models import SourceRecord
from ..shared.settings import ApiSettings
from ..shared.text import normalize_phrase, normalize_whitespace, similarity
from ..shared.http_utils import http_get as _http_get


ROOT = Path(__file__).resolve().parent.parent.parent
DEMO_RECORDS_PATH = ROOT / "examples" / "demo_records.json"


class Retriever:
    name = "retriever"


    def search(self, query: str, limit: int = 10) -> list[SourceRecord]:  # pragma: no cover
        raise NotImplementedError


def _reconstruct_openalex_abstract(inverted_index: dict | None) -> str:
    if not inverted_index:
        return ""
    positions: dict[int, str] = {}
    for word, indices in inverted_index.items():
        for index in indices:
            positions[int(index)] = word
    return normalize_whitespace(" ".join(positions[index] for index in sorted(positions)))


class OpenAlexRetriever(Retriever):
    """OpenAlex retriever with support for three stratified paper categories.

    Category A – Highly-cited classics: sorted by citation count descending.
    Category B – Recent papers (last 2 years): sorted by publication date.
    Category C – Survey / Review / Perspective papers: type filter = review.
    """

    name = "openalex"

    # Current year window used to define "recent"
    _RECENT_YEAR_WINDOW = 2

    def __init__(
        self, settings: ApiSettings | None = None, *,
        from_publication_date: str | None = None,
        to_publication_date: str | None = None,
        monthly_limit: int = 10,
    ):
        self.settings = settings or ApiSettings.from_env()
        if bool(from_publication_date) != bool(to_publication_date):
            raise ValueError("Both publication dates are required for incremental discovery")
        self.date_start = date.fromisoformat(from_publication_date) if from_publication_date else None
        self.date_end = date.fromisoformat(to_publication_date) if to_publication_date else None
        if self.date_start and self.date_start > self.date_end:
            raise ValueError("Publication start must not be after end")
        if monthly_limit < 1 or monthly_limit > 200:
            raise ValueError("monthly_limit must be between 1 and 200")
        self.monthly_limit = monthly_limit

    def search_topic_date_window(self, topic_id: str) -> list[SourceRecord]:
        """Sample each calendar month in an explicit inclusive publication window.

        Unlike legacy retrieval, failures propagate after the shared HTTP retry
        budget. An API outage must not be checkpointed as an empty month.
        """
        if not self.date_start or not self.date_end:
            raise ValueError("An explicit publication window is required")
        records: list[SourceRecord] = []
        seen: set[str] = set()
        start = self.date_start
        while start <= self.date_end:
            next_month = (start.replace(day=28) + timedelta(days=4)).replace(day=1)
            end = min(self.date_end, next_month - timedelta(days=1))
            url = self._build_topic_url(
                topic_id, self.monthly_limit,
                extra_filter=(f"from_publication_date:{start.isoformat()},"
                              f"to_publication_date:{end.isoformat()},type:article|review|preprint"),
                sort="cited_by_count:desc",
            )
            payload = json.loads(_http_get(
                url, headers=self._headers(), timeout=self.settings.timeout_seconds,
                retries=self.settings.retries,
            ).decode("utf-8"))
            if not isinstance(payload.get("results"), list):
                raise ValueError("OpenAlex response is missing results")
            accepted = 0
            for item in payload["results"]:
                published = date.fromisoformat(item["publication_date"])
                if not start <= published <= end:
                    raise ValueError(f"OpenAlex returned a paper outside {start}..{end}")
                abstract = _reconstruct_openalex_abstract(item.get("abstract_inverted_index"))
                source_id = item.get("doi") or item.get("id")
                if not abstract or not source_id or source_id in seen:
                    continue
                raw = dict(item)
                raw.update(_topic_sourced=True, _topic_id=topic_id,
                           _paper_category=f"monthly_{start:%Y-%m}",
                           _publication_window=[self.date_start.isoformat(), self.date_end.isoformat()])
                records.append(SourceRecord(
                    source="openalex", source_id=source_id, title=item.get("display_name", ""),
                    abstract=abstract,
                    url=(item.get("primary_location") or {}).get("landing_page_url") or item["id"],
                    published_year=published.year, topic_id=topic_id, raw=raw,
                ))
                seen.add(source_id)
                accepted += 1
                if accepted >= self.monthly_limit:
                    break
            start = next_month
        return records

    def _headers(self) -> dict[str, str]:
        return {"User-Agent": self.settings.user_agent}

    def _build_url(self, query: str, limit: int, extra_filter: str = "", sort: str = "") -> str:
        """Construct an OpenAlex /works search URL with the given parameters."""
        base_filter = "has_abstract:true"
        full_filter = f"{base_filter},{extra_filter}" if extra_filter else base_filter
        params: dict[str, str] = {
            "search": query,
            "per-page": str(min(limit * 3, 200)),
            "filter": full_filter,
        }
        if sort:
            params["sort"] = sort
        if self.settings.openalex_api_key:
            params["api_key"] = self.settings.openalex_api_key
        if self.settings.openalex_email:
            params["mailto"] = self.settings.openalex_email
        return self.settings.openalex_endpoint.rstrip("/") + "/works?" + urllib.parse.urlencode(params)

    def _build_topic_url(self, topic_id: str, limit: int, extra_filter: str = "", sort: str = "") -> str:
        """Construct an OpenAlex /works filter URL using a topic ID.

        Uses ``filter=topics.id:TXXXXX`` which returns papers semantically
        tagged to that topic by OpenAlex — more precise than free-text search.

        Accepts both short IDs (``T10462``) and full URIs
        (``https://openalex.org/T10462``).
        """
        # Normalise to short form: "T10462"
        tid = topic_id.strip()
        if tid.startswith("http"):
            tid = tid.rstrip("/").rsplit("/", 1)[-1]
        tid = tid.upper()

        base_filter = f"has_abstract:true,topics.id:{tid}"
        full_filter = f"{base_filter},{extra_filter}" if extra_filter else base_filter
        params: dict[str, str] = {
            "per-page": str(min(limit * 3, 200)),
            "filter": full_filter,
        }
        if sort:
            params["sort"] = sort
        if self.settings.openalex_api_key:
            params["api_key"] = self.settings.openalex_api_key
        if self.settings.openalex_email:
            params["mailto"] = self.settings.openalex_email
        return self.settings.openalex_endpoint.rstrip("/") + "/works?" + urllib.parse.urlencode(params)

    def _fetch_records(self, url: str, limit: int, paper_category: str = "") -> list[SourceRecord]:
        """Fetch and parse SourceRecord objects from a single OpenAlex URL.

        Requests up to 3× the desired limit so that papers without abstracts
        (filtered out below) don't reduce the final count below ``limit``.
        """
        try:
            payload = json.loads(
                _http_get(url, headers=self._headers(), timeout=self.settings.timeout_seconds, retries=self.settings.retries).decode("utf-8")
            )
        except (urllib.error.URLError, json.JSONDecodeError):
            return []

        records: list[SourceRecord] = []
        # Iterate over all returned results (URL already requests an overfetch budget),
        # filter out missing abstracts, then truncate to the caller's limit.
        for item in payload.get("results", []):
            source_id = item.get("doi") or item.get("id") or ""
            abstract = _reconstruct_openalex_abstract(item.get("abstract_inverted_index"))
            if not abstract:
                continue
            raw = dict(item)
            if paper_category:
                raw["_paper_category"] = paper_category
            records.append(
                SourceRecord(
                    source="openalex",
                    source_id=source_id,
                    title=item.get("display_name", ""),
                    abstract=abstract,
                    url=(item.get("primary_location") or {}).get("landing_page_url") or item.get("id", ""),
                    published_year=item.get("publication_year"),
                    score=float(item.get("relevance_score") or 0.0),
                    raw=raw,
                )
            )
            if len(records) >= limit:
                break
        return records

    # ------------------------------------------------------------------
    # Public search methods
    # ------------------------------------------------------------------

    def search(self, query: str, limit: int = 10) -> list[SourceRecord]:
        """Generic search – wraps category A (highly-cited) for backward compat."""
        return self.search_highly_cited(query, limit=limit)

    def search_highly_cited(self, query: str, limit: int = 10) -> list[SourceRecord]:
        """Category A: highly-cited classics, sorted by citation count descending."""
        url = self._build_url(query, limit, sort="cited_by_count:desc")
        return self._fetch_records(url, limit, paper_category="highly_cited")

    def search_recent(self, query: str, limit: int = 10, year_window: int | None = None) -> list[SourceRecord]:
        """Category B: papers from the last N years, sorted by publication date descending."""
        import datetime
        window = year_window if year_window is not None else self._RECENT_YEAR_WINDOW
        cutoff_year = datetime.date.today().year - window
        extra_filter = f"publication_year:>{cutoff_year}"
        url = self._build_url(query, limit, extra_filter=extra_filter, sort="publication_date:desc")
        return self._fetch_records(url, limit, paper_category="recent")

    def search_surveys(self, query: str, limit: int = 10) -> list[SourceRecord]:
        """Category C: survey / review / perspective papers (OpenAlex type = review)."""
        extra_filter = "type:review"
        url = self._build_url(query, limit, extra_filter=extra_filter, sort="cited_by_count:desc")
        return self._fetch_records(url, limit, paper_category="survey")

    def search_stratified(
        self,
        query: str,
        limit_per_category: int = 5,
        year_window: int | None = None,
    ) -> list[SourceRecord]:
        """Fetch all three categories and return deduplicated results.

        Deduplication is by source_id (DOI preferred).  Order: A → B → C.
        """
        seen: set[str] = set()
        merged: list[SourceRecord] = []

        for records in (
            self.search_highly_cited(query, limit=limit_per_category),
            self.search_recent(query, limit=limit_per_category, year_window=year_window),
            self.search_surveys(query, limit=limit_per_category),
        ):
            for record in records:
                key = record.source_id or f"openalex:{record.title}"
                if key in seen:
                    continue
                seen.add(key)
                merged.append(record)

        return merged

    # ------------------------------------------------------------------
    # Topic-based retrieval (uses filter=topics.id:TXXXXX)
    # ------------------------------------------------------------------

    def search_by_topic(
        self,
        topic_id: str,
        limit: int = 10,
        sort: str = "cited_by_count:desc",
        paper_category: str = "topic",
    ) -> list[SourceRecord]:
        """Retrieve papers for a single OpenAlex topic ID.

        Uses ``filter=topics.id:TXXXXX`` — semantically precise retrieval that
        bypasses free-text search entirely.  Default sort: highly-cited.

        All returned records are stamped with ``raw["_topic_sourced"] = True``
        and ``raw["_topic_id"] = topic_id`` so that downstream filters can
        relax the domain-keyword gate for these already-validated papers.
        """
        import time
        time.sleep(0.2)
        url = self._build_topic_url(topic_id, limit, sort=sort)
        records = self._fetch_records(url, limit, paper_category=paper_category)
        for record in records:
            record.raw["_topic_sourced"] = True
            record.raw["_topic_id"] = topic_id
            record.topic_id = topic_id
        return records

    def search_topic_yearly_slices(
        self,
        topic_id: str,
        start_year: int = 2020,
        limit_per_year: int = 20,
    ) -> list[SourceRecord]:
        """Per-year slices from start_year to the current year, sorted by citation count.

        Each year is a separate API call so every year contributes equally,
        avoiding the bias toward a single time window.  Papers are stamped with
        ``_paper_category = "yearly_YYYY"`` for traceability.
        """
        import datetime
        import time
        current_year = datetime.date.today().year
        seen: set[str] = set()
        merged: list[SourceRecord] = []
        for year in range(start_year, current_year + 1):
            time.sleep(0.2)
            url = self._build_topic_url(
                topic_id, limit_per_year,
                extra_filter=f"publication_year:{year}",
                sort="cited_by_count:desc",
            )
            for record in self._fetch_records(url, limit_per_year, paper_category=f"yearly_{year}"):
                key = record.source_id or f"openalex:{record.title}"
                if key not in seen:
                    seen.add(key)
                    record.raw["_topic_sourced"] = True
                    record.raw["_topic_id"] = topic_id
                    record.topic_id = topic_id
                    merged.append(record)
        return merged

    def search_topic_stratified(
        self,
        topic_id: str,
        limit_per_category: int = 5,
        year_window: int | None = None,
        yearly_start_year: int = 2020,
        yearly_limit_per_year: int = 20,
    ) -> list[SourceRecord]:
        """Stratified retrieval for a single topic ID.

        Three categories:
          A — highly-cited classics (``limit_per_category`` papers)
          B — per-year slices from ``yearly_start_year`` to present
              (``yearly_limit_per_year`` papers per year, sorted by citations)
          C — survey/review papers (``limit_per_category`` papers)

        Deduplication by source_id (DOI preferred) across all categories.
        ``year_window`` is kept for backward compatibility but unused when
        yearly slices are active.
        """
        if self.date_start:
            return self.search_topic_date_window(topic_id)
        seen: set[str] = set()
        merged: list[SourceRecord] = []

        # Category A — highly-cited classics
        for record in self.search_by_topic(
            topic_id, limit=limit_per_category,
            sort="cited_by_count:desc", paper_category="highly_cited"
        ):
            key = record.source_id or f"openalex:{record.title}"
            if key not in seen:
                seen.add(key)
                merged.append(record)

        # Category B — per-year slices (replaces single recent-window fetch)
        for record in self.search_topic_yearly_slices(
            topic_id,
            start_year=yearly_start_year,
            limit_per_year=yearly_limit_per_year,
        ):
            key = record.source_id or f"openalex:{record.title}"
            if key not in seen:
                seen.add(key)
                merged.append(record)

        # Category C — survey/review papers
        url = self._build_topic_url(
            topic_id, limit_per_category,
            extra_filter="type:review", sort="cited_by_count:desc"
        )
        for record in self._fetch_records(url, limit_per_category, paper_category="survey"):
            key = record.source_id or f"openalex:{record.title}"
            if key not in seen:
                seen.add(key)
                merged.append(record)

        return merged


class ArxivRetriever(Retriever):
    name = "arxiv"

    def __init__(self, settings: ApiSettings | None = None):
        self.settings = settings or ApiSettings.from_env()

    def search(self, query: str, limit: int = 10) -> list[SourceRecord]:
        params = {"search_query": f"all:{query}", "start": "0", "max_results": str(limit)}
        url = self.settings.arxiv_endpoint + "?" + urllib.parse.urlencode(params)
        try:
            payload = _http_get(url, headers={"User-Agent": self.settings.user_agent}, timeout=self.settings.timeout_seconds, retries=self.settings.retries)
        except urllib.error.URLError:
            return []

        try:
            root = ET.fromstring(payload)
        except ET.ParseError:
            return []

        atom = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
        records: list[SourceRecord] = []
        for entry in root.findall("atom:entry", atom)[:limit]:
            title = normalize_whitespace(entry.findtext("atom:title", default="", namespaces=atom))
            summary = normalize_whitespace(entry.findtext("atom:summary", default="", namespaces=atom))
            arxiv_id = normalize_whitespace(entry.findtext("atom:id", default="", namespaces=atom))
            link = ""
            for candidate in entry.findall("atom:link", atom):
                if candidate.attrib.get("rel") == "alternate":
                    link = candidate.attrib.get("href", "")
                    break
            records.append(
                SourceRecord(
                    source="arxiv",
                    source_id=arxiv_id,
                    title=title,
                    abstract=summary,
                    url=link or arxiv_id,
                    raw={"xml": ET.tostring(entry, encoding="unicode")},
                )
            )
        return records


class SemanticScholarRetriever(Retriever):
    name = "semantic_scholar"

    def __init__(self, settings: ApiSettings | None = None):
        self.settings = settings or ApiSettings.from_env()

    def _headers(self) -> dict[str, str]:
        headers = {"User-Agent": self.settings.user_agent}
        if self.settings.semantic_scholar_api_key:
            headers["x-api-key"] = self.settings.semantic_scholar_api_key
        return headers

    def search(self, query: str, limit: int = 10) -> list[SourceRecord]:
        fields = "title,abstract,url,year,venue,citationCount,externalIds"
        params = {"query": query, "limit": str(limit), "fields": fields}
        url = self.settings.semantic_scholar_endpoint + "?" + urllib.parse.urlencode(params)
        try:
            payload = json.loads(
                _http_get(url, headers=self._headers(), timeout=self.settings.timeout_seconds, retries=self.settings.retries).decode("utf-8")
            )
        except (urllib.error.URLError, json.JSONDecodeError):
            return []

        records: list[SourceRecord] = []
        for item in payload.get("data", [])[:limit]:
            external_ids = item.get("externalIds") or {}
            source_id = external_ids.get("DOI") or item.get("paperId") or item.get("url") or ""
            abstract = item.get("abstract") or ""
            if not abstract:
                continue
            records.append(
                SourceRecord(
                    source="semantic_scholar",
                    source_id=source_id,
                    title=item.get("title") or "",
                    abstract=abstract,
                    url=item.get("url") or "",
                    published_year=item.get("year"),
                    score=float(item.get("citationCount") or 0.0),
                    raw=item,
                )
            )
        return records


class PubMedRetriever(Retriever):
    """PubMed retriever using NCBI eutils REST API. No API key required."""

    name = "pubmed"
    _SEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    _FETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

    def __init__(self, settings: ApiSettings | None = None):
        self.settings = settings or ApiSettings.from_env()

    def search(self, query: str, limit: int = 10) -> list[SourceRecord]:
        params = {
            "db": "pubmed",
            "term": query,
            "retmax": str(limit),
            "retmode": "json",
            "usehistory": "n",
        }
        search_url = self._SEARCH_URL + "?" + urllib.parse.urlencode(params)
        try:
            raw = _http_get(search_url, headers={"User-Agent": self.settings.user_agent}, timeout=self.settings.timeout_seconds, retries=self.settings.retries)
            data = json.loads(raw.decode("utf-8"))
            ids = data.get("esearchresult", {}).get("idlist", [])[:limit]
        except Exception:
            return []

        if not ids:
            return []

        fetch_params = {
            "db": "pubmed",
            "id": ",".join(ids),
            "retmode": "xml",
            "rettype": "abstract",
        }
        fetch_url = self._FETCH_URL + "?" + urllib.parse.urlencode(fetch_params)
        try:
            raw_xml = _http_get(fetch_url, headers={"User-Agent": self.settings.user_agent}, timeout=self.settings.timeout_seconds, retries=self.settings.retries)
            root = ET.fromstring(raw_xml.decode("utf-8"))
        except Exception:
            return []

        records: list[SourceRecord] = []
        for article in root.findall(".//PubmedArticle"):
            pmid = article.findtext(".//PMID", default="")
            title = normalize_whitespace(article.findtext(".//ArticleTitle", default=""))
            abstract_node = article.find(".//AbstractText")
            abstract = normalize_whitespace(abstract_node.text or "") if abstract_node is not None and abstract_node.text else ""
            if not title or not abstract:
                continue
            year_node = article.find(".//PubDate/Year")
            year = int(year_node.text) if year_node is not None and year_node.text and year_node.text.isdigit() else None
            records.append(SourceRecord(
                source="pubmed",
                source_id=pmid,
                title=title,
                abstract=abstract,
                url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                published_year=year,
            ))
        return records


class StaticDemoRetriever(Retriever):
    name = "demo"

    def __init__(self, records: list[SourceRecord]):
        self._records = records

    @classmethod
    def from_path(cls, path: str | Path | None = None) -> "StaticDemoRetriever":
        records_path = Path(path) if path else DEMO_RECORDS_PATH
        if records_path.exists():
            payload = json.loads(records_path.read_text(encoding="utf-8"))
        else:
            payload = [
                {
                    "source": "demo",
                    "source_id": "demo-001",
                    "domain": "robotics",
                    "title": "Simulation benchmark for dexterous manipulation under domain shift",
                    "abstract": "We present a robotics benchmark for dexterous manipulation. The task requires planning and control in a high-dimensional state space, with a simulator used for rapid evaluation.",
                    "url": "https://example.org/demo-001",
                    "published_year": 2025,
                }
            ]
        records = [
            SourceRecord(
                source=item.get("source", "demo"),
                source_id=item.get("source_id", ""),
                domain=item.get("domain", ""),
                title=item.get("title", ""),
                abstract=item.get("abstract", ""),
                url=item.get("url", ""),
                published_year=item.get("published_year"),
                score=float(item.get("score") or 0.0),
                raw=item,
            )
            for item in payload
        ]
        return cls(records)

    def search(self, query: str, limit: int = 10) -> list[SourceRecord]:
        query_tokens = [token for token in normalize_phrase(query).split() if token]
        scored: list[tuple[float, SourceRecord]] = []
        for record in self._records:
            haystack = normalize_phrase(f"{record.title} {record.abstract} {record.domain}")
            overlap = sum(1 for token in query_tokens if token in haystack)
            score = overlap + similarity(query, record.title) + record.score
            scored.append((score, record))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in scored[:limit]]


class CombinedRetriever(Retriever):
    def __init__(self, retrievers: list[Retriever]):
        self.retrievers = retrievers
        self.name = "+".join(retriever.name for retriever in retrievers)

    def search(self, query: str, limit: int = 10) -> list[SourceRecord]:
        if not self.retrievers:
            return []
        per_retriever = max(1, limit // len(self.retrievers))
        records: list[SourceRecord] = []
        seen: set[str] = set()
        for retriever in self.retrievers:
            for record in retriever.search(query, per_retriever):
                key = record.source_id or f"{record.source}:{record.title}"
                if key in seen:
                    continue
                seen.add(key)
                records.append(record)
        return records[:limit]
