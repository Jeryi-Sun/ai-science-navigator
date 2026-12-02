"""Explicit, fresh abstract recovery from scholarly sources, not LLM memory.

This module is enabled only by --recover-web-evidence. It resolves the same paper
by DOI (or exact title/year), preserves unsuccessful attempts, and never labels a
webpage or an abstract as full text. All HTTP uses the shared project transport.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from html.parser import HTMLParser
from typing import Any
from urllib.parse import quote, urlencode

from ..shared.http_utils import http_get, safe_url_identity, sanitize_diagnostic
from ..shared.settings import ApiSettings


WEB_EVIDENCE_POLICY = "crossref-europepmc-publisher-abstract-v1"


class _ArticleHTML(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.meta: dict[str, str] = {}
        self.text: list[str] = []
        self.abstract: list[str] = []
        self.depth = 0
        self.abstract_depth: int | None = None
        self.hidden_depth: int | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {k.lower(): v or "" for k, v in attrs}
        if tag == "meta":
            self.meta.setdefault((values.get("name") or values.get("property", "")).lower(), values.get("content", ""))
        if tag in {"meta", "link", "br", "hr", "img", "input", "source", "wbr", "area", "base", "embed", "param"}:
            return
        self.depth += 1
        if tag in {"script", "style", "nav"} and self.hidden_depth is None:
            self.hidden_depth = self.depth
        label = " ".join(values.get(key, "") for key in ("id", "class", "role"))
        if self.abstract_depth is None and re.search(r"\b(?:abstracts?|abs1)(?:\b|[-_])", label, re.I):
            self.abstract_depth = self.depth

    def handle_endtag(self, tag: str) -> None:
        if tag in {"meta", "link", "br", "hr", "img", "input", "source", "wbr"}:
            return
        if self.abstract_depth == self.depth:
            self.abstract_depth = None
        if self.hidden_depth == self.depth:
            self.hidden_depth = None
        self.depth = max(0, self.depth - 1)

    def handle_data(self, data: str) -> None:
        if self.hidden_depth is None:
            self.text.append(data)
            if self.abstract_depth is not None:
                self.abstract.append(data)


def _plain(value: str) -> str:
    parser = _ArticleHTML()
    parser.feed(value)
    return " ".join(" ".join(parser.text).split()).strip()


def _doi(value: Any) -> str:
    return re.sub(r"^https?://(?:dx\.)?doi\.org/", "", str(value or "").strip(), flags=re.I).casefold()


def _title(value: Any) -> str:
    return " ".join(re.findall(r"\w+", _plain(str(value or "")).casefold()))


def _same_paper(candidate: dict[str, Any], doi: str, title: str, year: Any = None) -> bool:
    expected = _doi(candidate.get("doi"))
    if expected and doi:
        return expected == _doi(doi)
    if not _title(candidate.get("title")) or _title(title) != _title(candidate["title"]):
        return False
    if candidate.get("year") and year and str(candidate["year"]) != str(year):
        return False
    return True


def extract_publisher_abstract(html: str, candidate: dict[str, Any]) -> str:
    parser = _ArticleHTML()
    parser.feed(html)
    doi = parser.meta.get("citation_doi") or parser.meta.get("dc.identifier.doi", "")
    title = parser.meta.get("citation_title") or parser.meta.get("dc.title", "")
    if not _same_paper(candidate, doi, title):
        return ""
    choices = [parser.meta.get(key, "") for key in (
        "citation_abstract", "dc.description", "dcterms.abstract",
    )]
    choices.append(" ".join(parser.abstract))
    for value in choices:
        text = _plain(value)
        if len(text) >= 120:
            return text[:6000]
    return ""


def record_abstract(candidate: dict[str, Any], text: str, *, backend: str, url: str) -> None:
    candidate["abstract"] = text[:6000]
    candidate["abstract_provenance"] = {
        "backend": backend, "url": safe_url_identity(url),
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "evidence_status": "abstract_only",
    }


def recover_abstract(candidate: dict[str, Any], settings: ApiSettings) -> list[dict[str, Any]]:
    """Find current, identity-matched text. No previous run or cached result is read."""
    attempts: list[dict[str, Any]] = []
    if candidate.get("abstract"):
        return attempts
    doi = _doi(candidate.get("doi"))
    title = str(candidate.get("title") or "").strip()
    urls: list[str] = []
    for value in (candidate.get("url"), "https://doi.org/" + doi if doi else ""):
        if value and str(value).startswith(("http://", "https://")) and value not in urls:
            urls.append(str(value))

    def fetch(url: str, backend: str) -> bytes | None:
        started = datetime.now(timezone.utc).isoformat()
        try:
            return http_get(url, timeout=min(20.0, settings.timeout_seconds), retries=settings.retries)
        except MemoryError:
            raise
        except Exception as exc:
            from .fulltext import _raise_if_resource_failure

            _raise_if_resource_failure(exc)
            attempts.append({"backend": backend, "url": safe_url_identity(url),
                             "status": "source_failed", "started_at": started,
                             "error": sanitize_diagnostic(exc), "error_type": type(exc).__name__})
            return None

    def accept(text: str, backend: str, url: str) -> bool:
        cleaned = _plain(text)
        if len(cleaned) < 120:
            attempts.append({"backend": backend, "url": safe_url_identity(url), "status": "no_usable_abstract"})
            return False
        record_abstract(candidate, cleaned, backend=backend, url=url)
        attempts.append({"backend": backend, "url": safe_url_identity(url),
                         "status": "abstract_recovered", "chars": len(candidate["abstract"]),
                         "retrieved_at": candidate["abstract_provenance"]["retrieved_at"]})
        return True

    crossref = ("https://api.crossref.org/works/" + quote(doi, safe="") if doi else
                "https://api.crossref.org/works?" + urlencode({"query.bibliographic": title, "rows": 3}))
    data = fetch(crossref, "crossref")
    if data is not None:
        try:
            message = json.loads(data)["message"]
            records = [message] if doi else message["items"]
            for row in records:
                row_title = (row.get("title") or [""])[0]
                dates = (row.get("published") or {}).get("date-parts") or [[None]]
                if not _same_paper(candidate, row.get("DOI", ""), row_title, dates[0][0]):
                    attempts.append({"backend": "crossref", "url": crossref, "status": "identity_mismatch"})
                    continue
                resource_url = ((row.get("resource") or {}).get("primary") or {}).get("URL")
                if resource_url and resource_url not in urls:
                    urls.insert(0, resource_url)
                if accept(row.get("abstract") or "", "crossref", crossref):
                    return attempts
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            attempts.append({"backend": "crossref", "url": crossref, "status": "invalid_response", "error_type": type(exc).__name__})

    query = 'DOI:"' + doi + '"' if doi else 'TITLE:"' + title.replace('"', '') + '"'
    epmc = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urlencode({
        "query": query, "format": "json", "resultType": "core", "pageSize": 3,
    })
    data = fetch(epmc, "europepmc")
    if data is not None:
        try:
            results = json.loads(data)["resultList"]["result"]
            attempts.append({"backend": "europepmc", "url": epmc, "status": "search_success", "hit_count": len(results)})
            for row in results:
                if _same_paper(candidate, row.get("doi", ""), row.get("title", ""), row.get("pubYear")):
                    if accept(row.get("abstractText") or "", "europepmc", epmc):
                        return attempts
        except (ValueError, KeyError, TypeError) as exc:
            attempts.append({"backend": "europepmc", "url": epmc, "status": "invalid_response", "error_type": type(exc).__name__})

    for url in urls[:3]:
        data = fetch(url, "publisher_html")
        if data is None:
            continue
        text = extract_publisher_abstract(data.decode("utf-8", errors="replace"), candidate)
        if accept(text, "publisher_html", url):
            return attempts
    if not attempts:
        attempts.append({"status": "no_identity_matched_web_abstract"})
    return attempts
