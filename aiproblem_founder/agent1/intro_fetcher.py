"""Fetch the Introduction section of a paper.

Two strategies, tried in order:

  1. arXiv HTML (fast, clean text)
     Derives an arXiv ID from the record, fetches
     https://arxiv.org/html/<arxiv_id> and parses the Introduction section.

  2. PDF fallback via pdf_fetcher (broader coverage)
     When arXiv HTML is unavailable or yields no text, looks for a PDF URL
     in: Semantic Scholar openAccessPdf, OpenAlex open_access.oa_url,
     locations[].pdf_url, or record.url ending in .pdf.
     Downloads the PDF and extracts the Introduction via pymupdf4llm.

Falls back gracefully (returns "") when both strategies fail.
"""
from __future__ import annotations

import re
from html.parser import HTMLParser

from ..shared.http_utils import http_get
from ..shared.models import SourceRecord
from ..shared.text import normalize_whitespace


# ---------------------------------------------------------------------------
# arXiv ID extraction helpers
# ---------------------------------------------------------------------------

_ARXIV_ID_PATTERNS = [
    re.compile(r"arxiv\.org/(?:abs|html|pdf)/(\d{4}\.\d{4,5}(?:v\d+)?)"),
    re.compile(r"arxiv\.org/(?:abs|html|pdf)/([a-z\-]+/\d{7}(?:v\d+)?)"),
    re.compile(r"\b(\d{4}\.\d{4,5}(?:v\d+)?)\b"),
]


def _extract_arxiv_id(record: SourceRecord) -> str | None:
    """Try to extract an arXiv paper ID from source_id, url, or OpenAlex raw fields."""
    # Collect candidate URL strings: direct fields first, then OpenAlex raw metadata
    candidates = [record.source_id or "", record.url or ""]

    raw = record.raw or {}
    # OpenAlex: open_access.oa_url often points directly to arXiv
    oa = raw.get("open_access") or {}
    if oa.get("oa_url"):
        candidates.append(oa["oa_url"])
    # OpenAlex: locations[].pdf_url or landing_page_url may be arXiv links
    for loc in raw.get("locations") or []:
        if loc.get("pdf_url"):
            candidates.append(loc["pdf_url"])
        if loc.get("landing_page_url"):
            candidates.append(loc["landing_page_url"])
    # OpenAlex: primary_location
    primary = raw.get("primary_location") or {}
    if primary.get("landing_page_url"):
        candidates.append(primary["landing_page_url"])

    for text in candidates:
        if not text:
            continue
        for pattern in _ARXIV_ID_PATTERNS:
            match = pattern.search(text)
            if match:
                return match.group(1)
    return None


# ---------------------------------------------------------------------------
# Minimal HTML parser — extracts Introduction section text
# ---------------------------------------------------------------------------

class _IntroParser(HTMLParser):
    """SAX-style parser that pulls the Introduction section from arXiv HTML."""

    _HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
    _INTRO_RE = re.compile(r"\bintroduction\b", re.IGNORECASE)

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._in_intro = False
        self._intro_heading_depth: int = 0  # depth of the intro <hN> tag
        self._current_depth = 0
        self._current_heading_tag: str = ""
        self._depth_stack: list[int] = []
        self._text_parts: list[str] = []

        # Track current heading
        self._collecting_heading = False
        self._current_heading_text: list[str] = []

        # Track block depth (div/section/article) to detect section boundaries
        self._block_tags = {"div", "section", "article", "p", "li", "blockquote"}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._HEADING_TAGS:
            self._collecting_heading = True
            self._current_heading_text = []
            self._current_heading_tag = tag

    def handle_endtag(self, tag: str) -> None:
        if tag in self._HEADING_TAGS and self._collecting_heading:
            self._collecting_heading = False
            heading_text = " ".join(self._current_heading_text).strip()
            if self._INTRO_RE.search(heading_text):
                # Found the introduction heading — start collecting
                self._in_intro = True
                self._intro_heading_depth = int(tag[1])  # h2 → 2
            elif self._in_intro:
                # Another heading at the same or higher level → end of intro
                current_level = int(tag[1])
                if current_level <= self._intro_heading_depth:
                    self._in_intro = False

    def handle_data(self, data: str) -> None:
        if self._collecting_heading:
            self._current_heading_text.append(data)
        elif self._in_intro:
            stripped = data.strip()
            if stripped:
                self._text_parts.append(stripped)

    def get_text(self) -> str:
        return " ".join(self._text_parts)


def _parse_introduction(html: bytes, max_chars: int) -> str:
    parser = _IntroParser()
    try:
        parser.feed(html.decode("utf-8", errors="replace"))
    except Exception:
        return ""
    text = normalize_whitespace(parser.get_text())
    return text[:max_chars]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _collect_pdf_urls(record: SourceRecord) -> list[str]:
    """Return candidate PDF URLs from the record's raw metadata (S2, OpenAlex, etc.)."""
    urls: list[str] = []
    raw = record.raw or {}

    # Semantic Scholar: openAccessPdf.url
    s2_pdf = (raw.get("openAccessPdf") or {}).get("url", "")
    if s2_pdf:
        urls.append(s2_pdf)

    # OpenAlex: open_access.oa_url (may be a PDF or landing page)
    oa_url = (raw.get("open_access") or {}).get("oa_url", "")
    if oa_url and oa_url not in urls:
        urls.append(oa_url)

    # OpenAlex: locations[].pdf_url
    for loc in raw.get("locations") or []:
        pdf_url = loc.get("pdf_url", "")
        if pdf_url and pdf_url not in urls:
            urls.append(pdf_url)

    # Plain record.url if it looks like a PDF
    if record.url and record.url.lower().endswith(".pdf") and record.url not in urls:
        urls.append(record.url)

    return urls


def fetch_introduction(
    record: SourceRecord,
    *,
    max_chars: int = 3000,
    timeout: float = 20.0,
) -> str:
    """Fetch and return the Introduction section text for *record*.

    Tries arXiv HTML first (fast); falls back to PDF download (broader coverage).
    Returns "" when both strategies fail.
    """
    # --- Strategy 1: arXiv HTML ---
    arxiv_id = _extract_arxiv_id(record)
    if arxiv_id:
        base_id = re.sub(r"v\d+$", "", arxiv_id)
        arxiv_url = f"https://arxiv.org/html/{base_id}"
        try:
            html = http_get(arxiv_url, timeout=timeout)
            text = _parse_introduction(html, max_chars=max_chars)
            if text:
                return text
        except Exception:
            pass

    # --- Strategy 2: PDF via pymupdf4llm ---
    from .pdf_fetcher import fetch_introduction_from_pdf
    for pdf_url in _collect_pdf_urls(record):
        text = fetch_introduction_from_pdf(pdf_url, max_chars=max_chars, timeout=timeout)
        if text:
            return text

    return ""


def enrich_records_with_introduction(
    records: list[SourceRecord],
    *,
    max_chars: int = 3000,
    timeout: float = 20.0,
) -> list[SourceRecord]:
    """Fetch introduction for each record in-place; returns the same list.

    Records that already have a non-empty introduction are skipped.
    """
    for record in records:
        if record.introduction:
            continue
        record.introduction = fetch_introduction(record, max_chars=max_chars, timeout=timeout)
    return records
