"""Download a PDF from a URL and extract the Introduction section as plain text.

Uses pymupdf4llm to convert PDF bytes → Markdown, then locates the
Introduction section by scanning for common heading patterns.

Requires: pymupdf4llm  (pip install pymupdf4llm)
Falls back gracefully (returns "") when:
  - The PDF URL is empty or missing.
  - The download fails (network error, timeout, non-200 status).
  - pymupdf4llm is not installed.
  - No recognisable Introduction heading is found in the Markdown.
"""
from __future__ import annotations

import io
import re

from ..shared.http_utils import http_get
from ..shared.text import normalize_whitespace

# Matches heading lines like:
#   ## Introduction
#   ## 1 Introduction
#   ## **1 Introduction**      ← pymupdf4llm bold-wrapped headings
#   ### 1.1 Introduction
_INTRO_HEADING_RE = re.compile(
    r"^(#{1,4})\s+\*{0,2}\d*\.?\s*\*{0,2}introduction\b",
    re.IGNORECASE | re.MULTILINE,
)


def _extract_intro_from_markdown(md: str, max_chars: int) -> str:
    """Return the Introduction section text from a Markdown string."""
    m = _INTRO_HEADING_RE.search(md)
    if not m:
        return ""

    section_start = m.end()
    heading_hashes = m.group(1)  # the '#' characters captured in group 1
    heading_level = len(heading_hashes)

    # Pattern for a heading at the same or shallower level (ends this section)
    end_pattern = re.compile(
        r"^#{1," + str(heading_level) + r"}\s+\S",
        re.MULTILINE,
    )
    end_match = end_pattern.search(md, section_start)
    section_text = md[section_start: end_match.start() if end_match else section_start + max_chars * 2]

    # Strip residual markdown syntax (links, bold, italic, code ticks)
    section_text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", section_text)  # [text](url) → text
    section_text = re.sub(r"[*_`]{1,2}([^*_`]+)[*_`]{1,2}", r"\1", section_text)  # bold/italic
    section_text = re.sub(r"!?\[.*?\]", "", section_text)  # bare image/link refs
    section_text = re.sub(r"\s{2,}", " ", section_text)

    return normalize_whitespace(section_text)[:max_chars]


def fetch_introduction_from_pdf(
    pdf_url: str,
    *,
    max_chars: int = 3000,
    timeout: float = 30.0,
) -> str:
    """Download *pdf_url*, convert to Markdown, return Introduction text.

    Returns "" on any failure so callers can treat it as a safe no-op.
    """
    if not pdf_url:
        return ""

    try:
        import pymupdf4llm  # type: ignore
        import pymupdf       # type: ignore  (bundled with pymupdf4llm)
    except ImportError:
        return ""

    try:
        pdf_bytes = http_get(pdf_url, timeout=timeout)
    except Exception:
        return ""

    try:
        doc = pymupdf.open(stream=io.BytesIO(pdf_bytes), filetype="pdf")
        md = pymupdf4llm.to_markdown(doc)
    except Exception:
        return ""

    return _extract_intro_from_markdown(md, max_chars)
