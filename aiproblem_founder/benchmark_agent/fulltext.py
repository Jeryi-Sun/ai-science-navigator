"""Fulltext extraction for benchmark_agent.

Differs from ``solved_agent/fulltext.py`` in three ways:

  1. Also extracts the **Methods / Methodology** section — central for our
     ground-truth dataset since we use the paper's method as a held-out
     target for LLM evaluation.
  2. More tolerant section-heading regex: matches ``## **Results**``,
     ``## 2. Results``, ``Methods``, ``Methodology``, ``Materials and Methods``,
     etc. Nature/Science PDFs render as bolded markdown headings via
     pymupdf4llm, which the solved_agent regex misses.
  3. Falls back to a *concatenated raw section dump* (Intro chunk + Methods
     chunk + first Results paragraphs) rather than just the abstract when
     the precise regex match fails — much better than 0 chars.

Output is a dict with three keys: ``intro``, ``methods``, ``results``.
Each value may be empty if the section was not recoverable.
"""
from __future__ import annotations

import io
import hashlib
import json
import logging
import multiprocessing as mp
import os
import queue
import re
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..shared.http_utils import http_get
from ..shared.text import normalize_whitespace
from ..solved_agent.searcher import VenueHit

logger = logging.getLogger(__name__)

_FULLTEXT_CACHE_VERSION = "fulltext_sections_v1_20260713"
_FULLTEXT_FIELDS = (
    "intro", "methods", "results",
    "intro_raw", "methods_raw", "results_raw",
)


# Match a markdown heading whose visible text contains one of the target
# keywords, possibly wrapped in ** (bold), backticks, optional numbering,
# and case-insensitive.
#
#   ## **Results**
#   ## 2. Methods
#   ### Methodology
#   ## Materials and Methods
def _section_pattern(keywords: list[str]) -> re.Pattern[str]:
    kw = "|".join(re.escape(k) for k in keywords)
    return re.compile(
        r"^(#{1,4})\s+\*{0,2}(?:\d+\.?\s*)?\*{0,2}\s*(?:" + kw + r")\b[^\n]*$",
        re.IGNORECASE | re.MULTILINE,
    )


_INTRO_PAT = _section_pattern(["introduction", "background"])
# Widened 2026-06-10: many papers (esp. ML/CS) title their methods section
# "Model" / "Architecture" / "Experimental Setup" / "Implementation" rather than
# "Methods", so the regex used to miss them entirely (intro+abstract only).
_METHODS_PAT = _section_pattern([
    "methods", "methodology", "materials and methods",
    "experimental methods", "experimental setup", "experimental settings",
    "method", "approach", "model", "models", "architecture",
    "model architecture", "network architecture", "implementation",
    "proposed method", "our method", "our approach",
])
# Results-side: also catch Evaluation / Findings / Discussion (and existing
# Results / Experiments). "experiments" stays here (not in methods) to avoid
# both patterns grabbing the same heading.
_RESULTS_PAT = _section_pattern([
    "results", "results and discussion", "experiments",
    "evaluation", "findings", "discussion",
])
# Any further heading at the same or higher level ends the current section.
_NEXT_HEADING_TMPL = r"^#{{1,{level}}}\s+\S"


def _clean_section(text: str) -> str:
    # Strip markdown link wrappers, emphasis markers, image refs, picture-text
    # blocks that pymupdf4llm injects for figures.
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\*\*\-{3,}\s*Start of picture text\s*\-{3,}\*\*.*?"
                  r"\*\*\-{3,}\s*End of picture text\s*\-{3,}\*\*",
                  " ", text, flags=re.DOTALL)
    text = re.sub(r"\*\*==>.*?<==\*\*", " ", text)
    text = re.sub(r"[*_`]{1,3}([^\n*_`]+)[*_`]{1,3}", r"\1", text)
    text = re.sub(r"!?\[.*?\]", "", text)
    text = re.sub(r"<br\s*/?>", " ", text)
    text = re.sub(r"\s{2,}", " ", text)
    return normalize_whitespace(text)


def _extract_section(md: str, pattern: re.Pattern[str], max_chars: int) -> tuple[str, str]:
    """Find the first heading matching ``pattern`` and return ``(raw_full, truncated)``.

    ``raw_full`` is the cleaned section body up to the next heading at the
    same or higher level — no length cap. ``truncated`` is the same content
    capped at ``max_chars``. Both empty if the heading wasn't found.
    """
    m = pattern.search(md)
    if not m:
        return "", ""
    level = len(m.group(1))
    body_start = m.end()
    end_pat = re.compile(_NEXT_HEADING_TMPL.format(level=level), re.MULTILINE)
    end = end_pat.search(md, body_start)
    raw = md[body_start: end.start() if end else len(md)]
    cleaned = _clean_section(raw)
    return cleaned, cleaned[:max_chars]


def _pdf_bytes_to_markdown_worker(
    pdf_bytes: bytes,
    pages: int | None,
    out_path: str,
    out_q: Any,
) -> None:
    """Child-process worker for PDF -> markdown conversion."""
    try:
        import pymupdf  # type: ignore
        import pymupdf4llm  # type: ignore

        doc = pymupdf.open(stream=io.BytesIO(pdf_bytes), filetype="pdf")
        kwargs: dict[str, Any] = {}
        if pages and pages > 0:
            kwargs["pages"] = list(range(min(pages, doc.page_count)))
        text = pymupdf4llm.to_markdown(doc, **kwargs)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text)
        out_q.put(("ok", ""))
    except BaseException as exc:
        out_q.put(("err", f"{type(exc).__name__}: {exc}"))


def _pdf_bytes_to_raw_text_worker(
    pdf_bytes: bytes,
    pages: int | None,
    out_path: str,
    out_q: Any,
) -> None:
    """Fast low-fidelity fallback: PyMuPDF native text for the first N pages."""
    try:
        import pymupdf  # type: ignore

        doc = pymupdf.open(stream=io.BytesIO(pdf_bytes), filetype="pdf")
        limit = min(pages or doc.page_count, doc.page_count)
        chunks = [doc[i].get_text("text") for i in range(limit)]
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("\n\n".join(chunks))
        out_q.put(("ok", ""))
    except BaseException as exc:
        out_q.put(("err", f"{type(exc).__name__}: {exc}"))


def _mp_context() -> mp.context.BaseContext:
    """Use a process start method that is safe when called from worker threads."""
    for method in ("spawn", "forkserver"):
        try:
            return mp.get_context(method)
        except ValueError:
            continue
    return mp.get_context()


def _run_pdf_worker_with_timeout(
    pdf_bytes: bytes,
    *,
    timeout: float,
    pages: int | None,
    worker: Callable[[bytes, int | None, str, Any], None],
    timeout_label: str,
) -> str:
    if not pdf_bytes:
        return ""

    ctx = _mp_context()
    out_q = ctx.Queue(maxsize=1)
    tmp = tempfile.NamedTemporaryFile(
        prefix="aiproblem_fulltext_",
        suffix=".txt",
        delete=False,
    )
    out_path = tmp.name
    tmp.close()
    proc = ctx.Process(target=worker, args=(pdf_bytes, pages, out_path, out_q))
    proc.start()
    try:
        proc.join(timeout=max(0.1, float(timeout)))
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5.0)
            if proc.is_alive() and hasattr(proc, "kill"):
                proc.kill()
                proc.join(timeout=2.0)
            logger.warning("%s hard-timeout after %.1fs", timeout_label, timeout)
            return ""
        try:
            status, payload = out_q.get(timeout=1.0)
        except queue.Empty:
            logger.debug("%s worker exited without a result", timeout_label)
            return ""
        if status == "ok":
            try:
                with open(out_path, "r", encoding="utf-8") as f:
                    return f.read()
            except OSError as exc:
                logger.debug("%s output read failed: %s", timeout_label, exc)
                return ""
        logger.debug("%s failed: %s", timeout_label, payload)
        return ""
    finally:
        try:
            # A worker killed during a queue write can leave the Queue feeder
            # thread waiting forever.  The payload is already consumed (or the
            # attempt has failed), so never block pipeline progress on feeder
            # cleanup after the hard timeout.
            out_q.cancel_join_thread()
            out_q.close()
        except Exception:
            pass
        try:
            os.unlink(out_path)
        except OSError:
            pass


def _convert_pdf_bytes_to_markdown_with_timeout(
    pdf_bytes: bytes,
    *,
    timeout: float,
    fallback_pages: int = 20,
    worker: Callable[[bytes, int | None, str, Any], None] = _pdf_bytes_to_markdown_worker,
) -> str:
    """Convert PDF bytes with staged fallbacks.

    The preferred path is full-document ``pymupdf4llm`` markdown. If that hangs,
    retry ``pymupdf4llm`` on the first ``fallback_pages`` only. If layout
    analysis still hangs, return fast native PyMuPDF text from those pages.
    """
    total = max(0.1, float(timeout))
    if worker is not _pdf_bytes_to_markdown_worker:
        return _run_pdf_worker_with_timeout(
            pdf_bytes,
            timeout=total,
            pages=None,
            worker=worker,
            timeout_label="pymupdf4llm conversion",
        )

    full_timeout = min(total, max(1.0, min(45.0, total * 0.5)))
    md = _run_pdf_worker_with_timeout(
        pdf_bytes,
        timeout=full_timeout,
        pages=None,
        worker=_pdf_bytes_to_markdown_worker,
        timeout_label="pymupdf4llm full-document conversion",
    )
    if md:
        return md

    remaining = max(0.1, total - full_timeout)
    page_timeout = min(remaining, max(1.0, min(30.0, total * 0.35)))
    md = _run_pdf_worker_with_timeout(
        pdf_bytes,
        timeout=page_timeout,
        pages=fallback_pages,
        worker=_pdf_bytes_to_markdown_worker,
        timeout_label=f"pymupdf4llm first-{fallback_pages}-pages conversion",
    )
    if md:
        logger.info("PDF markdown recovered via first-%d-pages fallback", fallback_pages)
        return md

    raw_timeout = max(0.1, total - full_timeout - page_timeout)
    md = _run_pdf_worker_with_timeout(
        pdf_bytes,
        timeout=raw_timeout,
        pages=fallback_pages,
        worker=_pdf_bytes_to_raw_text_worker,
        timeout_label=f"PyMuPDF raw first-{fallback_pages}-pages extraction",
    )
    if md:
        logger.info("PDF text recovered via raw first-%d-pages fallback", fallback_pages)
    return md


def _pdf_to_markdown(pdf_url: str, timeout: float, *, fallback_pages: int = 20) -> str:
    """Download PDF and convert to markdown via pymupdf4llm. Empty on failure."""
    if not pdf_url:
        return ""
    try:
        import pymupdf4llm  # type: ignore
    except ImportError:
        logger.warning("pymupdf/pymupdf4llm not installed; Methods section "
                       "cannot be extracted. Install: pip install pymupdf pymupdf4llm")
        return ""
    try:
        pdf_bytes = http_get(pdf_url, timeout=timeout)
    except Exception as exc:
        logger.debug("PDF download failed for %s: %s", pdf_url, exc)
        return ""
    t0 = time.monotonic()
    md = _convert_pdf_bytes_to_markdown_with_timeout(
        pdf_bytes,
        timeout=timeout,
        fallback_pages=fallback_pages,
    )
    if md:
        logger.debug("PDF conversion finished in %.1fs for %s",
                     time.monotonic() - t0, pdf_url[:80])
    return md


def _fulltext_cache_dir(settings: Any | None) -> Path | None:
    if settings is None:
        return None
    raw = str(getattr(settings, "agent2_fulltext_cache_dir", "") or "").strip()
    if not raw:
        return None
    return Path(raw)


def _fulltext_cache_key(
    hit: VenueHit,
    *,
    intro_max: int,
    methods_max: int,
    results_max: int,
    fallback_pages: int,
) -> str:
    identity = {
        "version": _FULLTEXT_CACHE_VERSION,
        "doi": _normalize_doi(getattr(hit, "doi", "") or "").lower(),
        "title": normalize_whitespace((getattr(hit, "title", "") or "").lower()),
        "url": (getattr(hit, "url", "") or "").strip().lower(),
        # OpenAlex work IDs are useful, but source S-IDs are often venue IDs, so
        # they are only one part of the identity rather than the sole key.
        "source_id": (getattr(hit, "source_id", "") or "").strip().lower(),
        "intro_max": int(intro_max),
        "methods_max": int(methods_max),
        "results_max": int(results_max),
        "fallback_pages": int(fallback_pages),
    }
    payload = json.dumps(identity, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _fulltext_cache_path(
    hit: VenueHit,
    settings: Any | None,
    *,
    intro_max: int,
    methods_max: int,
    results_max: int,
    fallback_pages: int,
) -> Path | None:
    cache_dir = _fulltext_cache_dir(settings)
    if cache_dir is None:
        return None
    key = _fulltext_cache_key(
        hit,
        intro_max=intro_max,
        methods_max=methods_max,
        results_max=results_max,
        fallback_pages=fallback_pages,
    )
    return cache_dir / key[:2] / f"{key}.json"


def _load_fulltext_cache(path: Path | None) -> dict[str, str] | None:
    if path is None or not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.debug("fulltext cache read failed for %s: %s", path, exc)
        return None
    if data.get("version") != _FULLTEXT_CACHE_VERSION:
        return None
    sections = data.get("sections")
    if not isinstance(sections, dict):
        return None
    out = {field: str(sections.get(field) or "") for field in _FULLTEXT_FIELDS}
    if not any(out.values()):
        return None
    return out


def _save_fulltext_cache(path: Path | None, sections: dict[str, str]) -> None:
    if path is None or not any(str(sections.get(field) or "").strip() for field in _FULLTEXT_FIELDS):
        return
    payload = {
        "version": _FULLTEXT_CACHE_VERSION,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sections": {field: str(sections.get(field) or "") for field in _FULLTEXT_FIELDS},
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except Exception as exc:
        logger.debug("fulltext cache write failed for %s: %s", path, exc)
        try:
            tmp.unlink()  # type: ignore[name-defined]
        except Exception:
            pass


def _collect_pdf_urls(hit: VenueHit) -> list[str]:
    urls: list[str] = []
    raw = hit.raw or {}
    oa_url = (raw.get("open_access") or {}).get("oa_url", "")
    if oa_url:
        urls.append(oa_url)
    for loc in raw.get("locations") or []:
        pdf_url = loc.get("pdf_url", "")
        if pdf_url and pdf_url not in urls:
            urls.append(pdf_url)
    if hit.url.lower().endswith(".pdf") and hit.url not in urls:
        urls.append(hit.url)
    return urls


def _normalize_doi(doi: str) -> str:
    """Strip the https://doi.org/ prefix if present."""
    if not doi:
        return ""
    d = doi.strip()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi.org/", "doi:"):
        if d.lower().startswith(prefix):
            d = d[len(prefix):]
            break
    return d.strip()


def _unpaywall_pdf_urls(doi: str, email: str, timeout: float) -> list[str]:
    """Hit Unpaywall API for a DOI → return any open-access PDF URLs found.

    Unpaywall is the canonical "is this DOI open access?" service: it indexes
    legitimate open PDFs across publishers, preprint servers, and institutional
    repositories. Useful when OpenAlex's own oa_url is empty (which is most of
    the time for Nature Communications / PNAS even though they're OA).
    """
    doi = _normalize_doi(doi)
    if not doi or not email:
        return []
    url = f"https://api.unpaywall.org/v2/{doi}?email={email}"
    try:
        body = http_get(url, timeout=timeout)
    except Exception as exc:
        logger.debug("Unpaywall fetch failed for %s: %s", doi, exc)
        return []
    try:
        import json
        data = json.loads(body)
    except Exception:
        return []
    urls: list[str] = []
    # best_oa_location is the highest-quality open copy.
    best = data.get("best_oa_location") or {}
    pdf = best.get("url_for_pdf") or best.get("url")
    if pdf:
        urls.append(pdf)
    for loc in data.get("oa_locations") or []:
        u = loc.get("url_for_pdf") or loc.get("url")
        if u and u not in urls:
            urls.append(u)
    return urls


_ARXIV_DOI_RE = re.compile(r"^10\.48550/arxiv\.([a-z0-9./\-]+)$", re.IGNORECASE)


def _arxiv_pdf_urls(doi: str) -> list[str]:
    """If the DOI is itself an arXiv DOI (10.48550/arXiv.<id>), build the PDF URL.

    Many recent NCS papers register an arXiv preprint with this DOI scheme.
    """
    doi = _normalize_doi(doi)
    m = _ARXIV_DOI_RE.match(doi)
    if not m:
        return []
    arxiv_id = m.group(1)
    return [f"https://arxiv.org/pdf/{arxiv_id}"]


def _all_pdf_urls(hit: VenueHit, *, settings=None, timeout: float = 60.0) -> list[str]:
    """Aggregate every PDF URL we can find, in fallback order.

    Order: OpenAlex (cheapest, already in memory) → arXiv DOI shortcut → Unpaywall.
    Each layer is a no-op if its inputs are missing.
    """
    urls = _collect_pdf_urls(hit)
    # Layer 2: arXiv DOI shortcut (free, no API call)
    for u in _arxiv_pdf_urls(hit.doi):
        if u not in urls:
            urls.append(u)
    # Layer 3: Unpaywall (one HTTP call per paper, needs email)
    email = getattr(settings, "openalex_email", None) if settings else None
    if email:
        for u in _unpaywall_pdf_urls(hit.doi, email, timeout=timeout):
            if u not in urls:
                urls.append(u)
    return urls


def fetch_paper_sections(
    hit: VenueHit,
    *,
    intro_max: int = 2500,
    methods_max: int = 4000,
    results_max: int = 1500,
    timeout: float = 60.0,
    settings=None,
) -> dict[str, str]:
    """Return six string fields for *hit*. All best-effort.

    Truncated (length-capped, fed to LLM extraction and stored in papers.jsonl):
      ``intro``, ``methods``, ``results``
    Untruncated (cleaned but no length cap, stored in raw_papers.jsonl):
      ``intro_raw``, ``methods_raw``, ``results_raw``

    A failed PDF fetch leaves all six empty. When the PDF parsed but no
    section heading matched, the fallback fills ``intro`` / ``methods``
    from the start of the markdown — and the same content is mirrored to
    ``intro_raw`` / ``methods_raw`` so consumers don't need a special case.

    ``settings`` lets the fetcher escalate to Unpaywall when OpenAlex/arXiv
    don't have a PDF — Unpaywall covers Nature Communications / PNAS / JACS
    which OpenAlex frequently leaves with empty ``oa_url``.
    """
    out = {
        "intro": "", "methods": "", "results": "",
        "intro_raw": "", "methods_raw": "", "results_raw": "",
    }

    fallback_pages = 20
    if settings is not None:
        fallback_pages = int(getattr(settings, "agent2_fulltext_fallback_pages", 20) or 0)

    cache_path = _fulltext_cache_path(
        hit,
        settings,
        intro_max=intro_max,
        methods_max=methods_max,
        results_max=results_max,
        fallback_pages=fallback_pages,
    )
    cached = _load_fulltext_cache(cache_path)
    if cached is not None:
        logger.debug("fulltext cache hit for %s", hit.title[:60])
        return cached

    md = ""
    for pdf_url in _all_pdf_urls(hit, settings=settings, timeout=timeout):
        md = _pdf_to_markdown(
            pdf_url,
            timeout=timeout,
            fallback_pages=fallback_pages,
        )
        if md:
            logger.debug("Got %d-char markdown for %s via %s",
                         len(md), hit.title[:60], pdf_url[:80])
            break
    if not md:
        return out

    out["intro_raw"], out["intro"] = _extract_section(md, _INTRO_PAT, intro_max)
    out["methods_raw"], out["methods"] = _extract_section(md, _METHODS_PAT, methods_max)
    out["results_raw"], out["results"] = _extract_section(md, _RESULTS_PAT, results_max)

    # Fallback when *no* sections matched but we did get markdown: just take
    # the first chunk after the title. Better than nothing.
    if not (out["intro"] or out["methods"] or out["results"]):
        cleaned = _clean_section(md[:intro_max + methods_max])
        out["intro"] = cleaned[:intro_max]
        out["methods"] = cleaned[intro_max: intro_max + methods_max]
        # No section boundaries — raw is the same as truncated for the fallback.
        out["intro_raw"] = out["intro"]
        out["methods_raw"] = out["methods"]

    _save_fulltext_cache(cache_path, out)
    return out
