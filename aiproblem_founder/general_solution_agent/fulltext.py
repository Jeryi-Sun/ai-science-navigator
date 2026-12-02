"""Fresh, uncached full-text attempts for the General Solution branch."""
from __future__ import annotations

import multiprocessing
import errno
import os
import tempfile
import time
from typing import Any

from ..shared.http_utils import _write_heartbeat, http_get, safe_url_identity, sanitize_diagnostic
from ..shared.settings import ApiSettings
from ..shared.text import normalize_whitespace


MIN_FULLTEXT_CHARS = 500
_RESOURCE_ERRNOS = {errno.ENOSPC, errno.EDQUOT, errno.EROFS, errno.EIO}


class FulltextResourceError(OSError):
    """Local resource failures must stop the run, not degrade paper evidence."""


class FulltextDownloadError(RuntimeError):
    def __init__(self, error_type: str, message: str, status_code: int | None) -> None:
        self.original_error_type = error_type
        self.status_code = status_code
        super().__init__(f"{error_type}: {message}")


def _download_worker(url: str, timeout: float, retries: int, heartbeat_dir: str, sender: Any) -> None:
    # Keep short-lived child heartbeat files out of the production PID directory.
    # The parent records this whole request in its own heartbeat/error log.
    os.environ["AIPROBLEM_HEARTBEAT_DIR"] = heartbeat_dir
    try:
        data = http_get(url, timeout=timeout, retries=retries)
        sender.send(("ok", data))
    except Exception as exc:
        sender.send(("error", type(exc).__name__, sanitize_diagnostic(exc), _status_code(exc), getattr(exc, "errno", None)))
    finally:
        sender.close()


def _download_pdf(url: str, *, timeout: float, retries: int) -> bytes:
    """Bound the whole shared-HTTP retry sequence, including slow/dripping reads.

    Socket timeouts alone are not elapsed-time limits. Use a spawn process (safe
    from pipeline worker threads) so an expired download is actually terminated.
    The existing timeout and maximum attempt count remain unchanged.
    """
    budget = max(0.1, float(timeout)) * max(1, retries + 1)
    deadline = time.monotonic() + budget
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    _write_heartbeat("start", url)
    try:
        with tempfile.TemporaryDirectory(prefix="general-pdf-download-") as heartbeat_dir:
            process = context.Process(
                target=_download_worker, args=(url, timeout, retries, heartbeat_dir, sender),
            )
            try:
                process.start()
                sender.close()
                if not receiver.poll(max(0.0, deadline - time.monotonic())):
                    raise TimeoutError(
                        f"PDF download wall timeout after {budget:g}s at {safe_url_identity(url)}"
                    )
                try:
                    result = receiver.recv()
                except EOFError as exc:
                    raise RuntimeError("PDF download worker exited without a result") from exc
                if result[0] == "error":
                    if result[1] == "MemoryError":
                        raise MemoryError(result[2])
                    if len(result) > 4 and result[4] in _RESOURCE_ERRNOS:
                        raise FulltextResourceError(result[4], result[2])
                    raise FulltextDownloadError(result[1], result[2], result[3])
                _write_heartbeat("ok", url)
                return result[1]
            finally:
                if process.pid is not None:
                    process.join(timeout=0.1)
                    if process.is_alive():
                        process.terminate()
                        process.join(timeout=0.5)
                    if process.is_alive():
                        process.kill()
                        process.join(timeout=0.5)
                process.close()
    except BaseException:
        _write_heartbeat("err", url)
        raise
    finally:
        receiver.close()
        sender.close()


def _status_code(exc: BaseException) -> int | None:
    for value in (
        getattr(getattr(exc, "response", None), "status_code", None),
        getattr(exc, "status_code", None),
        getattr(exc, "code", None),
    ):
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _raise_if_resource_failure(exc: Exception) -> None:
    if isinstance(exc, MemoryError):
        raise exc
    if isinstance(exc, OSError) and exc.errno in _RESOURCE_ERRNOS:
        raise FulltextResourceError(exc.errno, str(exc)) from exc


def _pdf_urls(candidate: dict[str, Any]) -> list[str]:
    raw = candidate.get("openalex_raw")
    raw = raw if isinstance(raw, dict) else {}
    locations = [raw.get("best_oa_location"), raw.get("primary_location")]
    locations.extend(raw.get("locations") or [])
    urls: list[str] = []
    for location in locations:
        if not isinstance(location, dict):
            continue
        url = str(location.get("pdf_url") or "").strip()
        if url and url not in urls:
            urls.append(url)
    ordered: list[str] = []
    for url in urls:
        # Only prefer an HTTPS equivalent supplied by this retrieval. Keep the
        # HTTP location as a fallback; do not invent or remove evidence URLs.
        https = "https:" + url[5:] if url.startswith("http:") else url
        for option in (https, url):
            if option in urls and option not in ordered:
                ordered.append(option)
    return ordered


def fetch_current_fulltext(
    candidate: dict[str, Any],
    settings: ApiSettings,
    *,
    max_chars: int = 6000,
    min_fulltext_chars: int = MIN_FULLTEXT_CHARS,
    allow_abstract_on_fulltext_failure: bool = False,
    recover_web_evidence: bool = False,
) -> tuple[str, str, list[dict[str, Any]]]:
    """Attempt current OpenAlex PDF locations; never consult a historical cache.

    Transport errors remain fail-closed unless the caller explicitly enables the
    auditable abstract-only degradation and the current record has an abstract.
    All current PDF locations are attempted before that decision.
    """

    if recover_web_evidence and not allow_abstract_on_fulltext_failure:
        raise ValueError("web recovery requires explicit abstract degradation permission")
    attempts: list[dict[str, Any]] = []

    def recover_missing_text() -> None:
        if not recover_web_evidence or candidate.get("abstract"):
            return
        from .web_evidence import recover_abstract

        attempts.extend(recover_abstract(candidate, settings))
        if not candidate.get("abstract"):
            candidate["evidence_unavailable"] = True
            attempts.append({"status": "evidence_unavailable_after_web_recovery"})

    transport_errors: list[Exception] = []
    urls = _pdf_urls(candidate)
    if not urls:
        attempts.append({"status": "no_pdf_url"})
        recover_missing_text()
        status = "abstract_only" if candidate.get("abstract") else "metadata_only"
        return status, "", attempts
    for url in urls:
        safe_url = safe_url_identity(url)
        started = time.monotonic()
        try:
            data = _download_pdf(
                url,
                timeout=settings.agent2_fulltext_timeout_seconds,
                retries=settings.retries,
            )
        except Exception as exc:
            _raise_if_resource_failure(exc)
            status_code = _status_code(exc)
            attempts.append({
                "url": safe_url,
                "status": "http_unavailable" if status_code in {401, 403, 404, 410} else "transport_failed",
                "http_status": status_code,
                "error_type": getattr(exc, "original_error_type", type(exc).__name__),
                "download_seconds": round(time.monotonic() - started, 3),
            })
            if status_code in {401, 403, 404, 410}:
                continue
            transport_errors.append(exc)
            continue
        download_seconds = round(time.monotonic() - started, 3)
        if recover_web_evidence and data.lstrip().startswith(b"<"):
            from .web_evidence import extract_publisher_abstract, record_abstract

            abstract = extract_publisher_abstract(data.decode("utf-8", errors="replace"), candidate)
            if abstract:
                record_abstract(candidate, abstract, backend="publisher_html", url=url)
                attempts.append({"url": safe_url, "status": "html_abstract_recovered",
                                 "download_seconds": download_seconds})
                return "abstract_only", "", attempts
        try:
            # Reuse only the project's generic hard-timeout conversion helper.
            # No cache or prior paper result is consulted by this branch.
            from ..benchmark_agent.fulltext import _convert_pdf_bytes_to_markdown_with_timeout

            converted = _convert_pdf_bytes_to_markdown_with_timeout(
                data,
                timeout=settings.agent2_fulltext_timeout_seconds,
                fallback_pages=settings.agent2_fulltext_fallback_pages,
            )
            text = normalize_whitespace(converted)[:max_chars]
        except Exception as exc:
            _raise_if_resource_failure(exc)
            attempts.append({
                "url": safe_url,
                "status": "parse_unavailable",
                "error_type": type(exc).__name__,
                "download_seconds": download_seconds,
            })
            continue
        if len(text) >= min_fulltext_chars:
            attempts.append({
                "url": safe_url, "status": "fulltext", "chars": len(text),
                "download_seconds": download_seconds,
            })
            return "fulltext", text, attempts
        attempts.append({
            "url": safe_url,
            "status": "insufficient_pdf_text" if text else "empty_pdf_text",
            "chars": len(text),
            "download_seconds": download_seconds,
        })
    recover_missing_text()
    if transport_errors:
        if allow_abstract_on_fulltext_failure and candidate.get("abstract"):
            attempts.append({
                "status": "abstract_only_due_to_fulltext_transport_failure",
                "failed_pdf_locations": len(transport_errors),
            })
            return "abstract_only", "", attempts
        if recover_web_evidence:
            # Preserve this candidate and its failure trace for screening. The
            # recovery evidence gate rejects unknown on-topic evidence instead
            # of converting missing text into an Untouched assessment.
            return "metadata_only", "", attempts
        raise transport_errors[-1]
    status = "abstract_only" if candidate.get("abstract") else "metadata_only"
    return status, "", attempts
