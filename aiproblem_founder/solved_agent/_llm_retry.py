"""Light-weight retry wrapper for transient LLM-call errors.

Used by searcher / assessor / deep_searcher to retry network or parse
hiccups (the LLM is called at temperature=0 so retries are idempotent).

**Failure model — bounded retry then raise.** An unreachable LLM relay /
overloaded model / proxy blip is retried with exponential backoff, then raised
to the fail-closed pipeline. It is never silently downgraded to a rule result.

Non-transient errors (HTTP 4xx other than 429, local input/configuration
errors) are re-raised immediately so the caller can surface them. A malformed
LLM response can opt into bounded retry via ``LLMOutputSchemaError``.
"""
from __future__ import annotations

import json
import logging
import time
import urllib.error
from typing import Callable, TypeVar

from ..shared.stage_heartbeat import write_stage
from .runtime_audit import record_llm_retry

logger = logging.getLogger(__name__)

T = TypeVar("T")

_DEFAULT_BACKOFFS = (10.0, 20.0, 40.0, 60.0)


class LLMOutputSchemaError(ValueError):
    """The LLM answered, but its content did not match the required schema."""


def _is_transient(exc: BaseException) -> bool:
    if isinstance(
        exc,
        (TimeoutError, ConnectionError, json.JSONDecodeError, LLMOutputSchemaError),
    ):
        return True
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code == 429 or 500 <= exc.code < 600
    # requests-style HTTPError: it is NOT a urllib.error.HTTPError, so detect
    # the wrapped status via exc.response.status_code. Without this, a 429 /
    # 5xx from the `requests` backend of shared.http_utils propagates as a
    # hard failure instead of being retried — which silently inflates
    # extraction_partial / failure counts under high relay concurrency.
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if isinstance(status, int):
        return status == 429 or 500 <= status < 600
    name = type(exc).__name__
    if name in {
        "ConnectionError", "ReadTimeout", "ChunkedEncodingError",
        "RemoteDisconnected", "ProtocolError", "ContentDecodingError",
    }:
        return True
    msg = str(exc).lower()
    if "remote end closed" in msg or "connection aborted" in msg or "timed out" in msg:
        return True
    # Message-based fallback (covers RuntimeError-wrapped relay errors and the
    # requests "429 Client Error: Too Many Requests" / "503 Server Error" form
    # when no .response is attached).
    if "too many requests" in msg or "429" in msg:
        return True
    if "server error" in msg or "503" in msg or "502" in msg or "504" in msg:
        return True
    return False


def _backoff_for(attempt: int) -> float:
    if attempt < len(_DEFAULT_BACKOFFS):
        return _DEFAULT_BACKOFFS[attempt]
    return _DEFAULT_BACKOFFS[-1]


def call_with_retry(
    fn: Callable[[], T],
    *,
    label: str,
    subfield: str = "",
    max_retries: int = 3,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Call ``fn`` with bounded transient retries and no silent fallback.

    ``max_retries`` excludes the first attempt. A value of 3 therefore permits
    four total calls, matching the managed Agent3 contract.
    """
    attempt = 0
    while True:
        try:
            result = fn()
            if attempt > 0:
                write_stage(
                    "llm_retry_recovered",
                    subfield=subfield,
                    topic_done=attempt, topic_total=attempt,
                    detail=label[:120],
                )
            return result
        except BaseException as exc:
            if not _is_transient(exc):
                raise
            attempt += 1
            if attempt > max(0, max_retries):
                write_stage(
                    "llm_retry_exhausted",
                    subfield=subfield,
                    topic_done=attempt - 1,
                    topic_total=max(0, max_retries),
                    detail=f"{type(exc).__name__}: {str(exc)[:80]} | {label[:60]}",
                )
                raise
            wait = _backoff_for(attempt - 1)
            record_llm_retry(type(exc).__name__)
            logger.warning(
                "%s: transient error %s; retry #%d after %.1fs",
                label, type(exc).__name__, attempt, wait,
            )
            write_stage(
                "llm_retry",
                subfield=subfield,
                topic_done=attempt, topic_total=attempt,
                detail=f"{type(exc).__name__}: {str(exc)[:80]} | {label[:60]}",
            )
            sleep(wait)
