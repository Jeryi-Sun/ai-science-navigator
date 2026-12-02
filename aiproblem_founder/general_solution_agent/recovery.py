"""Explicit service probes; no probe content can become scientific evidence."""
from __future__ import annotations

import signal
import threading
from contextlib import contextmanager
from typing import Any
from urllib.parse import urlparse

from ..shared.http_utils import http_get_response, sanitize_diagnostic
from ..shared.settings import ApiSettings
from ..solved_agent.openalex_client import (
    OpenAlexClient, OpenAlexHttpError, OpenAlexQuotaExhausted, OpenAlexTransportError,
)
from .llm import GeneralSolutionLLM, LLMServiceError, StructuredOutputError, _retryable


@contextmanager
def interruptible_waits(enabled: bool):
    """Route termination through the run's checkpoint/finally path."""
    previous = {}
    if enabled and threading.current_thread() is threading.main_thread():
        def interrupt(signum, _frame):
            raise KeyboardInterrupt(f"General Solution interrupted by signal {signum}")

        for signum in (signal.SIGTERM, signal.SIGINT):
            previous[signum] = signal.signal(signum, interrupt)
    try:
        yield
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def is_recoverable_service_error(error: BaseException) -> bool:
    if isinstance(error, LLMServiceError):
        return error.retry_safe
    if isinstance(error, (OpenAlexQuotaExhausted, OpenAlexTransportError)):
        return True
    if isinstance(error, OpenAlexHttpError):
        return error.status_code in {408, 429} or 500 <= error.status_code <= 599
    return False


def probe_services(
    settings: ApiSettings, openalex: OpenAlexClient, llm: GeneralSolutionLLM,
) -> dict[str, Any]:
    keys = openalex.probe_availability()
    result: dict[str, Any] = {"ready": False, "openalex_keys": keys, "model": {"status": "not_checked"}}
    if not any(key["status"] == "available" for key in keys):
        result["reason"] = "openalex_unavailable"
        return result
    try:
        metadata = llm.probe()
    except Exception as exc:
        if not (is_recoverable_service_error(exc) or isinstance(exc, StructuredOutputError)):
            raise
        result.update(reason="model_unavailable", model={
            "status": "unavailable", "error": sanitize_diagnostic(exc),
        })
        return result
    result.update(ready=True, reason=None, model={
        "status": "available", "actual_model": metadata["returned_model"],
    })
    return result
