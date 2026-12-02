"""Fail-closed runtime bounds for Gap Agent LLM configuration."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

from ..shared.settings import ApiSettings


@dataclass(frozen=True)
class GapFailureDisposition:
    """Code-owned action boundary for one surfaced Gap failure.

    ``scope`` tells the orchestrator whether it may isolate one item, must pause
    the run, or must terminate the run.  ``automatic_retry_safe`` only permits
    the planner's finite retry budget; it never authorizes an unbounded retry.
    """

    scope: Literal["run_fatal", "run_paused", "item_local", "indeterminate"]
    retry_class: Literal[
        "none",
        "bounded_transient",
        "item_resume",
        "operator_reconciliation",
    ]
    automatic_retry_safe: bool
    error_code: str
    http_status: int | None


def classify_gap_failure(
    error: BaseException,
    *,
    error_code: str | None = None,
) -> GapFailureDisposition:
    """Classify a surfaced failure without mutating it or performing recovery."""
    metadata = getattr(error, "failure_metadata", None)
    if not isinstance(metadata, dict):
        metadata = getattr(error, "gap_failure_metadata", None)
    metadata = metadata if isinstance(metadata, dict) else {}
    status = getattr(error, "status_code", None)
    if not isinstance(status, int) or isinstance(status, bool):
        status = getattr(getattr(error, "response", None), "status_code", None)
    if not isinstance(status, int) or isinstance(status, bool):
        status = getattr(error, "code", None)
    if not isinstance(status, int) or isinstance(status, bool):
        status = metadata.get("http_status")
    if not isinstance(status, int) or isinstance(status, bool):
        status = None
    code = error_code if isinstance(error_code, str) and error_code.strip() else None
    if code is None:
        code = metadata.get("error_code")
    if not isinstance(code, str) or not code.strip():
        attributed_code = getattr(error, "error_code", None)
        code = (
            attributed_code
            if isinstance(attributed_code, str) and attributed_code.strip()
            else f"http_{status}" if status is not None else type(error).__name__
        )
    if code == "post_completion_indeterminate":
        return GapFailureDisposition(
            scope="indeterminate",
            retry_class="operator_reconciliation",
            automatic_retry_safe=False,
            error_code=code,
            http_status=status,
        )
    run_fatal_code = any(
        marker in code.casefold() for marker in ("journal", "storage", "contract")
    )
    if code == "exact_model_mismatch" or run_fatal_code:
        return GapFailureDisposition(
            scope="run_fatal",
            retry_class="none",
            automatic_retry_safe=False,
            error_code=code,
            http_status=status,
        )
    if is_retryable_llm_http_status(status) or (
        status is None and is_explicitly_transient_transport_error(error)
    ):
        return GapFailureDisposition(
            scope="run_paused",
            retry_class="bounded_transient",
            automatic_retry_safe=True,
            error_code=code,
            http_status=status,
        )
    if status in {400, 413, 422}:
        return GapFailureDisposition(
            scope="item_local",
            retry_class="item_resume",
            automatic_retry_safe=False,
            error_code=code,
            http_status=status,
        )
    if (
        metadata.get("retry_disposition") == "total_attempt_cap_exhausted"
        and code
        in {
            "structured_response_parse_failed",
            "structured_output_invalid",
        }
    ):
        return GapFailureDisposition(
            scope="item_local",
            retry_class="item_resume",
            automatic_retry_safe=False,
            error_code=code,
            http_status=status,
        )
    return GapFailureDisposition(
        scope="run_fatal",
        retry_class="none",
        automatic_retry_safe=False,
        error_code=code,
        http_status=status,
    )


def is_retryable_llm_http_status(status: int | None) -> bool:
    """Only request timeout, rate-limit, and server failures are retryable."""
    return status in {408, 429} or (
        isinstance(status, int)
        and not isinstance(status, bool)
        and 500 <= status <= 599
    )


def is_explicitly_transient_transport_error(error: BaseException) -> bool:
    """Recognize transport failures carrying an affirmative transient signal."""
    if getattr(error, "retry_safe", None) is True:
        return True
    if isinstance(error, (ConnectionError, TimeoutError)):
        return True
    return type(error).__name__ in {
        "ChunkedEncodingError",
        "ConnectTimeout",
        "ConnectionError",
        "ContentDecodingError",
        "ProtocolError",
        "ProxyError",
        "ReadTimeout",
        "RemoteDisconnected",
    }


def _bounded_int(
    name: str,
    value: Any,
    *,
    minimum: int,
    maximum: int | None = None,
) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be an integer <= {maximum}")


def _finite_number(
    name: str,
    value: Any,
    *,
    minimum: float,
    maximum: float | None = None,
    inclusive_minimum: bool = True,
) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be a finite number")
    below = numeric < minimum if inclusive_minimum else numeric <= minimum
    if below:
        relation = ">=" if inclusive_minimum else ">"
        raise ValueError(f"{name} must be {relation} {minimum}")
    if maximum is not None and numeric > maximum:
        raise ValueError(f"{name} must be <= {maximum}")


def validate_gap_api_settings(settings: ApiSettings) -> ApiSettings:
    """Validate the finite Gap-specific execution envelope and return it unchanged."""
    _bounded_int("retries", settings.retries, minimum=0, maximum=5)
    _bounded_int("judge_max_tokens", settings.judge_max_tokens, minimum=1)
    _finite_number(
        "llm_timeout_seconds",
        settings.llm_timeout_seconds,
        minimum=0.0,
        inclusive_minimum=False,
    )
    _finite_number(
        "judge_temperature",
        settings.judge_temperature,
        minimum=0.0,
        maximum=2.0,
    )
    _bounded_int(
        "judge_thinking_budget",
        settings.judge_thinking_budget,
        minimum=0,
    )
    return settings
