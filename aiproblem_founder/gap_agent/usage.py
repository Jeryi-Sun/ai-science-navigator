"""Provider-neutral, fail-closed LLM call accounting for gap-agent planning."""
from __future__ import annotations

import copy
from typing import Any, Iterable

from ..shared.http_utils import safe_url_identity, sanitize_diagnostic


USAGE_SCHEMA_VERSION = "gap-llm-usage-v4-single-call-advisory"
TOKEN_FIELDS = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "cached_prompt_tokens",
    "reasoning_tokens",
)


def safe_endpoint_identity(endpoint: str) -> dict[str, str]:
    """Persist a routable endpoint identity without userinfo, query, or fragment secrets."""
    raw = str(endpoint or "").strip()
    return {"endpoint": safe_url_identity(raw)}


def sanitize_error_text(
    error: BaseException | str,
    *,
    secrets: Iterable[str | None] = (),
    max_chars: int = 1000,
) -> str:
    """Return a diagnostic label without credentials or model-output fragments."""
    return sanitize_diagnostic(error, secrets=secrets, max_chars=max_chars)


def _nonnegative_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _first_present(mapping: dict[str, Any], *keys: str) -> tuple[bool, Any]:
    for key in keys:
        if key in mapping:
            return True, mapping[key]
    return False, None


def _token_value(
    usage: dict[str, Any],
    errors: list[str],
    output_name: str,
    *provider_names: str,
) -> tuple[bool, int | None]:
    present, raw = _first_present(usage, *provider_names)
    value = _nonnegative_int(raw) if present else None
    if present and value is None:
        errors.append(f"{output_name}_invalid")
    return present, value


def _details(
    usage: dict[str, Any],
    errors: list[str],
    output_name: str,
    *provider_names: str,
) -> dict[str, Any]:
    present, raw = _first_present(usage, *provider_names)
    if not present:
        return {}
    if not isinstance(raw, dict):
        errors.append(f"{output_name}_invalid")
        return {}
    return raw


def normalized_token_counts(raw_usage: Any) -> dict[str, Any]:
    """Normalize common provider fields while exposing missing or contradictory data."""
    errors: list[str] = []
    if raw_usage is None:
        usage: dict[str, Any] = {}
    elif isinstance(raw_usage, dict):
        usage = raw_usage
    else:
        usage = {}
        errors.append("usage_not_object")

    _, prompt = _token_value(
        usage, errors, "prompt_tokens", "prompt_tokens", "input_tokens",
    )
    _, completion = _token_value(
        usage, errors, "completion_tokens", "completion_tokens", "output_tokens",
    )
    total_present, total = _token_value(
        usage, errors, "total_tokens", "total_tokens",
    )
    if not total_present and prompt is not None and completion is not None:
        total = prompt + completion
    elif (
        total is not None
        and prompt is not None
        and completion is not None
        and total != prompt + completion
    ):
        errors.append("total_tokens_mismatch")
        total = None

    prompt_details = _details(
        usage,
        errors,
        "prompt_tokens_details",
        "prompt_tokens_details",
        "input_tokens_details",
    )
    completion_details = _details(
        usage,
        errors,
        "completion_tokens_details",
        "completion_tokens_details",
        "output_tokens_details",
    )
    cached_present, cached_raw = _first_present(prompt_details, "cached_tokens")
    if not cached_present:
        cached_present, cached_raw = _first_present(usage, "cache_read_input_tokens")
    cached = _nonnegative_int(cached_raw) if cached_present else None
    if cached_present and cached is None:
        errors.append("cached_prompt_tokens_invalid")
    elif cached is not None and prompt is not None and cached > prompt:
        errors.append("cached_prompt_tokens_exceed_prompt_tokens")
        cached = None

    reasoning_present, reasoning_raw = _first_present(
        completion_details, "reasoning_tokens",
    )
    reasoning = _nonnegative_int(reasoning_raw) if reasoning_present else None
    if reasoning_present and reasoning is None:
        errors.append("reasoning_tokens_invalid")
    elif reasoning is not None and completion is not None and reasoning > completion:
        errors.append("reasoning_tokens_exceed_completion_tokens")
        reasoning = None

    complete_core = prompt is not None and completion is not None and total is not None
    return {
        "usage_reported": complete_core,
        "usage_valid": not errors,
        "usage_validation_errors": errors,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total,
        "cached_prompt_tokens": cached,
        "reasoning_tokens": reasoning,
    }


def call_record(
    *,
    phase: str,
    attempt: int,
    outcome: str,
    raw_usage: Any,
    returned_model: str | None,
    error_type: str | None,
    error_stage: str | None = None,
    error_code: str | None = None,
    sanitized_error: str | None = None,
    finish_reason: str | None = None,
    http_status: int | None = None,
) -> dict[str, Any]:
    counts = normalized_token_counts(raw_usage)
    return {
        "phase": phase,
        "attempt": attempt,
        "outcome": outcome,
        **counts,
        "returned_model": returned_model,
        "error_type": error_type,
        "error_stage": error_stage,
        "error_code": error_code,
        "sanitized_error": sanitized_error,
        "finish_reason": finish_reason,
        "http_status": http_status,
    }


def _retry_count(calls: list[dict[str, Any]]) -> int:
    """Count every call after the first for the same problem and phase."""
    seen: set[tuple[str, str]] = set()
    retries = 0
    for call in calls:
        problem_id = str(call.get("problem_id") or "__standalone__")
        phase = str(call.get("phase") or "unknown")
        key = (problem_id, phase)
        if key in seen:
            retries += 1
        else:
            seen.add(key)
    return retries


def _summary(calls: list[dict[str, Any]]) -> dict[str, Any]:
    usage_reported = sum(call.get("usage_reported") is True for call in calls)
    usage_valid = sum(call.get("usage_valid") is True for call in calls)
    cached_reported = sum(
        _nonnegative_int(call.get("cached_prompt_tokens")) is not None for call in calls
    )
    reasoning_reported = sum(
        _nonnegative_int(call.get("reasoning_tokens")) is not None for call in calls
    )
    core_complete = usage_reported == len(calls)
    summary: dict[str, Any] = {
        "call_count": len(calls),
        "retry_calls": _retry_count(calls),
        "accepted_calls": sum(call.get("outcome") == "accepted" for call in calls),
        "rejected_calls": sum(call.get("outcome") == "rejected" for call in calls),
        "error_calls": sum(call.get("outcome") == "error" for call in calls),
        "usage_reported_calls": usage_reported,
        "usage_unreported_calls": len(calls) - usage_reported,
        "usage_valid_calls": usage_valid,
        "invalid_usage_calls": len(calls) - usage_valid,
        "usage_complete": core_complete and usage_valid == len(calls),
        "totals_are_lower_bounds": not core_complete,
        "cached_prompt_tokens_reported_calls": cached_reported,
        "cached_prompt_tokens_unreported_calls": len(calls) - cached_reported,
        "cache_usage_complete": cached_reported == len(calls),
        "reasoning_tokens_reported_calls": reasoning_reported,
        "reasoning_tokens_unreported_calls": len(calls) - reasoning_reported,
        "reasoning_usage_complete": reasoning_reported == len(calls),
    }
    for field in TOKEN_FIELDS:
        summary[field] = sum(
            value
            for call in calls
            if (value := _nonnegative_int(call.get(field))) is not None
        )
    return summary


def summarize_calls(calls: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Return exact known totals plus core and optional-field coverage signals."""
    copied = [copy.deepcopy(call) for call in calls]
    phases = sorted({str(call.get("phase") or "unknown") for call in copied})
    return {
        "schema_version": USAGE_SCHEMA_VERSION,
        **_summary(copied),
        "by_phase": {
            phase: _summary([call for call in copied if call.get("phase") == phase])
            for phase in phases
        },
        "calls": copied,
    }


def empty_usage() -> dict[str, Any]:
    return summarize_calls([])


def compact_usage(usage: dict[str, Any]) -> dict[str, Any]:
    """Remove per-call rows for embedding the same totals in manifests and indexes."""
    return {key: copy.deepcopy(value) for key, value in usage.items() if key != "calls"}
