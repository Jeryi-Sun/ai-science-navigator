"""Strict OpenAI-compatible model calls for the redesigned R5 benchmark."""
from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Callable
from urllib.parse import urlsplit, urlunsplit

from ..shared.http_utils import http_get, http_post_json
from ..shared.settings import ApiSettings
from .probes import _extract_json_object, _extract_message_text
from .r5_io import R5DataError


def models_endpoint(completion_endpoint: str) -> str:
    parts = urlsplit(completion_endpoint)
    path = parts.path.rstrip("/")
    suffix = "/chat/completions"
    if not path.endswith(suffix):
        raise R5DataError(
            f"cannot derive /models endpoint from completion endpoint: {completion_endpoint}"
        )
    path = path[: -len(suffix)] + "/models"
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))


def _headers(settings: ApiSettings) -> dict[str, str]:
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": settings.user_agent,
    }
    if settings.openrouter_api_key:
        headers["Authorization"] = f"Bearer {settings.openrouter_api_key}"
    return headers


def _endpoint_model(label: str) -> str:
    """Resolve study labels only when making a live request."""
    if not re.fullmatch(r"(?:M|J|R|X)[0-9]{2}", label):
        return label
    variable = f"AIPROBLEM_MODEL_{label}"
    identifier = os.environ.get(variable, "").strip()
    if not identifier:
        raise R5DataError(f"Set {variable} to the model identifier used by your endpoint")
    return identifier


def _is_rate_limit_error(error: Exception) -> bool:
    text = str(error).lower()
    return "429" in text or "rate limit" in text or "too many requests" in text


def _is_transient_transport_error(error: Exception) -> bool:
    if isinstance(error, (ConnectionError, TimeoutError)):
        return True
    text = str(error).lower()
    return any(
        marker in text
        for marker in (
            "connection refused",
            "connection reset",
            "connection aborted",
            "remote end closed",
            "read timed out",
            "connect timeout",
            "max retries exceeded",
            "proxyerror",
            "temporary failure in name resolution",
            "status code 502",
            "status code 503",
            "status code 504",
        )
    )


def _is_fatal_auth_error(error: Exception) -> bool:
    text = str(error).lower()
    return (
        "401" in text
        or "unauthorized" in text
        or "403" in text
        or "forbidden" in text
    )


def preflight_exact_model(
    model: str,
    settings: ApiSettings,
    *,
    get_fn: Callable[..., bytes] = http_get,
    post_fn: Callable[..., bytes] = http_post_json,
    rate_limit_retries: int = 4,
    backoff_base_seconds: float = 5.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Require the exact requested slug to be advertised before launching a batch."""
    requested = _endpoint_model(model)
    endpoint = models_endpoint(settings.openrouter_endpoint)
    try:
        payload = json.loads(
            get_fn(
                endpoint,
                headers=_headers(settings),
                timeout=settings.timeout_seconds,
                retries=settings.retries,
            )
        )
    except Exception:
        payload = None
    rows = payload.get("data") if isinstance(payload, dict) else None
    if isinstance(rows, list):
        exact = [row for row in rows if isinstance(row, dict) and row.get("id") == requested]
        if not exact:
            advertised = sorted(
                str(row.get("id")) for row in rows if isinstance(row, dict) and row.get("id")
            )
            raise R5DataError(
                f"exact model {model!r} is not advertised at {endpoint}; available={advertised[:20]}"
            )
        result = {"verification_method": "models_registry", "model": model}
        if requested == model:
            result.update(endpoint=endpoint, registry_record=exact[0])
        return result

    # Some OpenAI-compatible relays intentionally expose chat/completions only.
    # In that case, make one minimal live request and require the provider to
    # echo the exact requested slug. An error or alias substitution fails closed.
    probe_payload = {
        "model": requested,
        "messages": [{"role": "user", "content": "Return exactly this JSON object: {}"}],
        "max_tokens": 64,
        "stream": False,
        "response_format": {"type": "json_object"},
    }
    if rate_limit_retries < 0 or backoff_base_seconds < 0:
        raise R5DataError("preflight retry count and backoff must be non-negative")
    probe: Any = None
    failures: list[str] = []
    for attempt in range(rate_limit_retries + 1):
        try:
            probe = json.loads(
                post_fn(
                    settings.openrouter_endpoint,
                    probe_payload,
                    headers=_headers(settings),
                    timeout=settings.llm_timeout_seconds,
                )
            )
            if not isinstance(probe, dict) or probe.get("error"):
                raise R5DataError(f"live exact-model probe rejected {model!r}: {probe}")
            break
        except Exception as exc:
            failures.append(f"attempt_{attempt + 1}:{type(exc).__name__}:{exc}")
            if attempt >= rate_limit_retries or not _is_rate_limit_error(exc):
                raise R5DataError(
                    "model registry unavailable and live exact-model probe failed for "
                    f"{model!r}: {' | '.join(failures)}"
                ) from exc
            sleep_fn(backoff_base_seconds * (2 ** attempt))
    if not isinstance(probe, dict):
        raise AssertionError("unreachable exact-model preflight retry state")
    returned_model = str(probe.get("model") or "")
    if returned_model != requested:
        raise R5DataError(
            f"live probe returned model {returned_model!r} for requested {model!r}"
        )
    choices = probe.get("choices")
    if not isinstance(choices, list) or not choices:
        raise R5DataError(f"live exact-model probe returned no choices for {model!r}")
    result = {"verification_method": "live_completion_probe", "model": model}
    if requested == model:
        result.update(endpoint=settings.openrouter_endpoint, request_id=probe.get("id"))
    return result


def strict_chat_json(
    *,
    model: str,
    system_prompt: str,
    user_prompt: str,
    settings: ApiSettings,
    max_tokens: int,
    temperature: float = 0.0,
    retries: int = 2,
    seed: int | None = None,
    response_format: dict[str, Any] | None = None,
    send_response_format: bool = True,
    extra_payload: dict[str, Any] | None = None,
    post_fn: Callable[..., bytes] = http_post_json,
    rate_limit_backoff_base_seconds: float = 5.0,
    transport_backoff_base_seconds: float = 5.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Retry empty, malformed, or provider-substituted responses, then raise."""
    if not model.strip():
        raise R5DataError("model slug is empty")
    if rate_limit_backoff_base_seconds < 0 or transport_backoff_base_seconds < 0:
        raise R5DataError("retry backoff values must be non-negative")
    requested = _endpoint_model(model)
    payload: dict[str, Any] = {
        "model": requested,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "stream": False,
    }
    if send_response_format:
        payload["response_format"] = response_format or {"type": "json_object"}
    temperature_sent = settings.judge_send_temperature and "temperature" not in settings.llm_omit_parameters
    if temperature_sent:
        payload["temperature"] = temperature
    if seed is not None:
        payload["seed"] = seed
    if extra_payload:
        protected = {"model", "messages", "max_tokens", "stream", "response_format"}
        conflicts = sorted(protected & set(extra_payload))
        if conflicts:
            raise R5DataError(f"extra_payload cannot override protected fields: {conflicts}")
        payload.update(extra_payload)
    failures: list[str] = []
    for attempt in range(1, retries + 2):
        started = time.monotonic()
        try:
            raw = post_fn(
                settings.openrouter_endpoint,
                payload,
                headers=_headers(settings),
                timeout=settings.llm_timeout_seconds,
            )
            response = json.loads(raw)
            if not isinstance(response, dict):
                raise R5DataError("provider response is not a JSON object")
            if response.get("error"):
                raise R5DataError(f"provider error: {response['error']}")
            returned_model = str(response.get("model") or "")
            if returned_model != requested:
                raise R5DataError(
                    f"provider substituted model {returned_model!r} for requested {model!r}"
                )
            choices = response.get("choices")
            if not isinstance(choices, list) or not choices:
                raise R5DataError("provider response has no choices")
            message = choices[0].get("message") if isinstance(choices[0], dict) else None
            if not isinstance(message, dict):
                raise R5DataError("provider response has no assistant message")
            text = _extract_message_text(message)
            if not text.strip():
                raise R5DataError("model returned empty content")
            parsed = _extract_json_object(text)
            if parsed is None:
                snippet = " ".join(text.strip().split())[:500]
                raise R5DataError(
                    f"model output is not a parseable JSON object; prefix={snippet!r}"
                )
            metadata = {
                "attempts": attempt,
                "latency_seconds": round(time.monotonic() - started, 6),
                "returned_model": model,
                "temperature_requested": temperature,
                "temperature_sent": temperature_sent,
            }
            usage = response.get("usage") or {}
            if requested == model:
                metadata.update(provider=response.get("provider"), request_id=response.get("id"), usage=usage)
            else:
                metadata["usage"] = {key: usage[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens") if isinstance(usage.get(key), int)}
            return parsed, metadata
        except Exception as exc:
            failures.append(f"attempt_{attempt}:{type(exc).__name__}:{exc}")
            if attempt <= retries and not _is_fatal_auth_error(exc):
                if _is_rate_limit_error(exc):
                    delay = rate_limit_backoff_base_seconds * (2 ** (attempt - 1))
                elif _is_transient_transport_error(exc):
                    delay = transport_backoff_base_seconds * (2 ** (attempt - 1))
                else:
                    delay = 1.0
                sleep_fn(delay)
            elif _is_fatal_auth_error(exc):
                break
    raise R5DataError(
        f"strict model call failed after {retries + 1} attempts: {' | '.join(failures)}"
    )


def strict_validated_chat_json(
    *,
    model: str,
    system_prompt: str,
    user_prompt: str,
    settings: ApiSettings,
    max_tokens: int,
    validator: Callable[[dict[str, Any]], dict[str, Any]],
    caller: Callable[..., tuple[dict[str, Any], dict[str, Any]]] = strict_chat_json,
    temperature: float = 0.0,
    retries: int = 2,
    validation_retries: int = 2,
    seed: int | None = None,
    response_format: dict[str, Any] | None = None,
    send_response_format: bool = True,
    extra_payload: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Retry responses that parse as JSON but violate the task schema."""
    validation_failures: list[str] = []
    active_prompt = user_prompt
    for validation_attempt in range(1, validation_retries + 2):
        call_kwargs = dict(
            model=model,
            system_prompt=system_prompt,
            user_prompt=active_prompt,
            settings=settings,
            max_tokens=max_tokens,
            temperature=temperature,
            retries=retries,
            seed=None if seed is None else seed + validation_attempt - 1,
            send_response_format=send_response_format,
        )
        if extra_payload:
            call_kwargs["extra_payload"] = extra_payload
        if response_format:
            call_kwargs["response_format"] = response_format
        parsed, call_meta = caller(**call_kwargs)
        try:
            validated = validator(parsed)
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
            validation_failures.append(failure)
            if validation_attempt > validation_retries:
                raise R5DataError(
                    "model returned parseable JSON that failed schema validation "
                    f"after {validation_attempt} attempts: {' | '.join(validation_failures)}"
                ) from exc
            active_prompt = (
                user_prompt
                + "\n\nYour previous JSON failed strict validation: "
                + failure
                + "\nReturn the entire JSON object again. Use only the exact enum values "
                "and required fields shown in the schema; do not add prose."
            )
            continue
        return validated, {
            **call_meta,
            "validation_attempts": validation_attempt,
            "validation_failures": validation_failures,
        }
    raise AssertionError("unreachable validation retry state")
