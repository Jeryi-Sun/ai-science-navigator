"""OpenAlex client with ordered API-key failover and auditable usage."""
from __future__ import annotations

import json
import math
import threading
import time
import urllib.parse
from dataclasses import dataclass
from typing import Any, Callable

from ..shared.http_utils import http_get_response
from ..shared.settings import ApiSettings
from .runtime_audit import record_openalex_request


@dataclass(frozen=True)
class OpenAlexResponse:
    body: bytes
    headers: dict[str, str]
    status_code: int = 200


class OpenAlexHttpError(RuntimeError):
    def __init__(
        self,
        *,
        status_code: int,
        body: bytes = b"",
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(f"OpenAlex HTTP {status_code}")
        self.status_code = status_code
        self.body = body
        self.headers = headers or {}


class OpenAlexQuotaExhausted(RuntimeError):
    """All configured OpenAlex keys have exhausted their daily allowance."""

    def __init__(self, *, reset_seconds: int | None) -> None:
        super().__init__("all configured OpenAlex daily quotas are exhausted")
        self.reset_seconds = reset_seconds


class OpenAlexTransportError(RuntimeError):
    """Network failure whose message intentionally excludes URL and secrets."""


Transport = Callable[[str, float], OpenAlexResponse]
Sleeper = Callable[[float], None]


def _default_transport(url: str, timeout: float) -> OpenAlexResponse:
    try:
        response = http_get_response(url, timeout=timeout, retries=0)
        return OpenAlexResponse(
            body=response.body,
            headers=response.headers,
            status_code=response.status_code,
        )
    except Exception as exc:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None)
        headers = dict(getattr(response, "headers", {}) or {})
        body = bytes(getattr(response, "content", b"") or b"")
        if not isinstance(status, int):
            status = int(getattr(exc, "code", 0) or 0)
            headers = dict(getattr(exc, "headers", {}) or headers)
            try:
                body = exc.read()
            except Exception:
                pass
        if status:
            raise OpenAlexHttpError(status_code=status, body=body, headers=headers) from None
        raise OpenAlexTransportError(
            f"OpenAlex transport failed ({type(exc).__name__})"
        ) from None


def _header(headers: dict[str, str], name: str) -> str:
    wanted = name.casefold()
    for key, value in headers.items():
        if key.casefold() == wanted:
            return str(value)
    return ""


_ENDPOINT_CREDIT_COST = {
    "singleton": 0.0,
    "rate_limit": 0.0,
    "list": 1.0,
    "search": 10.0,
    "content": 100.0,
    "semantic": 10.0,
    "text": 100.0,
}


def _daily_quota_exhausted(
    error: OpenAlexHttpError,
    endpoint_kind: str = "search",
) -> bool:
    if error.status_code != 429:
        return False
    remaining = _header(error.headers, "X-RateLimit-Remaining").strip()
    if remaining:
        try:
            remaining_credits = float(remaining)
            request_cost = _as_float(
                _header(error.headers, "X-RateLimit-Credits-Used")
            )
            if request_cost is None:
                request_cost = _ENDPOINT_CREDIT_COST.get(endpoint_kind, 1.0)
            if remaining_credits < max(0.0, request_cost):
                return True
        except ValueError:
            pass
    text = error.body.decode("utf-8", errors="ignore").casefold()
    return any(
        marker in text
        for marker in (
            "daily budget exhausted",
            "daily limit exceeded",
            "daily quota exhausted",
            "credits exhausted",
        )
    )


def _as_float(value: str) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_int(value: str) -> int | None:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _endpoint_kind(path: str, params: dict[str, str]) -> str:
    if path.strip("/") == "rate-limit":
        return "rate_limit"
    if "search" in params:
        return "search"
    if "filter" in params or path.rstrip("/").endswith("works"):
        return "list"
    return "singleton"


class OpenAlexClient:
    """Small public interface hiding ordered keys, failover, and usage audit."""

    def __init__(
        self,
        settings: ApiSettings,
        *,
        transport: Transport | None = None,
        sleep: Sleeper = time.sleep,
        rotate_keys: bool = False,
        include_default_key: bool = True,
        retry_service_errors: bool = False,
    ) -> None:
        self._settings = settings
        self._transport = transport or _default_transport
        self._sleep = sleep
        self._rotate_keys = rotate_keys
        self._retry_service_errors = retry_service_errors
        self._next_index = 0
        self._quota_reset_at: dict[int, float] = {}
        self._keys = [
            ("key2", settings.openalex_api_key2),
            ("key3", settings.openalex_api_key3),
            ("key4", settings.openalex_api_key4),
            ("key5", settings.openalex_api_key5),
            ("key6", settings.openalex_api_key6),
            ("key7", settings.openalex_api_key7),
        ]
        self._keys = [(label, value) for label, value in self._keys if value]
        if include_default_key and settings.openalex_api_key:
            if all(value != settings.openalex_api_key for _, value in self._keys):
                self._keys.append(("default", settings.openalex_api_key))
        if not self._keys:
            raise ValueError(
                "OpenAlex requires AIPROBLEM_OPENALEX_API_KEY; additional numbered keys are optional"
            )
        self._active_index = 0
        self._lock = threading.Lock()
        self._requests = 0
        self._evidence_requests_by_key: dict[str, int] = {}
        self._cost_usd = 0.0
        self._key_switches = 0
        self._quota_exhausted = False

    def get_json(self, path: str, params: dict[str, str] | None = None) -> dict[str, Any]:
        transient_attempt = 0
        quota_rejected: set[int] = set()
        while True:
            with self._lock:
                if self._rotate_keys:
                    now = time.time()
                    for offset in range(len(self._keys)):
                        key_index = (self._next_index + offset) % len(self._keys)
                        if key_index in quota_rejected or self._quota_reset_at.get(key_index, 0) > now:
                            continue
                        self._next_index = (key_index + 1) % len(self._keys)
                        self._key_switches += int(key_index != self._active_index)
                        self._active_index = key_index
                        self._quota_exhausted = False
                        break
                    else:
                        self._quota_exhausted = True
                        raise OpenAlexQuotaExhausted(reset_seconds=max(
                            0, math.ceil(min(self._quota_reset_at.values()) - now)
                        ))
                key_index = self._active_index
                key_label, key_value = self._keys[key_index]
                self._evidence_requests_by_key[key_label] = self._evidence_requests_by_key.get(key_label, 0) + 1
            query = dict(params or {})
            endpoint_kind = _endpoint_kind(path, query)
            if self._settings.openalex_email:
                query.setdefault("mailto", self._settings.openalex_email)
            query["api_key"] = str(key_value)
            base = self._settings.openalex_endpoint.rstrip("/")
            url = base + "/" + path.lstrip("/")
            if query:
                url += "?" + urllib.parse.urlencode(query)
            try:
                response = self._transport(url, self._settings.timeout_seconds)
            except OpenAlexTransportError:
                with self._lock:
                    self._requests += 1
                will_retry = transient_attempt < self._settings.retries
                record_openalex_request(
                    endpoint=endpoint_kind,
                    key_label=key_label,
                    transport_error=True,
                    retried=will_retry,
                )
                if will_retry:
                    waits = (10.0, 20.0, 40.0)
                    wait = waits[min(transient_attempt, len(waits) - 1)]
                    transient_attempt += 1
                    self._sleep(wait)
                    continue
                raise
            except OpenAlexHttpError as exc:
                with self._lock:
                    self._requests += 1
                if _daily_quota_exhausted(exc, endpoint_kind):
                    if self._rotate_keys:
                        now = time.time()
                        reset_seconds = _as_int(_header(exc.headers, "X-RateLimit-Reset"))
                        # OpenAlex reports seconds until midnight UTC. If the
                        # header is missing, do not permanently discard the key.
                        if reset_seconds is None or reset_seconds < 0:
                            reset_seconds = math.ceil(86400 - now % 86400)
                        with self._lock:
                            self._quota_reset_at[key_index] = now + max(1, reset_seconds)
                        # At most one quota rejection per key in this logical
                        # request, even when a server keeps reporting reset=0.
                        quota_rejected.add(key_index)
                        record_openalex_request(
                            endpoint=endpoint_kind, key_label=key_label,
                            rate_limited=True,
                            remaining_credits=_as_float(
                                _header(exc.headers, "X-RateLimit-Remaining")
                            ),
                            reset_seconds=reset_seconds,
                        )
                        transient_attempt = 0
                        continue
                    with self._lock:
                        if self._active_index > key_index:
                            switched = True
                        elif key_index + 1 < len(self._keys):
                            self._active_index = key_index + 1
                            self._key_switches += 1
                            switched = True
                        else:
                            self._quota_exhausted = True
                            switched = False
                    if switched:
                        record_openalex_request(
                            endpoint=endpoint_kind,
                            key_label=key_label,
                            rate_limited=True,
                            key_switched=True,
                            remaining_credits=_as_float(
                                _header(exc.headers, "X-RateLimit-Remaining")
                            ),
                            reset_seconds=_as_int(
                                _header(exc.headers, "X-RateLimit-Reset")
                            ),
                        )
                        transient_attempt = 0
                        continue
                    record_openalex_request(
                        endpoint=endpoint_kind,
                        key_label=key_label,
                        rate_limited=True,
                        remaining_credits=_as_float(
                            _header(exc.headers, "X-RateLimit-Remaining")
                        ),
                        reset_seconds=_as_int(
                            _header(exc.headers, "X-RateLimit-Reset")
                        ),
                    )
                    reset_raw = _header(exc.headers, "X-RateLimit-Reset").strip()
                    try:
                        reset_seconds = int(float(reset_raw))
                    except ValueError:
                        reset_seconds = None
                    raise OpenAlexQuotaExhausted(reset_seconds=reset_seconds) from exc
                if exc.status_code == 429 and transient_attempt < self._settings.retries:
                    record_openalex_request(
                        endpoint=endpoint_kind,
                        key_label=key_label,
                        rate_limited=True,
                        remaining_credits=_as_float(
                            _header(exc.headers, "X-RateLimit-Remaining")
                        ),
                        reset_seconds=_as_int(
                            _header(exc.headers, "X-RateLimit-Reset")
                        ),
                    )
                    retry_after = _header(exc.headers, "Retry-After").strip()
                    try:
                        wait = min(60.0, max(0.0, float(retry_after)))
                    except ValueError:
                        wait = min(8.0, 0.5 * (2**transient_attempt))
                    transient_attempt += 1
                    self._sleep(wait)
                    continue
                if (
                    self._retry_service_errors and (exc.status_code == 408 or 500 <= exc.status_code <= 599)
                    and transient_attempt < self._settings.retries
                ):
                    record_openalex_request(endpoint=endpoint_kind, key_label=key_label, retried=True)
                    self._sleep((10.0, 20.0, 40.0)[min(transient_attempt, 2)])
                    transient_attempt += 1
                    continue
                raise
            payload = json.loads(response.body)
            cost_usd = 0.0
            with self._lock:
                self._requests += 1
                meta = payload.get("meta") if isinstance(payload, dict) else None
                if isinstance(meta, dict):
                    cost_usd = float(meta.get("cost_usd") or 0.0)
                    self._cost_usd += cost_usd
            record_openalex_request(
                endpoint=endpoint_kind,
                key_label=key_label,
                cost_usd=cost_usd,
                remaining_credits=_as_float(
                    _header(response.headers, "X-RateLimit-Remaining")
                ),
                reset_seconds=_as_int(_header(response.headers, "X-RateLimit-Reset")),
            )
            return payload

    def probe_availability(self) -> list[dict[str, Any]]:
        """Explicit recovery probe; never supplies evidence to a caller's search.

        Probe every configured key, including keys cached as exhausted until
        midnight. Normal get_json behavior is unchanged unless this is called.
        """
        probes = []
        for key_index, (key_label, key_value) in enumerate(self._keys):
            query = {"search": "polymer", "per-page": "1", "select": "id", "api_key": key_value}
            url = self._settings.openalex_endpoint.rstrip("/") + "/works?" + urllib.parse.urlencode(query)
            diagnostic = None
            for attempt in range(max(0, self._settings.retries) + 1):
                headers: dict[str, str] = {}
                cost_usd = 0.0
                will_retry = False
                with self._lock:
                    self._requests += 1
                try:
                    response = self._transport(url, self._settings.timeout_seconds)
                    headers = response.headers
                    if response.status_code != 200:
                        raise OpenAlexHttpError(
                            status_code=response.status_code, body=response.body, headers=headers,
                        )
                    payload = json.loads(response.body)
                    records = payload.get("results") if isinstance(payload, dict) else None
                    if not (
                        isinstance(records, list) and len(records) == 1
                        and isinstance(records[0], dict) and isinstance(records[0].get("id"), str)
                        and records[0]["id"].strip()
                    ):
                        raise OpenAlexTransportError("OpenAlex probe returned an invalid results array")
                    cost_usd = float((payload.get("meta") or {}).get("cost_usd") or 0.0)
                    status = "available"
                    diagnostic = None
                    with self._lock:
                        self._quota_reset_at.pop(key_index, None)
                        self._cost_usd += cost_usd
                except (OpenAlexHttpError, OpenAlexTransportError, json.JSONDecodeError, UnicodeError) as exc:
                    headers = exc.headers if isinstance(exc, OpenAlexHttpError) else headers
                    diagnostic = type(exc).__name__
                    if isinstance(exc, OpenAlexHttpError) and _daily_quota_exhausted(exc, "search"):
                        status = "quota_exhausted"
                        now = time.time()
                        reset = _as_int(_header(headers, "X-RateLimit-Reset"))
                        if reset is None or reset < 0:
                            reset = math.ceil(86400 - now % 86400)
                        with self._lock:
                            self._quota_reset_at[key_index] = now + max(1, reset)
                    else:
                        if isinstance(exc, OpenAlexHttpError) and not (
                            exc.status_code in {408, 429} or 500 <= exc.status_code <= 599
                        ):
                            raise
                        status = "temporary_error"
                        will_retry = attempt < self._settings.retries
                remaining = _as_float(_header(headers, "X-RateLimit-Remaining"))
                record_openalex_request(
                    endpoint="search", key_label=key_label, cost_usd=cost_usd,
                    rate_limited=status == "quota_exhausted", remaining_credits=remaining,
                    transport_error=status == "temporary_error", retried=will_retry,
                )
                if will_retry:
                    self._sleep((10.0, 20.0, 40.0)[min(attempt, 2)])
                    continue
                break
            probes.append({
                "key_label": key_label, "status": status, "remaining_credits": remaining,
                "attempts": attempt + 1, "error_type": diagnostic,
            })
        with self._lock:
            self._quota_exhausted = all(row["status"] == "quota_exhausted" for row in probes)
        return probes

    def audit_snapshot(self) -> dict[str, Any]:
        with self._lock:
            active = self._keys[self._active_index][0]
            return {
                "requests": self._requests,
                "evidence_requests_by_key": dict(self._evidence_requests_by_key),
                "cost_usd": round(self._cost_usd, 8),
                "key_switches": self._key_switches,
                "active_key": active,
                "quota_exhausted": self._quota_exhausted,
            }
