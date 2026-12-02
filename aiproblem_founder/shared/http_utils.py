"""HTTP utility helpers shared across all agents.

Provides a proxy-aware HTTP client that respects HTTP_PROXY / HTTPS_PROXY /
ALL_PROXY environment variables loaded from .env at startup.

Two backends are supported:
  - ``requests`` (preferred): supports SOCKS5 proxies (e.g. socks5h://...)
    via the ``requests[socks]`` / ``PySocks`` package.
  - ``urllib`` (fallback): used when ``requests`` is not installed; only
    supports HTTP/HTTPS proxies, NOT SOCKS.

Configure an HTTP proxy only if your own network requires one.
All LLM POST requests include "Connection: close" to prevent keep-alive hangs.
"""
from __future__ import annotations

import json as _json
import os
import re
import ssl
import threading
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Iterable


_SECRET_QUERY_KEYS = {"api_key", "apikey", "access_token", "token", "key"}

@dataclass(frozen=True)
class HttpResponse:
    body: bytes
    status_code: int
    headers: dict[str, str]


def safe_url_identity(url: str) -> str:
    """Return a log-safe endpoint identity with all incidental secrets removed.

    Query strings and fragments are never needed to identify a service boundary.
    User information is likewise excluded even when it does not look secret.
    """
    try:
        parsed = urllib.parse.urlsplit(str(url or "").strip())
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        try:
            port = parsed.port
        except ValueError:
            port = None
        netloc = host + (f":{port}" if port is not None else "")
        return urllib.parse.urlunsplit((parsed.scheme, netloc, parsed.path, "", ""))
    except Exception:
        return "<unparseable-url>"


def redact_url_secrets(url: str) -> str:
    """Redact secret query values while preserving non-secret request context."""
    try:
        parsed = urllib.parse.urlsplit(url)
        pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
        redacted = [
            (name, "<redacted>" if name.casefold() in _SECRET_QUERY_KEYS else value)
            for name, value in pairs
        ]
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        try:
            port = parsed.port
        except ValueError:
            port = None
        netloc = host + (f":{port}" if port is not None else "")
        return urllib.parse.urlunsplit(
            (parsed.scheme, netloc, parsed.path, urllib.parse.urlencode(redacted), "")
        )
    except Exception:
        return "<unparseable-url>"


def sanitize_diagnostic(
    error: BaseException | str,
    *,
    secrets: Iterable[str | None] = (),
    max_chars: int = 1000,
) -> str:
    """Return a bounded diagnostic without credentials or response fragments."""
    text = " ".join(str(error).split()) or type(error).__name__
    for secret in secrets:
        if secret:
            text = text.replace(str(secret), "<redacted-secret>")

    def _safe_url(match: re.Match[str]) -> str:
        return safe_url_identity(match.group(0).rstrip(".,;)]}"))

    text = re.sub(r"(?i)https?://[^\s,;]+", _safe_url, text)
    text = re.sub(
        r"(?i)\bauthorization\b\s*[:=]\s*(?:bearer\s+)?[^\s,;]+",
        "Authorization=<redacted-secret>",
        text,
    )
    text = re.sub(
        r"(?i)(violation\s+in\s+[^:]{1,160}:)\s*(?:\"[^\"]*\"|'[^']*')",
        r"\1 <redacted-output>",
        text,
    )
    text = re.sub(
        r"(?i)(unsupported\s+absolute\s+nonexistence\s+claim)\s+"
        r"(?:\"[^\"]*\"|'[^']*')",
        r"\1 <redacted-output>",
        text,
    )
    text = re.sub(
        r"(?i)\bbearer\s+[^\s,;]+",
        "Bearer <redacted-secret>",
        text,
    )
    text = re.sub(
        r"(?i)(?:['\"])?\b(api[_ -]?key|access[_ -]?token|token|secret)\b"
        r"(?:['\"])?\s*[:=]\s*(?:\"[^\"]*\"|'[^']*'|[^\s,;]+)",
        lambda match: f"{match.group(1)}=<redacted-secret>",
        text,
    )
    text = re.sub(
        r"(?i)\b(response(?:[_ -]?(?:body|text|content|data))?|actual|expected|tail|"
        r"excerpt|span)\s*[:=]\s*"
        r"(?:\[[^\]]*\]|\{[^}]*\}|\"[^\"]*\"|'[^']*'|[^,;|]+)",
        lambda match: f"{match.group(1)}=<redacted-output>",
        text,
    )
    return text[:max(1, int(max_chars))]


def install_safe_logging() -> None:
    """Apply the existing diagnostic sanitizer to every CLI logging handler."""
    import logging
    import traceback
    previous = logging.getLogRecordFactory()
    if getattr(previous, '_aiproblem_safe', False):
        return
    def factory(*args, **kwargs):
        record = previous(*args, **kwargs)
        secrets = [v for k, v in os.environ.items()
                   if any(part in k.upper() for part in ('KEY', 'TOKEN', 'SECRET', 'PASSWORD'))]
        record.msg = sanitize_diagnostic(record.getMessage(), secrets=secrets, max_chars=4000)
        record.args = ()
        if record.exc_info:
            record.exc_text = sanitize_diagnostic(''.join(traceback.format_exception(*record.exc_info)),
                                                 secrets=secrets, max_chars=4000)
            record.exc_info = None
        return record
    factory._aiproblem_safe = True
    logging.setLogRecordFactory(factory)


class IndeterminatePostError(TimeoutError):
    """A POST exceeded the local wall clock after it may have reached the server."""

    error_code = "post_completion_indeterminate"
    retry_safe = False

    def __init__(self, *, endpoint: str, hard_limit_seconds: float) -> None:
        self.endpoint = safe_url_identity(endpoint)
        self.hard_limit_seconds = float(hard_limit_seconds)
        super().__init__(
            "http_post_json completion is indeterminate after hard timeout "
            f"({self.hard_limit_seconds:.0f}s) at {self.endpoint}; automatic retry is unsafe"
        )


def _no_proxy_hosts() -> list[str]:
    """Return the list of hostnames/IPs that should bypass the proxy."""
    for var in ("NO_PROXY", "no_proxy"):
        val = os.environ.get(var, "").strip()
        if val:
            return [h.strip() for h in val.split(",") if h.strip()]
    return []


def _url_bypasses_proxy(url: str) -> bool:
    """Return True if *url* should bypass the proxy (matches NO_PROXY)."""
    no_proxy = _no_proxy_hosts()
    if not no_proxy:
        return False
    try:
        host = urllib.parse.urlparse(url).hostname or ""
    except Exception:
        return False
    for entry in no_proxy:
        if entry == "*":
            return True
        if host == entry or host.endswith("." + entry):
            return True
    return False


def _get_proxies(url: str = "") -> dict[str, str]:
    """Collect proxy settings from environment variables.

    If *url* is given and matches NO_PROXY, returns an empty dict so the
    caller bypasses the proxy entirely (e.g. LLM calls to 127.0.0.1:YOUR_LLM_PORT).
    """
    if url and _url_bypasses_proxy(url):
        return {}
    proxies: dict[str, str] = {}
    for scheme in ("http", "https"):
        for var in (f"{scheme}_proxy", f"{scheme.upper()}_PROXY"):
            val = os.environ.get(var, "").strip()
            if val:
                proxies[scheme] = val
                break
    if not proxies:
        for var in ("ALL_PROXY", "all_proxy"):
            val = os.environ.get(var, "").strip()
            if val:
                proxies = {"http": val, "https": val}
                break
    return proxies


def _is_socks_proxy(proxies: dict[str, str]) -> bool:
    return any(v.lower().startswith("socks") for v in proxies.values())


# ── requests backend (supports SOCKS5) ───────────────────────────────────────

def _try_import_requests():
    try:
        import requests  # type: ignore
        return requests
    except ImportError:
        return None


def _requests_get(
    url: str,
    headers: dict[str, str] | None = None,
    timeout: float = 20.0,
    retries: int = 1,
    proxies: dict[str, str] | None = None,
) -> bytes:
    requests = _try_import_requests()
    if requests is None:
        raise ImportError("requests package not installed")
    # Force Connection: close so HTTP CONNECT proxies don't hang on large chunked responses.
    hdrs = {"User-Agent": "aiproblem-founder/0.1", "Connection": "close"}
    if headers:
        hdrs.update(headers)
    for attempt in range(max(1, retries + 1)):
        try:
            resp = requests.get(url, headers=hdrs, timeout=timeout, proxies=proxies or {})
            resp.raise_for_status()
            return resp.content
        except Exception as err:
            last_err = err
            if attempt + 1 >= max(1, retries + 1):
                raise last_err  # type: ignore[possibly-undefined]
    raise RuntimeError("request failed")


def _requests_post(
    url: str,
    payload: dict,
    headers: dict[str, str] | None = None,
    timeout: float = 60.0,
    proxies: dict[str, str] | None = None,
) -> bytes:
    requests = _try_import_requests()
    if requests is None:
        raise ImportError("requests package not installed")
    # Force Connection: close so keep-alive servers flush and close after response.
    # This prevents HTTP CONNECT proxies from hanging on chunked keep-alive responses.
    hdrs = {
        "Content-Type": "application/json",
        "User-Agent": "aiproblem-founder/0.1",
        "Connection": "close",
    }
    if headers:
        hdrs.update(headers)
    # Use (connect_timeout, read_timeout) tuple — scalar timeout only covers the
    # TCP connection phase; once ESTAB the call blocks indefinitely without read timeout.
    req_timeout = (10.0, timeout)
    resp = requests.post(url, json=payload, headers=hdrs, timeout=req_timeout, proxies=proxies or {})
    resp.raise_for_status()
    return resp.content


# ── urllib backend (HTTP proxy only) ─────────────────────────────────────────

def _make_ssl_context() -> ssl.SSLContext:
    """Return an SSL context using certifi's CA bundle when available.

    Certifi provides an up-to-date CA bundle that works even when the system
    or conda environment's ca-certificates package is corrupted (e.g. 0-byte cacert.pem).
    """
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _urllib_opener(proxies: dict[str, str]) -> urllib.request.OpenerDirector:
    ssl_ctx = _make_ssl_context()
    https_handler = urllib.request.HTTPSHandler(context=ssl_ctx)
    proxy_handler = urllib.request.ProxyHandler(proxies) if proxies else urllib.request.ProxyHandler({})
    return urllib.request.build_opener(proxy_handler, https_handler)


def _urllib_get(
    url: str,
    headers: dict[str, str] | None = None,
    timeout: float = 20.0,
    retries: int = 1,
    proxies: dict[str, str] | None = None,
) -> bytes:
    opener = _urllib_opener(proxies or {})
    # Force Connection: close — without it, OpenAlex sends a chunked keep-alive
    # response that HTTP CONNECT proxies fail to fully forward, raising
    # IncompleteRead. This matches the behavior of the requests backend.
    hdrs = {"User-Agent": "aiproblem-founder/0.1", "Connection": "close"}
    if headers:
        hdrs.update(headers)
    request = urllib.request.Request(url, headers=hdrs)
    last_error: Exception | None = None
    for _ in range(max(1, retries + 1)):
        try:
            with opener.open(request, timeout=timeout) as resp:
                data = resp.read()
                return data
        except (urllib.error.URLError, TimeoutError, ConnectionError) as err:
            last_error = err
        except Exception as err:
            # http.client.IncompleteRead is not a subclass of URLError. The
            # partial payload is on err.partial; we still treat it as retriable
            # so a transient chunked-truncation does not kill the whole worker.
            if err.__class__.__name__ == "IncompleteRead":
                last_error = err
                continue
            raise
    if last_error:
        raise last_error
    raise urllib.error.URLError("request failed")


# ── Heartbeat ─────────────────────────────────────────────────────────────────
# Per-process heartbeat: epoch|phase|url, with phases start, ok and err.
_HEARTBEAT_DIR_ENV = "AIPROBLEM_HEARTBEAT_DIR"


def _heartbeat_path() -> str | None:
    d = os.environ.get(_HEARTBEAT_DIR_ENV) or "runs/logs/heartbeats"
    try:
        os.makedirs(d, exist_ok=True)
    except OSError:
        return None
    return os.path.join(d, f"{os.getpid()}.txt")


def _err_log_path() -> str | None:
    """Append-only error log: one timestamp per line, one file per PID.
    Used by monitor to count recent HTTP failures per worker."""
    d = os.environ.get(_HEARTBEAT_DIR_ENV) or "runs/logs/heartbeats"
    try:
        os.makedirs(d, exist_ok=True)
    except OSError:
        return None
    return os.path.join(d, f"{os.getpid()}.errors")


def _write_heartbeat(phase: str, url: str) -> None:
    path = _heartbeat_path()
    if not path:
        return
    try:
        # Limit heartbeat file size.
        short_url = safe_url_identity(url)[:120]
        line = f"{int(__import__('time').time())}|{phase}|{short_url}\n"
        with open(path, "w", encoding="utf-8") as f:
            f.write(line)
    except OSError:
        pass

    # Additionally append every err to a per-PID error log so monitor.sh can
    # count "recent errors" without polling at exactly the err instant.
    if phase == "err":
        err_path = _err_log_path()
        if err_path:
            try:
                with open(err_path, "a", encoding="utf-8") as f:
                    safe_url = safe_url_identity(url)
                    f.write(f"{int(__import__('time').time())}|{safe_url[:100]}\n")
            except OSError:
                pass


# ── Public API ────────────────────────────────────────────────────────────────

def http_get(
    url: str,
    headers: dict[str, str] | None = None,
    timeout: float = 20.0,
    retries: int = 1,
) -> bytes:
    """GET *url* using the configured proxy (SOCKS5 supported via requests)."""
    return http_get_response(url, headers=headers, timeout=timeout, retries=retries).body


def http_get_response(
    url: str,
    headers: dict[str, str] | None = None,
    timeout: float = 20.0,
    retries: int = 1,
) -> HttpResponse:
    """GET *url* while preserving response status and headers for audit."""
    proxies = _get_proxies(url)
    _write_heartbeat("start", url)
    try:
        requests = _try_import_requests()
        if requests is not None:
            hdrs = {"User-Agent": "aiproblem-founder/0.1", "Connection": "close"}
            if headers:
                hdrs.update(headers)
            last_error: Exception | None = None
            for attempt in range(max(1, retries + 1)):
                try:
                    response = requests.get(
                        url=url,
                        headers=hdrs,
                        timeout=timeout,
                        proxies=proxies or {},
                    )
                    response.raise_for_status()
                    result = HttpResponse(
                        body=response.content,
                        status_code=int(response.status_code),
                        headers={str(k): str(v) for k, v in response.headers.items()},
                    )
                    break
                except Exception as exc:
                    last_error = exc
                    if attempt + 1 >= max(1, retries + 1):
                        raise
            else:
                raise last_error or RuntimeError("request failed")
        else:
            opener = _urllib_opener(proxies)
            hdrs = {"User-Agent": "aiproblem-founder/0.1", "Connection": "close"}
            if headers:
                hdrs.update(headers)
            request = urllib.request.Request(url, headers=hdrs)
            last_error = None
            for attempt in range(max(1, retries + 1)):
                try:
                    with opener.open(request, timeout=timeout) as response:
                        result = HttpResponse(
                            body=response.read(),
                            status_code=int(response.getcode()),
                            headers={str(k): str(v) for k, v in response.headers.items()},
                        )
                    break
                except Exception as exc:
                    last_error = exc
                    if attempt + 1 >= max(1, retries + 1):
                        raise
            else:
                raise last_error or urllib.error.URLError("request failed")
        _write_heartbeat("ok", url)
        return result
    except BaseException:
        _write_heartbeat("err", url)
        raise


class ExactModelMismatch(RuntimeError):
    error_code = "exact_model_mismatch"


def _public_llm_payload(payload: dict) -> dict:
    """Apply only explicitly requested provider parameter omissions."""
    if "messages" not in payload or "model" not in payload:
        return payload
    omitted = {x.strip() for x in os.environ.get("AIPROBLEM_LLM_OMIT_PARAMETERS", "").split(",") if x.strip()}
    allowed = {"temperature", "max_tokens", "max_completion_tokens", "thinking",
               "thinking_token_budget", "chat_template_kwargs", "seed", "response_format", "stream"}
    if omitted - allowed:
        raise ValueError("AIPROBLEM_LLM_OMIT_PARAMETERS contains unsupported names")
    result = {k: v for k, v in payload.items() if k not in omitted}
    response_format = payload.get('response_format')
    if 'response_format' in omitted and isinstance(response_format, dict):
        schema = (response_format.get('json_schema') or {}).get('schema')
        instruction = 'Return only valid JSON, without Markdown fences.'
        if schema:
            instruction += ' The response must conform to this JSON schema: ' + _json.dumps(schema, ensure_ascii=False)
        result['messages'] = [{'role': 'system', 'content': instruction}, *payload['messages']]
    return result


def _check_llm_identity(payload: dict, data: bytes) -> bytes:
    if "messages" in payload and "model" in payload:
        reply = _json.loads(data)
        if reply.get("model") != payload["model"]:
            raise ExactModelMismatch("Returned model differs from requested model; result rejected")
    return data


def http_post_json(
    url: str,
    payload: dict,
    headers: dict[str, str] | None = None,
    timeout: float = 60.0,
) -> bytes:
    """POST JSON *payload* using the configured proxy (SOCKS5 supported).

    Prefers the ``requests`` backend when available — it handles CLOSE_WAIT
    and connection timeouts more reliably than urllib for long-running LLM calls.

    A hard wall-clock timeout is enforced via a daemon thread + Event so that
    half-open TCP connections (where poll() never returns) cannot hang indefinitely
    even when the socket-level read timeout fails to fire. The daemon thread is
    NOT joined — if it stays stuck, it will be reaped at process exit.
    """
    proxies = _get_proxies(url)
    payload = _public_llm_payload(payload)
    result: dict = {}
    _write_heartbeat("start", url)

    def _do_post() -> None:
        try:
            if _try_import_requests() is not None:
                result["data"] = _requests_post(url, payload, headers=headers,
                                                timeout=timeout, proxies=proxies or {})
                return
            # Fallback: urllib POST
            body = _json.dumps(payload).encode("utf-8")
            hdrs = {
                "Content-Type": "application/json",
                "User-Agent": "aiproblem-founder/0.1",
                "Connection": "close",
            }
            if headers:
                hdrs.update(headers)
            opener = _urllib_opener(proxies)
            request = urllib.request.Request(url, data=body, headers=hdrs, method="POST")
            with opener.open(request, timeout=timeout) as resp:
                result["data"] = resp.read()
        except BaseException as exc:
            result["error"] = exc

    # Hard wall-clock timeout via daemon thread (NOT joined on timeout) — guards
    # against half-open TCP where socket-level read timeout never fires. Using
    # ThreadPoolExecutor here would deadlock at `with` exit because shutdown(wait=True)
    # blocks until the child thread finishes.
    hard_limit = timeout + 15.0
    worker = threading.Thread(target=_do_post, daemon=True, name="http_post_json")
    worker.start()
    worker.join(timeout=hard_limit)
    if worker.is_alive():
        _write_heartbeat("err", url)
        raise IndeterminatePostError(
            endpoint=url,
            hard_limit_seconds=hard_limit,
        )
    if "error" in result:
        _write_heartbeat("err", url)
        raise result["error"]
    _write_heartbeat("ok", url)
    return _check_llm_identity(payload, result["data"])


def build_proxy_opener() -> urllib.request.OpenerDirector:
    """Legacy helper — returns a urllib opener with HTTP proxy configured.

    Note: SOCKS5 proxies are NOT supported by this opener.
    Use http_get() / http_post_json() instead for full proxy support.
    """
    return _urllib_opener(_get_proxies())
