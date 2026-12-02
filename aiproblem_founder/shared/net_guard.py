"""Network guard utilities: connectivity probe and circuit-breaker exception."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .settings import ApiSettings


class NetworkUnavailableError(RuntimeError):
    """Raised when the network cannot be reached after retries."""


def probe_connectivity(settings: "ApiSettings", timeout: float = 10.0) -> bool:
    """Return True if OpenAlex API is reachable, False otherwise."""
    from .http_utils import http_get

    probe_url = settings.openalex_endpoint.rstrip("/") + "/works?per-page=1&filter=has_abstract:true"
    if settings.openalex_api_key:
        from urllib.parse import urlencode
        probe_url += "&" + urlencode({"api_key": settings.openalex_api_key})
    try:
        http_get(probe_url, headers={"User-Agent": settings.user_agent}, timeout=timeout, retries=0)
        return True
    except Exception:
        return False
