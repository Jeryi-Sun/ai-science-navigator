"""Small command-line helpers for the source release."""
from __future__ import annotations
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aiproblem_founder.shared.settings import ApiSettings, load_env_file
from aiproblem_founder.shared.http_utils import http_get, http_post_json, sanitize_diagnostic, safe_url_identity


def configuration(path: str | Path) -> ApiSettings:
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise ValueError("Environment file missing: copy .env.example and supply your own API configuration")
    load_env_file(path, override=True)
    for key in ["AIPROBLEM_OPENROUTER_ENDPOINT", "AIPROBLEM_OPENROUTER_API_KEY", "AIPROBLEM_OPENROUTER_MODEL", "AIPROBLEM_OPENALEX_API_KEY"]:
        if not os.environ.get(key, "").strip():
            raise ValueError(f"Required configuration is empty: {key}")
    for key in ["AIPROBLEM_DEEP_SEARCH_MODEL", "AIPROBLEM_OPENROUTER_REVIEW_MODEL"]:
        if not os.environ.get(key, "").strip():
            os.environ[key] = os.environ["AIPROBLEM_OPENROUTER_MODEL"]
    settings = ApiSettings.from_env()
    if settings.judge_provider != "openrouter" or settings.include_demo_fallback:
        raise ValueError("The real pipeline requires JUDGE_PROVIDER=openrouter and INCLUDE_DEMO_FALLBACK=false")
    return settings


def preflight(settings: ApiSettings) -> dict:
    from urllib.parse import urlencode
    result = {}
    for model in sorted({settings.openrouter_model, settings.deep_search_model, settings.openrouter_review_model} - {None}):
        raw = http_post_json(settings.openrouter_endpoint,
            {"model": model, "messages": [{"role": "user", "content": "Reply only OK"}], "max_tokens": 16, "temperature": 0},
            headers={"Authorization": f"Bearer {settings.openrouter_api_key}"}, timeout=settings.llm_timeout_seconds)
        reply = json.loads(raw)
        if not reply.get("choices") or not reply["choices"][0].get("message", {}).get("content"):
            raise ValueError("Preflight returned no assistant content")
        result[model] = {"requested_model": model, "returned_model": reply["model"]}
    url = settings.openalex_endpoint.rstrip('/') + '/works?' + urlencode({"per-page": 1, "api_key": settings.openalex_api_key})
    body = json.loads(http_get(url, timeout=30, retries=1))
    if not isinstance(body.get('results'), list) or not body['results']:
        raise ValueError("OpenAlex preflight returned no works")
    return {"models": result, "openalex": "passed", "endpoint": safe_url_identity(settings.openrouter_endpoint),
            "omitted_request_parameters": settings.llm_omit_parameters}


def safe_main(function):
    try:
        function()
    except Exception as exc:
        secrets = [v for k, v in os.environ.items() if any(t in k.upper() for t in ['KEY', 'TOKEN', 'PASSWORD', 'SECRET'])]
        print('ERROR: ' + sanitize_diagnostic(exc, secrets=secrets), file=sys.stderr)
        raise SystemExit(1) from None
