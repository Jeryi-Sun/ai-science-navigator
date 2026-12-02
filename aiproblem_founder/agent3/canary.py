"""Three-layer model-based Agent3 canary."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ..shared.settings import ApiSettings
from .pipeline import _load_dossiers_from_jsonl
from .scorer import (
    _build_headers,
    _post_json,
    score_dossier_with_metadata,
)


def run_canary(
    input_jsonl: str | Path,
    env_file: str | Path,
    output_json: str | Path,
    *,
    concurrency: int = 4,
) -> dict[str, Any]:
    if not 1 <= concurrency <= 4:
        raise ValueError("Agent3 canary concurrency must be between 1 and 4")
    settings = ApiSettings.from_env(env_file=env_file, override_env_file=True)
    if settings.judge_provider != "openrouter":
        raise ValueError("Agent3 model canary requires judge_provider=openrouter")
    if not settings.openrouter_api_key:
        raise ValueError("Agent3 model canary requires an API key")
    dossiers = _load_dossiers_from_jsonl(input_jsonl)
    if len(dossiers) < concurrency:
        raise ValueError(
            f"Agent3 canary requires at least {concurrency} dossiers for "
            f"concurrency={concurrency}"
        )

    minimal_payload: dict[str, Any] = {
        "model": settings.openrouter_model,
        "messages": [{"role": "user", "content": "Reply with exactly OK."}],
        "max_tokens": 32,
        "stream": False,
    }
    if settings.judge_send_temperature:
        minimal_payload["temperature"] = settings.judge_temperature
    minimal = _post_json(
        settings.openrouter_endpoint,
        minimal_payload,
        _build_headers(settings),
        timeout=settings.llm_timeout_seconds,
        retries=settings.retries,
    )
    minimal_model = str(minimal.get("model") or "")
    if minimal_model != settings.openrouter_model:
        raise ValueError(
            f"minimal canary model mismatch: requested={settings.openrouter_model!r}, "
            f"returned={minimal_model!r}"
        )

    schema_outcome = score_dossier_with_metadata(dossiers[0], settings)
    concurrent_outcomes = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [
            pool.submit(score_dossier_with_metadata, dossier, settings)
            for dossier in dossiers[:concurrency]
        ]
        for future in as_completed(futures):
            concurrent_outcomes.append(future.result())
    report = {
        "status": "pass",
        "requested_model": settings.openrouter_model,
        "temperature_sent": settings.judge_send_temperature,
        "minimal_request": {
            "returned_model": minimal_model,
            "attempts": int(minimal.get("_agent3_request_attempts") or 1),
        },
        "full_schema": {
            "returned_model": schema_outcome.metadata.returned_model,
            "attempts": schema_outcome.metadata.attempts,
            "latency_seconds": schema_outcome.metadata.latency_seconds,
            "judge": asdict(schema_outcome.judge),
        },
        "concurrency": {
            "requested": concurrency,
            "successes": len(concurrent_outcomes),
            "returned_models": sorted({item.metadata.returned_model for item in concurrent_outcomes}),
            "latencies_seconds": sorted(item.metadata.latency_seconds for item in concurrent_outcomes),
        },
    }
    output_json = Path(output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report
