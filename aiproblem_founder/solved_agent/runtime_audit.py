"""Per-item runtime accounting for Solved campaign gates."""
from __future__ import annotations

import contextvars
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator


@dataclass
class ItemRuntimeAudit:
    item_id: str
    openalex_requests: int = 0
    openalex_requests_by_endpoint: dict[str, int] = field(default_factory=dict)
    openalex_requests_by_key: dict[str, int] = field(default_factory=dict)
    openalex_cost_usd: float = 0.0
    openalex_rate_limited: int = 0
    openalex_transport_errors: int = 0
    openalex_retries: int = 0
    openalex_key_switches: int = 0
    openalex_remaining_credits: dict[str, float] = field(default_factory=dict)
    openalex_reset_seconds: dict[str, int] = field(default_factory=dict)
    llm_calls: int = 0
    llm_calls_by_stage: dict[str, int] = field(default_factory=dict)
    llm_prompt_tokens: int = 0
    llm_completion_tokens: int = 0
    llm_total_tokens: int = 0
    llm_latency_seconds: float = 0.0
    llm_retries: int = 0
    llm_retries_by_error: dict[str, int] = field(default_factory=dict)
    llm_relevance_reconciliations: int = 0
    llm_returned_models: list[str] = field(default_factory=list)
    candidates_total: int = 0
    tier1_count: int = 0
    tier2_count: int = 0
    fulltext_attempted: int = 0
    fulltext_success: int = 0
    elapsed_seconds: float = 0.0

    def snapshot(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "openalex": {
                "requests": self.openalex_requests,
                "requests_by_endpoint": dict(self.openalex_requests_by_endpoint),
                "requests_by_key": dict(self.openalex_requests_by_key),
                "cost_usd": round(self.openalex_cost_usd, 8),
                "rate_limited": self.openalex_rate_limited,
                "transport_errors": self.openalex_transport_errors,
                "retries": self.openalex_retries,
                "key_switches": self.openalex_key_switches,
                "remaining_credits": dict(self.openalex_remaining_credits),
                "reset_seconds": dict(self.openalex_reset_seconds),
            },
            "llm": {
                "calls": self.llm_calls,
                "calls_by_stage": dict(self.llm_calls_by_stage),
                "prompt_tokens": self.llm_prompt_tokens,
                "completion_tokens": self.llm_completion_tokens,
                "total_tokens": self.llm_total_tokens,
                "latency_seconds": round(self.llm_latency_seconds, 6),
                "retries": self.llm_retries,
                "retries_by_error": dict(self.llm_retries_by_error),
                "relevance_reconciliations": self.llm_relevance_reconciliations,
                "returned_models": list(self.llm_returned_models),
            },
            "retrieval": {
                "candidates_total": self.candidates_total,
                "tier1_count": self.tier1_count,
                "tier2_count": self.tier2_count,
                "fulltext_attempted": self.fulltext_attempted,
                "fulltext_success": self.fulltext_success,
                "fulltext_success_rate": (
                    round(self.fulltext_success / self.fulltext_attempted, 6)
                    if self.fulltext_attempted else 0.0
                ),
                "elapsed_seconds": round(self.elapsed_seconds, 6),
            },
        }


_CURRENT: contextvars.ContextVar[ItemRuntimeAudit | None] = contextvars.ContextVar(
    "solved_item_runtime_audit", default=None
)


@contextmanager
def item_audit(item_id: str) -> Iterator[ItemRuntimeAudit]:
    audit = ItemRuntimeAudit(item_id=item_id)
    token = _CURRENT.set(audit)
    try:
        yield audit
    finally:
        _CURRENT.reset(token)


def record_openalex_request(
    *,
    endpoint: str,
    key_label: str,
    cost_usd: float = 0.0,
    rate_limited: bool = False,
    transport_error: bool = False,
    retried: bool = False,
    key_switched: bool = False,
    remaining_credits: float | None = None,
    reset_seconds: int | None = None,
) -> None:
    audit = _CURRENT.get()
    if audit is None:
        return
    audit.openalex_requests += 1
    audit.openalex_requests_by_endpoint[endpoint] = (
        audit.openalex_requests_by_endpoint.get(endpoint, 0) + 1
    )
    audit.openalex_requests_by_key[key_label] = (
        audit.openalex_requests_by_key.get(key_label, 0) + 1
    )
    audit.openalex_cost_usd += cost_usd
    audit.openalex_rate_limited += int(rate_limited)
    audit.openalex_transport_errors += int(transport_error)
    audit.openalex_retries += int(retried)
    audit.openalex_key_switches += int(key_switched)
    if remaining_credits is not None:
        audit.openalex_remaining_credits[key_label] = remaining_credits
    if reset_seconds is not None:
        audit.openalex_reset_seconds[key_label] = reset_seconds


def record_llm_call(
    *,
    stage: str,
    returned_model: str = "",
    usage: dict[str, Any] | None = None,
    latency_seconds: float = 0.0,
    success: bool = True,
) -> None:
    audit = _CURRENT.get()
    if audit is None:
        return
    audit.llm_calls += 1
    audit.llm_calls_by_stage[stage] = audit.llm_calls_by_stage.get(stage, 0) + 1
    usage = usage or {}
    audit.llm_prompt_tokens += int(usage.get("prompt_tokens") or 0)
    audit.llm_completion_tokens += int(usage.get("completion_tokens") or 0)
    audit.llm_total_tokens += int(usage.get("total_tokens") or 0)
    audit.llm_latency_seconds += max(0.0, latency_seconds)
    audit.llm_retries += int(not success)
    if returned_model and returned_model not in audit.llm_returned_models:
        audit.llm_returned_models.append(returned_model)


def record_llm_retry(error_type: str = "unknown") -> None:
    """Record one additional LLM attempt scheduled after a transient failure."""
    audit = _CURRENT.get()
    if audit is None:
        return
    audit.llm_retries += 1
    label = str(error_type or "unknown")
    audit.llm_retries_by_error[label] = audit.llm_retries_by_error.get(label, 0) + 1


def record_relevance_reconciliation() -> None:
    """Record one explicit repair of redundant relevance fields."""
    audit = _CURRENT.get()
    if audit is not None:
        audit.llm_relevance_reconciliations += 1


def record_item_outcome(
    *,
    candidates_total: int,
    tier1_count: int,
    tier2_count: int,
    fulltext_attempted: int,
    fulltext_success: int,
    elapsed_seconds: float,
) -> None:
    audit = _CURRENT.get()
    if audit is None:
        return
    audit.candidates_total = max(0, int(candidates_total))
    audit.tier1_count = max(0, int(tier1_count))
    audit.tier2_count = max(0, int(tier2_count))
    audit.fulltext_attempted = max(0, int(fulltext_attempted))
    audit.fulltext_success = max(0, int(fulltext_success))
    audit.elapsed_seconds = max(0.0, float(elapsed_seconds))
