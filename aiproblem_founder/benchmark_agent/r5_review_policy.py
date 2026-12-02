"""Shared RQ5.5 review-provenance policy."""
from __future__ import annotations

from typing import Any

from .r5_schema import normalize_space


DOMAIN_HUMAN_REVIEWER_KIND = "domain_qualified_human"
HUMAN_VERIFIED_LLM_DRAFTED_KIND = "human_verified_llm_drafted"
LLM_DRAFTED_PROXY_REFERENCE_KIND = "llm_drafted_proxy_reference"
RQ55_REVIEW_POLICY_AMENDMENT_ID = (
    "rq55-human-verified-llm-drafted-evaluation-v1"
)
RQ55_MODEL_PROXY_REFERENCE_AMENDMENT_ID = (
    "rq55-llm-drafted-proxy-reference-evaluation-v1"
)
EVALUATION_REVIEWER_KINDS = {
    DOMAIN_HUMAN_REVIEWER_KIND,
    HUMAN_VERIFIED_LLM_DRAFTED_KIND,
    LLM_DRAFTED_PROXY_REFERENCE_KIND,
}


def evaluation_review_provenance_is_eligible(manifest: dict[str, Any]) -> bool:
    """Return whether a review/freeze manifest satisfies the amended evaluation gate."""
    reviewer_kind = normalize_space(
        manifest.get("reviewer_kind")
        or manifest.get("reference_reviewer_kind")
        or manifest.get("human_reviewer_kind")
    )
    if reviewer_kind == DOMAIN_HUMAN_REVIEWER_KIND:
        return True
    amendment = (manifest.get("artifacts") or {}).get(
        "review_policy_amendment"
    ) or {}
    if reviewer_kind == HUMAN_VERIFIED_LLM_DRAFTED_KIND:
        return (
            manifest.get("evaluation_gate_eligible") is True
            and manifest.get("confirmatory_human_gate_eligible") is False
            and bool(normalize_space(manifest.get("review_process_note")))
            and bool(normalize_space(amendment.get("sha256")))
        )
    return (
        reviewer_kind == LLM_DRAFTED_PROXY_REFERENCE_KIND
        and manifest.get("evaluation_gate_eligible") is True
        and manifest.get("confirmatory_human_gate_eligible") is False
        and manifest.get("human_review_verified") is not True
        and manifest.get("model_proxy_only") is True
        and bool(normalize_space(manifest.get("review_process_note")))
        and bool(normalize_space(amendment.get("sha256")))
    )
