"""Fail-closed AI-core screening for Dataset A retrospective candidates."""
from __future__ import annotations

import hashlib
from collections import Counter
import json
from pathlib import Path
from typing import Any, Callable

from ..shared.settings import ApiSettings
from .r5_io import (
    R5DataError,
    artifact_manifest,
    now_iso,
    read_json,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from .r5_llm import preflight_exact_model, strict_chat_json
from .r5_schema import normalize_space


PROMPT_VERSION = "r5-ai-core-v1"
MERGE_VERSION = "r5-ai-core-review-merge-v1"
AGREEMENT_VERSION = "r5-ai-core-cross-model-agreement-v1"
CONSENSUS_VERSION = "r5-ai-core-dual-proxy-consensus-v1"
EXTERNAL_PACKET_VERSION = "r5-ai-core-external-packets-v1"
EXTERNAL_IMPORT_VERSION = "r5-ai-core-external-import-v1"
SYSTEM_PROMPT = """You are screening scientific papers for a retrospective AI-for-science benchmark.
Include a paper only when it studies a concrete scientific problem, AI/computational learning is a
core causal part of the method rather than incidental analysis, and the paper reports an empirical
or theoretical outcome. Review conservatively. Return JSON only."""


def _prompt(row: dict[str, Any]) -> str:
    outcome = row.get("outcome_packet") or {}
    return f"""Paper title: {normalize_space(row.get('title'))}
Abstract: {normalize_space(outcome.get('abstract')) or '[missing]'}
Methods excerpt: {normalize_space(outcome.get('methods_excerpt')) or '[missing]'}
Results excerpt: {normalize_space(outcome.get('results_excerpt')) or '[missing]'}
Existing method seed: {normalize_space(outcome.get('method_summary_seed')) or '[missing]'}

Return:
{{
  "decision": "include|exclude",
  "is_concrete_scientific_problem": true,
  "ai_is_core_method": true,
  "has_reported_outcome": true,
  "confidence": 0.0,
  "reason": "brief source-grounded reason"
}}"""


def validate_ai_core_review(value: dict[str, Any]) -> dict[str, Any]:
    decision = normalize_space(value.get("decision")).lower()
    if decision not in {"include", "exclude"}:
        raise R5DataError(f"invalid AI-core decision: {decision!r}")
    flags = {
        field: value.get(field)
        for field in (
            "is_concrete_scientific_problem",
            "ai_is_core_method",
            "has_reported_outcome",
        )
    }
    if any(type(flag) is not bool for flag in flags.values()):
        raise R5DataError("AI-core review flags must be booleans")
    confidence = value.get("confidence")
    if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
        raise R5DataError("AI-core confidence must be numeric")
    if not 0 <= float(confidence) <= 1:
        raise R5DataError("AI-core confidence must be in [0, 1]")
    reason = normalize_space(value.get("reason"))
    if not reason:
        raise R5DataError("AI-core review reason is empty")
    all_flags = all(flags.values())
    if (decision == "include") != all_flags:
        raise R5DataError("AI-core include decision is inconsistent with criterion flags")
    return {"decision": decision, **flags, "confidence": float(confidence), "reason": reason}


def ai_core_output_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "decision": {"type": "string", "enum": ["include", "exclude"]},
            "is_concrete_scientific_problem": {"type": "boolean"},
            "ai_is_core_method": {"type": "boolean"},
            "has_reported_outcome": {"type": "boolean"},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "reason": {"type": "string", "minLength": 1},
        },
        "required": [
            "decision",
            "is_concrete_scientific_problem",
            "ai_is_core_method",
            "has_reported_outcome",
            "confidence",
            "reason",
        ],
        "additionalProperties": False,
    }


def _packet_sha256(packet: dict[str, Any]) -> str:
    payload = {key: value for key, value in packet.items() if key != "packet_sha256"}
    canonical = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def export_ai_core_external_packets(
    *,
    candidates_path: Path,
    output_dir: Path,
    model: str = "R02",
) -> dict[str, Any]:
    """Freeze one restricted external packet per candidate for verified review."""
    candidates = read_jsonl(candidates_path)
    item_ids = [normalize_space(row.get("item_id")) for row in candidates]
    if not candidates or any(not item_id for item_id in item_ids):
        raise R5DataError("AI-core external export requires non-empty item IDs")
    if len(set(item_ids)) != len(item_ids):
        raise R5DataError("AI-core external export has duplicate item IDs")
    packets: list[dict[str, Any]] = []
    schema = ai_core_output_schema()
    for row, item_id in zip(candidates, item_ids):
        packet: dict[str, Any] = {
            "score_packet_id": f"r5_ai_core::{item_id}::{model}",
            "packet_type": "rq55_ai_core",
            "requested_model": model,
            "system_prompt": SYSTEM_PROMPT,
            "user_prompt": _prompt(row),
            "output_schema": schema,
            "validation_context": {
                "item_id": item_id,
                "source_row_sha256": hashlib.sha256(
                    json.dumps(
                        row,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode()
                ).hexdigest(),
            },
        }
        packet["packet_sha256"] = _packet_sha256(packet)
        packets.append(packet)
    output_dir.mkdir(parents=True, exist_ok=True)
    packets_path = write_jsonl(output_dir / "packets.restricted.jsonl", packets)
    schema_path = output_dir / "output_schema.json"
    write_json(schema_path, schema)
    manifest = artifact_manifest(
        {
            "candidates": candidates_path,
            "packets": packets_path,
            "output_schema": schema_path,
        },
        version=EXTERNAL_PACKET_VERSION,
        requested_model=model,
        packet_count=len(packets),
        prompt_version=PROMPT_VERSION,
        prompt_sha256=hashlib.sha256((SYSTEM_PROMPT + PROMPT_VERSION).encode()).hexdigest(),
        disclosure_class="restricted_public_literature_target_identity_and_excerpts",
        tools_allowed=False,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def import_ai_core_external_outputs(
    *,
    candidates_path: Path,
    packets_path: Path,
    packet_manifest_path: Path,
    external_outputs_path: Path,
    external_errors_path: Path | None = None,
    output_dir: Path,
    model: str = "R02",
) -> dict[str, Any]:
    """Reassociate and validate model-specific packet outputs on the dev server."""
    candidates = {
        normalize_space(row.get("item_id")): row for row in read_jsonl(candidates_path)
        if normalize_space(row.get("item_id"))
    }
    packets = {
        normalize_space(row.get("score_packet_id")): row for row in read_jsonl(packets_path)
        if normalize_space(row.get("score_packet_id"))
    }
    outputs = {
        normalize_space(row.get("score_packet_id")): row
        for row in read_jsonl(external_outputs_path)
        if normalize_space(row.get("score_packet_id"))
    }
    technical_errors = {
        normalize_space(row.get("score_packet_id")): row
        for row in (
            read_jsonl(external_errors_path)
            if external_errors_path is not None
            else []
        )
        if normalize_space(row.get("score_packet_id"))
    }
    if len(candidates) != len(read_jsonl(candidates_path)):
        raise R5DataError("AI-core external import candidate IDs are not unique")
    if (
        not packets
        or len(packets) != len(candidates)
        or set(outputs) & set(technical_errors)
        or set(packets) != set(outputs) | set(technical_errors)
    ):
        raise R5DataError("AI-core external packet/output coverage is incomplete")
    packet_manifest = read_json(packet_manifest_path)
    if (
        not isinstance(packet_manifest, dict)
        or packet_manifest.get("requested_model") != model
        or int(packet_manifest.get("packet_count", -1)) != len(packets)
        or (packet_manifest.get("artifacts") or {}).get("packets", {}).get("sha256")
        != sha256_file(packets_path)
    ):
        raise R5DataError("AI-core external packet manifest mismatch")
    reviewed: list[dict[str, Any]] = []
    seen_items: set[str] = set()
    for packet_id in sorted(packets):
        packet = packets[packet_id]
        output = outputs.get(packet_id)
        if packet.get("requested_model") != model or _packet_sha256(packet) != packet.get(
            "packet_sha256"
        ):
            raise R5DataError(f"AI-core packet/model hash mismatch: {packet_id}")
        context = packet.get("validation_context") or {}
        item_id = normalize_space(context.get("item_id"))
        source = candidates.get(item_id)
        if not source or item_id in seen_items:
            raise R5DataError(f"AI-core packet has unknown or duplicate item: {item_id}")
        seen_items.add(item_id)
        if context.get("source_row_sha256") != hashlib.sha256(
            json.dumps(
                source,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest():
            raise R5DataError(f"AI-core packet source hash mismatch: {item_id}")
        if output is None:
            failure = technical_errors[packet_id]
            if (
                failure.get("requested_model") != model
                or failure.get("provider") != "usage_verified_runner"
                or int(failure.get("attempts", 0)) < 3
                or not normalize_space(failure.get("error"))
            ):
                raise R5DataError(
                    f"AI-core technical exclusion lacks bounded-retry provenance: {item_id}"
                )
            reviewed.append({
                **source,
                "ai_core_review_status": "excluded",
                "ai_core_review_reason": (
                    "verified provider failed after bounded retries; "
                    "the item is excluded fail-closed."
                ),
                "requires_ai_core_review": False,
                "r5_ai_core_review": {
                    "decision": "exclude",
                    "is_concrete_scientific_problem": False,
                    "ai_is_core_method": False,
                    "has_reported_outcome": False,
                    "confidence": 0.0,
                    "reason": normalize_space(failure.get("error")),
                    "model": model,
                    "prompt_version": PROMPT_VERSION,
                    "reviewed_at": failure.get("failed_at") or now_iso(),
                    "technical_exclusion": True,
                    "call": failure,
                },
            })
            continue
        if (
            output.get("requested_model") != model
            or output.get("actual_model") != model
            or output.get("provider_model") != model
        ):
            raise R5DataError(f"AI-core external exact-model mismatch: {item_id}")
        call = output.get("call") or {}
        model_usage = call.get("modelUsage") or {}
        if (
            call.get("verification_method") != "usage_verified_identity"
            or model not in model_usage
            or call.get("packet_sha256") != packet.get("packet_sha256")
        ):
            raise R5DataError(f"AI-core reviewer model-usage verification failed: {item_id}")
        decision = validate_ai_core_review(output.get("response") or {})
        status = "verified" if decision["decision"] == "include" else "excluded"
        reviewed.append({
            **source,
            "ai_core_review_status": status,
            "ai_core_review_reason": decision["reason"],
            "requires_ai_core_review": False,
            "r5_ai_core_review": {
                **decision,
                "model": model,
                "prompt_version": PROMPT_VERSION,
                "reviewed_at": output.get("generated_at") or now_iso(),
                "call": call,
            },
        })
    if seen_items != set(candidates):
        raise R5DataError("AI-core external import does not cover every candidate")
    output_dir.mkdir(parents=True, exist_ok=True)
    reviewed_path = write_jsonl(
        output_dir / "retrospective_candidates_reviewed.jsonl",
        sorted(reviewed, key=lambda row: normalize_space(row.get("item_id"))),
    )
    errors_path = write_jsonl(output_dir / "ai_core_review_errors.jsonl", [])
    status_counts = Counter(row["ai_core_review_status"] for row in reviewed)
    manifest = artifact_manifest(
        {
            "candidates": candidates_path,
            "packets": packets_path,
            "packet_manifest": packet_manifest_path,
            "external_outputs": external_outputs_path,
            **(
                {"external_errors": external_errors_path}
                if external_errors_path is not None
                else {}
            ),
            "reviewed": reviewed_path,
            "errors": errors_path,
        },
        version=EXTERNAL_IMPORT_VERSION,
        model=model,
        prompt_version=PROMPT_VERSION,
        requested=len(candidates),
        completed=len(reviewed),
        errors=0,
        status_counts=dict(sorted(status_counts.items())),
        exact_model_verification="usage_verified_identity",
        technical_exclusion_count=len(technical_errors),
        technical_failure_policy="bounded_retry_then_fail_closed_exclusion",
    )
    write_json(output_dir / "ai_core_review_manifest.json", manifest)
    return manifest


def _review_key(item_id: str, model: str) -> str:
    return "\x1f".join((item_id, model, PROMPT_VERSION))


def review_retrospective_candidates(
    *,
    candidates_path: Path,
    output_dir: Path,
    model: str,
    settings: ApiSettings,
    limit: int | None = None,
    enable_thinking: bool | None = None,
    thinking_token_budget: int | None = None,
    provider_reasoning_enabled: bool | None = None,
    reviewer: Callable[..., tuple[dict[str, Any], dict[str, Any]]] = strict_chat_json,
    preflight: Callable[..., dict[str, Any]] = preflight_exact_model,
) -> dict[str, Any]:
    reasoning_controls = sum(
        value is not None
        for value in (enable_thinking, provider_reasoning_enabled)
    )
    if reasoning_controls > 1:
        raise R5DataError("AI-core review accepts only one provider reasoning control")
    if (enable_thinking is False or provider_reasoning_enabled is False) and thinking_token_budget:
        raise R5DataError("AI-core review cannot disable reasoning and set a thinking budget")
    if thinking_token_budget is not None and thinking_token_budget < 0:
        raise R5DataError("AI-core thinking_token_budget must be non-negative")
    candidates = read_jsonl(candidates_path)
    if limit is not None:
        if limit <= 0:
            raise R5DataError("limit must be positive")
        candidates = candidates[:limit]
    output_dir.mkdir(parents=True, exist_ok=True)
    reviewed_path = output_dir / "retrospective_candidates_reviewed.jsonl"
    errors_path = output_dir / "ai_core_review_errors.jsonl"
    existing = read_jsonl(reviewed_path) if reviewed_path.exists() else []
    completed = {
        _review_key(str(row["item_id"]), str(row["r5_ai_core_review"]["model"])): row
        for row in existing
        if isinstance(row.get("r5_ai_core_review"), dict)
    }
    registry = preflight(model, settings)
    errors: list[dict[str, Any]] = []
    for row in candidates:
        item_id = normalize_space(row.get("item_id"))
        key = _review_key(item_id, model)
        if key in completed:
            continue
        try:
            extra_payload: dict[str, Any] = {}
            if enable_thinking is False:
                extra_payload["chat_template_kwargs"] = {"enable_thinking": False}
            elif provider_reasoning_enabled is not None:
                extra_payload["reasoning"] = {"enabled": provider_reasoning_enabled}
                extra_payload["include_reasoning"] = provider_reasoning_enabled
            elif thinking_token_budget:
                extra_payload["thinking_token_budget"] = thinking_token_budget
            parsed, call_meta = reviewer(
                model=model,
                system_prompt=SYSTEM_PROMPT,
                user_prompt=_prompt(row),
                settings=settings,
                max_tokens=settings.benchmark_max_tokens,
                temperature=0.0,
                retries=2,
                extra_payload=extra_payload or None,
            )
            decision = validate_ai_core_review(parsed)
            status = "verified" if decision["decision"] == "include" else "excluded"
            reviewed = {
                **row,
                "ai_core_review_status": status,
                "ai_core_review_reason": decision["reason"],
                "requires_ai_core_review": False,
                "r5_ai_core_review": {
                    **decision,
                    "model": model,
                    "prompt_version": PROMPT_VERSION,
                    "reviewed_at": now_iso(),
                    "call": call_meta,
                },
            }
            completed[key] = reviewed
            write_jsonl(reviewed_path, [completed[k] for k in sorted(completed)])
        except Exception as exc:
            errors.append({
                "item_id": item_id,
                "model": model,
                "prompt_version": PROMPT_VERSION,
                "error_type": type(exc).__name__,
                "error": str(exc),
            })
    write_jsonl(reviewed_path, [completed[k] for k in sorted(completed)])
    write_jsonl(errors_path, errors)
    rows = [completed[k] for k in sorted(completed)]
    status_counts: dict[str, int] = {}
    for row in rows:
        status = str(row.get("ai_core_review_status"))
        status_counts[status] = status_counts.get(status, 0) + 1
    manifest = artifact_manifest(
        {"source": candidates_path, "reviewed": reviewed_path, "errors": errors_path},
        model_registry=registry,
        model=model,
        prompt_version=PROMPT_VERSION,
        prompt_sha256=hashlib.sha256((SYSTEM_PROMPT + PROMPT_VERSION).encode()).hexdigest(),
        enable_thinking=enable_thinking,
        provider_reasoning_enabled=provider_reasoning_enabled,
        thinking_token_budget=thinking_token_budget,
        requested=len(candidates),
        completed=len(rows),
        errors=len(errors),
        status_counts=status_counts,
    )
    write_json(output_dir / "ai_core_review_manifest.json", manifest)
    if errors:
        raise R5DataError(f"AI-core review produced {len(errors)} explicit errors; rerun to resume")
    return manifest


def merge_retrospective_ai_core_reviews(
    *,
    universe_path: Path,
    review_paths: list[Path],
    review_manifest_paths: list[Path],
    output_dir: Path,
) -> dict[str, Any]:
    """Merge exact-model shards only after strict source and coverage checks."""
    if not review_paths or len(review_paths) != len(review_manifest_paths):
        raise R5DataError("AI-core merge requires matching review and manifest paths")
    universe_rows = read_jsonl(universe_path)
    universe_ids = {
        normalize_space(row.get("item_id")) for row in universe_rows
        if normalize_space(row.get("item_id"))
    }
    if len(universe_ids) != len(universe_rows):
        raise R5DataError("AI-core merge universe has missing or duplicate item IDs")

    merged: dict[str, dict[str, Any]] = {}
    models: set[str] = set()
    prompts: set[str] = set()
    paths: dict[str, Path] = {"universe": universe_path}
    for index, (review_path, manifest_path) in enumerate(
        zip(review_paths, review_manifest_paths)
    ):
        manifest = read_json(manifest_path)
        if (
            not isinstance(manifest, dict)
            or int(manifest.get("errors", -1)) != 0
            or int(manifest.get("completed", -1))
            != int(manifest.get("requested", -2))
            or (manifest.get("artifacts") or {}).get("reviewed", {}).get("sha256")
            != sha256_file(review_path)
        ):
            raise R5DataError(f"AI-core shard manifest is incomplete: {manifest_path}")
        models.add(normalize_space(manifest.get("model")))
        prompts.add(normalize_space(manifest.get("prompt_version")))
        paths[f"review_{index:02d}"] = review_path
        paths[f"review_manifest_{index:02d}"] = manifest_path
        for row in read_jsonl(review_path):
            item_id = normalize_space(row.get("item_id"))
            if not item_id or item_id in merged:
                raise R5DataError(f"AI-core merge has missing or duplicate item: {item_id!r}")
            if item_id not in universe_ids:
                raise R5DataError(f"AI-core merge has unknown item: {item_id}")
            review = row.get("r5_ai_core_review") or {}
            if normalize_space(review.get("model")) != normalize_space(manifest.get("model")):
                raise R5DataError(f"AI-core row/model mismatch: {item_id}")
            merged[item_id] = row
    if models != {next(iter(models), "")} or "" in models:
        raise R5DataError(f"AI-core shards use different models: {sorted(models)}")
    if prompts != {PROMPT_VERSION}:
        raise R5DataError(f"AI-core shards use unexpected prompts: {sorted(prompts)}")
    missing = sorted(universe_ids - set(merged))
    if missing:
        raise R5DataError(f"AI-core merge is missing {len(missing)} items: {missing[:5]}")

    output_dir.mkdir(parents=True, exist_ok=True)
    reviewed_path = write_jsonl(
        output_dir / "retrospective_candidates_reviewed.jsonl",
        [merged[item_id] for item_id in sorted(merged)],
    )
    errors_path = write_jsonl(output_dir / "ai_core_review_errors.jsonl", [])
    paths["merged_reviewed"] = reviewed_path
    paths["merged_errors"] = errors_path
    status_counts = Counter(
        normalize_space(row.get("ai_core_review_status")) for row in merged.values()
    )
    manifest = artifact_manifest(
        paths,
        version=MERGE_VERSION,
        model=next(iter(models)),
        prompt_version=PROMPT_VERSION,
        requested=len(universe_ids),
        completed=len(merged),
        errors=0,
        status_counts=dict(sorted(status_counts.items())),
        exact_coverage=True,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def audit_ai_core_cross_model_agreement(
    *,
    reference_reviews_path: Path,
    candidate_reviews_path: Path,
    output_dir: Path,
    expected_overlap: int | None = None,
) -> dict[str, Any]:
    """Audit a final screening model against the frozen reviewer pilot subset."""
    reference = {
        normalize_space(row.get("item_id")): row
        for row in read_jsonl(reference_reviews_path)
        if normalize_space(row.get("item_id"))
    }
    candidate = {
        normalize_space(row.get("item_id")): row
        for row in read_jsonl(candidate_reviews_path)
        if normalize_space(row.get("item_id"))
    }
    overlap = sorted(set(reference) & set(candidate))
    if expected_overlap is not None and len(overlap) != expected_overlap:
        raise R5DataError(
            f"AI-core agreement expected {expected_overlap} overlap items, found {len(overlap)}"
        )
    if not overlap:
        raise R5DataError("AI-core agreement has no overlapping items")
    labels = ("verified", "excluded")
    confusion = {
        f"reference_{left}__candidate_{right}": 0
        for left in labels for right in labels
    }
    disagreements: list[dict[str, Any]] = []
    reference_counts: Counter[str] = Counter()
    candidate_counts: Counter[str] = Counter()
    observed = 0
    for item_id in overlap:
        left = normalize_space(reference[item_id].get("ai_core_review_status"))
        right = normalize_space(candidate[item_id].get("ai_core_review_status"))
        if left not in labels or right not in labels:
            raise R5DataError(f"AI-core agreement found an invalid status for {item_id}")
        reference_counts[left] += 1
        candidate_counts[right] += 1
        confusion[f"reference_{left}__candidate_{right}"] += 1
        observed += int(left == right)
        if left != right:
            disagreements.append({
                "item_id": item_id,
                "title": normalize_space(candidate[item_id].get("title")),
                "reference_status": left,
                "candidate_status": right,
                "reference_reason": normalize_space(
                    reference[item_id].get("ai_core_review_reason")
                ),
                "candidate_reason": normalize_space(
                    candidate[item_id].get("ai_core_review_reason")
                ),
            })
    n = len(overlap)
    observed_rate = observed / n
    expected_rate = sum(
        reference_counts[label] / n * candidate_counts[label] / n for label in labels
    )
    kappa = (
        1.0 if expected_rate == 1 and observed_rate == 1
        else 0.0 if expected_rate == 1
        else (observed_rate - expected_rate) / (1 - expected_rate)
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    disagreements_path = write_jsonl(
        output_dir / "disagreements.jsonl", disagreements
    )
    result = artifact_manifest(
        {
            "reference_reviews": reference_reviews_path,
            "candidate_reviews": candidate_reviews_path,
            "disagreements": disagreements_path,
        },
        version=AGREEMENT_VERSION,
        overlap_count=n,
        agreement_count=observed,
        disagreement_count=len(disagreements),
        observed_agreement=observed_rate,
        cohen_kappa=kappa,
        reference_status_counts=dict(sorted(reference_counts.items())),
        candidate_status_counts=dict(sorted(candidate_counts.items())),
        confusion=confusion,
        role="diagnostic_only",
    )
    write_json(output_dir / "agreement.json", result)
    return result


def build_ai_core_dual_proxy_consensus(
    *,
    reviewer_a_path: Path,
    reviewer_b_path: Path,
    reviewer_a_manifest_path: Path,
    reviewer_b_manifest_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Include only candidates accepted by both independent screening proxies."""

    def load_review(
        path: Path, manifest_path: Path
    ) -> tuple[dict[str, dict[str, Any]], str]:
        rows = read_jsonl(path)
        indexed = {
            normalize_space(row.get("item_id")): row
            for row in rows
            if normalize_space(row.get("item_id"))
        }
        manifest = read_json(manifest_path)
        artifacts = manifest.get("artifacts") if isinstance(manifest, dict) else {}
        hash_bound = any(
            isinstance(record, dict) and record.get("sha256") == sha256_file(path)
            for record in (artifacts or {}).values()
        )
        model = normalize_space(manifest.get("model")) if isinstance(manifest, dict) else ""
        if (
            len(indexed) != len(rows)
            or not rows
            or not isinstance(manifest, dict)
            or int(manifest.get("errors", -1)) != 0
            or int(manifest.get("completed", -1)) != len(rows)
            or not hash_bound
            or not model
        ):
            raise R5DataError(f"invalid AI-core review artifact: {path}")
        return indexed, model

    reviewer_a, model_a = load_review(reviewer_a_path, reviewer_a_manifest_path)
    reviewer_b, model_b = load_review(reviewer_b_path, reviewer_b_manifest_path)
    if model_a == model_b:
        raise R5DataError("AI-core consensus requires two distinct proxy models")
    if set(reviewer_a) != set(reviewer_b):
        raise R5DataError("AI-core consensus reviewer coverage mismatch")

    consensus: list[dict[str, Any]] = []
    disagreements: list[dict[str, Any]] = []
    for item_id in sorted(reviewer_a):
        left = reviewer_a[item_id]
        right = reviewer_b[item_id]
        for field in ("paper_id", "doi", "title", "target_first_public_date"):
            if normalize_space(left.get(field)) != normalize_space(right.get(field)):
                raise R5DataError(
                    f"AI-core consensus source mismatch for {item_id}: {field}"
                )
        left_status = normalize_space(left.get("ai_core_review_status"))
        right_status = normalize_space(right.get("ai_core_review_status"))
        if left_status not in {"verified", "excluded"} or right_status not in {
            "verified",
            "excluded",
        }:
            raise R5DataError(f"AI-core consensus has invalid status: {item_id}")
        accepted = left_status == right_status == "verified"
        status = "verified" if accepted else "excluded"
        agreement = left_status == right_status
        consensus.append({
            **left,
            "ai_core_review_status": status,
            "ai_core_review_reason": (
                "Both independent model proxies accepted every AI-core criterion."
                if accepted
                else "Fail-closed exclusion because at least one proxy did not accept all criteria."
            ),
            "requires_ai_core_review": False,
            "r5_ai_core_consensus": {
                "version": CONSENSUS_VERSION,
                "policy": "unanimous_include_otherwise_exclude",
                "reviewer_a_model": model_a,
                "reviewer_b_model": model_b,
                "reviewer_a_status": left_status,
                "reviewer_b_status": right_status,
                "status_agreement": agreement,
                "accepted": accepted,
                "reviewer_a_review": left.get("r5_ai_core_review"),
                "reviewer_b_review": right.get("r5_ai_core_review"),
            },
        })
        if not agreement:
            disagreements.append({
                "item_id": item_id,
                "title": normalize_space(left.get("title")),
                "reviewer_a_model": model_a,
                "reviewer_b_model": model_b,
                "reviewer_a_status": left_status,
                "reviewer_b_status": right_status,
                "reviewer_a_reason": normalize_space(
                    left.get("ai_core_review_reason")
                ),
                "reviewer_b_reason": normalize_space(
                    right.get("ai_core_review_reason")
                ),
                "consensus_status": "excluded",
            })

    output_dir.mkdir(parents=True, exist_ok=True)
    consensus_path = write_jsonl(
        output_dir / "retrospective_candidates_reviewed.jsonl", consensus
    )
    disagreements_path = write_jsonl(
        output_dir / "disagreements.jsonl", disagreements
    )
    errors_path = write_jsonl(output_dir / "ai_core_review_errors.jsonl", [])
    status_counts = Counter(row["ai_core_review_status"] for row in consensus)
    manifest = artifact_manifest(
        {
            "reviewer_a": reviewer_a_path,
            "reviewer_b": reviewer_b_path,
            "reviewer_a_manifest": reviewer_a_manifest_path,
            "reviewer_b_manifest": reviewer_b_manifest_path,
            "consensus_reviewed": consensus_path,
            "disagreements": disagreements_path,
            "errors": errors_path,
        },
        version=CONSENSUS_VERSION,
        model=f"{model_a}+{model_b}",
        reviewer_models=[model_a, model_b],
        policy="unanimous_include_otherwise_exclude",
        requested=len(consensus),
        completed=len(consensus),
        errors=0,
        status_counts=dict(sorted(status_counts.items())),
        disagreement_count=len(disagreements),
        effect_statistics_used=False,
        canonical_for_final_selection=True,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest
