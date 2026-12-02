"""Validate model-proxy retrospective reviews and freeze third-review packets."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

from ..shared.settings import ApiSettings

from .r5_annotation import (
    _RETROSPECTIVE_SOURCE_FIELDS,
    export_retrospective_adjudication_packet,
    unblind_retrospective_adjudications,
    validate_retrospective_annotation,
)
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
from .r5_llm import preflight_exact_model
from .r5_llm import strict_chat_json, strict_validated_chat_json
from .r5_review_policy import (
    DOMAIN_HUMAN_REVIEWER_KIND,
    EVALUATION_REVIEWER_KINDS,
    HUMAN_VERIFIED_LLM_DRAFTED_KIND,
    LLM_DRAFTED_PROXY_REFERENCE_KIND,
    RQ55_MODEL_PROXY_REFERENCE_AMENDMENT_ID,
    RQ55_REVIEW_POLICY_AMENDMENT_ID,
)
from .r5_schema import normalize_space


VERSION = "r5-retrospective-model-proxy-review-v1"
EXTERNAL_PACKET_VERSION = "r5-retrospective-proxy-external-packets-v1"
OUTCOME_COVERAGE_VERSION = "r5-retrospective-outcome-evidence-coverage-v1"
REVIEWER_KIND = "independent_model_proxy_retrospective_annotation"
ADJUDICATOR_KIND = "independent_model_proxy_retrospective_adjudication"
HUMAN_REVIEW_MANIFEST_VERSION = "r5-rq55-human-truth-review-v1"
HUMAN_DRAFT_MANIFEST_VERSION = "r5-rq55-human-verified-llm-draft-v1"
MODEL_PROXY_REFERENCE_MANIFEST_VERSION = "r5-rq55-llm-drafted-proxy-reference-v1"
_HUMAN_REVIEW_HIDDEN_FIELDS = {
    "target_title",
    "target_doi",
    "method_summary_seed",
}
PROXY_MODELS = {"X04", "R02"}
PROXY_VISIBLE_FIELDS = (
    "annotation_id",
    "pre_solution_research_question",
    "methods_excerpt",
    "results_excerpt",
)
PROXY_SYSTEM_PROMPT = (
    "You are an independent retrospective contribution annotator. "
    "Use only the frozen excerpts, do not use tools or outside knowledge, and return JSON only."
)
EXTERNAL_PROXY_PROVIDERS = {
    "X04": "transcript_verified_runner",
    "R02": "usage_verified_runner",
}
PROXY_REVIEWER_MODELS = {
    "a": "X04",
    "b": "R02",
}
PROXY_PROMPT_PROFILES = {
    "base_v1": "",
    "verbatim_span_v2": (
        "\nFor every evidence_span, copy one contiguous substring exactly as printed in "
        "methods_excerpt or results_excerpt. Do not paraphrase, join non-contiguous text, "
        "insert ellipses, change punctuation, or add a citation. If no exact supporting "
        "substring exists, do not emit that contribution."
    ),
}


def audit_retrospective_outcome_coverage(
    *,
    source_path: Path,
    output_path: Path,
    expected_items: int = 26,
    minimum_evidence_ready: int = 20,
    minimum_excerpt_characters: int = 80,
) -> dict[str, Any]:
    """Fail before proxy calls when the target-outcome excerpts cannot support the pilot gate."""
    if expected_items <= 0 or minimum_evidence_ready <= 0:
        raise R5DataError("outcome-evidence coverage thresholds must be positive")
    if minimum_evidence_ready > expected_items or minimum_excerpt_characters <= 0:
        raise R5DataError("invalid outcome-evidence coverage thresholds")
    source = _index(read_jsonl(source_path), "retrospective outcome source")
    rows: list[dict[str, Any]] = []
    for annotation_id, row in sorted(source.items()):
        methods = normalize_space(row.get("methods_excerpt"))
        results = normalize_space(row.get("results_excerpt"))
        admissible_characters = len(methods) + len(results)
        rows.append({
            "annotation_id": annotation_id,
            "target_doi": normalize_space(row.get("target_doi")),
            "methods_characters": len(methods),
            "results_characters": len(results),
            "admissible_characters": admissible_characters,
            "necessary_evidence_ready": admissible_characters >= minimum_excerpt_characters,
        })
    evidence_ready = sum(row["necessary_evidence_ready"] for row in rows)
    report = {
        "version": OUTCOME_COVERAGE_VERSION,
        "source_path": str(source_path.resolve()),
        "source_sha256": sha256_file(source_path),
        "item_count": len(rows),
        "expected_items": expected_items,
        "minimum_excerpt_characters": minimum_excerpt_characters,
        "necessary_evidence_ready_count": evidence_ready,
        "minimum_evidence_ready": minimum_evidence_ready,
        "passed": len(rows) == expected_items and evidence_ready >= minimum_evidence_ready,
        "interpretation": (
            "Necessary source-level check only; proxy and human reviewers still decide inclusion."
        ),
        "items": rows,
    }
    write_json(output_path, report)
    if len(rows) != expected_items:
        raise R5DataError(
            f"retrospective outcome audit expected {expected_items} items, found {len(rows)}"
        )
    if evidence_ready < minimum_evidence_ready:
        raise R5DataError(
            "retrospective target-outcome evidence is not ready for proxy annotation: "
            f"{evidence_ready}/{len(rows)} meet the necessary excerpt threshold; "
            f"at least {minimum_evidence_ready} are required"
        )
    return report


def preflight_retrospective_proxy_models(
    *,
    models: list[str],
    settings: ApiSettings,
    output_path: Path,
    preflight: Callable[..., dict[str, Any]] = preflight_exact_model,
) -> dict[str, Any]:
    """Fail closed unless both requested annotation models are exactly available."""
    normalized = [normalize_space(model) for model in models]
    if len(normalized) != 2 or len(set(normalized)) != 2 or any(not model for model in normalized):
        raise R5DataError("retrospective annotation requires exactly two distinct proxy models")
    if set(normalized) != PROXY_MODELS:
        raise R5DataError(f"retrospective proxy models are frozen as {sorted(PROXY_MODELS)}")
    registries = {model: preflight(model, settings) for model in normalized}
    result = {
        "version": VERSION,
        "complete": True,
        "fallback_allowed": False,
        "requested_models": normalized,
        "exact_model_registries": registries,
    }
    write_json(output_path, result)
    return result


def _proxy_prompt(source: dict[str, Any], *, prompt_profile: str = "base_v1") -> str:
    if prompt_profile not in PROXY_PROMPT_PROFILES:
        raise R5DataError(
            f"unsupported retrospective proxy prompt profile {prompt_profile!r}"
        )
    visible = {field: source.get(field) for field in PROXY_VISIBLE_FIELDS}
    return f"""Extract the key method contributions from a later successful target paper.
Use only the supplied methods/results excerpts. Return 1-5 atomic contributions when evidence is
sufficient. Mark required=true only for contributions necessary to identify the target paper's
core solution. Every evidence_span must be copied verbatim from methods_excerpt or results_excerpt.
If the excerpts are insufficient, use annotation_status=insufficient_outcome_evidence, return an
empty contribution list, and explain the gap. Do not use tools or outside knowledge.{PROXY_PROMPT_PROFILES[prompt_profile]}

Frozen source:
{json.dumps(visible, ensure_ascii=False, sort_keys=True)}

Return JSON:
{{
  "broad_domain": "...",
  "topic_id": "...",
  "annotation_status": "included|insufficient_outcome_evidence",
  "atomic_contributions": [
    {{"contribution_id": "c1", "description": "...", "required": true,
      "evidence_span": "verbatim span"}}
  ],
  "reviewer_notes": "..."
}}"""


def retrospective_proxy_output_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "broad_domain": {"type": "string"},
            "topic_id": {"type": "string"},
            "annotation_status": {
                "type": "string",
                "enum": ["included", "insufficient_outcome_evidence"],
            },
            "atomic_contributions": {
                "type": "array",
                "maxItems": 5,
                "items": {
                    "type": "object",
                    "properties": {
                        "contribution_id": {"type": "string", "minLength": 1},
                        "description": {"type": "string", "minLength": 1},
                        "required": {"type": "boolean"},
                        "evidence_span": {"type": "string"},
                    },
                    "required": [
                        "contribution_id", "description", "required", "evidence_span"
                    ],
                    "additionalProperties": False,
                },
            },
            "reviewer_notes": {"type": "string", "minLength": 1},
        },
        "required": [
            "broad_domain", "topic_id", "annotation_status",
            "atomic_contributions", "reviewer_notes",
        ],
        "additionalProperties": False,
    }


def _validate_proxy_identity(model: str, reviewer: str) -> tuple[str, str]:
    model = normalize_space(model)
    reviewer = normalize_space(reviewer).lower()
    if reviewer not in {"a", "b"}:
        raise R5DataError("retrospective proxy reviewer must be a or b")
    if model not in PROXY_MODELS:
        raise R5DataError(f"retrospective proxy model must be one of {sorted(PROXY_MODELS)}")
    if PROXY_REVIEWER_MODELS[reviewer] != model:
        raise R5DataError(
            f"retrospective proxy reviewer {reviewer} is frozen to "
            f"{PROXY_REVIEWER_MODELS[reviewer]}"
        )
    return model, reviewer


def _external_packet(
    source: dict[str, Any], *, model: str, reviewer: str, prompt_profile: str = "base_v1"
) -> dict[str, Any]:
    return {
        "annotation_id": normalize_space(source.get("annotation_id")),
        "requested_model": model,
        "reviewer": reviewer,
        "system_prompt": PROXY_SYSTEM_PROMPT,
        "user_prompt": _proxy_prompt(source, prompt_profile=prompt_profile),
    }


def proxy_packet_prompt_sha256(packet: dict[str, Any]) -> str:
    payload = {
        "requested_model": normalize_space(packet.get("requested_model")),
        "reviewer": normalize_space(packet.get("reviewer")),
        "system_prompt": normalize_space(packet.get("system_prompt")),
        "user_prompt": normalize_space(packet.get("user_prompt")),
    }
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def export_retrospective_proxy_packets(
    *, source_path: Path, coverage_audit_path: Path, identity_audit_path: Path,
    output_dir: Path,
    model: str, reviewer: str, prompt_profile: str = "base_v1",
) -> dict[str, Any]:
    """Freeze prompt-safe external packets after the repaired-source gate passes."""
    model, reviewer = _validate_proxy_identity(model, reviewer)
    if prompt_profile not in PROXY_PROMPT_PROFILES:
        raise R5DataError(
            f"unsupported retrospective proxy prompt profile {prompt_profile!r}"
        )
    source = _index(read_jsonl(source_path), "retrospective proxy packet source")
    coverage = read_json(coverage_audit_path)
    identity_audit = read_json(identity_audit_path)
    if (
        not isinstance(coverage, dict)
        or coverage.get("passed") is not True
        or coverage.get("source_sha256") != sha256_file(source_path)
        or int(coverage.get("item_count") or -1) != len(source)
        or int(coverage.get("necessary_evidence_ready_count") or -1) < 20
    ):
        raise R5DataError("external proxy packet export requires the hash-bound 20/26 source gate")
    identity_artifacts = (
        identity_audit.get("artifacts") if isinstance(identity_audit, dict) else {}
    ) or {}
    if (
        identity_audit.get("complete") is not True
        or identity_audit.get("target_identity_visible") is not False
        or identity_audit.get("remaining_identity_leak_count") != 0
        or identity_audit.get("source_sha256") != sha256_file(source_path)
        or (identity_artifacts.get("prompt_safe_source") or {}).get("sha256")
        != sha256_file(source_path)
    ):
        raise R5DataError(
            "external proxy packet export requires a hash-bound zero-leak identity audit"
        )
    packets = [
        _external_packet(
            source[annotation_id], model=model, reviewer=reviewer,
            prompt_profile=prompt_profile,
        )
        for annotation_id in sorted(source)
    ]
    for packet in packets:
        packet["prompt_sha256"] = proxy_packet_prompt_sha256(packet)
    output_dir.mkdir(parents=True, exist_ok=True)
    packets_path = output_dir / f"reviewer_{reviewer}_packets.jsonl"
    manifest_path = output_dir / f"reviewer_{reviewer}_packet_manifest.json"
    if packets_path.exists() or manifest_path.exists():
        raise R5DataError(
            f"external proxy packet artifact already exists for reviewer {reviewer}; "
            "use a new output directory"
        )
    write_jsonl(packets_path, packets)
    schema_path = output_dir / "proxy_output_schema.json"
    expected_schema = retrospective_proxy_output_schema()
    if schema_path.exists():
        if read_json(schema_path) != expected_schema:
            raise R5DataError("existing external proxy output schema is not canonical")
    else:
        write_json(schema_path, expected_schema)
    manifest = artifact_manifest(
        {
            "source": source_path,
            "coverage_audit": coverage_audit_path,
            "identity_audit": identity_audit_path,
            "packets": packets_path,
            "output_schema": schema_path,
        },
        version=EXTERNAL_PACKET_VERSION,
        requested_model=model,
        reviewer=reviewer,
        provider=EXTERNAL_PROXY_PROVIDERS[model],
        prompt_profile=prompt_profile,
        item_count=len(packets),
        prompt_visible_fields=list(PROXY_VISIBLE_FIELDS),
        target_identity_visible=False,
        method_summary_seed_visible=False,
        tools_allowed=False,
        complete=True,
    )
    write_json(manifest_path, manifest)
    return manifest


def _validate_external_call(
    row: dict[str, Any], *, packet: dict[str, Any], model: str, provider: str,
) -> dict[str, Any]:
    if normalize_space(row.get("requested_model")) != model:
        raise R5DataError("external proxy output requested_model mismatch")
    if normalize_space(row.get("actual_model_id")) != model:
        raise R5DataError("external proxy output exact model mismatch")
    if normalize_space(row.get("provider")) != provider:
        raise R5DataError("external proxy output provider mismatch")
    call = row.get("call")
    if not isinstance(call, dict) or call.get("tools_disabled") is not True:
        raise R5DataError("external proxy output must prove tools were disabled")
    if call.get("prompt_sha256") != proxy_packet_prompt_sha256(packet):
        raise R5DataError("external proxy output prompt hash mismatch")
    verification = normalize_space(call.get("verification_method"))
    if provider == "usage_verified_runner":
        usage = call.get("modelUsage")
        if verification != "usage_verified_identity" or not isinstance(usage, dict):
            raise R5DataError("usage-verified runner proxy output lacks verified modelUsage provenance")
        if model not in usage:
            raise R5DataError("usage-verified runner proxy modelUsage does not include the requested model")
    elif provider == "transcript_verified_runner":
        model_flag = call.get("model_flag") or {}
        if (
            verification != "transcript_verified_identity"
            or model_flag.get("value") != model
            or normalize_space(call.get("reported_model")) != model
        ):
            raise R5DataError("reviewer proxy output lacks exact reported-model provenance")
    else:
        raise R5DataError(f"unsupported external proxy provider {provider!r}")
    return call


def import_external_retrospective_proxy_outputs(
    *, source_path: Path, packets_path: Path, packet_manifest_path: Path,
    external_outputs_path: Path, output_dir: Path, model: str, reviewer: str,
) -> dict[str, Any]:
    """Validate external CLI responses and materialize canonical reviewer artifacts."""
    model, reviewer = _validate_proxy_identity(model, reviewer)
    provider = EXTERNAL_PROXY_PROVIDERS[model]
    output_paths = [
        output_dir / f"reviewer_{reviewer}.jsonl",
        output_dir / f"reviewer_{reviewer}_calls.jsonl",
        output_dir / f"reviewer_{reviewer}_errors.jsonl",
        output_dir / f"reviewer_{reviewer}_manifest.json",
    ]
    if any(path.exists() for path in output_paths):
        raise R5DataError(
            f"canonical reviewer {reviewer} artifact already exists; use a new output directory"
        )
    source = _index(read_jsonl(source_path), "retrospective external proxy source")
    packets = _index(read_jsonl(packets_path), "retrospective external proxy packets")
    outputs = _index(read_jsonl(external_outputs_path), "retrospective external proxy outputs")
    if set(source) != set(packets) or set(source) != set(outputs):
        raise R5DataError("external retrospective proxy coverage must match all source items")
    packet_manifest = read_json(packet_manifest_path)
    packet_artifacts = packet_manifest.get("artifacts") if isinstance(packet_manifest, dict) else {}
    packet_record = (packet_artifacts or {}).get("packets") or {}
    if (
        packet_manifest.get("complete") is not True
        or packet_manifest.get("requested_model") != model
        or packet_manifest.get("reviewer") != reviewer
        or packet_record.get("sha256") != sha256_file(packets_path)
        or ((packet_artifacts or {}).get("source") or {}).get("sha256") != sha256_file(source_path)
    ):
        raise R5DataError("external retrospective proxy packet manifest mismatch")
    prompt_profile = normalize_space(packet_manifest.get("prompt_profile")) or "base_v1"
    if prompt_profile not in PROXY_PROMPT_PROFILES:
        raise R5DataError("external retrospective proxy packet manifest has unknown prompt profile")

    completed: list[dict[str, Any]] = []
    calls: list[dict[str, Any]] = []
    for annotation_id in sorted(source):
        expected_packet = _external_packet(
            source[annotation_id], model=model, reviewer=reviewer,
            prompt_profile=prompt_profile,
        )
        expected_packet["prompt_sha256"] = proxy_packet_prompt_sha256(expected_packet)
        if packets[annotation_id] != expected_packet:
            raise R5DataError(f"{annotation_id}: external proxy packet differs from source")
        external = outputs[annotation_id]
        call = _validate_external_call(
            external, packet=expected_packet, model=model, provider=provider
        )
        response = external.get("response")
        if not isinstance(response, dict):
            raise R5DataError(f"{annotation_id}: external proxy response is not an object")
        merged = {
            **source[annotation_id],
            "broad_domain": normalize_space(response.get("broad_domain")),
            "topic_id": normalize_space(response.get("topic_id")),
            "annotation_status": normalize_space(response.get("annotation_status")),
            "atomic_contributions": response.get("atomic_contributions"),
            "reviewer_notes": normalize_space(response.get("reviewer_notes")),
        }
        try:
            validate_retrospective_annotation(merged)
        except R5DataError as exc:
            raise R5DataError(f"{annotation_id}: {exc}") from exc
        completed.append(merged)
        calls.append({
            "annotation_id": annotation_id,
            "reviewer": reviewer,
            "requested_model": model,
            "actual_model_id": model,
            "provider": provider,
            "completed_at": normalize_space(external.get("generated_at")) or now_iso(),
            "call": call,
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = write_jsonl(output_paths[0], completed)
    calls_path = write_jsonl(output_paths[1], calls)
    errors_path = write_jsonl(output_paths[2], [])
    manifest = {
        **artifact_manifest(
            {
                "source": source_path,
                "packets": packets_path,
                "packet_manifest": packet_manifest_path,
                "external_outputs": external_outputs_path,
                "output": output_path,
                "calls": calls_path,
                "errors": errors_path,
            },
            version=VERSION,
            external_packet_version=EXTERNAL_PACKET_VERSION,
            prompt_profile=prompt_profile,
            requested_model=model,
            actual_model_id=model,
            provider=provider,
            reviewer_kind=REVIEWER_KIND,
            reviewer=reviewer,
            tools_disabled=True,
            fallback_allowed=False,
            total_items=len(source),
            completed_items=len(completed),
            error_count=0,
            complete=True,
        ),
        "source_sha256": sha256_file(source_path),
        "output_sha256": sha256_file(output_path),
    }
    write_json(output_paths[3], manifest)
    return manifest


def run_retrospective_proxy_annotation(
    *,
    source_path: Path,
    output_dir: Path,
    model: str,
    reviewer: str,
    settings: ApiSettings,
    seed: int = 20260719,
    caller: Callable[..., tuple[dict[str, Any], dict[str, Any]]] = strict_chat_json,
    preflight: Callable[..., dict[str, Any]] = preflight_exact_model,
) -> dict[str, Any]:
    """Run one exact, resumable proxy reviewer without model fallback."""
    model, reviewer = _validate_proxy_identity(model, reviewer)
    source = _index(read_jsonl(source_path), "retrospective source")
    registry = preflight(model, settings)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"reviewer_{reviewer}.jsonl"
    calls_path = output_dir / f"reviewer_{reviewer}_calls.jsonl"
    errors_path = output_dir / f"reviewer_{reviewer}_errors.jsonl"
    completed = _index(
        read_jsonl(output_path) if output_path.exists() else [],
        f"retrospective reviewer {reviewer} output",
    ) if output_path.exists() else {}
    calls = _index(
        read_jsonl(calls_path) if calls_path.exists() else [],
        f"retrospective reviewer {reviewer} calls",
    ) if calls_path.exists() else {}
    unknown = sorted(set(completed) - set(source))
    if unknown:
        raise R5DataError(f"retrospective proxy output has unknown IDs: {unknown[:5]}")
    for annotation_id, row in completed.items():
        changed = [
            field for field in _RETROSPECTIVE_SOURCE_FIELDS
            if normalize_space(row.get(field)) != normalize_space(source[annotation_id].get(field))
        ]
        if changed:
            raise R5DataError(f"{annotation_id}: resumed proxy output changed source fields {changed}")
        validate_retrospective_annotation(row)
    errors: list[dict[str, Any]] = []
    for annotation_id in sorted(source):
        if annotation_id in completed:
            continue
        frozen = source[annotation_id]
        try:
            def validator(value: dict[str, Any]) -> dict[str, Any]:
                merged = {
                    **frozen,
                    "broad_domain": normalize_space(value.get("broad_domain")),
                    "topic_id": normalize_space(value.get("topic_id")),
                    "annotation_status": normalize_space(value.get("annotation_status")),
                    "atomic_contributions": value.get("atomic_contributions"),
                    "reviewer_notes": normalize_space(value.get("reviewer_notes")),
                }
                validate_retrospective_annotation(merged)
                return merged

            validated, call_meta = strict_validated_chat_json(
                model=model,
                system_prompt=PROXY_SYSTEM_PROMPT,
                user_prompt=_proxy_prompt(frozen),
                settings=settings,
                max_tokens=settings.judge_max_tokens,
                validator=validator,
                caller=caller,
                temperature=0.0,
                retries=4,
                seed=seed,
            )
            returned_model = normalize_space(call_meta.get("returned_model"))
            if returned_model != model:
                raise R5DataError(
                    f"{annotation_id}: provider returned {returned_model!r} "
                    f"for requested proxy model {model!r}"
                )
            completed[annotation_id] = validated
            calls[annotation_id] = {
                "annotation_id": annotation_id,
                "reviewer": reviewer,
                "requested_model": model,
                "actual_model_id": returned_model,
                "completed_at": now_iso(),
                "call": call_meta,
            }
            write_jsonl(output_path, [completed[key] for key in sorted(completed)])
            write_jsonl(calls_path, [calls[key] for key in sorted(calls)])
        except Exception as exc:
            errors.append({
                "annotation_id": annotation_id,
                "reviewer": reviewer,
                "model": model,
                "error_type": type(exc).__name__,
                "error": str(exc),
            })
    write_jsonl(output_path, [completed[key] for key in sorted(completed)])
    write_jsonl(calls_path, [calls[key] for key in sorted(calls)])
    write_jsonl(errors_path, errors)
    manifest = {
        **artifact_manifest(
            {
                "source": source_path,
                "output": output_path,
                "calls": calls_path,
                "errors": errors_path,
            },
            version=VERSION,
            requested_model=model,
            actual_model_id=model,
            exact_model_registry=registry,
            reviewer_kind=REVIEWER_KIND,
            reviewer=reviewer,
            tools_disabled=True,
            fallback_allowed=False,
            total_items=len(source),
            completed_items=len(completed),
            error_count=len(errors),
            complete=len(completed) == len(source) and not errors,
        ),
        "source_sha256": sha256_file(source_path),
        "output_sha256": sha256_file(output_path),
    }
    manifest_path = output_dir / f"reviewer_{reviewer}_manifest.json"
    write_json(manifest_path, manifest)
    if errors or len(completed) != len(source):
        raise R5DataError("retrospective proxy annotation is incomplete; rerun to resume")
    return manifest


def _index(rows: list[dict[str, Any]], source: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        annotation_id = normalize_space(row.get("annotation_id"))
        if not annotation_id or annotation_id in result:
            raise R5DataError(f"{source}: missing or duplicate annotation ID")
        result[annotation_id] = row
    return result


def _manifest_model(
    *, manifest_path: Path, source_path: Path, output_path: Path,
    reviewer_kind: str, reviewer: str,
) -> str:
    manifest = read_json(manifest_path)
    model_id = normalize_space(manifest.get("actual_model_id"))
    if (
        manifest.get("complete") is not True
        or manifest.get("reviewer_kind") != reviewer_kind
        or manifest.get("reviewer") != reviewer
        or manifest.get("tools_disabled") is not True
        or not model_id
    ):
        raise R5DataError(f"invalid retrospective model-proxy manifest: {manifest_path}")
    if manifest.get("source_sha256") != sha256_file(source_path):
        raise R5DataError("retrospective model-proxy source hash mismatch")
    if manifest.get("output_sha256") != sha256_file(output_path):
        raise R5DataError("retrospective model-proxy output hash mismatch")
    if int(manifest.get("total_items") or -1) != len(read_jsonl(output_path)):
        raise R5DataError("retrospective model-proxy item count mismatch")
    return model_id


def _validate_review(
    *, source_path: Path, output_path: Path, manifest_path: Path, reviewer: str,
) -> tuple[dict[str, dict[str, Any]], str]:
    model_id = _manifest_model(
        manifest_path=manifest_path,
        source_path=source_path,
        output_path=output_path,
        reviewer_kind=REVIEWER_KIND,
        reviewer=reviewer,
    )
    source = _index(read_jsonl(source_path), "retrospective source")
    output = _index(read_jsonl(output_path), f"retrospective reviewer {reviewer}")
    if set(source) != set(output):
        raise R5DataError(f"retrospective reviewer {reviewer} coverage mismatch")
    for annotation_id, row in output.items():
        changed = [
            field for field in _RETROSPECTIVE_SOURCE_FIELDS
            if normalize_space(row.get(field))
            != normalize_space(source[annotation_id].get(field))
        ]
        if changed:
            raise R5DataError(
                f"{annotation_id}: reviewer {reviewer} changed source fields {changed}"
            )
        validate_retrospective_annotation(row)
    return output, model_id


def prepare_retrospective_model_proxy_adjudication(
    *, source_path: Path, reviewer_a_path: Path, reviewer_b_path: Path,
    reviewer_a_manifest_path: Path, reviewer_b_manifest_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    _, model_a = _validate_review(
        source_path=source_path,
        output_path=reviewer_a_path,
        manifest_path=reviewer_a_manifest_path,
        reviewer="a",
    )
    _, model_b = _validate_review(
        source_path=source_path,
        output_path=reviewer_b_path,
        manifest_path=reviewer_b_manifest_path,
        reviewer="b",
    )
    if model_a == model_b:
        raise R5DataError("retrospective reviewers must use distinct models")
    base = export_retrospective_adjudication_packet(
        reviewer_a_path=reviewer_a_path,
        reviewer_b_path=reviewer_b_path,
        output_dir=output_dir,
    )
    source_rows = read_jsonl(output_dir / "adjudicator.jsonl")
    adjudicator_source = write_jsonl(
        output_dir / "adjudicator_source_snapshot.jsonl", source_rows
    )
    manifest = artifact_manifest(
        {
            "source_snapshot": source_path,
            "reviewer_a": reviewer_a_path,
            "reviewer_b": reviewer_b_path,
            "adjudicator_source_snapshot": adjudicator_source,
        },
        version=VERSION,
        reviewer_models=[model_a, model_b],
        item_count=base["item_count"],
        disagreement_count=base["disagreement_count"],
        adjudication_policy="all supplied items require human verification",
        intended_final_adjudicator="evaluation-eligible human reviewer",
        complete=True,
    )
    write_json(output_dir / "model_proxy_manifest.json", manifest)
    return manifest


def prepare_retrospective_human_verified_draft(
    *, adjudication_dir: Path, output_dir: Path
) -> dict[str, Any]:
    """Prefill the all-item packet without representing it as human-reviewed."""
    proxy_manifest_path = adjudication_dir / "model_proxy_manifest.json"
    source_path = adjudication_dir / "adjudicator_source_snapshot.jsonl"
    proxy_manifest = read_json(proxy_manifest_path)
    source_record = (
        (proxy_manifest.get("artifacts") or {}).get("adjudicator_source_snapshot")
        if isinstance(proxy_manifest, dict)
        else {}
    ) or {}
    if (
        not isinstance(proxy_manifest, dict)
        or proxy_manifest.get("complete") is not True
        or source_record.get("sha256") != sha256_file(source_path)
    ):
        raise R5DataError("human-verified draft requires a valid proxy adjudication")

    source_rows = read_jsonl(source_path)
    draft_rows: list[dict[str, Any]] = []
    disagreement_count = 0
    for row in source_rows:
        reviewer_a = row.get("reviewer_a_annotation")
        pair_metrics = row.get("pair_metrics")
        if not isinstance(reviewer_a, dict) or not isinstance(pair_metrics, dict):
            raise R5DataError("human-verified draft source lacks proxy annotations")
        disagreement = not (
            pair_metrics.get("status_agreement") is True
            and pair_metrics.get("exact_atomic_contribution_agreement") is True
        )
        disagreement_count += int(disagreement)
        notes = normalize_space(reviewer_a.get("reviewer_notes"))
        draft = {
            **row,
            "broad_domain": normalize_space(reviewer_a.get("broad_domain")),
            "topic_id": normalize_space(reviewer_a.get("topic_id")),
            "annotation_status": normalize_space(
                reviewer_a.get("annotation_status")
            ),
            "atomic_contributions": reviewer_a.get("atomic_contributions"),
            "reviewer_notes": (
                "LLM draft seeded from reviewer A; human verification required for "
                f"every field; proxy_disagreement={str(disagreement).lower()}. "
                f"{notes}"
            ),
        }
        validate_retrospective_annotation(draft)
        draft_rows.append({
            field: value
            for field, value in draft.items()
            if field not in _HUMAN_REVIEW_HIDDEN_FIELDS
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    draft_path = write_jsonl(
        output_dir / "human_verified_llm_draft_TO_COMPLETE.jsonl",
        draft_rows,
    )
    manifest = artifact_manifest(
        {
            "proxy_adjudication_manifest": proxy_manifest_path,
            "adjudicator_source_snapshot": source_path,
            "draft_to_complete": draft_path,
        },
        version=HUMAN_DRAFT_MANIFEST_VERSION,
        item_count=len(draft_rows),
        disagreement_count=disagreement_count,
        draft_source_reviewer="a",
        not_human_reviewed=True,
        human_review_required_for_all_items=True,
        target_identity_visible=False,
        hidden_reviewer_fields=sorted(_HUMAN_REVIEW_HIDDEN_FIELDS),
        allowed_human_edit_fields=[
            "broad_domain",
            "topic_id",
            "annotation_status",
            "atomic_contributions",
            "reviewer_notes",
        ],
        complete=True,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def prepare_retrospective_llm_drafted_proxy_reference(
    *,
    adjudication_dir: Path,
    key_path: Path,
    output_dir: Path,
    review_policy_amendment_path: Path,
    eligible_item_ids_path: Path | None = None,
    review_process_note: str,
) -> dict[str, Any]:
    """Freeze reviewer-A drafts as an explicitly non-human proxy reference.

    This path is intentionally distinct from ``human_verified_llm_drafted``.
    Reviewer B remains bound in the source manifest for disagreement diagnostics,
    but no item is represented as human-verified.
    """
    review_process_note = normalize_space(review_process_note)
    if not review_process_note:
        raise R5DataError("LLM-drafted proxy reference requires a review_process_note")
    amendment_text = review_policy_amendment_path.read_text(encoding="utf-8")
    if RQ55_MODEL_PROXY_REFERENCE_AMENDMENT_ID not in amendment_text:
        raise R5DataError("RQ5.5 model-proxy reference amendment ID is missing")

    proxy_manifest_path = adjudication_dir / "model_proxy_manifest.json"
    source_path = adjudication_dir / "adjudicator_source_snapshot.jsonl"
    proxy_manifest = read_json(proxy_manifest_path)
    source_record = (
        (proxy_manifest.get("artifacts") or {}).get("adjudicator_source_snapshot")
        if isinstance(proxy_manifest, dict)
        else {}
    ) or {}
    if (
        not isinstance(proxy_manifest, dict)
        or proxy_manifest.get("complete") is not True
        or source_record.get("sha256") != sha256_file(source_path)
    ):
        raise R5DataError("LLM-drafted proxy reference requires a valid dual-proxy source")

    source_rows = read_jsonl(source_path)
    reconstructed: list[dict[str, Any]] = []
    for row in source_rows:
        reviewer_a = row.get("reviewer_a_annotation")
        if not isinstance(reviewer_a, dict):
            raise R5DataError("proxy reference source lacks reviewer A annotation")
        canonical = {
            **row,
            **{
                field: reviewer_a.get(field)
                for field in (
                    "broad_domain",
                    "topic_id",
                    "annotation_status",
                    "atomic_contributions",
                    "reviewer_notes",
                )
            },
        }
        validate_retrospective_annotation(canonical)
        reconstructed.append(canonical)

    output_dir.mkdir(parents=True, exist_ok=True)
    reconstructed_path = write_jsonl(
        output_dir / "llm_drafted_reconstructed.coordinator_only.jsonl",
        reconstructed,
    )
    all_unblinded_path = output_dir / "llm_drafted_all_unblinded.coordinator_only.jsonl"
    unblind_retrospective_adjudications(
        adjudicated_path=reconstructed_path,
        key_path=key_path,
        output_path=all_unblinded_path,
    )
    unblinded = read_jsonl(all_unblinded_path)
    eligible_ids: set[str] | None = None
    if eligible_item_ids_path is not None:
        eligible_rows = read_jsonl(eligible_item_ids_path)
        eligible_ids = {
            normalize_space(row.get("item_id"))
            for row in eligible_rows
            if normalize_space(row.get("item_id"))
            and row.get("eligible", True) is not False
            and (
                "sources" not in row
                or (
                    isinstance(row.get("sources"), list)
                    and 2 <= len(row["sources"]) <= 5
                )
            )
        }
        if not eligible_ids:
            raise R5DataError("eligible item file contains no item_id values")
    selected = [
        row
        for row in unblinded
        if row.get("annotation_status") == "included"
        and (eligible_ids is None or row["item_id"] in eligible_ids)
    ]
    if not selected:
        raise R5DataError("LLM-drafted proxy reference has no included eligible items")
    final_path = write_jsonl(
        output_dir / "model_proxy_reference_annotations.jsonl",
        sorted(selected, key=lambda row: row["item_id"]),
    )
    pair_disagreement_count = int(proxy_manifest.get("disagreement_count") or 0)
    artifacts = {
        "dual_proxy_manifest": proxy_manifest_path,
        "adjudicator_source_snapshot": source_path,
        "annotation_key": key_path,
        "llm_drafted_reconstructed": reconstructed_path,
        "all_unblinded": all_unblinded_path,
        "reference_final_annotations": final_path,
        "review_policy_amendment": review_policy_amendment_path,
    }
    if eligible_item_ids_path is not None:
        artifacts["eligible_item_ids"] = eligible_item_ids_path
    manifest = artifact_manifest(
        artifacts,
        manifest_version=MODEL_PROXY_REFERENCE_MANIFEST_VERSION,
        complete=True,
        reviewer_kind=LLM_DRAFTED_PROXY_REFERENCE_KIND,
        reference_source_reviewer="a",
        reviewer_models=proxy_manifest.get("reviewer_models") or [],
        proxy_pair_disagreement_count=pair_disagreement_count,
        source_item_count=len(source_rows),
        included_before_eligibility_filter=sum(
            row.get("annotation_status") == "included" for row in unblinded
        ),
        reviewed_item_count=len(selected),
        reference_item_count=len(selected),
        output_path=str(final_path.resolve()),
        output_sha256=sha256_file(final_path),
        review_process_note=review_process_note,
        evaluation_gate_eligible=True,
        confirmatory_human_gate_eligible=False,
        human_review_verified=False,
        model_proxy_only=True,
        target_identity_visible_to_proxy_reviewers=False,
        selection_uses_effect_results=False,
        reference_provenance=(
            "Reviewer A exact-model LLM draft; Reviewer B retained only for "
            "disagreement diagnostics; no human item-level verification."
        ),
    )
    write_json(output_dir / "model_proxy_reference_manifest.json", manifest)
    return manifest


def import_retrospective_human_adjudication(
    *, adjudication_dir: Path, completed_path: Path, key_path: Path,
    output_dir: Path, reviewer_id: str, reviewer_qualification: str,
    reviewer_kind: str = DOMAIN_HUMAN_REVIEWER_KIND,
    review_process_note: str = "",
    review_policy: str = "all_26_pilot_items",
    fresh_reviewed_item_count: int | None = None,
    carryforward_item_count: int = 0,
    evaluation_gate_eligible: bool | None = None,
    review_policy_amendment_path: Path | None = None,
) -> dict[str, Any]:
    """Validate an all-item adjudication while preserving its review provenance."""
    reviewer_id = normalize_space(reviewer_id)
    reviewer_qualification = normalize_space(reviewer_qualification)
    reviewer_kind = normalize_space(reviewer_kind)
    review_process_note = normalize_space(review_process_note)
    review_policy = normalize_space(review_policy)
    if not reviewer_id or not reviewer_qualification:
        raise R5DataError(
            "human adjudication requires reviewer_id and reviewer_qualification"
        )
    if reviewer_kind not in EVALUATION_REVIEWER_KINDS:
        raise R5DataError(f"unsupported retrospective reviewer kind: {reviewer_kind!r}")
    if (
        reviewer_kind == HUMAN_VERIFIED_LLM_DRAFTED_KIND
        and not review_process_note
    ):
        raise R5DataError(
            "human-verified LLM-drafted adjudication requires a review_process_note"
        )
    if not review_policy:
        raise R5DataError("retrospective adjudication requires a review_policy")
    if carryforward_item_count < 0:
        raise R5DataError("carryforward_item_count must be non-negative")
    if evaluation_gate_eligible is None:
        evaluation_gate_eligible = reviewer_kind == DOMAIN_HUMAN_REVIEWER_KIND
    if (
        reviewer_kind == HUMAN_VERIFIED_LLM_DRAFTED_KIND
        and evaluation_gate_eligible
    ):
        if review_policy_amendment_path is None or not review_policy_amendment_path.exists():
            raise R5DataError(
                "mixed-provenance evaluation eligibility requires a review-policy amendment"
            )
        amendment_text = review_policy_amendment_path.read_text(encoding="utf-8")
        if RQ55_REVIEW_POLICY_AMENDMENT_ID not in amendment_text:
            raise R5DataError("RQ5.5 review-policy amendment ID is missing or invalid")

    proxy_manifest = read_json(adjudication_dir / "model_proxy_manifest.json")
    if (
        not isinstance(proxy_manifest, dict)
        or proxy_manifest.get("complete") is not True
        or proxy_manifest.get("intended_final_adjudicator")
        not in {
            "domain-qualified human",
            "evaluation-eligible human reviewer",
        }
    ):
        raise R5DataError("invalid retrospective model-proxy adjudication manifest")

    source_path = adjudication_dir / "adjudicator_source_snapshot.jsonl"
    source_record = (proxy_manifest.get("artifacts") or {}).get(
        "adjudicator_source_snapshot"
    ) or {}
    if source_record.get("sha256") != sha256_file(source_path):
        raise R5DataError(
            "retrospective human adjudication source does not match the proxy manifest"
        )
    source = _index(read_jsonl(source_path), "retrospective human adjudication source")
    completed = _index(read_jsonl(completed_path), "retrospective human adjudication output")
    if set(source) != set(completed):
        raise R5DataError("retrospective human adjudication coverage mismatch")
    if len(completed) != proxy_manifest.get("item_count"):
        raise R5DataError("retrospective human adjudication item count mismatch")

    editable_fields = {
        "broad_domain",
        "topic_id",
        "annotation_status",
        "atomic_contributions",
        "reviewer_notes",
    }
    reconstructed: list[dict[str, Any]] = []
    reviewer_packet_blinded: bool | None = None
    for annotation_id, row in completed.items():
        source_row = source[annotation_id]
        full_fields = set(source_row)
        blinded_fields = full_fields - _HUMAN_REVIEW_HIDDEN_FIELDS
        row_fields = set(row)
        if row_fields == blinded_fields:
            row_is_blinded = True
        elif row_fields == full_fields:
            row_is_blinded = False
        else:
            missing = sorted(full_fields - row_fields)
            unexpected = sorted(row_fields - full_fields)
            raise R5DataError(
                f"{annotation_id}: invalid human packet fields "
                f"missing={missing}, unexpected={unexpected}"
            )
        if reviewer_packet_blinded is None:
            reviewer_packet_blinded = row_is_blinded
        elif reviewer_packet_blinded != row_is_blinded:
            raise R5DataError("human adjudication mixes blinded and unblinded rows")

        changed = [
            field for field in row
            if field not in editable_fields and row.get(field) != source_row.get(field)
        ]
        missing: list[str] = []
        unexpected: list[str] = []
        if changed or missing or unexpected:
            raise R5DataError(
                f"{annotation_id}: invalid human packet mutation "
                f"changed={changed}, missing={missing}, unexpected={unexpected}"
            )
        canonical_row = {
            **source_row,
            **{field: row[field] for field in editable_fields},
        }
        validate_retrospective_annotation(canonical_row)
        reconstructed.append(canonical_row)

    output_dir.mkdir(parents=True, exist_ok=True)
    reconstructed_path = write_jsonl(
        output_dir / "human_completed_reconstructed.coordinator_only.jsonl",
        reconstructed,
    )
    final_path = output_dir / "human_final_annotations.jsonl"
    unblinded = unblind_retrospective_adjudications(
        adjudicated_path=reconstructed_path,
        key_path=key_path,
        output_path=final_path,
    )
    if fresh_reviewed_item_count is None:
        fresh_reviewed_item_count = unblinded["rows"] - carryforward_item_count
    if (
        fresh_reviewed_item_count < 0
        or fresh_reviewed_item_count + carryforward_item_count != unblinded["rows"]
    ):
        raise R5DataError(
            "fresh_reviewed_item_count and carryforward_item_count must sum to "
            "the imported annotation count"
        )
    artifacts = {
        "adjudicator_source_snapshot": source_path,
        "completed_human_adjudication": completed_path,
        "reconstructed_human_adjudication": reconstructed_path,
        "annotation_key": key_path,
        "human_final_annotations": final_path,
    }
    if review_policy_amendment_path is not None:
        artifacts["review_policy_amendment"] = review_policy_amendment_path
    manifest = artifact_manifest(
        artifacts,
        manifest_version=HUMAN_REVIEW_MANIFEST_VERSION,
        complete=True,
        reviewer_kind=reviewer_kind,
        reviewer_id=reviewer_id,
        reviewer_qualification=reviewer_qualification,
        review_process_note=review_process_note,
        evaluation_gate_eligible=evaluation_gate_eligible,
        confirmatory_human_gate_eligible=(
            reviewer_kind == DOMAIN_HUMAN_REVIEWER_KIND
        ),
        review_policy=review_policy,
        reviewed_item_count=unblinded["rows"],
        fresh_reviewed_item_count=fresh_reviewed_item_count,
        carryforward_item_count=carryforward_item_count,
        reviewer_packet_target_identity_visible=not bool(reviewer_packet_blinded),
        reviewer_packet_hidden_fields=(
            sorted(_HUMAN_REVIEW_HIDDEN_FIELDS)
            if reviewer_packet_blinded
            else []
        ),
        output_path=str(final_path.resolve()),
        output_sha256=sha256_file(final_path),
    )
    write_json(output_dir / "human_truth_review_manifest.json", manifest)
    return manifest


def finalize_retrospective_model_proxy_adjudication(
    *, adjudication_dir: Path, adjudicator_path: Path,
    adjudicator_manifest_path: Path, key_path: Path, output_path: Path,
) -> dict[str, Any]:
    run_manifest = read_json(adjudication_dir / "model_proxy_manifest.json")
    prior_models = run_manifest.get("reviewer_models") or []
    source_path = adjudication_dir / "adjudicator_source_snapshot.jsonl"
    model_id = _manifest_model(
        manifest_path=adjudicator_manifest_path,
        source_path=source_path,
        output_path=adjudicator_path,
        reviewer_kind=ADJUDICATOR_KIND,
        reviewer="adjudicator",
    )
    if model_id in prior_models:
        raise R5DataError("retrospective adjudicator reuses a reviewer model")
    source = _index(read_jsonl(source_path), "retrospective adjudicator source")
    output = _index(read_jsonl(adjudicator_path), "retrospective adjudicator output")
    if set(source) != set(output):
        raise R5DataError("retrospective adjudicator coverage mismatch")
    frozen_fields = (
        *_RETROSPECTIVE_SOURCE_FIELDS,
        "reviewer_a_annotation",
        "reviewer_b_annotation",
        "pair_metrics",
        "adjudication_reason",
    )
    for annotation_id, row in output.items():
        changed = [
            field for field in frozen_fields
            if row.get(field) != source[annotation_id].get(field)
        ]
        if changed:
            raise R5DataError(
                f"{annotation_id}: adjudicator changed frozen fields {changed}"
            )
        validate_retrospective_annotation(row)
    unblinded = unblind_retrospective_adjudications(
        adjudicated_path=adjudicator_path,
        key_path=key_path,
        output_path=output_path,
    )
    manifest = artifact_manifest(
        {
            "adjudicator_output": adjudicator_path,
            "unblinded_final_labels": output_path,
        },
        version=VERSION,
        reviewer_models=prior_models,
        adjudicator_model=model_id,
        item_count=unblinded["rows"],
        complete=True,
    )
    write_json(adjudication_dir / "final_manifest.json", manifest)
    return manifest
