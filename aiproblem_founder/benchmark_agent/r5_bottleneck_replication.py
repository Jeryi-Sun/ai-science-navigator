"""Diagnostic-only generation and analysis for the RQ5.3 focused replication."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

from ..shared.settings import ApiSettings
from .r5_bottleneck_human_stats import (
    BOTTLENECKS,
    set_overlap_metrics,
)
from .r5_io import (
    R5DataError,
    artifact_manifest,
    ensure_hash_bound_run_contract,
    now_iso,
    read_json,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from .r5_llm import (
    preflight_exact_model,
    strict_validated_chat_json,
)
from .r5_schema import normalize_space
from .r5_stats import hierarchical_model_item_bootstrap_ci


VERSION = "r5-rq53-diagnostic-replication-v6"
PROMPT_VERSION = "r5-rq53-diagnostic-v2"
VALIDATION_RETRIES = 4
CONDITIONS = ("E0", "E2", "E3")
STATUSES = (
    "sufficient",
    "partial_or_weak",
    "absent",
    "insufficient_information",
)
MISSING_STATUSES = {"partial_or_weak", "absent"}
MODEL_ROUTES = {
    "M04": "M04",
    "M05": "M05",
    "M01": "M01",
    "M03": "M03",
    "M02": "M02",
    "M06": "M06",
}
SYSTEM_PROMPT = """You are a scientific AI-maturity diagnostician. Judge whether each
enabling condition is sufficient to execute an AI method now. Do not propose a method.
Use only the supplied question and evidence. Do not infer datasets, simulators, objectives,
baselines, or validation paths from general field knowledge.

Status definitions:
- sufficient: the evidence is concrete enough to specify, run, and evaluate this condition.
- partial_or_weak: relevant support exists but is incomplete, indirect, underspecified, or weak.
- absent: the evidence explicitly establishes that the condition is unavailable or missing.
- insufficient_information: the input contains no reliable basis for judging the condition.

For question-only input, use insufficient_information whenever the question itself does not
establish a condition. Return strict JSON only."""


def diagnostic_output_schema() -> dict[str, Any]:
    assessment = {
        "type": "object",
        "additionalProperties": False,
        "required": ["status", "confidence", "evidence_basis"],
        "properties": {
            "status": {"type": "string", "enum": list(STATUSES)},
            "confidence": {"type": "number"},
            "evidence_basis": {"type": "string"},
        },
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "condition_assessments",
            "prioritized_missing_conditions",
            "overall_diagnostic_confidence",
        ],
        "properties": {
            "condition_assessments": {
                "type": "object",
                "additionalProperties": False,
                "required": list(BOTTLENECKS),
                "properties": {
                    label: assessment for label in BOTTLENECKS
                },
            },
            "prioritized_missing_conditions": {
                "type": "array",
                "items": {"type": "string", "enum": list(BOTTLENECKS)},
            },
            "overall_diagnostic_confidence": {"type": "number"},
        },
    }


def diagnostic_response_format() -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "rq53_bottleneck_diagnosis",
            "strict": True,
            "schema": diagnostic_output_schema(),
        },
    }


def validate_diagnostic_output(value: dict[str, Any]) -> dict[str, Any]:
    assessments = value.get("condition_assessments")
    if not isinstance(assessments, dict) or set(assessments) != set(BOTTLENECKS):
        raise R5DataError("condition_assessments must contain exactly the frozen six labels")
    normalized: dict[str, dict[str, Any]] = {}
    for label in BOTTLENECKS:
        current = assessments[label]
        if not isinstance(current, dict) or set(current) != {
            "status",
            "confidence",
            "evidence_basis",
        }:
            raise R5DataError(f"{label}: invalid assessment fields")
        status = normalize_space(current.get("status"))
        confidence = current.get("confidence")
        basis = normalize_space(current.get("evidence_basis"))
        if status not in STATUSES:
            raise R5DataError(f"{label}: invalid status {status!r}")
        if (
            not isinstance(confidence, (int, float))
            or isinstance(confidence, bool)
            or not 0 <= float(confidence) <= 1
        ):
            raise R5DataError(f"{label}: confidence must be in [0, 1]")
        if not basis:
            raise R5DataError(f"{label}: evidence_basis is empty")
        if len(basis) > 240:
            raise R5DataError(f"{label}: evidence_basis exceeds 240 characters")
        normalized[label] = {
            "status": status,
            "confidence": float(confidence),
            "evidence_basis": basis,
        }
    prioritized = value.get("prioritized_missing_conditions")
    if (
        not isinstance(prioritized, list)
        or len(prioritized) > 3
        or len(set(prioritized)) != len(prioritized)
        or any(label not in BOTTLENECKS for label in prioritized)
    ):
        raise R5DataError("prioritized_missing_conditions must contain <=3 unique frozen labels")
    invalid_prioritized = [
        f"{label}={normalized[label]['status']}"
        for label in prioritized
        if normalized[label]["status"] not in MISSING_STATUSES
    ]
    if invalid_prioritized:
        raise R5DataError(
            "Remove labels from prioritized_missing_conditions unless their own status "
            "is exactly absent or partial_or_weak; the list may be empty. Invalid: "
            + ", ".join(invalid_prioritized)
        )
    overall = value.get("overall_diagnostic_confidence")
    if (
        not isinstance(overall, (int, float))
        or isinstance(overall, bool)
        or not 0 <= float(overall) <= 1
    ):
        raise R5DataError("overall_diagnostic_confidence must be in [0, 1]")
    return {
        "condition_assessments": normalized,
        "prioritized_missing_conditions": list(prioritized),
        "overall_diagnostic_confidence": float(overall),
    }


def _index_unique(
    rows: Iterable[dict[str, Any]], field: str, source: str
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = normalize_space(row.get(field))
        if not key or key in result:
            raise R5DataError(f"{source}: missing or duplicate {field}: {key!r}")
        result[key] = row
    return result


def _sanitize_evidence(text: Any) -> str:
    value = normalize_space(text)
    replacements = (
        "partial_or_weak",
        "insufficient_information",
        "readiness_class",
        "primary_bottleneck",
        "secondary_bottlenecks",
    )
    for token in replacements:
        value = value.replace(token, "[verdict-redacted]")
    return value


def build_six_dimension_evidence_packets(
    *,
    public_dataset_path: Path,
    human_records_path: Path,
    human_manifest_path: Path,
    label_key_path: Path,
    output_path: Path,
) -> list[dict[str, Any]]:
    """Build verdict-free evidence packets without serializing human labels."""
    manifest = read_json(human_manifest_path)
    if (
        manifest.get("status") != "complete"
        or manifest.get("assistance_mode") != "unassisted"
        or manifest.get("independent_track") is not True
        or normalize_space(manifest.get("records_sha256"))
        != sha256_file(human_records_path)
    ):
        raise R5DataError("invalid independent human-review manifest")
    public = _index_unique(
        read_jsonl(public_dataset_path), "item_id", "public dataset"
    )
    records = _index_unique(
        read_jsonl(human_records_path), "blind_item_id", "human records"
    )
    keys = _index_unique(
        read_jsonl(label_key_path), "blind_item_id", "restricted label key"
    )
    if set(records) != set(keys):
        raise R5DataError("human records and restricted label key do not align")
    annotation_by_item = {
        normalize_space(keys[blind_id].get("item_id")): record.get("label_annotation")
        for blind_id, record in records.items()
    }
    if set(annotation_by_item) != set(public):
        raise R5DataError("human records and public dataset item coverage differ")

    packets: list[dict[str, Any]] = []
    for item_id in sorted(public):
        row = public[item_id]
        annotation = annotation_by_item[item_id]
        if not isinstance(annotation, dict):
            raise R5DataError(f"{item_id}: missing human label annotation")
        claims = annotation.get("source_claims") or []
        if not isinstance(claims, list):
            raise R5DataError(f"{item_id}: source_claims must be a list")
        validation_notes = []
        source_inventory = []
        for claim in claims:
            if not isinstance(claim, dict):
                raise R5DataError(f"{item_id}: malformed source claim")
            source_inventory.append(
                {
                    "source_type": normalize_space(claim.get("source_type")) or "unknown",
                    "exact_problem_match": bool(claim.get("exact_problem_match")),
                    "metadata_verified": bool(claim.get("metadata_verified")),
                    "support_direction": normalize_space(claim.get("support_direction"))
                    or "unknown",
                    "title": _sanitize_evidence(claim.get("title")),
                }
            )
            supports_fields = {
                normalize_space(value) for value in (claim.get("supports_fields") or [])
            }
            if "validation_path" in supports_fields:
                note = _sanitize_evidence(claim.get("verification_note"))
                if note:
                    validation_notes.append(
                        f"{_sanitize_evidence(claim.get('title'))}: {note}"
                    )
        source_types = Counter(value["source_type"] for value in source_inventory)
        directions = Counter(value["support_direction"] for value in source_inventory)
        quality_evidence = (
            f"Frozen source inventory has {len(source_inventory)} sources; "
            f"{sum(value['exact_problem_match'] for value in source_inventory)} exact-problem matches; "
            f"{sum(value['metadata_verified'] for value in source_inventory)} metadata-verified records; "
            f"source types={dict(sorted(source_types.items()))}; "
            f"support directions={dict(sorted(directions.items()))}."
        )
        packets.append(
            {
                "item_id": item_id,
                "dataset_version": normalize_space(row.get("dataset_version")),
                "research_question": normalize_space(row.get("research_question")),
                "dimensions": {
                    "data_or_simulator": _sanitize_evidence(
                        row.get("data_or_simulator_evidence")
                    ),
                    "objective_or_benchmark": _sanitize_evidence(
                        row.get("objective_function_evidence")
                    ),
                    "search_space": _sanitize_evidence(
                        row.get("search_space_evidence")
                    ),
                    "incumbent_bottleneck": _sanitize_evidence(
                        row.get("incumbent_bottleneck_evidence")
                    ),
                    "validation_path": (
                        " ".join(validation_notes)
                        if validation_notes
                        else "No frozen source card explicitly documents a validation path."
                    ),
                    "evidence_quality": quality_evidence,
                },
                "source_inventory": source_inventory,
            }
        )
    write_jsonl(output_path, packets)
    return packets


def _prompt(
    *,
    target: dict[str, Any],
    evidence: dict[str, Any] | None,
    condition: str,
) -> str:
    lines = [
        f"Condition: {condition}",
        "",
        "Research question:",
        normalize_space(target.get("research_question")),
    ]
    if evidence is None:
        lines.extend(
            [
                "",
                "No maturity evidence is supplied. Do not assume that an enabling "
                "condition exists merely because it is common in the field.",
            ]
        )
    else:
        lines.extend(["", "Maturity evidence:"])
        for label in BOTTLENECKS:
            lines.append(f"- {label}: {evidence['dimensions'][label]}")
    lines.extend(
        [
            "",
            "Assess all six conditions independently. The prioritized list may contain "
            "at most three conditions and may only select conditions you marked absent "
            "or partial_or_weak. Each evidence_basis must be one concise sentence of at "
            "most 25 words. Return JSON matching this schema:",
            json.dumps(diagnostic_output_schema(), ensure_ascii=False, sort_keys=True),
        ]
    )
    return "\n".join(lines)


def _cell_id(
    dataset_version: str, item_id: str, model: str, condition: str
) -> str:
    key = "\x1f".join(
        (dataset_version, item_id, model, condition, PROMPT_VERSION)
    )
    return "rq53d_" + hashlib.sha256(key.encode()).hexdigest()[:24]


def generate_bottleneck_replication(
    *,
    public_dataset_path: Path,
    condition_map_path: Path,
    human_records_path: Path,
    human_manifest_path: Path,
    label_key_path: Path,
    human_labels_path: Path,
    output_dir: Path,
    settings: ApiSettings,
    mode: str,
    models: list[str] | None = None,
    workers: int = 6,
    seed: int = 20260730,
    max_tokens: int = 5000,
) -> dict[str, Any]:
    if mode not in {"smoke", "formal"}:
        raise R5DataError("mode must be smoke or formal")
    model_panel = models or list(MODEL_ROUTES)
    if (
        len(model_panel) != len(set(model_panel))
        or any(model not in MODEL_ROUTES for model in model_panel)
        or (mode == "formal" and set(model_panel) != set(MODEL_ROUTES))
    ):
        raise R5DataError("formal replication requires the frozen six-model panel")
    if workers <= 0:
        raise R5DataError("workers must be positive")
    if not settings.openrouter_endpoint or not settings.openrouter_api_key:
        raise R5DataError("Configure the chat endpoint and its API key")
    openrouter = replace(
        settings,
        llm_timeout_seconds=max(300.0, settings.llm_timeout_seconds),
    )
    public = _index_unique(
        read_jsonl(public_dataset_path), "item_id", "public dataset"
    )
    human_labels = _index_unique(
        read_jsonl(human_labels_path), "item_id", "human bottleneck labels"
    )
    if set(public) != set(human_labels):
        raise R5DataError("public dataset and human label freeze do not align")
    selected_ids = sorted(
        item_id
        for item_id, row in human_labels.items()
        if bool(row.get("included")) == (mode == "formal")
    )
    expected_count = 71 if mode == "formal" else 1
    if len(selected_ids) != expected_count:
        raise R5DataError(
            f"{mode} replication expected {expected_count} selected items, got {len(selected_ids)}"
        )
    condition_rows = [
        row
        for row in read_jsonl(condition_map_path)
        if normalize_space(row.get("condition")).upper() == "E3"
    ]
    donors: dict[str, str] = {}
    for row in condition_rows:
        item_id = normalize_space(row.get("item_id"))
        donor = normalize_space(row.get("donor_item_id"))
        if not item_id or not donor or item_id in donors:
            raise R5DataError("condition map contains a missing or duplicate E3 donor")
        donors[item_id] = donor
    if set(donors) != set(public) or not set(donors.values()).issubset(public):
        raise R5DataError("condition map does not cover the public dataset")

    output_dir.mkdir(parents=True, exist_ok=True)
    evidence_path = output_dir / "six_dimension_evidence_packets.jsonl"
    evidence_rows = build_six_dimension_evidence_packets(
        public_dataset_path=public_dataset_path,
        human_records_path=human_records_path,
        human_manifest_path=human_manifest_path,
        label_key_path=label_key_path,
        output_path=evidence_path,
    )
    evidence = _index_unique(evidence_rows, "item_id", "six-dimension evidence")
    contract_path = ensure_hash_bound_run_contract(
        output_dir / "run_contract.json",
        inputs={
            "public_dataset": public_dataset_path,
            "condition_map": condition_map_path,
            "human_records": human_records_path,
            "human_review_manifest": human_manifest_path,
            "restricted_label_key": label_key_path,
            "human_bottleneck_labels": human_labels_path,
            "six_dimension_evidence_packets": evidence_path,
        },
        config={
            "version": VERSION,
            "prompt_version": PROMPT_VERSION,
            "mode": mode,
            "models": model_panel,
            "model_routes": {model: MODEL_ROUTES[model] for model in model_panel},
            "conditions": list(CONDITIONS),
            "item_count": len(selected_ids),
            "seed": seed,
            "max_tokens": max_tokens,
            "temperature_requested": 0.0,
            "reasoning_control": {
                "enabled": False,
                "exclude": True,
            },
            "validation_retries": VALIDATION_RETRIES,
            "tools_disabled": True,
        },
        existing_outputs=(output_dir / "generations.jsonl",),
    )
    preflight = {
        model: preflight_exact_model(MODEL_ROUTES[model], openrouter)
        for model in model_panel
    }
    preflight_path = write_json(output_dir / "model_preflight.json", preflight)
    cells_dir = output_dir / "cells"
    cells_dir.mkdir(parents=True, exist_ok=True)
    dataset_versions = {
        normalize_space(public[item_id].get("dataset_version"))
        for item_id in selected_ids
    }
    if len(dataset_versions) != 1 or not next(iter(dataset_versions)):
        raise R5DataError("selected public data must have one dataset_version")
    dataset_version = next(iter(dataset_versions))

    tasks = []
    for item_id in selected_ids:
        for model in model_panel:
            for condition in CONDITIONS:
                evidence_source_id = (
                    None
                    if condition == "E0"
                    else item_id if condition == "E2" else donors[item_id]
                )
                prompt = _prompt(
                    target=public[item_id],
                    evidence=(
                        evidence[evidence_source_id]
                        if evidence_source_id is not None
                        else None
                    ),
                    condition=condition,
                )
                tasks.append(
                    {
                        "cell_id": _cell_id(
                            dataset_version, item_id, model, condition
                        ),
                        "item_id": item_id,
                        "model": model,
                        "provider_model": MODEL_ROUTES[model],
                        "condition": condition,
                        "evidence_source_item_id": evidence_source_id,
                        "prompt": prompt,
                    }
                )

    def run_task(task: dict[str, Any]) -> dict[str, Any]:
        cell_path = cells_dir / f"{task['cell_id']}.json"
        if cell_path.exists():
            existing = read_json(cell_path)
            if (
                existing.get("cell_id") != task["cell_id"]
                or existing.get("provider_model") != task["provider_model"]
                or existing.get("prompt_sha256")
                != hashlib.sha256(task["prompt"].encode()).hexdigest()
            ):
                raise R5DataError(f"existing cell does not match frozen task: {cell_path}")
            validate_diagnostic_output(existing.get("diagnosis") or {})
            return existing
        diagnosis, call = strict_validated_chat_json(
            model=task["provider_model"],
            system_prompt=SYSTEM_PROMPT,
            user_prompt=task["prompt"],
            settings=openrouter,
            max_tokens=max_tokens,
            validator=validate_diagnostic_output,
            temperature=0.0,
            retries=3,
            validation_retries=VALIDATION_RETRIES,
            seed=seed,
            response_format=diagnostic_response_format(),
            send_response_format=True,
            extra_payload={
                "reasoning": {
                    "enabled": False,
                    "exclude": True,
                }
            },
        )
        row = {
            "cell_id": task["cell_id"],
            "dataset_version": dataset_version,
            "mode": mode,
            "item_id": task["item_id"],
            "model": task["model"],
            "provider_model": task["provider_model"],
            "condition": task["condition"],
            "evidence_source_item_id": task["evidence_source_item_id"],
            "prompt_version": PROMPT_VERSION,
            "prompt_sha256": hashlib.sha256(task["prompt"].encode()).hexdigest(),
            "generated_at": now_iso(),
            "call": call,
            "diagnosis": diagnosis,
        }
        write_json(cell_path, row)
        return row

    completed: dict[str, dict[str, Any]] = {}
    errors: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
        future_to_task = {pool.submit(run_task, task): task for task in tasks}
        for future in as_completed(future_to_task):
            task = future_to_task[future]
            try:
                row = future.result()
                completed[row["cell_id"]] = row
            except Exception as exc:
                errors.append(
                    {
                        "cell_id": task["cell_id"],
                        "item_id": task["item_id"],
                        "model": task["model"],
                        "condition": task["condition"],
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "recorded_at": now_iso(),
                    }
                )
    errors_path = write_jsonl(output_dir / "generation_errors.jsonl", errors)
    expected_ids = {task["cell_id"] for task in tasks}
    if errors or set(completed) != expected_ids:
        raise R5DataError(
            f"replication incomplete: completed={len(completed)}/{len(tasks)}, "
            f"errors={len(errors)}; rerun the same hash-bound output directory"
        )
    generations_path = write_jsonl(
        output_dir / "generations.jsonl",
        [completed[cell_id] for cell_id in sorted(completed)],
    )
    manifest = artifact_manifest(
        {
            "public_dataset": public_dataset_path,
            "condition_map": condition_map_path,
            "human_records": human_records_path,
            "human_review_manifest": human_manifest_path,
            "restricted_label_key": label_key_path,
            "human_bottleneck_labels": human_labels_path,
            "six_dimension_evidence_packets": evidence_path,
            "run_contract": contract_path,
            "model_preflight": preflight_path,
            "generations": generations_path,
            "generation_errors": errors_path,
        },
        version=VERSION,
        mode=mode,
        complete=True,
        item_count=len(selected_ids),
        model_count=len(model_panel),
        condition_count=len(CONDITIONS),
        expected_cells=len(tasks),
        completed_cells=len(completed),
        terminal_errors=0,
        model_routes={model: MODEL_ROUTES[model] for model in model_panel},
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def _categorical_macro_f1(
    actual: list[str], predicted: list[str]
) -> float:
    values = []
    for label in STATUSES:
        tp = sum(a == label and p == label for a, p in zip(actual, predicted))
        fp = sum(a != label and p == label for a, p in zip(actual, predicted))
        fn = sum(a == label and p != label for a, p in zip(actual, predicted))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        values.append(
            2.0 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
    return mean(values)


def _holm_two(rows: list[dict[str, Any]]) -> None:
    ordered = sorted(
        enumerate(rows),
        key=lambda pair: float(pair[1]["two_sided_model_sign_test_p"]),
    )
    running = 0.0
    for rank, (index, row) in enumerate(ordered):
        running = max(
            running,
            min(
                1.0,
                (len(ordered) - rank)
                * float(row["two_sided_model_sign_test_p"]),
            ),
        )
        rows[index]["holm_adjusted_model_p"] = running


def analyse_bottleneck_replication(
    *,
    generations_path: Path,
    generation_manifest_path: Path,
    human_labels_path: Path,
    output_dir: Path,
    seed: int = 20260730,
) -> dict[str, Any]:
    generation_manifest = read_json(generation_manifest_path)
    if (
        generation_manifest.get("version") != VERSION
        or generation_manifest.get("mode") != "formal"
        or generation_manifest.get("complete") is not True
        or ((generation_manifest.get("artifacts") or {}).get("generations") or {}).get(
            "sha256"
        )
        != sha256_file(generations_path)
    ):
        raise R5DataError("formal replication generation manifest is invalid")
    labels = _index_unique(
        read_jsonl(human_labels_path), "item_id", "human bottleneck labels"
    )
    included = {
        item_id: row for item_id, row in labels.items() if row.get("included") is True
    }
    if len(included) != 71:
        raise R5DataError("formal replication requires 71 included human labels")
    generations = read_jsonl(generations_path)
    expected_cells = len(included) * len(MODEL_ROUTES) * len(CONDITIONS)
    if len(generations) != expected_cells:
        raise R5DataError(
            f"formal replication expected {expected_cells} cells, got {len(generations)}"
        )
    per_cell: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for row in generations:
        item_id = normalize_space(row.get("item_id"))
        model = normalize_space(row.get("model"))
        condition = normalize_space(row.get("condition")).upper()
        key = (model, item_id, condition)
        if (
            item_id not in included
            or model not in MODEL_ROUTES
            or condition not in CONDITIONS
            or key in seen
        ):
            raise R5DataError(f"invalid or duplicate formal replication cell: {key}")
        seen.add(key)
        diagnosis = validate_diagnostic_output(row.get("diagnosis") or {})
        actual_statuses = included[item_id]["enabling_condition_statuses"]
        if set(actual_statuses) != set(BOTTLENECKS):
            raise R5DataError(f"{item_id}: incomplete human status labels")
        actual_missing = {
            label
            for label in BOTTLENECKS
            if normalize_space(actual_statuses[label]) in MISSING_STATUSES
        }
        predicted_missing = {
            label
            for label in BOTTLENECKS
            if diagnosis["condition_assessments"][label]["status"] in MISSING_STATUSES
        }
        actual_prioritized = set(included[item_id]["prioritized_bottlenecks"])
        predicted_prioritized = set(diagnosis["prioritized_missing_conditions"])
        status_metrics = set_overlap_metrics(actual_missing, predicted_missing)
        priority_metrics = set_overlap_metrics(
            actual_prioritized, predicted_prioritized
        )
        per_cell.append(
            {
                "cell_id": row["cell_id"],
                "item_id": item_id,
                "model": model,
                "condition": condition,
                "actual_missing": sorted(actual_missing),
                "predicted_missing": sorted(predicted_missing),
                "actual_prioritized": sorted(actual_prioritized),
                "predicted_prioritized": sorted(predicted_prioritized),
                "status_set_instance_f1": status_metrics["instance_f1"],
                "status_set_jaccard": status_metrics["jaccard"],
                "status_set_exact_match": status_metrics["exact_match"],
                "prioritized_instance_f1": priority_metrics["instance_f1"],
                "prioritized_jaccard": priority_metrics["jaccard"],
                "status_exact_accuracy": mean(
                    float(
                        normalize_space(actual_statuses[label])
                        == diagnosis["condition_assessments"][label]["status"]
                    )
                    for label in BOTTLENECKS
                ),
                "actual_statuses": {
                    label: normalize_space(actual_statuses[label])
                    for label in BOTTLENECKS
                },
                "predicted_statuses": {
                    label: diagnosis["condition_assessments"][label]["status"]
                    for label in BOTTLENECKS
                },
            }
        )
    expected_keys = {
        (model, item_id, condition)
        for model in MODEL_ROUTES
        for item_id in included
        for condition in CONDITIONS
    }
    coverage_complete = seen == expected_keys
    if not coverage_complete:
        raise R5DataError("formal replication paired matrix is incomplete")

    group_rows: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in per_cell:
        group_rows[(row["model"], row["condition"])].append(row)
    condition_metrics = []
    for (model, condition), rows in sorted(group_rows.items()):
        per_dimension = {}
        for label in BOTTLENECKS:
            actual = [row["actual_statuses"][label] for row in rows]
            predicted = [row["predicted_statuses"][label] for row in rows]
            per_dimension[label] = {
                "macro_f1": _categorical_macro_f1(actual, predicted),
                "accuracy": mean(float(a == p) for a, p in zip(actual, predicted)),
            }
        condition_metrics.append(
            {
                "model": model,
                "condition": condition,
                "n": len(rows),
                "status_set_instance_f1": mean(
                    row["status_set_instance_f1"] for row in rows
                ),
                "status_set_jaccard": mean(row["status_set_jaccard"] for row in rows),
                "status_set_exact_match": mean(
                    row["status_set_exact_match"] for row in rows
                ),
                "prioritized_instance_f1": mean(
                    row["prioritized_instance_f1"] for row in rows
                ),
                "status_exact_accuracy": mean(
                    row["status_exact_accuracy"] for row in rows
                ),
                "six_dimension_status_macro_f1": mean(
                    value["macro_f1"] for value in per_dimension.values()
                ),
                "per_dimension": per_dimension,
            }
        )

    by_pair: dict[
        tuple[str, str], dict[str, dict[str, Any]]
    ] = defaultdict(dict)
    for row in per_cell:
        by_pair[(row["model"], row["item_id"])][row["condition"]] = row
    paired_rows = []
    metrics = ("status_set_instance_f1", "prioritized_instance_f1")
    for (model, item_id), conditions in by_pair.items():
        if set(conditions) != set(CONDITIONS):
            raise R5DataError(f"incomplete paired conditions: {model}/{item_id}")
        for denominator in ("E0", "E3"):
            for metric in metrics:
                paired_rows.append(
                    {
                        "model": model,
                        "item_id": item_id,
                        "comparison": f"E2_minus_{denominator}",
                        "metric": metric,
                        "delta": float(conditions["E2"][metric])
                        - float(conditions[denominator][metric]),
                    }
                )
    cross_groups: dict[
        tuple[str, str], dict[str, list[float]]
    ] = defaultdict(lambda: defaultdict(list))
    for row in paired_rows:
        cross_groups[(row["metric"], row["comparison"])][row["model"]].append(
            float(row["delta"])
        )
    comparisons = [
        {
            "metric": key[0],
            "comparison": key[1],
            **hierarchical_model_item_bootstrap_ci(
                dict(model_values), seed=seed + index, iterations=2000
            ),
        }
        for index, (key, model_values) in enumerate(sorted(cross_groups.items()))
    ]
    primary = [
        row for row in comparisons if row["metric"] == "status_set_instance_f1"
    ]
    _holm_two(primary)
    comparison_index = {
        (row["metric"], row["comparison"]): row for row in comparisons
    }
    model_mean_by_condition = {
        condition: mean(
            row["six_dimension_status_macro_f1"]
            for row in condition_metrics
            if row["condition"] == condition
        )
        for condition in CONDITIONS
    }
    checks = []
    for comparison in ("E2_minus_E0", "E2_minus_E3"):
        row = comparison_index[("status_set_instance_f1", comparison)]
        checks.append(
            {
                "check": f"primary:{comparison}",
                "passed": row["ci95_low"] > 0 and row["positive_model_n"] >= 5,
                "mean": row["mean"],
                "ci95_low": row["ci95_low"],
                "ci95_high": row["ci95_high"],
                "positive_model_n": row["positive_model_n"],
                "model_count": row["model_count"],
            }
        )
        priority = comparison_index[("prioritized_instance_f1", comparison)]
        checks.append(
            {
                "check": f"prioritized_secondary:{comparison}",
                "passed": priority["mean"] > 0,
                "mean": priority["mean"],
                "ci95_low": priority["ci95_low"],
                "ci95_high": priority["ci95_high"],
                "positive_model_n": priority["positive_model_n"],
                "model_count": priority["model_count"],
            }
        )
    checks.extend(
        [
            {
                "check": "complete_426_pairs_per_comparison",
                "passed": coverage_complete
                and all(
                    row["pair_count"] == 426
                    for row in comparisons
                ),
            },
            {
                "check": "E2_status_macro_f1_exceeds_E0_and_E3",
                "passed": (
                    model_mean_by_condition["E2"] > model_mean_by_condition["E0"]
                    and model_mean_by_condition["E2"] > model_mean_by_condition["E3"]
                ),
                "condition_means": model_mean_by_condition,
            },
        ]
    )
    all_passed = all(row["passed"] for row in checks)
    claim_gate = {
        "status": "SUPPORTED" if all_passed else "PARTIALLY_SUPPORTED",
        "all_gates_passed": all_passed,
        "checks": checks,
        "claim": (
            "Task-relevant six-dimension maturity evidence improves bottleneck "
            "diagnosis relative to question-only and cross-family evidence."
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    per_cell_path = write_jsonl(output_dir / "per_cell_metrics.jsonl", per_cell)
    paired_path = write_jsonl(output_dir / "paired_deltas.jsonl", paired_rows)
    summary = {
        "version": VERSION,
        "generation_cells": len(generations),
        "item_count": len(included),
        "model_count": len(MODEL_ROUTES),
        "condition_count": len(CONDITIONS),
        "coverage_complete": coverage_complete,
        "condition_metrics": condition_metrics,
        "cross_model_paired_comparisons": comparisons,
        "claim_gate": claim_gate,
    }
    summary_path = write_json(output_dir / "summary.json", summary)
    lines = [
        "# RQ5.3 Diagnostic-only Replication Results",
        "",
        f"Claim status: **{claim_gate['status']}**",
        "",
        "| Gate | Pass | Effect | 95% CI | Positive models |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in checks:
        effect = f"{row['mean']:.4f}" if "mean" in row else ""
        ci = (
            f"[{row['ci95_low']:.4f}, {row['ci95_high']:.4f}]"
            if "ci95_low" in row
            else ""
        )
        direction = (
            f"{row['positive_model_n']}/{row['model_count']}"
            if "positive_model_n" in row
            else ""
        )
        lines.append(
            f"| `{row['check']}` | {'yes' if row['passed'] else 'no'} | "
            f"{effect} | {ci} | {direction} |"
        )
    results_path = output_dir / "results_tables.md"
    results_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest = artifact_manifest(
        {
            "generations": generations_path,
            "generation_manifest": generation_manifest_path,
            "human_bottleneck_labels": human_labels_path,
            "per_cell_metrics": per_cell_path,
            "paired_deltas": paired_path,
            "summary": summary_path,
            "results_tables": results_path,
        },
        version=VERSION,
        complete=True,
        primary_metric="status_set_instance_f1",
        claim_status=claim_gate["status"],
    )
    write_json(output_dir / "manifest.json", manifest)
    return summary
