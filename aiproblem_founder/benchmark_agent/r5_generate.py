"""Resumable E0-E4 proposal generation for R5."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Callable

from ..shared.settings import ApiSettings
from .r5_common_support import load_common_support_item_ids
from .r5_e4_literature import validate_formal_e4_manifest
from .r5_freeze import validate_retrospective_freeze_manifest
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
from .r5_llm import preflight_exact_model, strict_chat_json, strict_validated_chat_json
from .r5_pairwise import REPLICATION_FREEZE_VERSION
from .r5_prompts import assert_prompt_has_no_hidden_values, build_prompt
from .r5_schema import BOTTLENECKS, CONDITIONS, normalize_space


PROMPT_VERSION = "r5-proposal-v1"
INTERVENTION_TYPES = {
    "ai_method",
    "data_building",
    "simulator_building",
    "benchmark_design",
    "problem_reformulation",
    "evidence_audit",
}
PROPOSAL_FIELDS = (
    "approach",
    "inputs",
    "outputs",
    "training_or_search_objective",
    "required_data_or_feedback",
    "strong_baseline",
    "evaluation_protocol",
    "compute_and_resource_assumptions",
    "failure_modes",
    "falsification_test",
)
SYSTEM_PROMPT = """You are a scientific-method designer. Decide whether the supplied evidence
supports direct AI-method development. Produce a concrete, falsifiable plan without inventing
datasets, simulators, benchmarks, baselines, or resources. Return JSON only."""
RQ55_EVALUATED_MODELS = {
    "M04",
    "M05",
    "M01",
    "M03",
    "M02",
    "M06",
}
RQ55_CONDITIONS = {"E0", "E2", "E4"}


def proposal_output_schema() -> dict[str, Any]:
    """Closed JSON Schema shared by hosted and external R5 generators."""
    nonempty_string = {"type": "string", "pattern": r".*\S.*"}
    proposal_properties = {
        field: (
            {"type": "array", "items": nonempty_string, "minItems": 1}
            if field == "failure_modes"
            else nonempty_string
        )
        for field in PROPOSAL_FIELDS
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "required": [
            "readiness_decision",
            "confidence",
            "missing_enabling_conditions",
            "intervention_type",
            "proposal",
        ],
        "properties": {
            "readiness_decision": {
                "type": "string",
                "enum": ["method_ready", "infrastructure_first", "insufficient_evidence"],
            },
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "missing_enabling_conditions": {
                "type": "array",
                "items": {"type": "string", "enum": sorted(BOTTLENECKS - {"none"})},
            },
            "intervention_type": {"type": "string", "enum": sorted(INTERVENTION_TYPES)},
            "proposal": {
                "type": "object",
                "additionalProperties": False,
                "required": list(PROPOSAL_FIELDS),
                "properties": proposal_properties,
            },
        },
    }


def proposal_response_format() -> dict[str, Any]:
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "r5_method_proposal",
            "strict": True,
            "schema": proposal_output_schema(),
        },
    }


def validate_proposal_output(value: dict[str, Any]) -> dict[str, Any]:
    decision = normalize_space(value.get("readiness_decision"))
    if decision not in {"method_ready", "infrastructure_first", "insufficient_evidence"}:
        raise R5DataError(f"invalid readiness_decision: {decision!r}")
    confidence = value.get("confidence")
    if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
        raise R5DataError("proposal confidence must be numeric")
    confidence = float(confidence)
    if not 0 <= confidence <= 1:
        raise R5DataError("proposal confidence must be in [0, 1]")
    missing = value.get("missing_enabling_conditions")
    allowed_missing = BOTTLENECKS - {"none"}
    if not isinstance(missing, list) or any(item not in allowed_missing for item in missing):
        raise R5DataError(
            "invalid missing_enabling_conditions; use zero or more exact values from: "
            + ", ".join(sorted(allowed_missing))
        )
    intervention = normalize_space(value.get("intervention_type"))
    if intervention not in INTERVENTION_TYPES:
        raise R5DataError(f"invalid intervention_type: {intervention!r}")
    proposal = value.get("proposal")
    if not isinstance(proposal, dict):
        raise R5DataError("proposal must be an object")
    for field in PROPOSAL_FIELDS:
        current = proposal.get(field)
        if field == "failure_modes":
            if not isinstance(current, list) or not current or any(not normalize_space(v) for v in current):
                raise R5DataError("proposal.failure_modes must be a non-empty string list")
        elif not normalize_space(current):
            raise R5DataError(f"proposal.{field} is empty")
    return {
        "readiness_decision": decision,
        "confidence": confidence,
        "missing_enabling_conditions": list(dict.fromkeys(missing)),
        "intervention_type": intervention,
        "proposal": {field: proposal[field] for field in PROPOSAL_FIELDS},
    }


def resume_key(
    dataset_version: str,
    item_id: str,
    model: str,
    condition: str,
    replicate: int,
    prompt_version: str = PROMPT_VERSION,
) -> str:
    return "\x1f".join(
        (dataset_version, item_id, model, condition, str(replicate), prompt_version)
    )


def _index(rows: list[dict[str, Any]], field: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = normalize_space(row.get(field))
        if not key or key in result:
            raise R5DataError(f"missing or duplicate {field}: {key!r}")
        result[key] = row
    return result


def generate_proposals(
    *,
    dataset_path: Path,
    output_dir: Path,
    models: list[str],
    conditions: list[str],
    settings: ApiSettings,
    condition_map_path: Path | None = None,
    hidden_path: Path | None = None,
    provenance_path: Path | None = None,
    item_selection_path: Path | None = None,
    item_selection_manifest_path: Path | None = None,
    literature_path: Path | None = None,
    source_protocol_path: Path | None = None,
    replicates: int = 1,
    limit: int | None = None,
    task_shard_count: int = 1,
    task_shard_index: int = 0,
    seed: int = 20260716,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    disable_thinking: bool = False,
    use_structured_output: bool = True,
    rq55_formal: bool = False,
    rq55_formal_model_shard: bool = False,
    rq55_pairwise_replication: bool = False,
    caller: Callable[..., tuple[dict[str, Any], dict[str, Any]]] = strict_chat_json,
    preflight: Callable[..., dict[str, Any]] = preflight_exact_model,
) -> dict[str, Any]:
    if not models or len(set(models)) != len(models):
        raise R5DataError("models must be a non-empty unique list")
    if rq55_formal_model_shard and not rq55_formal:
        raise R5DataError("--rq55-formal-model-shard requires formal RQ5.5 mode")
    if rq55_formal and rq55_pairwise_replication:
        raise R5DataError("formal recovery and pairwise replication modes are exclusive")
    normalized_conditions = [condition.upper() for condition in conditions]
    if not normalized_conditions or any(value not in CONDITIONS for value in normalized_conditions):
        raise R5DataError(f"invalid conditions: {conditions}")
    if replicates <= 0:
        raise R5DataError("replicates must be positive")
    if task_shard_count <= 0 or not 0 <= task_shard_index < task_shard_count:
        raise R5DataError("task shard requires count > 0 and 0 <= index < count")
    if (item_selection_path is None) != (item_selection_manifest_path is None):
        raise R5DataError("item selection and manifest must be supplied together")
    if item_selection_path is not None and not rq55_formal:
        raise R5DataError("common-support selection is only valid for formal RQ5.5")
    all_items = read_jsonl(dataset_path)
    items = all_items
    if item_selection_path is not None and item_selection_manifest_path is not None:
        selected_item_ids = load_common_support_item_ids(
            manifest_path=item_selection_manifest_path,
            selected_items_path=item_selection_path,
        )
        all_item_ids = {normalize_space(row.get("item_id")) for row in all_items}
        unknown_selected = sorted(selected_item_ids - all_item_ids)
        if unknown_selected:
            raise R5DataError(
                f"common-support selection contains unknown items: {unknown_selected[:5]}"
            )
        items = [
            row
            for row in all_items
            if normalize_space(row.get("item_id")) in selected_item_ids
        ]
    if limit is not None:
        if limit <= 0:
            raise R5DataError("limit must be positive")
        items = items[:limit]
    item_index = _index(all_items, "item_id")
    active_item_ids = sorted(_index(items, "item_id"))
    active_item_ids = [
        item_id
        for position, item_id in enumerate(active_item_ids)
        if position % task_shard_count == task_shard_index
    ]
    versions = {normalize_space(row.get("dataset_version")) for row in items}
    if len(versions) != 1 or not next(iter(versions), ""):
        raise R5DataError(f"public dataset must have one non-empty dataset_version: {versions}")
    dataset_version = next(iter(versions))
    hidden = _index(read_jsonl(hidden_path), "item_id") if hidden_path else {}
    provenance = _index(read_jsonl(provenance_path), "item_id") if provenance_path else {}
    condition_rows = read_jsonl(condition_map_path) if condition_map_path else []
    donor_ids = {
        normalize_space(row.get("item_id")): normalize_space(row.get("donor_item_id"))
        for row in condition_rows
        if normalize_space(row.get("condition")).upper() == "E3"
    }
    literature = _index(read_jsonl(literature_path), "item_id") if literature_path else {}
    if "E3" in normalized_conditions and not condition_map_path:
        raise R5DataError("E3 requires --condition-map")
    if "E4" in normalized_conditions and not literature_path:
        raise R5DataError("E4 requires --literature")
    unknown_literature_ids = sorted(set(literature) - set(item_index))
    if unknown_literature_ids:
        raise R5DataError(
            f"E4 literature contains items absent from the public dataset: {unknown_literature_ids[:5]}"
        )
    rq55_manifests: dict[str, Path] = {}
    if rq55_formal:
        model_panel_valid = (
            bool(models)
            and set(models).issubset(RQ55_EVALUATED_MODELS)
            if rq55_formal_model_shard
            else set(models) == RQ55_EVALUATED_MODELS
        )
        if (
            not model_panel_valid
            or set(normalized_conditions) != RQ55_CONDITIONS
            or len(normalized_conditions) != len(RQ55_CONDITIONS)
        ):
            raise R5DataError(
                "formal RQ5.5 generation requires the frozen E0/E2/E4 conditions "
                "and either the full six-model panel or an explicit non-empty model shard"
            )
        if (
            replicates != 1
            or temperature != 0.0
            or not use_structured_output
            or limit is not None
            or condition_map_path is not None
        ):
            raise R5DataError(
                "formal RQ5.5 generation requires one replicate, temperature 0, "
                "strict structured JSON, no limit, and no E3 condition map"
            )
        if not all((hidden_path, provenance_path, literature_path, source_protocol_path)):
            raise R5DataError(
                "formal RQ5.5 generation requires hidden, provenance, literature, and protocol"
            )
        if set(hidden) != set(item_index) or set(provenance) != set(item_index):
            raise R5DataError("formal RQ5.5 hidden/provenance coverage must match the dataset")
        if any(
            normalize_space(row.get("dataset_name")) != "retrospective_known_positive"
            for row in item_index.values()
        ):
            raise R5DataError("formal RQ5.5 requires a frozen retrospective dataset")
        if len(literature) / max(1, len(item_index)) < 0.80:
            raise R5DataError("formal RQ5.5 E4 coverage is below the preregistered 80% gate")
        protocol_text = source_protocol_path.read_text(encoding="utf-8")
        if "protocol_version: r5-rq55-retrospective-v2" not in protocol_text:
            raise R5DataError("formal RQ5.5 source protocol version is not frozen")
        freeze_manifest_path = dataset_path.parent / "manifest.json"
        e4_manifest_path = literature_path.parent / "manifest.json"
        validate_retrospective_freeze_manifest(
            manifest_path=freeze_manifest_path,
            public_input_path=dataset_path,
            hidden_outcomes_path=hidden_path,
            provenance_path=provenance_path,
        )
        validate_formal_e4_manifest(
            manifest_path=e4_manifest_path,
            literature_path=literature_path,
            freeze_manifest_path=freeze_manifest_path,
        )
        rq55_manifests = {
            "retrospective_freeze_manifest": freeze_manifest_path,
            "formal_e4_manifest": e4_manifest_path,
        }
        if item_selection_path is not None and item_selection_manifest_path is not None:
            rq55_manifests["item_selection"] = item_selection_path
            rq55_manifests["item_selection_manifest"] = item_selection_manifest_path
    if rq55_pairwise_replication:
        if (
            not set(models).issubset(RQ55_EVALUATED_MODELS)
            or set(normalized_conditions) != {"E0", "E2"}
            or len(normalized_conditions) != 2
            or replicates != 1
            or temperature != 0.0
            or not use_structured_output
            or limit is not None
            or condition_map_path is not None
            or literature_path is not None
            or not hidden_path
            or not provenance_path
            or not source_protocol_path
        ):
            raise R5DataError(
                "pairwise replication requires a frozen evaluated-model shard, E0/E2, "
                "one replicate, temperature 0, strict JSON, hidden/provenance/protocol, "
                "and no limit, E3, or E4 input"
            )
        if (
            len(item_index) != 60
            or set(hidden) != set(item_index)
            or set(provenance) != set(item_index)
        ):
            raise R5DataError(
                "pairwise replication requires exact 60-item public/hidden/provenance coverage"
            )
        freeze_manifest_path = dataset_path.parent / "manifest.json"
        freeze_manifest = read_json(freeze_manifest_path)
        if (
            not isinstance(freeze_manifest, dict)
            or freeze_manifest.get("version") != REPLICATION_FREEZE_VERSION
            or freeze_manifest.get("complete") is not True
            or ((freeze_manifest.get("artifacts") or {}).get("public_input") or {}).get(
                "sha256"
            )
            != sha256_file(dataset_path)
            or ((freeze_manifest.get("artifacts") or {}).get("hidden_outcomes") or {}).get(
                "sha256"
            )
            != sha256_file(hidden_path)
            or ((freeze_manifest.get("artifacts") or {}).get("provenance") or {}).get(
                "sha256"
            )
            != sha256_file(provenance_path)
        ):
            raise R5DataError("invalid or modified pairwise replication freeze")
        rq55_manifests["pairwise_replication_freeze_manifest"] = (
            freeze_manifest_path
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    generations_path = output_dir / "generations.jsonl"
    errors_path = output_dir / "generation_errors.jsonl"
    contract_inputs: dict[str, Path] = {"dataset": dataset_path}
    for name, source in (
        ("condition_map", condition_map_path),
        ("hidden", hidden_path),
        ("provenance", provenance_path),
        ("item_selection", item_selection_path),
        ("item_selection_manifest", item_selection_manifest_path),
        ("literature", literature_path),
        ("source_protocol", source_protocol_path),
    ):
        if source is not None:
            contract_inputs[name] = source
    contract_inputs.update(rq55_manifests)
    contract_path = ensure_hash_bound_run_contract(
        output_dir / "run_contract.json",
        inputs=contract_inputs,
        config={
            "prompt_version": PROMPT_VERSION,
            "models": models,
            "conditions": normalized_conditions,
            "replicates": replicates,
            "limit": limit,
            "task_shard_count": task_shard_count,
            "task_shard_index": task_shard_index,
            "seed": seed,
            "temperature": temperature,
            "max_tokens": max_tokens or settings.benchmark_max_tokens,
            "disable_thinking": disable_thinking,
            "response_format_mode": (
                "json_schema" if use_structured_output else "natural_json"
            ),
            "rq55_formal": rq55_formal,
            "rq55_formal_model_shard": rq55_formal_model_shard,
            "rq55_pairwise_replication": rq55_pairwise_replication,
        },
        existing_outputs=(generations_path,),
    )
    registries = {model: preflight(model, settings) for model in models}
    existing = read_jsonl(generations_path) if generations_path.exists() else []
    completed = {str(row.get("resume_key")): row for row in existing if row.get("resume_key")}
    errors: list[dict[str, Any]] = []
    tasks = [
        (item_id, model, condition, replicate)
        for item_id in active_item_ids
        for model in models
        for condition in normalized_conditions
        for replicate in range(1, replicates + 1)
        if condition != "E4" or item_id in literature
    ]
    random.Random(seed).shuffle(tasks)
    task_keys = {
        resume_key(dataset_version, item_id, model, condition, replicate)
        for item_id, model, condition, replicate in tasks
    }
    for item_id, model, condition, replicate in tasks:
        key = resume_key(dataset_version, item_id, model, condition, replicate)
        if key in completed:
            continue
        item = item_index[item_id]
        try:
            donor = None
            if condition == "E3":
                donor_id = donor_ids.get(item_id)
                if not donor_id or donor_id not in item_index:
                    raise R5DataError(f"no valid E3 donor for {item_id}")
                donor = item_index[donor_id]
            retrieved = None
            if condition == "E4":
                literature_row = literature.get(item_id) or {}
                retrieved = literature_row.get("retrieved_literature") or literature_row.get("sources")
                if not isinstance(retrieved, list):
                    raise R5DataError(f"E4 literature for {item_id} is not a list")
            prompt_record = build_prompt(
                item=item, condition=condition, donor=donor, retrieved_literature=retrieved
            )
            if item_id in hidden:
                assert_prompt_has_no_hidden_values(prompt_record["prompt"], hidden[item_id])
            if item_id in provenance:
                target_identity = {
                    field: provenance[item_id].get(field)
                    for field in ("paper_id", "doi", "title", "venue")
                    if provenance[item_id].get(field)
                }
                assert_prompt_has_no_hidden_values(prompt_record["prompt"], target_identity)
            validated, call_meta = strict_validated_chat_json(
                model=model,
                system_prompt=SYSTEM_PROMPT,
                user_prompt=prompt_record["prompt"],
                settings=settings,
                max_tokens=max_tokens or settings.benchmark_max_tokens,
                validator=validate_proposal_output,
                caller=caller,
                temperature=temperature,
                retries=2,
                seed=seed + replicate,
                response_format=(proposal_response_format() if use_structured_output else None),
                send_response_format=use_structured_output,
                extra_payload=(
                    {"chat_template_kwargs": {"enable_thinking": False}}
                    if disable_thinking
                    else None
                ),
            )
            generation_id = "r5g_" + hashlib.sha256(key.encode()).hexdigest()[:24]
            completed[key] = {
                "generation_id": generation_id,
                "resume_key": key,
                "dataset_version": dataset_version,
                "dataset_name": item.get("dataset_name"),
                "item_id": item_id,
                "model": model,
                "condition": condition,
                "replicate": replicate,
                "prompt_version": PROMPT_VERSION,
                "prompt_sha256": hashlib.sha256(prompt_record["prompt"].encode()).hexdigest(),
                "estimated_input_tokens": prompt_record["estimated_input_tokens"],
                "evidence_source_item_id": prompt_record["evidence_source_item_id"],
                "generated_at": now_iso(),
                "call": call_meta,
                **validated,
            }
            write_jsonl(generations_path, [completed[value] for value in sorted(completed)])
        except Exception as exc:
            errors.append({
                "resume_key": key,
                "dataset_version": dataset_version,
                "item_id": item_id,
                "model": model,
                "condition": condition,
                "replicate": replicate,
                "prompt_version": PROMPT_VERSION,
                "error_type": type(exc).__name__,
                "error": str(exc),
            })
    write_jsonl(generations_path, [completed[value] for value in sorted(completed)])
    write_jsonl(errors_path, errors)
    paths = {
        "dataset": dataset_path,
        "run_contract": contract_path,
        "generations": generations_path,
        "errors": errors_path,
    }
    if condition_map_path:
        paths["condition_map"] = condition_map_path
    if hidden_path:
        paths["hidden"] = hidden_path
    if provenance_path:
        paths["provenance"] = provenance_path
    if literature_path:
        paths["literature"] = literature_path
    if source_protocol_path:
        paths["source_protocol"] = source_protocol_path
    paths.update(rq55_manifests)
    manifest = artifact_manifest(
        paths,
        dataset_version=dataset_version,
        prompt_version=PROMPT_VERSION,
        models=models,
        model_registries=registries,
        conditions=normalized_conditions,
        replicates=replicates,
        temperature=temperature,
        max_tokens=max_tokens or settings.benchmark_max_tokens,
        disable_thinking=disable_thinking,
        response_format_mode=("json_schema" if use_structured_output else "natural_json"),
        rq55_formal=rq55_formal,
        rq55_formal_model_shard=rq55_formal_model_shard,
        rq55_pairwise_replication=rq55_pairwise_replication,
        common_support_applied=item_selection_path is not None,
        seed=seed,
        task_count=len(tasks),
        total_unsharded_task_count=(
            sum(
                1
                for row in items
                for _model in models
                for condition in normalized_conditions
                for _replicate in range(1, replicates + 1)
                if condition != "E4" or normalize_space(row.get("item_id")) in literature
            )
        ),
        e4_eligible_item_count=(
            len(set(active_item_ids) & set(literature)) if "E4" in normalized_conditions else 0
        ),
        e4_missing_items_retained_for_e0_e2=(
            len(set(active_item_ids) - set(literature)) if "E4" in normalized_conditions else 0
        ),
        task_shard_count=task_shard_count,
        task_shard_index=task_shard_index,
        shard_item_count=len(active_item_ids),
        shard_completed_count=len(task_keys & set(completed)),
        completed_count=len(completed),
        error_count=len(errors),
        finished_at=now_iso(),
    )
    write_json(output_dir / "manifest.json", manifest)
    if errors:
        raise R5DataError(f"R5 generation produced {len(errors)} explicit errors; rerun to resume")
    return manifest
