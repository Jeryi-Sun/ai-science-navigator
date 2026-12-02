"""Provider-neutral, fail-closed packet exchange for external R5 generation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from .r5_common_support import load_common_support_item_ids
from .r5_generate import (
    INTERVENTION_TYPES,
    PROMPT_VERSION,
    PROPOSAL_FIELDS,
    SYSTEM_PROMPT,
    proposal_output_schema,
    resume_key,
    validate_proposal_output,
)
from .r5_e4_literature import validate_formal_e4_manifest
from .r5_freeze import validate_retrospective_freeze_manifest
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
from .r5_prompts import assert_prompt_has_no_hidden_values, build_prompt
from .r5_pairwise import REPLICATION_FREEZE_VERSION
from .r5_schema import BOTTLENECKS, normalize_space


VERSION = "r5-external-generation-v1"
DATASET_B_CONDITIONS = ("E0", "E1", "E2", "E3")
RQ55_CONDITIONS = ("E0", "E2", "E4")
RQ55_PAIRWISE_REPLICATION_CONDITIONS = ("E0", "E2")
COMPACT_OUTPUT_FIELDS = (
    "generation_id",
    "requested_model",
    "actual_model",
    "provider",
    "generated_at",
    "response",
    "call",
)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _index(rows: Iterable[dict[str, Any]], field: str, source: str) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = normalize_space(row.get(field))
        if not key or key in indexed:
            raise R5DataError(f"{source}: missing or duplicate {field}: {key!r}")
        indexed[key] = row
    return indexed


def _require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise R5DataError(f"{label} is missing or not a file: {path}")


def _normalize_conditions(
    conditions: Iterable[str],
    *,
    rq55_formal: bool,
    rq55_pairwise_replication: bool,
) -> tuple[str, ...]:
    values = tuple(normalize_space(value).upper() for value in conditions)
    if rq55_formal and rq55_pairwise_replication:
        raise R5DataError("formal recovery and pairwise replication modes are exclusive")
    expected = (
        RQ55_CONDITIONS
        if rq55_formal
        else (
            RQ55_PAIRWISE_REPLICATION_CONDITIONS
            if rq55_pairwise_replication
            else DATASET_B_CONDITIONS
        )
    )
    if len(values) != len(set(values)) or set(values) != set(expected):
        raise R5DataError(
            "external R5 generation requires exactly " + ", ".join(expected)
        )
    return expected


def _provenance_identity(row: dict[str, Any]) -> dict[str, Any]:
    return {
        field: row.get(field)
        for field in ("paper_id", "doi", "title", "venue")
        if row.get(field)
    }


def _build_packets(
    *,
    dataset_path: Path,
    condition_map_path: Path | None,
    literature_path: Path | None,
    source_protocol_path: Path,
    requested_model: str,
    conditions: Iterable[str],
    seed: int,
    replicates: int,
    hidden_path: Path | None,
    provenance_path: Path | None,
    item_selection_path: Path | None,
    item_selection_manifest_path: Path | None,
    rq55_formal: bool,
    rq55_pairwise_replication: bool,
) -> tuple[list[dict[str, Any]], str, tuple[str, ...]]:
    _require_file(dataset_path, "frozen public dataset")
    _require_file(source_protocol_path, "source protocol")
    if hidden_path is not None:
        _require_file(hidden_path, "hidden layer")
    if provenance_path is not None:
        _require_file(provenance_path, "provenance layer")
    if (item_selection_path is None) != (item_selection_manifest_path is None):
        raise R5DataError(
            "common-support selection and manifest must be supplied together"
        )
    if item_selection_path is not None and not rq55_formal:
        raise R5DataError("common-support selection is only valid for formal RQ5.5")
    model = normalize_space(requested_model)
    if not model:
        raise R5DataError("requested model is required")
    if replicates <= 0:
        raise R5DataError("replicates must be positive")
    normalized_conditions = _normalize_conditions(
        conditions,
        rq55_formal=rq55_formal,
        rq55_pairwise_replication=rq55_pairwise_replication,
    )
    if "E3" in normalized_conditions:
        if condition_map_path is None:
            raise R5DataError("external E3 generation requires a condition map")
        _require_file(condition_map_path, "E3 condition map")
    elif condition_map_path is not None:
        raise R5DataError("RQ5.5 E0/E2/E4 packets must not include a condition map")
    if "E4" in normalized_conditions:
        if literature_path is None:
            raise R5DataError("external E4 generation requires frozen literature")
        _require_file(literature_path, "frozen E4 literature")
    elif literature_path is not None:
        raise R5DataError("Dataset B E0-E3 packets must not include E4 literature")

    all_items = _index(read_jsonl(dataset_path), "item_id", "public dataset")
    items = all_items
    if item_selection_path is not None and item_selection_manifest_path is not None:
        selected_item_ids = load_common_support_item_ids(
            manifest_path=item_selection_manifest_path,
            selected_items_path=item_selection_path,
        )
        unknown_selected = sorted(selected_item_ids - set(all_items))
        if unknown_selected:
            raise R5DataError(
                f"common-support selection contains unknown items: {unknown_selected[:5]}"
            )
        items = {item_id: all_items[item_id] for item_id in sorted(selected_item_ids)}
    versions = {normalize_space(item.get("dataset_version")) for item in all_items.values()}
    if len(versions) != 1 or not next(iter(versions)):
        raise R5DataError(f"public dataset must have one non-empty dataset_version: {versions}")
    dataset_version = next(iter(versions))
    hidden = _index(read_jsonl(hidden_path), "item_id", "hidden layer") if hidden_path else {}
    provenance = (
        _index(read_jsonl(provenance_path), "item_id", "provenance layer")
        if provenance_path
        else {}
    )
    literature = (
        _index(read_jsonl(literature_path), "item_id", "E4 literature")
        if literature_path
        else {}
    )

    donors: dict[str, str] = {}
    if condition_map_path is not None:
        e3_rows = [
            row for row in read_jsonl(condition_map_path)
            if normalize_space(row.get("condition")).upper() == "E3"
        ]
        for row in e3_rows:
            item_id = normalize_space(row.get("item_id"))
            donor_id = normalize_space(row.get("donor_item_id"))
            if not item_id or not donor_id or item_id in donors:
                raise R5DataError(
                    f"E3 condition map has missing or duplicate donor mapping: {item_id!r}"
                )
            donors[item_id] = donor_id
        if set(donors) != set(items):
            missing = sorted(set(items) - set(donors))
            unknown = sorted(set(donors) - set(items))
            raise R5DataError(
                f"E3 condition map coverage mismatch: missing={missing[:5]}, "
                f"unknown={unknown[:5]}"
            )
    if literature and not set(literature).issubset(all_items):
        raise R5DataError("E4 literature contains item IDs outside the public dataset")
    if rq55_formal:
        if replicates != 1 or not hidden_path or not provenance_path or not literature_path:
            raise R5DataError(
                "formal RQ5.5 external packets require one replicate plus hidden, "
                "provenance, and E4 literature"
            )
        if len(literature) / max(1, len(items)) < 0.80:
            raise R5DataError("formal RQ5.5 E4 coverage is below 80%")
        if any(
            normalize_space(row.get("dataset_name")) != "retrospective_known_positive"
            for row in items.values()
        ):
            raise R5DataError("formal RQ5.5 packets require a retrospective dataset")
        if "protocol_version: r5-rq55-retrospective-v2" not in (
            source_protocol_path.read_text(encoding="utf-8")
        ):
            raise R5DataError("formal RQ5.5 packet protocol is not v2")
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
    if rq55_pairwise_replication:
        if (
            replicates != 1
            or not hidden_path
            or not provenance_path
            or condition_map_path is not None
            or literature_path is not None
        ):
            raise R5DataError(
                "pairwise replication requires one replicate, hidden and provenance "
                "layers, and no E3/E4 inputs"
            )
        if len(items) != 60 or set(hidden) != set(items) or set(provenance) != set(items):
            raise R5DataError(
                "pairwise replication requires exact 60-item public/hidden/provenance coverage"
            )
        if any(
            normalize_space(row.get("dataset_name")) != "retrospective_known_positive"
            for row in items.values()
        ):
            raise R5DataError("pairwise replication requires a retrospective dataset")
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

    packets: list[dict[str, Any]] = []
    for item_id in sorted(items):
        item = items[item_id]
        for condition in normalized_conditions:
            if condition == "E4" and item_id not in literature:
                continue
            donor = None
            if condition == "E3":
                donor_id = donors[item_id]
                if donor_id not in items or donor_id == item_id:
                    raise R5DataError(f"invalid E3 donor for {item_id}: {donor_id!r}")
                donor = items[donor_id]
            retrieved = None
            if condition == "E4":
                literature_row = literature[item_id]
                retrieved = (
                    literature_row.get("retrieved_literature")
                    or literature_row.get("sources")
                )
                if not isinstance(retrieved, list):
                    raise R5DataError(f"E4 literature for {item_id} is not a list")
            prompt_record = build_prompt(
                item=item,
                condition=condition,
                donor=donor,
                retrieved_literature=retrieved,
            )
            if item_id in hidden:
                assert_prompt_has_no_hidden_values(prompt_record["prompt"], hidden[item_id])
            if item_id in provenance:
                assert_prompt_has_no_hidden_values(
                    prompt_record["prompt"], _provenance_identity(provenance[item_id])
                )
            for replicate in range(1, replicates + 1):
                key = resume_key(dataset_version, item_id, model, condition, replicate)
                packet = {
                    "generation_id": "r5g_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:24],
                    "resume_key": key,
                    "dataset_version": dataset_version,
                    "dataset_name": item.get("dataset_name"),
                    "item_id": item_id,
                    "model": model,
                    "requested_model": model,
                    "condition": condition,
                    "replicate": replicate,
                    "prompt_version": PROMPT_VERSION,
                    "seed": seed,
                    "system_prompt": SYSTEM_PROMPT,
                    "user_prompt": prompt_record["prompt"],
                    "prompt_sha256": hashlib.sha256(prompt_record["prompt"].encode("utf-8")).hexdigest(),
                    "estimated_input_tokens": prompt_record["estimated_input_tokens"],
                    "evidence_source_item_id": prompt_record["evidence_source_item_id"],
                }
                packet["packet_sha256"] = _sha256(packet)
                packets.append(packet)
    return (
        sorted(packets, key=lambda row: row["resume_key"]),
        dataset_version,
        normalized_conditions,
    )


def prepare_external_generation_packets(
    *,
    dataset_path: Path,
    condition_map_path: Path | None,
    source_protocol_path: Path,
    requested_model: str,
    conditions: Iterable[str],
    seed: int,
    output_dir: Path,
    hidden_path: Path | None = None,
    provenance_path: Path | None = None,
    item_selection_path: Path | None = None,
    item_selection_manifest_path: Path | None = None,
    literature_path: Path | None = None,
    replicates: int = 1,
    rq55_formal: bool = False,
    rq55_pairwise_replication: bool = False,
) -> dict[str, Any]:
    """Create deterministic provider-neutral generation packets."""
    packets, dataset_version, normalized_conditions = _build_packets(
        dataset_path=dataset_path,
        condition_map_path=condition_map_path,
        literature_path=literature_path,
        source_protocol_path=source_protocol_path,
        requested_model=requested_model,
        conditions=conditions,
        seed=seed,
        replicates=replicates,
        hidden_path=hidden_path,
        provenance_path=provenance_path,
        item_selection_path=item_selection_path,
        item_selection_manifest_path=item_selection_manifest_path,
        rq55_formal=rq55_formal,
        rq55_pairwise_replication=rq55_pairwise_replication,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    packets_path = write_jsonl(output_dir / "packets.jsonl", packets)
    schema_path = write_json(output_dir / "proposal_output_schema.json", proposal_output_schema())
    exported_paths: dict[str, Path] = {
        "packets": packets_path,
        "proposal_output_schema": schema_path,
    }
    source_paths = {
        "dataset": dataset_path,
        "source_protocol": source_protocol_path,
    }
    if condition_map_path is not None:
        source_paths["condition_map"] = condition_map_path
    if literature_path is not None:
        source_paths["literature"] = literature_path
    if rq55_formal:
        source_paths["retrospective_freeze_manifest"] = (
            dataset_path.parent / "manifest.json"
        )
        source_paths["formal_e4_manifest"] = literature_path.parent / "manifest.json"
    if rq55_pairwise_replication:
        source_paths["pairwise_replication_freeze_manifest"] = (
            dataset_path.parent / "manifest.json"
        )
    if item_selection_path is not None and item_selection_manifest_path is not None:
        source_paths["item_selection"] = item_selection_path
        source_paths["item_selection_manifest"] = item_selection_manifest_path
    source_artifacts = artifact_manifest(source_paths)["artifacts"]
    manifest = artifact_manifest(
        exported_paths,
        version=VERSION,
        dataset_version=dataset_version,
        requested_model=normalize_space(requested_model),
        conditions=list(normalized_conditions),
        seed=seed,
        replicates=replicates,
        packet_count=len(packets),
        exact_coverage=True,
        prompt_version=PROMPT_VERSION,
        external_provider_execution_required=True,
        source_artifact_sha256={
            name: record["sha256"] for name, record in source_artifacts.items()
        },
        local_leakage_checks={
            "hidden_layer_checked": hidden_path is not None,
            "provenance_identity_checked": provenance_path is not None,
        },
        external_manifest_contains_hidden_or_provenance_artifacts=False,
        rq55_formal=rq55_formal,
        rq55_pairwise_replication=rq55_pairwise_replication,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def _validate_response_contract(response: Any) -> dict[str, Any]:
    if not isinstance(response, dict):
        raise R5DataError("external response must be a JSON object")
    expected = {
        "readiness_decision",
        "confidence",
        "missing_enabling_conditions",
        "intervention_type",
        "proposal",
    }
    if set(response) != expected:
        raise R5DataError("external response does not match the closed proposal output contract")
    proposal = response.get("proposal")
    if not isinstance(proposal, dict) or set(proposal) != set(PROPOSAL_FIELDS):
        raise R5DataError("external response proposal does not match the closed proposal output contract")
    return validate_proposal_output(response)


def _read_compact_outputs(paths: Iterable[Path]) -> dict[str, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        _require_file(path, "external compact output")
        rows.extend(read_jsonl(path))
    outputs = _index(rows, "generation_id", "external compact output")
    for generation_id, row in outputs.items():
        if set(row) != set(COMPACT_OUTPUT_FIELDS):
            raise R5DataError(f"external compact output has unexpected fields: {generation_id}")
        if any(not normalize_space(row.get(field)) for field in ("requested_model", "actual_model", "provider", "generated_at")):
            raise R5DataError(f"external compact output has empty provenance: {generation_id}")
        if not isinstance(row["call"], dict):
            raise R5DataError(f"external compact output call must be an object: {generation_id}")
    return outputs


def _verify_prepare_manifest(
    *,
    packet_manifest_path: Path | None,
    source_paths: dict[str, Path],
    packets_path: Path,
) -> None:
    if packet_manifest_path is None:
        return
    _require_file(packet_manifest_path, "packet manifest")
    manifest = read_json(packet_manifest_path)
    if not isinstance(manifest, dict) or manifest.get("version") != VERSION:
        raise R5DataError("packet manifest has an unexpected version")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict):
        raise R5DataError("packet manifest has no artifact records")
    packet_record = artifacts.get("packets")
    packet_sha = artifact_manifest({"packets": packets_path})["artifacts"]["packets"][
        "sha256"
    ]
    if not isinstance(packet_record, dict) or packet_record.get("sha256") != packet_sha:
        raise R5DataError("packet manifest source hash mismatch: packets")
    source_hashes = manifest.get("source_artifact_sha256")
    for name, path in source_paths.items():
        expected_sha = artifact_manifest({name: path})["artifacts"][name]["sha256"]
        recorded_sha = (
            source_hashes.get(name)
            if isinstance(source_hashes, dict)
            else (artifacts.get(name) or {}).get("sha256")
        )
        if recorded_sha != expected_sha:
            raise R5DataError(f"packet manifest source hash mismatch: {name}")


def import_external_generations(
    *,
    dataset_path: Path,
    condition_map_path: Path | None,
    source_protocol_path: Path,
    requested_model: str,
    conditions: Iterable[str],
    seed: int,
    packets_path: Path,
    external_output_paths: Iterable[Path],
    output_dir: Path,
    hidden_path: Path | None = None,
    provenance_path: Path | None = None,
    item_selection_path: Path | None = None,
    item_selection_manifest_path: Path | None = None,
    literature_path: Path | None = None,
    replicates: int = 1,
    packet_manifest_path: Path | None = None,
    provider_model: str | None = None,
    rq55_formal: bool = False,
    rq55_pairwise_replication: bool = False,
) -> dict[str, Any]:
    """Import a complete external response set only after rebuilding every packet."""
    _require_file(packets_path, "generation packets")
    expected_packets, dataset_version, normalized_conditions = _build_packets(
        dataset_path=dataset_path,
        condition_map_path=condition_map_path,
        literature_path=literature_path,
        source_protocol_path=source_protocol_path,
        requested_model=requested_model,
        conditions=conditions,
        seed=seed,
        replicates=replicates,
        hidden_path=hidden_path,
        provenance_path=provenance_path,
        item_selection_path=item_selection_path,
        item_selection_manifest_path=item_selection_manifest_path,
        rq55_formal=rq55_formal,
        rq55_pairwise_replication=rq55_pairwise_replication,
    )
    supplied_packets = _index(read_jsonl(packets_path), "generation_id", "generation packets")
    expected_by_id = _index(expected_packets, "generation_id", "rebuilt generation packets")
    if set(supplied_packets) != set(expected_by_id):
        missing = sorted(set(expected_by_id) - set(supplied_packets))
        unknown = sorted(set(supplied_packets) - set(expected_by_id))
        raise R5DataError(f"packet coverage mismatch: missing={missing[:5]}, unknown={unknown[:5]}")
    for generation_id, expected in expected_by_id.items():
        if supplied_packets[generation_id] != expected:
            raise R5DataError(f"generation packet was modified: {generation_id}")

    input_paths: dict[str, Path] = {
        "dataset": dataset_path,
        "source_protocol": source_protocol_path,
    }
    if condition_map_path is not None:
        input_paths["condition_map"] = condition_map_path
    if literature_path is not None:
        input_paths["literature"] = literature_path
    if hidden_path is not None:
        input_paths["hidden"] = hidden_path
    if provenance_path is not None:
        input_paths["provenance"] = provenance_path
    if rq55_formal:
        input_paths["retrospective_freeze_manifest"] = (
            dataset_path.parent / "manifest.json"
        )
        input_paths["formal_e4_manifest"] = literature_path.parent / "manifest.json"
    if rq55_pairwise_replication:
        input_paths["pairwise_replication_freeze_manifest"] = (
            dataset_path.parent / "manifest.json"
        )
    if item_selection_path is not None and item_selection_manifest_path is not None:
        input_paths["item_selection"] = item_selection_path
        input_paths["item_selection_manifest"] = item_selection_manifest_path
    _verify_prepare_manifest(
        packet_manifest_path=packet_manifest_path,
        source_paths={
            name: path
            for name, path in input_paths.items()
            if name not in {"hidden", "provenance"}
        },
        packets_path=packets_path,
    )

    output_paths = list(external_output_paths)
    if not output_paths:
        raise R5DataError("at least one external compact output is required")
    compact = _read_compact_outputs(output_paths)
    if set(compact) != set(expected_by_id):
        missing = sorted(set(expected_by_id) - set(compact))
        unknown = sorted(set(compact) - set(expected_by_id))
        raise R5DataError(f"external output coverage mismatch: missing={missing[:5]}, unknown={unknown[:5]}")

    model = normalize_space(requested_model)
    exact_provider_model = normalize_space(provider_model) or model
    canonical: list[dict[str, Any]] = []
    providers: set[str] = set()
    for generation_id in sorted(expected_by_id):
        packet = expected_by_id[generation_id]
        row = compact[generation_id]
        if normalize_space(row["requested_model"]) != model or normalize_space(row["actual_model"]) != model:
            raise R5DataError(f"external output model substitution: {generation_id}")
        if provider_model is not None:
            call = row["call"]
            if (
                normalize_space(call.get("canonical_model")) != model
                or normalize_space(call.get("provider_model")) != exact_provider_model
                or normalize_space(call.get("returned_provider_model"))
                != exact_provider_model
                or call.get("provider_model_alias_used")
                is not (exact_provider_model != model)
            ):
                raise R5DataError(
                    f"external output provider-model mapping mismatch: {generation_id}"
                )
        validated = _validate_response_contract(row["response"])
        provider = normalize_space(row["provider"])
        providers.add(provider)
        canonical.append({
            "generation_id": generation_id,
            "resume_key": packet["resume_key"],
            "dataset_version": packet["dataset_version"],
            "dataset_name": packet["dataset_name"],
            "item_id": packet["item_id"],
            "model": model,
            "condition": packet["condition"],
            "replicate": packet["replicate"],
            "prompt_version": packet["prompt_version"],
            "prompt_sha256": packet["prompt_sha256"],
            "estimated_input_tokens": packet["estimated_input_tokens"],
            "evidence_source_item_id": packet["evidence_source_item_id"],
            "generated_at": row["generated_at"],
            "call": {
                "provider": provider,
                "requested_model": model,
                "actual_model": model,
                "provider_model": exact_provider_model,
                "provider_model_alias_used": exact_provider_model != model,
                "external_generation": True,
                "model_proxy_not_human": True,
                "packet_sha256": packet["packet_sha256"],
                "external_call": row["call"],
            },
            **validated,
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    generations_path = write_jsonl(output_dir / "generations.jsonl", canonical)
    errors_path = write_jsonl(output_dir / "generation_errors.jsonl", [])
    artifacts: dict[str, Path] = {
        **input_paths,
        "packets": packets_path,
        "generations": generations_path,
        "generation_errors": errors_path,
    }
    for index, path in enumerate(output_paths):
        artifacts[f"external_output_{index:02d}"] = path
    if packet_manifest_path is not None:
        artifacts["packet_manifest"] = packet_manifest_path
    manifest = artifact_manifest(
        artifacts,
        version=VERSION,
        dataset_version=dataset_version,
        requested_model=model,
        actual_models=[model],
        provider_model=exact_provider_model,
        provider_model_alias_used=exact_provider_model != model,
        external_providers=sorted(providers),
        conditions=list(normalized_conditions),
        seed=seed,
        replicates=replicates,
        generation_count=len(canonical),
        error_count=0,
        complete=True,
        model_proxy_not_human=True,
        generation_provenance="external_provider_generation",
        packets_rebuilt_and_verified=True,
        exact_packet_coverage=True,
        source_artifact_hashes_recorded=True,
        imported_at=now_iso(),
        rq55_formal=rq55_formal,
        rq55_pairwise_replication=rq55_pairwise_replication,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def rebase_external_generations_for_technical_replacement(
    *,
    old_packets_path: Path,
    new_packets_path: Path,
    external_output_paths: Iterable[Path],
    replacement_manifest_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Retain only byte-equivalent packet outputs after whole-item replacement."""
    _require_file(old_packets_path, "old generation packets")
    _require_file(new_packets_path, "new generation packets")
    _require_file(replacement_manifest_path, "technical replacement manifest")
    replacement_manifest = read_json(replacement_manifest_path)
    if (
        not isinstance(replacement_manifest, dict)
        or replacement_manifest.get("version")
        != "r5-rq55-pairwise-replication-technical-replacement-v1"
        or replacement_manifest.get("effect_statistics_used") is not False
        or replacement_manifest.get("confirmatory_replication_eligible")
        is not True
    ):
        raise R5DataError("technical replacement manifest is ineligible")
    removed_items = {
        normalize_space(item_id)
        for item_id in replacement_manifest.get("removed_item_ids", [])
        if normalize_space(item_id)
    }
    if not removed_items:
        raise R5DataError("technical replacement manifest has no removed items")

    old_packets = _index(
        read_jsonl(old_packets_path), "generation_id", "old generation packets"
    )
    new_packets = _index(
        read_jsonl(new_packets_path), "generation_id", "new generation packets"
    )
    if len(old_packets) != 120 or len(new_packets) != 120:
        raise R5DataError("pairwise replication rebase requires 120 packets")
    old_models = {
        normalize_space(row.get("requested_model"))
        for row in old_packets.values()
    }
    new_models = {
        normalize_space(row.get("requested_model"))
        for row in new_packets.values()
    }
    if len(old_models) != 1 or old_models != new_models:
        raise R5DataError("old/new packet model panels do not match")

    output_paths = list(external_output_paths)
    compact = _read_compact_outputs(output_paths)
    if not set(compact) <= set(old_packets):
        raise R5DataError("external outputs contain IDs absent from old packets")
    shared_ids = set(old_packets) & set(new_packets)
    for generation_id in shared_ids:
        if old_packets[generation_id] != new_packets[generation_id]:
            raise R5DataError(
                f"retained generation packet changed: {generation_id}"
            )
    removed_old_ids = set(old_packets) - set(new_packets)
    if {
        normalize_space(old_packets[generation_id].get("item_id"))
        for generation_id in removed_old_ids
    } != removed_items:
        raise R5DataError(
            "old/new packet difference does not match removed item set"
        )
    unexpected_removed_outputs = {
        generation_id
        for generation_id in set(compact) - set(new_packets)
        if normalize_space(old_packets[generation_id].get("item_id"))
        not in removed_items
    }
    if unexpected_removed_outputs:
        raise R5DataError(
            "rebase would remove outputs outside technical replacement items"
        )

    retained = {
        generation_id: compact[generation_id]
        for generation_id in sorted(set(compact) & set(new_packets))
    }
    missing_new_ids = sorted(set(new_packets) - set(retained))
    missing_new_items = {
        normalize_space(new_packets[generation_id].get("item_id"))
        for generation_id in missing_new_ids
    }
    replacement_items = {
        normalize_space(item_id)
        for item_id in (
            replacement_manifest.get("replacement_map") or {}
        ).values()
        if normalize_space(item_id)
    }
    if missing_new_items != replacement_items:
        raise R5DataError(
            "rebase missing cells are not exactly the replacement items"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    retained_path = write_jsonl(
        output_dir / "retained_external_outputs.jsonl",
        [retained[generation_id] for generation_id in sorted(retained)],
    )
    missing_path = write_jsonl(
        output_dir / "missing_generation_ids.jsonl",
        [
            {
                "generation_id": generation_id,
                "item_id": new_packets[generation_id].get("item_id"),
                "condition": new_packets[generation_id].get("condition"),
                "requested_model": new_packets[generation_id].get(
                    "requested_model"
                ),
            }
            for generation_id in missing_new_ids
        ],
    )
    artifacts: dict[str, Path] = {
        "old_packets": old_packets_path,
        "new_packets": new_packets_path,
        "replacement_manifest": replacement_manifest_path,
        "retained_external_outputs": retained_path,
        "missing_generation_ids": missing_path,
    }
    for index, path in enumerate(output_paths, start=1):
        artifacts[f"external_output_{index:02d}"] = path
    expected_retained = (60 - len(removed_items)) * 2
    expected_missing = len(replacement_items) * 2
    manifest = artifact_manifest(
        artifacts,
        version="r5-rq55-pairwise-generation-rebase-v1",
        requested_model=next(iter(new_models)),
        old_packet_count=len(old_packets),
        new_packet_count=len(new_packets),
        removed_item_ids=sorted(removed_items),
        replacement_item_ids=sorted(replacement_items),
        retained_output_count=len(retained),
        missing_output_count=len(missing_new_ids),
        expected_retained_output_count=expected_retained,
        expected_missing_output_count=expected_missing,
        packet_objects_identical_for_retained_ids=True,
        effect_statistics_used=False,
        resume_eligible=(
            len(retained) == expected_retained
            and len(missing_new_ids) == expected_missing
        ),
    )
    if manifest["resume_eligible"] is not True:
        raise R5DataError("rebased generation output coverage is incomplete")
    write_json(output_dir / "manifest.json", manifest)
    return manifest


# Explicit aliases keep the public API discoverable beside other R5 helpers.
prepare_r5_external_generation_packets = prepare_external_generation_packets
import_r5_external_generations = import_external_generations
