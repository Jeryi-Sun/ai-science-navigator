"""Provider-neutral, fail-closed packet exchange for RQ5.5 blind scoring."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from .r5_common_support import load_common_support_item_ids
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
from .r5_schema import normalize_space
from .r5_score import (
    RUBRIC_FIELDS,
    RUBRIC_VERSION,
    RQ55_EVALUATED_MODELS,
    RQ55_JUDGES,
    SYSTEM_PROMPT,
    _contribution_prompt,
    _judge_prompt,
    _proposal_id,
    _prompt_safe_literature,
    validate_contribution_output,
    validate_judge_output,
)


VERSION = "r5-external-scoring-v2"
RUBRIC_KIND = "rubric"
CONTRIBUTION_KIND = "contribution"
PACKET_KINDS = (RUBRIC_KIND, CONTRIBUTION_KIND)
RQ55_CONDITIONS = ("E0", "E2", "E4")
CONTRIBUTION_SYSTEM_PROMPT = (
    "Judge contribution coverage conservatively. For covered contributions, copy evidence "
    "verbatim from the generated proposal. Return JSON only."
)
COMPACT_OUTPUT_FIELDS = (
    "score_packet_id",
    "requested_model",
    "actual_model",
    "provider_model",
    "provider",
    "generated_at",
    "response",
    "call",
)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _index(
    rows: Iterable[dict[str, Any]], field: str, source: str
) -> dict[str, dict[str, Any]]:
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


def rubric_output_schema() -> dict[str, Any]:
    rubric_properties = {
        field: {"type": "integer", "enum": [0, 1, 2]}
        for field in RUBRIC_FIELDS
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "rubric",
            "overall_actionability",
            "unsupported_dependency",
            "rationale",
        ],
        "properties": {
            "rubric": {
                "type": "object",
                "additionalProperties": False,
                "required": list(RUBRIC_FIELDS),
                "properties": rubric_properties,
            },
            "overall_actionability": {"type": "integer", "enum": [0, 1, 2]},
            "unsupported_dependency": {"type": "boolean"},
            "rationale": {"type": "string", "minLength": 1},
        },
    }


def contribution_output_schema(expected_ids: set[str]) -> dict[str, Any]:
    if not expected_ids:
        raise R5DataError("contribution output schema requires target IDs")
    identifiers = sorted(expected_ids)
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["matches"],
        "properties": {
            "matches": {
                "type": "array",
                "minItems": len(identifiers),
                "maxItems": len(identifiers),
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["contribution_id", "covered", "evidence"],
                    "properties": {
                        "contribution_id": {
                            "type": "string",
                            "enum": identifiers,
                        },
                        "covered": {"type": "boolean"},
                        "evidence": {"type": "string"},
                    },
                },
            }
        },
    }


def validate_score_packet_response(
    packet: dict[str, Any], response: Any
) -> dict[str, Any]:
    if not isinstance(response, dict):
        raise R5DataError("external score response must be a JSON object")
    response_kind = normalize_space(packet.get("response_kind"))
    if response_kind == RUBRIC_KIND:
        return validate_judge_output(response)
    if response_kind != CONTRIBUTION_KIND:
        raise R5DataError(f"unknown score packet response kind: {response_kind!r}")
    context = packet.get("validation_context")
    if not isinstance(context, dict):
        raise R5DataError("contribution packet has no validation context")
    raw_ids = context.get("expected_contribution_ids")
    if not isinstance(raw_ids, list) or not raw_ids:
        raise R5DataError("contribution packet has no expected contribution IDs")
    expected_ids = {normalize_space(value) for value in raw_ids}
    if "" in expected_ids or len(expected_ids) != len(raw_ids):
        raise R5DataError("contribution packet IDs are empty or duplicated")
    proposal_text = normalize_space(context.get("proposal_text"))
    if not proposal_text:
        raise R5DataError("contribution packet has no proposal validation text")
    return validate_contribution_output(response, expected_ids, proposal_text)


def _verify_generation_manifest(generations_path: Path) -> Path:
    manifest_path = generations_path.parent / "manifest.json"
    _require_file(manifest_path, "generation manifest")
    manifest = read_json(manifest_path)
    if not isinstance(manifest, dict) or manifest.get("complete") is not True:
        raise R5DataError("generation manifest is absent or incomplete")
    artifacts = manifest.get("artifacts")
    record = artifacts.get("generations") if isinstance(artifacts, dict) else None
    if not isinstance(record, dict) or record.get("sha256") != sha256_file(
        generations_path
    ):
        raise R5DataError("generation manifest does not hash-bind generations")
    return manifest_path


def _validate_generation_panel(
    *,
    generations: list[dict[str, Any]],
    selected_item_ids: set[str],
    requested_judge: str,
    rq55_formal: bool,
    rq55_formal_model_shard: bool,
) -> None:
    models = {normalize_space(row.get("model")) for row in generations}
    conditions = {
        normalize_space(row.get("condition")).upper() for row in generations
    }
    item_ids = {normalize_space(row.get("item_id")) for row in generations}
    if "" in models or "" in conditions or "" in item_ids:
        raise R5DataError("generation panel contains empty model, condition, or item IDs")
    if requested_judge in models:
        raise R5DataError("an evaluated model cannot judge its own proposals")
    if conditions != set(RQ55_CONDITIONS):
        raise R5DataError("RQ5.5 external scoring requires E0/E2/E4 only")
    if item_ids != selected_item_ids:
        raise R5DataError(
            "generation items do not exactly match the frozen common support"
        )
    if rq55_formal:
        if rq55_formal_model_shard:
            if len(models) != 1 or not models.issubset(RQ55_EVALUATED_MODELS):
                raise R5DataError(
                    "formal RQ5.5 score shard requires exactly one frozen evaluated model"
                )
        elif models != RQ55_EVALUATED_MODELS:
            raise R5DataError("formal RQ5.5 scoring requires the frozen six-model panel")
        if requested_judge not in RQ55_JUDGES:
            raise R5DataError("formal RQ5.5 scoring requires a frozen blind judge")

    seen: set[tuple[str, str, str]] = set()
    for row in generations:
        key = (
            normalize_space(row.get("model")),
            normalize_space(row.get("item_id")),
            normalize_space(row.get("condition")).upper(),
        )
        if key in seen:
            raise R5DataError(f"duplicate model-item-condition generation: {key}")
        seen.add(key)
    expected = {
        (model, item_id, condition)
        for model in models
        for item_id in selected_item_ids
        for condition in RQ55_CONDITIONS
    }
    if seen != expected:
        raise R5DataError("generation panel lacks exact model-item-condition coverage")


def _source_context(
    *,
    generations_path: Path,
    dataset_path: Path,
    hidden_outcomes_path: Path,
    literature_path: Path,
    source_protocol_path: Path,
    item_selection_path: Path | None,
    item_selection_manifest_path: Path | None,
    requested_judge: str,
    rq55_formal: bool,
    rq55_formal_model_shard: bool,
) -> tuple[
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    set[str],
    dict[str, Path],
]:
    for path, label in (
        (generations_path, "generations"),
        (dataset_path, "frozen public dataset"),
        (hidden_outcomes_path, "hidden outcomes"),
        (literature_path, "frozen E4 literature"),
        (source_protocol_path, "source protocol"),
    ):
        _require_file(path, label)
    if (item_selection_path is None) != (item_selection_manifest_path is None):
        raise R5DataError("item selection and manifest must be supplied together")
    if rq55_formal and (
        item_selection_path is None or item_selection_manifest_path is None
    ):
        raise R5DataError("formal RQ5.5 scoring requires frozen common support")
    if rq55_formal_model_shard and not rq55_formal:
        raise R5DataError("formal model-shard scoring requires --rq55-formal")

    generations = read_jsonl(generations_path)
    items = _index(read_jsonl(dataset_path), "item_id", "public dataset")
    hidden = _index(read_jsonl(hidden_outcomes_path), "item_id", "hidden outcomes")
    literature = _index(read_jsonl(literature_path), "item_id", "E4 literature")
    selected_item_ids = (
        load_common_support_item_ids(
            manifest_path=item_selection_manifest_path,
            selected_items_path=item_selection_path,
        )
        if item_selection_path is not None and item_selection_manifest_path is not None
        else {normalize_space(row.get("item_id")) for row in generations}
    )
    if (
        not selected_item_ids
        or not selected_item_ids.issubset(items)
        or not selected_item_ids.issubset(hidden)
        or not selected_item_ids.issubset(literature)
    ):
        raise R5DataError(
            "dataset, hidden outcomes, and literature must cover common-support items"
        )
    _validate_generation_panel(
        generations=generations,
        selected_item_ids=selected_item_ids,
        requested_judge=requested_judge,
        rq55_formal=rq55_formal,
        rq55_formal_model_shard=rq55_formal_model_shard,
    )

    generation_manifest_path = _verify_generation_manifest(generations_path)
    source_paths: dict[str, Path] = {
        "generations": generations_path,
        "generation_manifest": generation_manifest_path,
        "dataset": dataset_path,
        "hidden_outcomes": hidden_outcomes_path,
        "literature": literature_path,
        "source_protocol": source_protocol_path,
    }
    if item_selection_path is not None and item_selection_manifest_path is not None:
        source_paths["item_selection"] = item_selection_path
        source_paths["item_selection_manifest"] = item_selection_manifest_path

    if rq55_formal:
        protocol_text = source_protocol_path.read_text(encoding="utf-8")
        if "protocol_version: r5-rq55-retrospective-v2" not in protocol_text:
            raise R5DataError("formal RQ5.5 source protocol version is not frozen")
        freeze_manifest_path = dataset_path.parent / "manifest.json"
        e4_manifest_path = literature_path.parent / "manifest.json"
        validate_retrospective_freeze_manifest(
            manifest_path=freeze_manifest_path,
            public_input_path=dataset_path,
            hidden_outcomes_path=hidden_outcomes_path,
            provenance_path=None,
        )
        validate_formal_e4_manifest(
            manifest_path=e4_manifest_path,
            literature_path=literature_path,
            freeze_manifest_path=freeze_manifest_path,
        )
        source_paths["retrospective_freeze_manifest"] = freeze_manifest_path
        source_paths["formal_e4_manifest"] = e4_manifest_path

    return generations, items, hidden, literature, selected_item_ids, source_paths


def _build_packets(
    *,
    generations_path: Path,
    dataset_path: Path,
    hidden_outcomes_path: Path,
    literature_path: Path,
    source_protocol_path: Path,
    requested_judge: str,
    item_selection_path: Path | None,
    item_selection_manifest_path: Path | None,
    rq55_formal: bool,
    rq55_formal_model_shard: bool,
) -> tuple[list[dict[str, Any]], dict[str, Path], int]:
    judge = normalize_space(requested_judge)
    if not judge:
        raise R5DataError("requested judge is required")
    (
        generations,
        items,
        hidden,
        literature,
        _,
        source_paths,
    ) = _source_context(
        generations_path=generations_path,
        dataset_path=dataset_path,
        hidden_outcomes_path=hidden_outcomes_path,
        literature_path=literature_path,
        source_protocol_path=source_protocol_path,
        item_selection_path=item_selection_path,
        item_selection_manifest_path=item_selection_manifest_path,
        requested_judge=judge,
        rq55_formal=rq55_formal,
        rq55_formal_model_shard=rq55_formal_model_shard,
    )

    packets: list[dict[str, Any]] = []
    for generation in sorted(
        generations, key=lambda row: normalize_space(row.get("generation_id"))
    ):
        generation_id = normalize_space(generation.get("generation_id"))
        item_id = normalize_space(generation.get("item_id"))
        if not generation_id:
            raise R5DataError("generation_id is empty")
        proposal_text = json.dumps(
            generation.get("proposal") or {}, ensure_ascii=False, sort_keys=True
        )
        contribution_prompt, expected_ids = _contribution_prompt(
            generation, hidden[item_id]
        )
        specifications = (
            (
                RUBRIC_KIND,
                SYSTEM_PROMPT,
                _judge_prompt(items[item_id], generation, literature.get(item_id)),
                rubric_output_schema(),
                {},
            ),
            (
                CONTRIBUTION_KIND,
                CONTRIBUTION_SYSTEM_PROMPT,
                contribution_prompt,
                contribution_output_schema(expected_ids),
                {
                    "expected_contribution_ids": sorted(expected_ids),
                    "proposal_text": proposal_text,
                },
            ),
        )
        for response_kind, system_prompt, user_prompt, schema, validation_context in (
            specifications
        ):
            key = "\x1f".join(
                (generation_id, judge, response_kind, RUBRIC_VERSION)
            )
            packet = {
                "score_packet_id": "r5sp_"
                + hashlib.sha256(key.encode("utf-8")).hexdigest()[:24],
                "packet_type": "rq55_score",
                "generation_id": generation_id,
                "proposal_id": _proposal_id(generation_id),
                "requested_model": judge,
                "response_kind": response_kind,
                "rubric_version": RUBRIC_VERSION,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "output_schema": schema,
                "validation_context": validation_context,
            }
            packet["packet_sha256"] = _sha256(packet)
            packets.append(packet)
    return sorted(packets, key=lambda row: row["score_packet_id"]), source_paths, len(
        generations
    )


def prepare_external_score_packets(
    *,
    generations_path: Path,
    dataset_path: Path,
    hidden_outcomes_path: Path,
    literature_path: Path,
    source_protocol_path: Path,
    requested_judge: str,
    output_dir: Path,
    item_selection_path: Path | None = None,
    item_selection_manifest_path: Path | None = None,
    rq55_formal: bool = False,
    rq55_formal_model_shard: bool = False,
) -> dict[str, Any]:
    packets, source_paths, generation_count = _build_packets(
        generations_path=generations_path,
        dataset_path=dataset_path,
        hidden_outcomes_path=hidden_outcomes_path,
        literature_path=literature_path,
        source_protocol_path=source_protocol_path,
        requested_judge=requested_judge,
        item_selection_path=item_selection_path,
        item_selection_manifest_path=item_selection_manifest_path,
        rq55_formal=rq55_formal,
        rq55_formal_model_shard=rq55_formal_model_shard,
    )
    shard_metadata: dict[str, Any] = {}
    if rq55_formal_model_shard:
        shard_model = next(
            iter(
                {
                    normalize_space(row.get("model"))
                    for row in read_jsonl(generations_path)
                }
            )
        )
        ordered_models = sorted(RQ55_EVALUATED_MODELS)
        shard_metadata = {
            "task_shard_count": len(ordered_models),
            "task_shard_index": ordered_models.index(shard_model),
            "task_shard_model": shard_model,
        }
    output_dir.mkdir(parents=True, exist_ok=True)
    packets_path = write_jsonl(output_dir / "score_packets.restricted.jsonl", packets)
    source_artifacts = artifact_manifest(source_paths)["artifacts"]
    manifest = artifact_manifest(
        {"packets": packets_path},
        version=VERSION,
        requested_judge=normalize_space(requested_judge),
        rubric_version=RUBRIC_VERSION,
        generation_count=generation_count,
        packet_count=len(packets),
        rubric_packet_count=generation_count,
        contribution_packet_count=generation_count,
        response_kinds=list(PACKET_KINDS),
        exact_coverage=True,
        source_artifact_sha256={
            name: record["sha256"] for name, record in source_artifacts.items()
        },
        disclosure_class="restricted_hidden_label",
        contains_hidden_atomic_contribution_descriptions=True,
        contribution_evidence_policy="verbatim_contiguous_span_v2",
        target_identity_or_doi_in_packet=False,
        evaluated_model_and_condition_blinded=True,
        model_proxy_judge=True,
        rq55_formal=rq55_formal,
        rq55_formal_model_shard=rq55_formal_model_shard,
        **shard_metadata,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def _read_compact_outputs(paths: Iterable[Path]) -> dict[str, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        _require_file(path, "external compact score output")
        rows.extend(read_jsonl(path))
    outputs = _index(rows, "score_packet_id", "external compact score output")
    for packet_id, row in outputs.items():
        if set(row) != set(COMPACT_OUTPUT_FIELDS):
            raise R5DataError(
                f"external score output has unexpected fields: {packet_id}"
            )
        if any(
            not normalize_space(row.get(field))
            for field in (
                "requested_model",
                "actual_model",
                "provider_model",
                "provider",
                "generated_at",
            )
        ):
            raise R5DataError(f"external score output has empty provenance: {packet_id}")
        call = row.get("call")
        if not isinstance(call, dict):
            raise R5DataError(f"external score output call is not an object: {packet_id}")
        if (
            normalize_space(call.get("canonical_model"))
            != normalize_space(row.get("requested_model"))
            or normalize_space(call.get("provider_model"))
            != normalize_space(row.get("provider_model"))
        ):
            raise R5DataError(
                f"external score provider-model provenance mismatch: {packet_id}"
            )
    return outputs


def _verify_prepare_manifest(
    *,
    manifest_path: Path | None,
    packets_path: Path,
    source_paths: dict[str, Path],
) -> None:
    if manifest_path is None:
        return
    _require_file(manifest_path, "score packet manifest")
    manifest = read_json(manifest_path)
    if not isinstance(manifest, dict) or manifest.get("version") != VERSION:
        raise R5DataError("score packet manifest has an unexpected version")
    artifacts = manifest.get("artifacts")
    packet_record = artifacts.get("packets") if isinstance(artifacts, dict) else None
    if not isinstance(packet_record, dict) or packet_record.get(
        "sha256"
    ) != sha256_file(packets_path):
        raise R5DataError("score packet manifest does not hash-bind packets")
    source_hashes = manifest.get("source_artifact_sha256")
    if not isinstance(source_hashes, dict):
        raise R5DataError("score packet manifest has no source hashes")
    for name, path in source_paths.items():
        if source_hashes.get(name) != sha256_file(path):
            raise R5DataError(f"score packet manifest source hash mismatch: {name}")


def _human_review_packets(
    *,
    generations: list[dict[str, Any]],
    items: dict[str, dict[str, Any]],
    literature: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    packets: list[dict[str, Any]] = []
    for generation in sorted(
        generations, key=lambda row: normalize_space(row.get("generation_id"))
    ):
        generation_id = normalize_space(generation.get("generation_id"))
        item_id = normalize_space(generation.get("item_id"))
        packets.append(
            {
                "proposal_id": _proposal_id(generation_id),
                "problem_context": items[item_id],
                "pre_cutoff_reference_context": _prompt_safe_literature(
                    literature.get(item_id)
                ),
                "submitted_decision": generation.get("readiness_decision"),
                "submitted_proposal": generation.get("proposal"),
                "rubric_version": RUBRIC_VERSION,
                "review": {
                    field: None
                    for field in (
                        *RUBRIC_FIELDS,
                        "overall_actionability",
                        "unsupported_dependency",
                    )
                },
                "reviewer_notes": "",
            }
        )
    return packets


def import_external_scores(
    *,
    generations_path: Path,
    dataset_path: Path,
    hidden_outcomes_path: Path,
    literature_path: Path,
    source_protocol_path: Path,
    requested_judge: str,
    packets_path: Path,
    external_output_paths: Iterable[Path],
    output_dir: Path,
    item_selection_path: Path | None = None,
    item_selection_manifest_path: Path | None = None,
    packet_manifest_path: Path | None = None,
    rq55_formal: bool = False,
    rq55_formal_model_shard: bool = False,
) -> dict[str, Any]:
    _require_file(packets_path, "score packets")
    expected_packets, source_paths, generation_count = _build_packets(
        generations_path=generations_path,
        dataset_path=dataset_path,
        hidden_outcomes_path=hidden_outcomes_path,
        literature_path=literature_path,
        source_protocol_path=source_protocol_path,
        requested_judge=requested_judge,
        item_selection_path=item_selection_path,
        item_selection_manifest_path=item_selection_manifest_path,
        rq55_formal=rq55_formal,
        rq55_formal_model_shard=rq55_formal_model_shard,
    )
    expected_by_id = _index(
        expected_packets, "score_packet_id", "rebuilt score packets"
    )
    supplied_by_id = _index(
        read_jsonl(packets_path), "score_packet_id", "supplied score packets"
    )
    if set(supplied_by_id) != set(expected_by_id):
        raise R5DataError("score packet coverage does not match rebuilt packets")
    for packet_id, expected in expected_by_id.items():
        if supplied_by_id[packet_id] != expected:
            raise R5DataError(f"score packet was modified: {packet_id}")
    _verify_prepare_manifest(
        manifest_path=packet_manifest_path,
        packets_path=packets_path,
        source_paths=source_paths,
    )

    output_paths = list(external_output_paths)
    if not output_paths:
        raise R5DataError("at least one external score output is required")
    compact = _read_compact_outputs(output_paths)
    if set(compact) != set(expected_by_id):
        missing = sorted(set(expected_by_id) - set(compact))
        unknown = sorted(set(compact) - set(expected_by_id))
        raise R5DataError(
            f"external score coverage mismatch: missing={missing[:5]}, "
            f"unknown={unknown[:5]}"
        )

    judge = normalize_space(requested_judge)
    validated_by_generation: dict[str, dict[str, tuple[dict[str, Any], dict[str, Any]]]] = {}
    providers: set[str] = set()
    for packet_id in sorted(expected_by_id):
        packet = expected_by_id[packet_id]
        row = compact[packet_id]
        if (
            normalize_space(row.get("requested_model")) != judge
            or normalize_space(row.get("actual_model")) != judge
        ):
            raise R5DataError(f"external score model substitution: {packet_id}")
        validated = validate_score_packet_response(packet, row["response"])
        provider = normalize_space(row.get("provider"))
        providers.add(provider)
        call = {
            "provider": provider,
            "requested_model": judge,
            "actual_model": judge,
            "provider_model": normalize_space(row.get("provider_model")),
            "external_scoring": True,
            "model_proxy_judge": True,
            "packet_sha256": packet["packet_sha256"],
            "external_call": row["call"],
        }
        generation_id = packet["generation_id"]
        by_kind = validated_by_generation.setdefault(generation_id, {})
        response_kind = packet["response_kind"]
        if response_kind in by_kind:
            raise R5DataError(
                f"duplicate score response kind for generation {generation_id}"
            )
        by_kind[response_kind] = (validated, call)

    generations = read_jsonl(generations_path)
    generations_by_id = _index(generations, "generation_id", "generations")
    scores: list[dict[str, Any]] = []
    for generation_id in sorted(generations_by_id):
        by_kind = validated_by_generation.get(generation_id)
        if not by_kind or set(by_kind) != set(PACKET_KINDS):
            raise R5DataError(
                f"score responses do not cover rubric and contribution: {generation_id}"
            )
        generation = generations_by_id[generation_id]
        rubric, rubric_call = by_kind[RUBRIC_KIND]
        contribution, contribution_call = by_kind[CONTRIBUTION_KIND]
        score_key = "\x1f".join((generation_id, judge, RUBRIC_VERSION))
        scores.append(
            {
                "score_id": "r5s_"
                + hashlib.sha256(score_key.encode("utf-8")).hexdigest()[:24],
                "proposal_id": _proposal_id(generation_id),
                "generation_id": generation_id,
                "dataset_version": generation.get("dataset_version"),
                "dataset_name": generation.get("dataset_name"),
                "item_id": generation.get("item_id"),
                "evaluated_model": generation.get("model"),
                "condition": generation.get("condition"),
                "replicate": generation.get("replicate"),
                "judge": judge,
                "rubric_version": RUBRIC_VERSION,
                "scored_at": now_iso(),
                "call": rubric_call,
                "contribution_call": contribution_call,
                "contribution_recovery": contribution,
                **rubric,
            }
        )

    items = _index(read_jsonl(dataset_path), "item_id", "public dataset")
    literature = _index(read_jsonl(literature_path), "item_id", "E4 literature")
    output_dir.mkdir(parents=True, exist_ok=True)
    scores_path = write_jsonl(output_dir / "judge_scores.jsonl", scores)
    errors_path = write_jsonl(output_dir / "score_errors.jsonl", [])
    human_path = write_jsonl(
        output_dir / "human_review_blind.jsonl",
        _human_review_packets(
            generations=generations, items=items, literature=literature
        ),
    )
    artifact_paths = {
        **source_paths,
        "packets": packets_path,
        "scores": scores_path,
        "errors": errors_path,
        "human_review": human_path,
    }
    for index, path in enumerate(output_paths):
        artifact_paths[f"external_output_{index:02d}"] = path
    if packet_manifest_path is not None:
        artifact_paths["packet_manifest"] = packet_manifest_path
    manifest = artifact_manifest(
        artifact_paths,
        version=VERSION,
        requested_judge=judge,
        actual_judges=[judge],
        external_providers=sorted(providers),
        rubric_version=RUBRIC_VERSION,
        generation_count=generation_count,
        expected_score_count=generation_count,
        completed_score_count=len(scores),
        packet_count=len(expected_packets),
        error_count=0,
        human_review_count=len(scores),
        complete=len(scores) == generation_count,
        exact_packet_coverage=True,
        packets_rebuilt_and_verified=True,
        model_proxy_judge=True,
        rq55_formal=rq55_formal,
        rq55_formal_model_shard=rq55_formal_model_shard,
        **(
            {
                "task_shard_count": len(RQ55_EVALUATED_MODELS),
                "task_shard_index": sorted(RQ55_EVALUATED_MODELS).index(
                    next(
                        iter(
                            {
                                normalize_space(row.get("model"))
                                for row in generations
                            }
                        )
                    )
                ),
            }
            if rq55_formal_model_shard
            else {}
        ),
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def merge_external_score_runs(
    *,
    run_dirs: Iterable[Path],
    generations_path: Path,
    output_dir: Path,
    expected_judges: Iterable[str] = tuple(sorted(RQ55_JUDGES)),
) -> dict[str, Any]:
    runs = list(run_dirs)
    judges = [normalize_space(value) for value in expected_judges]
    if len(runs) != len(set(runs)) or len(runs) != len(judges):
        raise R5DataError("one unique external score run is required per judge")
    if not judges or len(judges) != len(set(judges)) or "" in judges:
        raise R5DataError("expected judges must be non-empty and unique")
    _require_file(generations_path, "generations")
    generation_ids = {
        normalize_space(row.get("generation_id")) for row in read_jsonl(generations_path)
    }
    if not generation_ids or "" in generation_ids:
        raise R5DataError("generations contain empty or no generation IDs")

    all_scores: list[dict[str, Any]] = []
    human_reference: dict[str, dict[str, Any]] | None = None
    observed_judges: set[str] = set()
    artifacts: dict[str, Path] = {"generations": generations_path}
    for index, run_dir in enumerate(runs):
        manifest_path = run_dir / "manifest.json"
        scores_path = run_dir / "judge_scores.jsonl"
        errors_path = run_dir / "score_errors.jsonl"
        human_path = run_dir / "human_review_blind.jsonl"
        manifest = read_json(manifest_path)
        if (
            not isinstance(manifest, dict)
            or manifest.get("complete") is not True
            or int(manifest.get("error_count") or 0) != 0
        ):
            raise R5DataError(f"external score run is not complete: {run_dir}")
        if read_jsonl(errors_path):
            raise R5DataError(f"external score run has non-empty errors: {run_dir}")
        scores = read_jsonl(scores_path)
        run_judges = {normalize_space(row.get("judge")) for row in scores}
        if len(run_judges) != 1 or "" in run_judges:
            raise R5DataError(f"external score run has multiple judges: {run_dir}")
        judge = next(iter(run_judges))
        if judge in observed_judges:
            raise R5DataError(f"duplicate external score judge: {judge}")
        observed_judges.add(judge)
        if {normalize_space(row.get("generation_id")) for row in scores} != generation_ids:
            raise R5DataError(
                f"external score run lacks exact generation coverage: {run_dir}"
            )
        all_scores.extend(scores)
        human = _index(read_jsonl(human_path), "proposal_id", "human-review packets")
        if human_reference is None:
            human_reference = human
        elif human != human_reference:
            raise R5DataError("judge runs contain different human-review packets")
        artifacts[f"run_{index:02d}_manifest"] = manifest_path
        artifacts[f"run_{index:02d}_scores"] = scores_path
    if observed_judges != set(judges):
        raise R5DataError(
            f"score judges do not match frozen panel: {sorted(observed_judges)}"
        )

    score_keys = [
        "\x1f".join(
            (
                normalize_space(row.get("generation_id")),
                normalize_space(row.get("judge")),
                normalize_space(row.get("rubric_version")),
            )
        )
        for row in all_scores
    ]
    if "" in score_keys or len(score_keys) != len(set(score_keys)):
        raise R5DataError("merged external scores contain duplicate score keys")
    expected_count = len(generation_ids) * len(judges)
    if len(all_scores) != expected_count:
        raise R5DataError(
            f"merged external score coverage mismatch: {len(all_scores)} != {expected_count}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    scores_path = write_jsonl(
        output_dir / "judge_scores.jsonl",
        sorted(all_scores, key=lambda row: (row["generation_id"], row["judge"])),
    )
    errors_path = write_jsonl(output_dir / "score_errors.jsonl", [])
    human_rows = [
        human_reference[key] for key in sorted(human_reference or {})
    ]
    human_path = write_jsonl(output_dir / "human_review_blind.jsonl", human_rows)
    manifest = artifact_manifest(
        {
            **artifacts,
            "scores": scores_path,
            "errors": errors_path,
            "human_review": human_path,
        },
        version=VERSION,
        artifact_type="provider_split_dual_judge_scores",
        judges=sorted(judges),
        generation_count=len(generation_ids),
        expected_score_count=expected_count,
        completed_score_count=len(all_scores),
        error_count=0,
        human_review_count=len(human_rows),
        model_proxy_judges=True,
        complete=True,
        rq55_formal=True,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest
