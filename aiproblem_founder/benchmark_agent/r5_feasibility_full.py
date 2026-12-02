"""Full pooled RQ5.5 prompt-v2 and feasibility-v3 experiment.

The module keeps source-set provenance for audit but treats all selected items as one
analysis pool. Dual-judge disagreements are resolved by an independent blind model
adjudicator; no model-proxy decision is represented as human review.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

from .r5_evidence_feasibility_v3 import (
    AXES,
    CRITICAL_BLOCKERS,
    EVIDENCE_USE_ERRORS,
    JUDGES,
    PACKET_TYPE,
    PROMPT_VERSION,
    RUBRIC_TEXT,
    SYSTEM_PROMPT,
    feasibility_user_prompt,
    import_feasibility_outputs,
    prepare_feasibility_packets,
)
from .r5_executability_v2 import (
    PROPOSAL_EVIDENCE_FIELDS,
    _canonical_json,
    _categorical_kappa,
    _evidence_context,
    _proposal_payload,
    _sha256,
)
from .r5_generate import proposal_output_schema, validate_proposal_output
from .r5_io import (
    R5DataError,
    artifact_manifest,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from .r5_pairwise import pairwise_output_schema, validate_pairwise_response
from .r5_prompt_ablation import (
    CONDITIONS,
    PLACEHOLDER_RE,
    PLANNING_MODELS,
    V2_SYSTEM_PROMPT,
    build_prompt_v2,
)
from .r5_schema import normalize_space, normalize_text
from .r5_stats import hierarchical_model_item_bootstrap_ci


VERSION = "r5-rq55-feasibility-full120-v1"
GENERATION_VERSION = "r5-rq55-prompt-v2-full120-v1"
# Frozen before the provider route changed from reviewer CLI to the configured service. Keep this
# protocol identifier stable so completed packet hashes remain reproducible.
ADJUDICATION_VERSION = "r5-rq55-feasibility-v3-external-adjudication-v1"
ADJUDICATOR = "X04"
CURRENT_ITEM_COUNT = 60
REPLICATION_ITEM_COUNT = 60
FULL_ITEM_COUNT = CURRENT_ITEM_COUNT + REPLICATION_ITEM_COUNT
SOURCE_SETS = ("current_selected60", "replication60")


def _index(
    rows: Iterable[dict[str, Any]], field: str, source: str
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = normalize_space(row.get(field))
        if not key or key in result:
            raise R5DataError(f"{source}: missing or duplicate {field}: {key!r}")
        result[key] = row
    return result


def _placeholder_fields(proposal: dict[str, Any]) -> list[str]:
    result: list[str] = []
    for field, value in proposal.items():
        values = value if isinstance(value, list) else [value]
        if any(PLACEHOLDER_RE.search(str(current)) for current in values):
            result.append(field)
    return sorted(result)


def freeze_unified_dataset(
    *,
    current_public_path: Path,
    current_selection_path: Path,
    replication_public_path: Path,
    output_dir: Path,
    expected_current_count: int = CURRENT_ITEM_COUNT,
    expected_replication_count: int = REPLICATION_ITEM_COUNT,
) -> dict[str, Path]:
    """Freeze the selected current rows and replication rows as one analysis pool."""
    current = _index(read_jsonl(current_public_path), "item_id", "current public")
    selection_rows = read_jsonl(current_selection_path)
    selected_ids: list[str] = []
    for row in selection_rows:
        item_id = normalize_space(row.get("item_id"))
        if row.get("included") is not True or not item_id:
            raise R5DataError("current selection must contain included=true item IDs")
        selected_ids.append(item_id)
    if len(selected_ids) != len(set(selected_ids)):
        raise R5DataError("current selection contains duplicate item IDs")
    if len(selected_ids) != expected_current_count:
        raise R5DataError(
            f"current selection requires {expected_current_count} rows, got {len(selected_ids)}"
        )
    missing = sorted(set(selected_ids) - set(current))
    if missing:
        raise R5DataError(f"current selection IDs absent from public input: {missing}")

    replication_rows = read_jsonl(replication_public_path)
    replication = _index(replication_rows, "item_id", "replication public")
    if len(replication) != expected_replication_count:
        raise R5DataError(
            "replication public input requires "
            f"{expected_replication_count} rows, got {len(replication)}"
        )

    pooled: list[dict[str, Any]] = []
    for item_id in selected_ids:
        pooled.append({**current[item_id], "source_set_provenance": SOURCE_SETS[0]})
    for item_id in sorted(replication):
        pooled.append(
            {**replication[item_id], "source_set_provenance": SOURCE_SETS[1]}
        )
    expected_total = expected_current_count + expected_replication_count
    if len(pooled) != expected_total:
        raise R5DataError("unified pool size mismatch")
    ids = [normalize_space(row.get("item_id")) for row in pooled]
    if len(ids) != len(set(ids)):
        raise R5DataError("unified pool contains duplicate item IDs")
    questions = [normalize_text(row.get("research_question")) for row in pooled]
    if any(not question for question in questions):
        raise R5DataError("unified pool contains an empty research question")
    duplicates = sorted(
        question for question, count in Counter(questions).items() if count > 1
    )
    if duplicates:
        raise R5DataError(
            f"unified pool contains {len(duplicates)} normalized duplicate question(s)"
        )

    pooled_path = write_jsonl(
        output_dir / "unified_public_input.jsonl",
        sorted(pooled, key=lambda row: normalize_space(row.get("item_id"))),
    )
    manifest_path = output_dir / "manifest.json"
    write_json(
        manifest_path,
        artifact_manifest(
            {
                "current_public": current_public_path,
                "current_selection": current_selection_path,
                "replication_public": replication_public_path,
                "unified_public_input": pooled_path,
            },
            version=VERSION,
            status="unified_pool_frozen",
            item_count=len(pooled),
            source_item_counts=dict(Counter(row["source_set_provenance"] for row in pooled)),
            analysis_pooling="single_unified_pool",
            source_set_not_an_analysis_stratum=True,
            holdout_distinction_used=False,
            normalized_duplicate_question_count=0,
        ),
    )
    return {"public_input": pooled_path, "manifest": manifest_path}


def prepare_full_generation_packets(
    *,
    dataset_path: Path,
    output_dir: Path,
    models: Iterable[str] = PLANNING_MODELS,
    expected_item_count: int = FULL_ITEM_COUNT,
) -> dict[str, Any]:
    rows = read_jsonl(dataset_path)
    items = _index(rows, "item_id", "unified public input")
    if len(items) != expected_item_count:
        raise R5DataError(
            f"full generation requires {expected_item_count} items, got {len(items)}"
        )
    model_list = tuple(normalize_space(model) for model in models)
    if not model_list or "" in model_list or len(model_list) != len(set(model_list)):
        raise R5DataError("invalid full-generation model panel")

    packet_paths: dict[str, Path] = {}
    total = 0
    for model in model_list:
        packets: list[dict[str, Any]] = []
        for item_id, item in sorted(items.items()):
            for condition in CONDITIONS:
                key = (
                    f"{GENERATION_VERSION}\x1f{item_id}\x1f{model}\x1f"
                    f"{PROMPT_VERSION}\x1f{condition}"
                )
                packet = {
                    "generation_id": "r5fullg_"
                    + hashlib.sha256(key.encode("utf-8")).hexdigest()[:24],
                    "requested_model": model,
                    "item_id": item_id,
                    "broad_domain": item.get("broad_domain"),
                    "condition": condition,
                    "prompt_version": PROMPT_VERSION,
                    "system_prompt": V2_SYSTEM_PROMPT,
                    "user_prompt": build_prompt_v2(item, condition),
                }
                packet["packet_sha256"] = _sha256(packet)
                packets.append(packet)
        path = write_jsonl(
            output_dir / "generation_packets" / model / "packets.jsonl",
            sorted(packets, key=lambda row: row["generation_id"]),
        )
        write_json(path.with_name("proposal_output_schema.json"), proposal_output_schema())
        packet_paths[model] = path
        total += len(packets)
    expected_total = expected_item_count * len(model_list) * len(CONDITIONS)
    if total != expected_total:
        raise R5DataError("full generation packet count mismatch")
    manifest_path = output_dir / "manifest.json"
    write_json(
        manifest_path,
        artifact_manifest(
            {
                "dataset": dataset_path,
                **{f"packets_{model}": path for model, path in sorted(packet_paths.items())},
            },
            version=GENERATION_VERSION,
            status="full_generation_packets_prepared",
            item_count=expected_item_count,
            models=list(model_list),
            conditions=list(CONDITIONS),
            prompt_version=PROMPT_VERSION,
            packet_count=total,
            expected_packet_count=expected_total,
            temperature=0,
            tools_disabled=True,
            endpoint_class="configured_chat_endpoint",
        ),
    )
    return {"packets": packet_paths, "manifest": manifest_path, "packet_count": total}


def import_full_generations(
    *,
    packets_dir: Path,
    output_paths: dict[str, Path],
    output_dir: Path,
    models: Iterable[str] = PLANNING_MODELS,
    expected_item_count: int = FULL_ITEM_COUNT,
) -> dict[str, Path]:
    model_list = tuple(normalize_space(model) for model in models)
    if set(output_paths) != set(model_list):
        raise R5DataError("full generation import requires every frozen model")
    packets: dict[str, dict[str, Any]] = {}
    per_model_packet_count: Counter[str] = Counter()
    for model in model_list:
        for packet in read_jsonl(packets_dir / model / "packets.jsonl"):
            generation_id = normalize_space(packet.get("generation_id"))
            expected_hash = _sha256(
                {key: value for key, value in packet.items() if key != "packet_sha256"}
            )
            if (
                not generation_id
                or generation_id in packets
                or packet.get("requested_model") != model
                or packet.get("prompt_version") != PROMPT_VERSION
                or packet.get("condition") not in CONDITIONS
                or packet.get("packet_sha256") != expected_hash
            ):
                raise R5DataError("full generation packet provenance is invalid")
            packets[generation_id] = packet
            per_model_packet_count[model] += 1
    expected_per_model = expected_item_count * len(CONDITIONS)
    if any(per_model_packet_count[model] != expected_per_model for model in model_list):
        raise R5DataError("full generation packet coverage per model is invalid")

    outputs: dict[str, dict[str, Any]] = {}
    source_hashes: dict[str, str] = {}
    for model, path in sorted(output_paths.items()):
        source_hashes[model] = sha256_file(path)
        for row in read_jsonl(path):
            generation_id = normalize_space(row.get("generation_id"))
            call = row.get("call") or {}
            if (
                not generation_id
                or generation_id in outputs
                or generation_id not in packets
                or packets[generation_id].get("requested_model") != model
                or row.get("requested_model") != model
                or row.get("actual_model") != model
                or row.get("provider") != "openai_compatible"
                or call.get("canonical_model") != model
                or call.get("provider_model") != model
                or call.get("returned_provider_model") != model
                or call.get("provider_model_alias_used") is not False
                or call.get("packet_sha256") != packets[generation_id].get("packet_sha256")
            ):
                raise R5DataError("configured service full-generation provenance is invalid")
            outputs[generation_id] = row
    if set(outputs) != set(packets):
        raise R5DataError(
            f"full generation coverage mismatch: {len(outputs)}/{len(packets)}"
        )

    generations: list[dict[str, Any]] = []
    for generation_id, packet in sorted(packets.items()):
        output = outputs[generation_id]
        response = validate_proposal_output(output.get("response"))
        call = output.get("call") or {}
        validation_feedback = normalize_space(call.get("validation_feedback"))
        placeholder_fields = _placeholder_fields(response["proposal"])
        generations.append(
            {
                "generation_id": generation_id,
                "item_id": packet["item_id"],
                "broad_domain": packet.get("broad_domain"),
                "model": packet["requested_model"],
                "condition": packet["condition"],
                "prompt_version": packet["prompt_version"],
                "prompt_sha256": hashlib.sha256(
                    packet["user_prompt"].encode("utf-8")
                ).hexdigest(),
                "packet_sha256": packet["packet_sha256"],
                "source_output_sha256": source_hashes[packet["requested_model"]],
                "technical_schema_repair_applied": bool(
                    call.get("prompt_modified_on_retry")
                ),
                "technical_schema_repair_feedback_sha256": (
                    hashlib.sha256(validation_feedback.encode("utf-8")).hexdigest()
                    if validation_feedback
                    else None
                ),
                "external_attempts": int(call.get("attempts") or 1),
                "placeholder_fields": placeholder_fields,
                "prompt_compliant_no_placeholders": not placeholder_fields,
                "proposal_length": len(_canonical_json(response["proposal"])),
                **response,
            }
        )
    generations_path = write_jsonl(output_dir / "generations.jsonl", generations)
    compliance: dict[str, Any] = {}
    for model in model_list:
        for condition in CONDITIONS:
            subset = [
                row
                for row in generations
                if row["model"] == model and row["condition"] == condition
            ]
            compliance[f"{model}:{condition}"] = {
                "n": len(subset),
                "no_placeholder_n": sum(row["prompt_compliant_no_placeholders"] for row in subset),
                "no_placeholder_rate": mean(
                    float(row["prompt_compliant_no_placeholders"]) for row in subset
                ),
                "mean_proposal_length": mean(row["proposal_length"] for row in subset),
                "technical_schema_repair_n": sum(
                    row["technical_schema_repair_applied"] for row in subset
                ),
                "readiness_counts": dict(
                    sorted(Counter(row["readiness_decision"] for row in subset).items())
                ),
            }
    compliance_path = write_json(output_dir / "compliance_summary.json", compliance)
    manifest_path = output_dir / "manifest.json"
    write_json(
        manifest_path,
        artifact_manifest(
            {
                "generations": generations_path,
                "compliance_summary": compliance_path,
                **{f"raw_{model}": path for model, path in sorted(output_paths.items())},
            },
            version=GENERATION_VERSION,
            status="full_generation_complete",
            generation_count=len(generations),
            expected_generation_count=expected_item_count * len(model_list) * len(CONDITIONS),
            item_count=expected_item_count,
            models=list(model_list),
            exact_model_validated=True,
            technical_schema_repair_generation_count=sum(
                row["technical_schema_repair_applied"] for row in generations
            ),
            endpoint_class="configured_chat_endpoint",
        ),
    )
    return {
        "generations": generations_path,
        "compliance_summary": compliance_path,
        "manifest": manifest_path,
    }


def prepare_full_feasibility_packets(
    *,
    public_input_path: Path,
    generations_path: Path,
    output_dir: Path,
    models: Iterable[str] = PLANNING_MODELS,
    expected_item_count: int = FULL_ITEM_COUNT,
) -> dict[str, Any]:
    return prepare_feasibility_packets(
        public_input_path=public_input_path,
        generations_path=generations_path,
        output_dir=output_dir,
        models=models,
        expected_item_count=expected_item_count,
        prompt_version=PROMPT_VERSION,
    )


def import_full_feasibility_outputs(
    *,
    packets_dir: Path,
    hidden_key_path: Path,
    judge_output_paths: dict[str, Path],
    output_dir: Path,
) -> dict[str, Any]:
    return import_feasibility_outputs(
        packets_dir=packets_dir,
        hidden_key_path=hidden_key_path,
        judge_output_paths=judge_output_paths,
        output_dir=output_dir,
    )


def _score_groups(scores: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in scores:
        by_pair[normalize_space(row.get("pair_id"))].append(row)
    for pair_id, rows in by_pair.items():
        if (
            not pair_id
            or len(rows) != len(JUDGES)
            or {row.get("judge") for row in rows} != set(JUDGES)
        ):
            raise R5DataError(f"pair lacks both frozen judges: {pair_id!r}")
    return dict(by_pair)


def _disagreement_fields(rows: list[dict[str, Any]]) -> list[str]:
    fields: list[str] = []
    if len({int(row["overall_preference_score"]) for row in rows}) > 1:
        fields.append("overall")
    for axis in AXES:
        if len({int(row["axis_preference_scores"][axis]) for row in rows}) > 1:
            fields.append(axis)
    return fields


def _adjudicator_e2_on_a(pair_id: str) -> bool:
    material = f"{ADJUDICATION_VERSION}\x1f{pair_id}"
    return int(hashlib.sha256(material.encode("utf-8")).hexdigest(), 16) % 2 == 0


def prepare_disagreement_adjudication_packets(
    *,
    public_input_path: Path,
    generations_path: Path,
    scores_path: Path,
    output_dir: Path,
    adjudicator: str = ADJUDICATOR,
) -> dict[str, Any]:
    if adjudicator in set(JUDGES) or adjudicator in set(PLANNING_MODELS):
        raise R5DataError("adjudicator must be independent of judges and generators")
    items = _index(read_jsonl(public_input_path), "item_id", "unified public input")
    generations = read_jsonl(generations_path)
    by_cell = {
        (
            normalize_space(row.get("item_id")),
            normalize_space(row.get("model")),
            normalize_space(row.get("condition")).upper(),
        ): row
        for row in generations
        if row.get("prompt_version") == PROMPT_VERSION
    }
    if len(by_cell) != len(generations):
        raise R5DataError("generation cells are missing, duplicated, or use another prompt")
    by_pair = _score_groups(read_jsonl(scores_path))
    packets: list[dict[str, Any]] = []
    hidden_rows: list[dict[str, Any]] = []
    for pair_id, rows in sorted(by_pair.items()):
        disagreement_fields = _disagreement_fields(rows)
        if not disagreement_fields:
            continue
        first = rows[0]
        item_id = normalize_space(first.get("item_id"))
        model = normalize_space(first.get("evaluated_model"))
        if item_id not in items:
            raise R5DataError(f"adjudication item missing from public input: {item_id}")
        try:
            e0 = by_cell[(item_id, model, "E0")]
            e2 = by_cell[(item_id, model, "E2")]
        except KeyError as exc:
            raise R5DataError(f"adjudication generation cell is missing: {exc}") from exc
        generation_a, generation_b = (e2, e0) if _adjudicator_e2_on_a(pair_id) else (e0, e2)
        packet_id = "r5fadj_" + hashlib.sha256(
            f"{ADJUDICATION_VERSION}\x1f{pair_id}\x1f{adjudicator}".encode("utf-8")
        ).hexdigest()[:24]
        proposal_a = _proposal_payload(generation_a)
        proposal_b = _proposal_payload(generation_b)
        packet = {
            "score_packet_id": packet_id,
            "packet_type": PACKET_TYPE,
            "requested_model": adjudicator,
            "rubric_version": ADJUDICATION_VERSION,
            "system_prompt": (
                SYSTEM_PROMPT
                + " You are the independent third reviewer. You are not shown and must not "
                "infer any prior review decisions."
            ),
            "user_prompt": feasibility_user_prompt(
                context=_evidence_context(items[item_id]),
                proposal_a=proposal_a,
                proposal_b=proposal_b,
            ),
            "output_schema": pairwise_output_schema(AXES),
            "validation_context": {
                "dimensions": list(AXES),
                "proposal_a_text": _canonical_json(proposal_a),
                "proposal_b_text": _canonical_json(proposal_b),
                "context_mode": "evidence_grounded_feasibility_v3_blind_adjudication",
                "rubric_version": ADJUDICATION_VERSION,
                "critical_blockers": list(CRITICAL_BLOCKERS),
                "evidence_use_errors": list(EVIDENCE_USE_ERRORS),
                "proposal_evidence_fields": list(PROPOSAL_EVIDENCE_FIELDS),
            },
        }
        packet["packet_sha256"] = _sha256(packet)
        packets.append(packet)
        hidden_rows.append(
            {
                "score_packet_id": packet_id,
                "pair_id": pair_id,
                "adjudicator": adjudicator,
                "item_id": item_id,
                "broad_domain": first.get("broad_domain"),
                "evaluated_model": model,
                "prompt_version": PROMPT_VERSION,
                "disagreement_fields": disagreement_fields,
                "proposal_a_condition": generation_a["condition"],
                "proposal_b_condition": generation_b["condition"],
                "proposal_a_generation_id": generation_a["generation_id"],
                "proposal_b_generation_id": generation_b["generation_id"],
            }
        )
    if not packets:
        raise R5DataError("no dual-judge disagreement requires adjudication")
    packet_path = write_jsonl(
        output_dir / "score_packets" / adjudicator / "packets.jsonl",
        sorted(packets, key=lambda row: row["score_packet_id"]),
    )
    hidden_path = write_jsonl(
        output_dir / "coordinator_only" / "hidden_key.restricted.jsonl",
        sorted(hidden_rows, key=lambda row: row["score_packet_id"]),
    )
    manifest_path = output_dir / "manifest.json"
    write_json(
        manifest_path,
        artifact_manifest(
            {
                "public_input": public_input_path,
                "generations": generations_path,
                "dual_judge_scores": scores_path,
                "packets": packet_path,
                "hidden_key": hidden_path,
            },
            version=ADJUDICATION_VERSION,
            status="blind_independent_model_adjudication_prepared",
            adjudicator=adjudicator,
            reviewer_kind="independent_model_proxy_adjudication",
            human_review_verified=False,
            packet_count=len(packets),
            selection_rule="any overall or axis disagreement",
            prior_judge_decisions_disclosed=False,
            condition_mapping_disclosed=False,
            disclosure_class="prompt_safe",
        ),
    )
    return {"packets": packet_path, "hidden_key": hidden_path, "manifest": manifest_path}


def _winner_score(winner: str, meta: dict[str, Any]) -> int:
    if winner == "tie":
        return 0
    condition = meta[f"proposal_{winner.lower()}_condition"]
    return 1 if condition == "E2" else -1


def _valid_adjudication_provenance(
    *,
    packet: dict[str, Any],
    output: dict[str, Any],
    call: dict[str, Any],
    adjudicator: str,
) -> bool:
    common = (
        packet.get("requested_model") == adjudicator
        and packet.get("packet_sha256")
        == _sha256(
            {key: value for key, value in packet.items() if key != "packet_sha256"}
        )
        and output.get("requested_model") == adjudicator
        and output.get("actual_model") == adjudicator
        and call.get("packet_sha256") == packet.get("packet_sha256")
    )
    if not common:
        return False
    if output.get("provider") == "transcript_runner":
        model_flag = call.get("model_flag") or {}
        return (
            output.get("provider_model") == adjudicator
            and call.get("canonical_model") == adjudicator
            and call.get("provider_model") == adjudicator
            and call.get("provider_model_alias_used") is False
            and call.get("verification_method") == "requested_identity_verified"
            and model_flag.get("value") == adjudicator
        )
    if output.get("provider") == "openai_compatible":
        provider_model = normalize_space(call.get("provider_model"))
        return (
            call.get("canonical_model") == adjudicator
            and bool(provider_model)
            and call.get("returned_provider_model") == provider_model
            and call.get("provider_model_alias_used")
            is (provider_model != adjudicator)
            and call.get("verification_method") == "preflight_plus_response_model"
        )
    return False


def import_adjudication_outputs(
    *,
    packets_path: Path,
    hidden_key_path: Path,
    output_path: Path,
    output_dir: Path,
    adjudicator: str = ADJUDICATOR,
) -> dict[str, Path]:
    packets = _index(read_jsonl(packets_path), "score_packet_id", "adjudication packets")
    hidden = _index(read_jsonl(hidden_key_path), "score_packet_id", "adjudication hidden key")
    if set(packets) != set(hidden):
        raise R5DataError("adjudication packet and hidden-key IDs differ")
    external = _index(read_jsonl(output_path), "score_packet_id", "adjudication output")
    if set(external) != set(packets):
        raise R5DataError("adjudication output coverage is incomplete")

    rows: list[dict[str, Any]] = []
    for packet_id, packet in sorted(packets.items()):
        output = external[packet_id]
        call = output.get("call") or {}
        if not _valid_adjudication_provenance(
            packet=packet,
            output=output,
            call=call,
            adjudicator=adjudicator,
        ):
            raise R5DataError("model adjudication provenance is invalid")
        response = validate_pairwise_response(packet, output.get("response"))
        meta = hidden[packet_id]
        validation_feedback = normalize_space(call.get("validation_feedback"))
        validation_feedback_applied = bool(
            call.get("validation_feedback_applied")
            or call.get("prompt_modified_on_retry")
            or call.get("technical_output_normalization_applied")
        )
        rows.append(
            {
                **meta,
                "reviewer_kind": "independent_model_proxy_adjudication",
                "human_review_verified": False,
                "overall_preference_score": _winner_score(response["overall_winner"], meta),
                "axis_preference_scores": {
                    axis: _winner_score(response["dimension_winners"][axis], meta)
                    for axis in AXES
                },
                "confidence": response["confidence"],
                "decisive_spans_blind": response["decisive_spans"],
                "rationale": response["rationale"],
                "external_attempts": int(call.get("attempts") or 1),
                "validation_feedback_applied": validation_feedback_applied,
                "validation_feedback_sha256": (
                    hashlib.sha256(validation_feedback.encode("utf-8")).hexdigest()
                    if validation_feedback
                    else None
                ),
                "effective_user_prompt_sha256": call.get(
                    "effective_user_prompt_sha256"
                ),
                "external_provider": output.get("provider"),
                "external_provider_model": (
                    output.get("provider_model") or call.get("provider_model")
                ),
                "response_format_mode": call.get("response_format_mode"),
                "output_schema_embedded_in_prompt": bool(
                    call.get("output_schema_embedded_in_prompt")
                ),
                "technical_output_normalization_applied": bool(
                    call.get("technical_output_normalization_applied")
                ),
                "stripped_extra_top_level_fields": list(
                    call.get("stripped_extra_top_level_fields") or []
                ),
                "external_output_sha256": sha256_file(output_path),
            }
        )
    adjudications_path = write_jsonl(output_dir / "adjudication_scores.jsonl", rows)
    manifest_path = output_dir / "manifest.json"
    write_json(
        manifest_path,
        artifact_manifest(
            {
                "packets": packets_path,
                "hidden_key": hidden_key_path,
                "external_output": output_path,
                "adjudication_scores": adjudications_path,
            },
            version=ADJUDICATION_VERSION,
            status="blind_independent_model_adjudication_complete",
            adjudicator=adjudicator,
            reviewer_kind="independent_model_proxy_adjudication",
            human_review_verified=False,
            score_count=len(rows),
            exact_model_validated=True,
            external_provider=rows[0]["external_provider"] if rows else None,
        ),
    )
    return {"scores": adjudications_path, "manifest": manifest_path}


def _effect_summary(rows: list[dict[str, Any]], field: str, seed: int) -> dict[str, Any]:
    groups: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        groups[row["evaluated_model"]].append(float(row[field]))
    return hierarchical_model_item_bootstrap_ci(dict(groups), seed=seed, iterations=10000)


def _direction_counts(rows: list[dict[str, Any]], field: str) -> dict[str, int]:
    return {
        "E2": sum(float(row[field]) > 0 for row in rows),
        "tie": sum(float(row[field]) == 0 for row in rows),
        "E0": sum(float(row[field]) < 0 for row in rows),
    }


def analyze_adjudicated_feasibility(
    *,
    scores_path: Path,
    adjudication_scores_path: Path,
    output_dir: Path,
    models: Iterable[str] = PLANNING_MODELS,
    expected_item_count: int = FULL_ITEM_COUNT,
) -> dict[str, Path]:
    model_list = tuple(sorted(normalize_space(model) for model in models))
    scores = read_jsonl(scores_path)
    expected_scores = expected_item_count * len(model_list) * len(JUDGES)
    if len(scores) != expected_scores:
        raise R5DataError(
            f"adjudicated stats require {expected_scores} dual-judge scores"
        )
    by_pair = _score_groups(scores)
    expected_pairs = expected_item_count * len(model_list)
    if len(by_pair) != expected_pairs:
        raise R5DataError(f"adjudicated stats require {expected_pairs} pairs")
    adjudications = _index(
        read_jsonl(adjudication_scores_path), "pair_id", "adjudication scores"
    )
    required_adjudication = {
        pair_id for pair_id, rows in by_pair.items() if _disagreement_fields(rows)
    }
    if set(adjudications) != required_adjudication:
        raise R5DataError("adjudication coverage does not match all disagreement pairs")

    pair_rows: list[dict[str, Any]] = []
    for pair_id, rows in sorted(by_pair.items()):
        first = rows[0]
        disagreement_fields = _disagreement_fields(rows)
        adjudication = adjudications.get(pair_id)
        raw_overall = mean(float(row["overall_preference_score"]) for row in rows)
        raw_axes = {
            axis: mean(float(row["axis_preference_scores"][axis]) for row in rows)
            for axis in AXES
        }
        if "overall" in disagreement_fields:
            final_overall = int(adjudication["overall_preference_score"])
            overall_provenance = "independent_model_adjudication"
        else:
            final_overall = int(rows[0]["overall_preference_score"])
            overall_provenance = "dual_judge_agreement"
        final_axes: dict[str, int] = {}
        axis_provenance: dict[str, str] = {}
        technical_schema_repair_judges = sorted(
            str(row["judge"])
            for row in rows
            if row.get("validation_feedback_applied")
        )
        adjudication_technical_schema_repair = bool(
            adjudication and adjudication.get("validation_feedback_applied")
        )
        for axis in AXES:
            if axis in disagreement_fields:
                final_axes[axis] = int(adjudication["axis_preference_scores"][axis])
                axis_provenance[axis] = "independent_model_adjudication"
            else:
                final_axes[axis] = int(rows[0]["axis_preference_scores"][axis])
                axis_provenance[axis] = "dual_judge_agreement"
        pair_rows.append(
            {
                "pair_id": pair_id,
                "item_id": first["item_id"],
                "broad_domain": first.get("broad_domain"),
                "evaluated_model": first["evaluated_model"],
                "raw_dual_judge_mean_score": raw_overall,
                "raw_dual_judge_axis_scores": raw_axes,
                "adjudicated_preference_score": final_overall,
                "tie_adjusted_e2_win_probability": (final_overall + 1) / 2,
                "adjudicated_axis_scores": final_axes,
                "overall_decision_provenance": overall_provenance,
                "axis_decision_provenance": axis_provenance,
                "dual_judge_disagreement_fields": disagreement_fields,
                "technical_schema_repair_any": bool(
                    technical_schema_repair_judges
                    or adjudication_technical_schema_repair
                ),
                "technical_schema_repair_judges": technical_schema_repair_judges,
                "adjudication_technical_schema_repair": (
                    adjudication_technical_schema_repair
                ),
            }
        )

    primary = _effect_summary(pair_rows, "adjudicated_preference_score", 20261401)
    raw_sensitivity = _effect_summary(pair_rows, "raw_dual_judge_mean_score", 20261402)
    clean_pair_rows = [
        row for row in pair_rows if not row["technical_schema_repair_any"]
    ]
    clean_primary = (
        _effect_summary(
            clean_pair_rows, "adjudicated_preference_score", 20261403
        )
        if clean_pair_rows
        else None
    )
    axis_results = {
        axis: _effect_summary(
            [
                {**row, "_axis": row["adjudicated_axis_scores"][axis]}
                for row in pair_rows
            ],
            "_axis",
            20261500 + index,
        )
        for index, axis in enumerate(AXES)
    }
    judge_maps = {
        judge: {
            row["pair_id"]: row for row in scores if row.get("judge") == judge
        }
        for judge in JUDGES
    }
    ordered_pairs = sorted(by_pair)
    overall_left = [
        str(judge_maps[JUDGES[0]][pair_id]["overall_preference_score"])
        for pair_id in ordered_pairs
    ]
    overall_right = [
        str(judge_maps[JUDGES[1]][pair_id]["overall_preference_score"])
        for pair_id in ordered_pairs
    ]
    per_axis_agreement = {}
    for axis in AXES:
        left = [
            str(judge_maps[JUDGES[0]][pair_id]["axis_preference_scores"][axis])
            for pair_id in ordered_pairs
        ]
        right = [
            str(judge_maps[JUDGES[1]][pair_id]["axis_preference_scores"][axis])
            for pair_id in ordered_pairs
        ]
        per_axis_agreement[axis] = {
            "raw_agreement": mean(a == b for a, b in zip(left, right)),
            "kappa": _categorical_kappa(left, right),
            "disagreement_count": sum(a != b for a, b in zip(left, right)),
        }
    summary = {
        "version": VERSION,
        "status": "complete_pooled_full120_model_proxy_adjudicated",
        "confirmatory": False,
        "analysis_pooling": "single_unified_pool",
        "holdout_distinction_used": False,
        "item_count": expected_item_count,
        "model_count": len(model_list),
        "models": list(model_list),
        "pair_count": len(pair_rows),
        "dual_judge_score_count": len(scores),
        "adjudicated_pair_count": len(adjudications),
        "overall_adjudicated_pair_count": sum(
            "overall" in row["dual_judge_disagreement_fields"] for row in pair_rows
        ),
        "primary_adjudicated": primary,
        "raw_dual_judge_mean_sensitivity": raw_sensitivity,
        "primary_excluding_technical_schema_repair_pairs": clean_primary,
        "technical_schema_repair_score_count": (
            sum(bool(row.get("validation_feedback_applied")) for row in scores)
            + sum(
                bool(row.get("validation_feedback_applied"))
                for row in adjudications.values()
            )
        ),
        "dual_judge_technical_schema_repair_score_count": sum(
            bool(row.get("validation_feedback_applied")) for row in scores
        ),
        "adjudication_technical_schema_repair_score_count": sum(
            bool(row.get("validation_feedback_applied"))
            for row in adjudications.values()
        ),
        "technical_schema_repair_pair_count": len(pair_rows) - len(clean_pair_rows),
        "tie_adjusted_e2_win_probability": mean(
            row["tie_adjusted_e2_win_probability"] for row in pair_rows
        ),
        "pair_direction_counts": _direction_counts(
            pair_rows, "adjudicated_preference_score"
        ),
        "axis_results_adjudicated": axis_results,
        "judge_agreement": {
            "overall_raw_agreement": mean(
                left == right for left, right in zip(overall_left, overall_right)
            ),
            "overall_kappa": _categorical_kappa(overall_left, overall_right),
            "overall_disagreement_count": sum(
                left != right for left, right in zip(overall_left, overall_right)
            ),
            "per_axis": per_axis_agreement,
        },
        "adjudication_provenance": {
            "reviewer_kind": "independent_model_proxy_adjudication",
            "adjudicator": ADJUDICATOR,
            "human_review_verified": False,
            "selection_rule": "any overall or axis disagreement",
        },
        "claim_boundary": (
            "This pooled full-available-set analysis estimates blind model-proxy preference "
            "for evidence-grounded implementation feasibility. It is not a human-expert "
            "validation, a held-out confirmatory replication, or evidence of real-world "
            "performance, novelty, future prediction, or SOTA competitiveness."
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    pairs_path = write_jsonl(output_dir / "per_pair_adjudicated.jsonl", pair_rows)
    summary_path = write_json(output_dir / "summary.json", summary)
    table_lines = [
        "# Full pooled RQ5.5 feasibility-v3 results",
        "",
        "| Endpoint | Mean | 95% CI | Positive models | Pairs |",
        "|---|---:|---:|---:|---:|",
        (
            "| Adjudicated E2-E0 preference | "
            f"{primary['mean']:.4f} | [{primary['ci95_low']:.4f}, "
            f"{primary['ci95_high']:.4f}] | {primary['positive_model_n']}/"
            f"{primary['model_count']} | {primary['pair_count']} |"
        ),
        (
            "| Raw dual-judge mean sensitivity | "
            f"{raw_sensitivity['mean']:.4f} | [{raw_sensitivity['ci95_low']:.4f}, "
            f"{raw_sensitivity['ci95_high']:.4f}] | "
            f"{raw_sensitivity['positive_model_n']}/{raw_sensitivity['model_count']} | "
            f"{raw_sensitivity['pair_count']} |"
        ),
        *(
            [
                (
                    "| Adjudicated, excluding technical-repair pairs | "
                    f"{clean_primary['mean']:.4f} | [{clean_primary['ci95_low']:.4f}, "
                    f"{clean_primary['ci95_high']:.4f}] | "
                    f"{clean_primary['positive_model_n']}/{clean_primary['model_count']} | "
                    f"{clean_primary['pair_count']} |"
                )
            ]
            if clean_primary
            else []
        ),
        "",
        "Positive values favour E2; zero is the null. All decisions are model-proxy reviews.",
    ]
    tables_path = output_dir / "results_tables.md"
    tables_path.parent.mkdir(parents=True, exist_ok=True)
    tables_path.write_text("\n".join(table_lines) + "\n", encoding="utf-8")
    manifest_path = output_dir / "manifest.json"
    write_json(
        manifest_path,
        artifact_manifest(
            {
                "dual_judge_scores": scores_path,
                "adjudication_scores": adjudication_scores_path,
                "per_pair_adjudicated": pairs_path,
                "summary": summary_path,
                "results_tables": tables_path,
            },
            version=VERSION,
            status="complete_pooled_full120_model_proxy_adjudicated",
            complete=True,
            confirmatory=False,
        ),
    )
    return {
        "per_pair": pairs_path,
        "summary": summary_path,
        "results_tables": tables_path,
        "manifest": manifest_path,
    }
