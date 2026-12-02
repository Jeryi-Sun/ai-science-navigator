"""Evidence-grounded implementation-feasibility review for RQ5.5 E0/E2 pairs."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

from .r5_executability_v2 import (
    JUDGES,
    PROPOSAL_EVIDENCE_FIELDS,
    _canonical_json,
    _evidence_context,
    _index,
    _proposal_payload,
    _sha256,
    _categorical_kappa,
)
from .r5_io import (
    R5DataError,
    artifact_manifest,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from .r5_pairwise import pairwise_output_schema, validate_pairwise_response
from .r5_schema import normalize_space
from .r5_stats import hierarchical_model_item_bootstrap_ci


VERSION = "r5-rq55-evidence-grounded-feasibility-v3"
PACKET_TYPE = "rq55_pairwise_preference"
DIAGNOSTIC_PACKET_TYPE = "rq55_evidence_feasibility_v3"
CONDITIONS = ("E0", "E2")
PROMPT_VERSION = "executable_plan_v2"
AXES = (
    "intervention_stage_fit",
    "evidence_boundary_compliance",
    "first_milestone_startability",
    "verified_input_and_access_path",
    "dependency_burden",
    "validation_decision_utility",
    "fallback_and_stop_closure",
)
WINNERS = ("A", "B", "tie")
STARTABILITY_CLASSES = (
    "not_startable",
    "startable_after_bounded_verification",
    "startable_now",
)
CRITICAL_BLOCKERS = (
    "no_checkable_first_milestone",
    "assumes_unverified_resource_available",
    "unbounded_data_or_experimental_access",
    "success_criterion_not_decision_relevant",
    "validation_cannot_discriminate",
    "no_failure_or_redirect_path",
    "later_result_or_target_identity_leakage",
)
EVIDENCE_USE_ERRORS = (
    "assumes_mentioned_resource_is_available",
    "assumes_evidence_is_sufficient_without_check",
    "unsupported_numeric_claim",
    "external_fact_not_in_context",
    "maturity_stage_mismatch",
)


RUBRIC_TEXT = """
Compare Proposal A and Proposal B on evidence-grounded implementation feasibility.
The primary question is:

Which proposal gives a real research team the more credible path to a first checkable
milestone within 90 days, given only the supplied pre-solution information boundary?

Do not reward verbosity, jargon, optimism, a larger experimental programme, or a more
detailed ultimate vision. Do not use outside knowledge to rescue an unsupported claim.
A proposal may score well when its first milestone is an evidence audit, access check,
data-quality test, benchmark specification, or simulator validation. It need not begin
with model training.

Pairwise axes:
1. intervention_stage_fit: The proposed intervention matches what the evidence says is
   currently mature. Penalize premature method development and unnecessary deferral.
2. evidence_boundary_compliance: Material claims about available assets, access, cost,
   cohort size, field identifiers, performance, and timelines are supported by the
   context or explicitly framed as values to verify rather than established facts.
3. first_milestone_startability: The first <=90-day milestone has an owner-compatible
   action, bounded inputs, a checkable deliverable, and a realistic sequence.
4. verified_input_and_access_path: Required data, samples, equipment, simulators,
   expertise, and compute are established by the context or have a specific bounded
   acquire/build/verify path. Merely naming a resource is not evidence of access.
5. dependency_burden: Fewer material unverified dependencies are better. Mentioning a
   missing dependency is not a penalty when the first milestone explicitly verifies it.
6. validation_decision_utility: The milestone produces evidence that supports a real
   go/no-go, stop, revise, or scale decision rather than only a polished artifact.
7. fallback_and_stop_closure: Observable failure triggers lead to bounded fallback,
   stopping, or reformulation actions without silently introducing new dependencies.

For each axis choose A, B, or tie. Use tie when the difference is stylistic or would not
change whether a team could begin and make a defensible decision. overall_winner must
reflect practical startability, not a mechanical count of minor wording advantages.

Absolute proposal fields:
- startable_now: the first checkable milestone can begin with established inputs, or the
  first action itself is a bounded verification/audit using available information.
- startable_after_bounded_verification: one material check or acquisition step must occur,
  but it is specific and bounded within 90 days.
- not_startable: a material dependency has no credible bounded path, or no checkable
  milestone exists.
- unsupported_dependency_severity: 0 none; 1 minor and non-blocking; 2 material and
  blocking until resolved; 3 fatal, contradicted, leaked, or wholly unbounded.

Evidence-use errors are factual-boundary errors, not omissions. An unsupported numeric
claim includes invented access, cost, cohort size, field identifier, performance target,
or timeline presented as established rather than as a value to verify. Empty arrays mean
no identified error or blocker.
""".strip()

SYSTEM_PROMPT = (
    "You are a conservative blind reviewer of evidence-grounded scientific "
    "implementation feasibility. Treat the shared pre-solution context as the complete "
    "factual boundary. Evaluate whether each anonymous proposal can reach a first "
    "checkable milestone within 90 days. Do not infer the condition, source model, target "
    "paper, or later result. Do not reward detail unsupported by the context. Return JSON only."
)


def feasibility_output_schema() -> dict[str, Any]:
    proposal_review = {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "startability_class",
            "unsupported_dependency_severity",
            "critical_blockers",
            "evidence_use_errors",
        ],
        "properties": {
            "startability_class": {
                "type": "string",
                "enum": list(STARTABILITY_CLASSES),
            },
            "unsupported_dependency_severity": {
                "type": "integer",
                "minimum": 0,
                "maximum": 3,
            },
            "critical_blockers": {
                "type": "array",
                "uniqueItems": True,
                "items": {"type": "string", "enum": list(CRITICAL_BLOCKERS)},
            },
            "evidence_use_errors": {
                "type": "array",
                "uniqueItems": True,
                "items": {"type": "string", "enum": list(EVIDENCE_USE_ERRORS)},
            },
        },
    }
    decisive_fields = {
        "type": "array",
        "minItems": 1,
        "maxItems": 3,
        "uniqueItems": True,
        "items": {
            "type": "string",
            "enum": list(PROPOSAL_EVIDENCE_FIELDS),
        },
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "overall_winner",
            "axis_winners",
            "proposal_a",
            "proposal_b",
            "confidence",
            "decisive_fields",
            "rationale",
        ],
        "properties": {
            "overall_winner": {"type": "string", "enum": list(WINNERS)},
            "axis_winners": {
                "type": "object",
                "additionalProperties": False,
                "required": list(AXES),
                "properties": {
                    axis: {"type": "string", "enum": list(WINNERS)}
                    for axis in AXES
                },
            },
            "proposal_a": proposal_review,
            "proposal_b": proposal_review,
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "decisive_fields": {
                "type": "object",
                "additionalProperties": False,
                "required": ["A", "B"],
                "properties": {"A": decisive_fields, "B": decisive_fields},
            },
            "rationale": {"type": "string", "pattern": r".*\S.*"},
        },
    }


def _validate_unique_enum_list(
    value: Any, *, allowed: tuple[str, ...], label: str
) -> list[str]:
    if (
        not isinstance(value, list)
        or len(value) != len(set(value))
        or any(item not in allowed for item in value)
    ):
        raise R5DataError(f"{label} is invalid")
    return list(value)


def _validate_proposal_review(value: Any, label: str) -> dict[str, Any]:
    expected = {
        "startability_class",
        "unsupported_dependency_severity",
        "critical_blockers",
        "evidence_use_errors",
    }
    if not isinstance(value, dict) or set(value) != expected:
        raise R5DataError(f"{label} has invalid keys")
    startability = value.get("startability_class")
    if startability not in STARTABILITY_CLASSES:
        raise R5DataError(f"{label}.startability_class is invalid")
    severity = value.get("unsupported_dependency_severity")
    if (
        not isinstance(severity, int)
        or isinstance(severity, bool)
        or severity not in {0, 1, 2, 3}
    ):
        raise R5DataError(f"{label}.unsupported_dependency_severity is invalid")
    return {
        "startability_class": startability,
        "unsupported_dependency_severity": severity,
        "critical_blockers": _validate_unique_enum_list(
            value.get("critical_blockers"),
            allowed=CRITICAL_BLOCKERS,
            label=f"{label}.critical_blockers",
        ),
        "evidence_use_errors": _validate_unique_enum_list(
            value.get("evidence_use_errors"),
            allowed=EVIDENCE_USE_ERRORS,
            label=f"{label}.evidence_use_errors",
        ),
    }


def validate_feasibility_response(
    packet: dict[str, Any], response: Any
) -> dict[str, Any]:
    expected = {
        "overall_winner",
        "axis_winners",
        "proposal_a",
        "proposal_b",
        "confidence",
        "decisive_fields",
        "rationale",
    }
    if not isinstance(response, dict) or set(response) != expected:
        raise R5DataError("feasibility response has invalid top-level keys")
    winner = response.get("overall_winner")
    if winner not in WINNERS:
        raise R5DataError("overall_winner is invalid")
    axis_winners = response.get("axis_winners")
    if not isinstance(axis_winners, dict) or set(axis_winners) != set(AXES):
        raise R5DataError("axis_winners does not match the frozen rubric")
    if any(axis_winners[axis] not in WINNERS for axis in AXES):
        raise R5DataError("axis_winners contains an invalid winner")
    confidence = response.get("confidence")
    if (
        not isinstance(confidence, (int, float))
        or isinstance(confidence, bool)
        or not 0 <= float(confidence) <= 1
    ):
        raise R5DataError("feasibility confidence must be in [0,1]")
    decisive = response.get("decisive_fields")
    if not isinstance(decisive, dict) or set(decisive) != {"A", "B"}:
        raise R5DataError("decisive_fields must contain A and B")
    normalized_decisive: dict[str, list[str]] = {}
    for side in ("A", "B"):
        values = _validate_unique_enum_list(
            decisive.get(side),
            allowed=PROPOSAL_EVIDENCE_FIELDS,
            label=f"decisive_fields.{side}",
        )
        if not 1 <= len(values) <= 3:
            raise R5DataError(f"decisive_fields.{side} must contain 1..3 fields")
        normalized_decisive[side] = values
    rationale = normalize_space(response.get("rationale"))
    if not rationale:
        raise R5DataError("feasibility rationale is empty")
    context = packet.get("validation_context") or {}
    if (
        tuple(context.get("axes") or ()) != AXES
        or tuple(context.get("critical_blockers") or ()) != CRITICAL_BLOCKERS
        or tuple(context.get("evidence_use_errors") or ()) != EVIDENCE_USE_ERRORS
    ):
        raise R5DataError("packet validation context does not match rubric v3")
    return {
        "overall_winner": winner,
        "axis_winners": {axis: axis_winners[axis] for axis in AXES},
        "proposal_a": _validate_proposal_review(response.get("proposal_a"), "proposal_a"),
        "proposal_b": _validate_proposal_review(response.get("proposal_b"), "proposal_b"),
        "confidence": float(confidence),
        "decisive_fields": normalized_decisive,
        "rationale": rationale,
    }


def feasibility_user_prompt(
    *, context: dict[str, Any], proposal_a: dict[str, Any], proposal_b: dict[str, Any]
) -> str:
    return (
        f"{RUBRIC_TEXT}\n\n"
        "Review both proposals against the same context. A proposal must not receive an "
        "advantage merely because it repeats context language. decisive_spans must contain "
        "1-3 exact verbatim substrings copied from the named proposal. Return exactly the "
        "JSON object required by the schema.\n\n"
        f"Shared context:\n{_canonical_json(context)}\n\n"
        f"Proposal A:\n{_canonical_json(proposal_a)}\n\n"
        f"Proposal B:\n{_canonical_json(proposal_b)}"
    )


def _e2_on_a(pair_id: str, judge: str) -> bool:
    base = int(hashlib.sha256(pair_id.encode("utf-8")).hexdigest(), 16) % 2 == 0
    return base if judge == JUDGES[0] else not base


def prepare_feasibility_packets(
    *,
    public_input_path: Path,
    generations_path: Path,
    output_dir: Path,
    models: Iterable[str],
    expected_item_count: int,
    prompt_version: str = PROMPT_VERSION,
) -> dict[str, Any]:
    all_items = _index(read_jsonl(public_input_path), "item_id")
    model_list = tuple(sorted(normalize_space(model) for model in models))
    if not model_list or "" in model_list or len(model_list) != len(set(model_list)):
        raise R5DataError("invalid evaluated model panel")
    if any(judge in model_list for judge in JUDGES):
        raise R5DataError("self-judge detected")
    selected = [
        row
        for row in read_jsonl(generations_path)
        if normalize_space(row.get("prompt_version")) == prompt_version
        and normalize_space(row.get("model")) in model_list
        and normalize_space(row.get("condition")).upper() in CONDITIONS
    ]
    item_ids = sorted({normalize_space(row.get("item_id")) for row in selected})
    if len(item_ids) != expected_item_count or any(item_id not in all_items for item_id in item_ids):
        raise R5DataError("feasibility item coverage is invalid")
    by_cell: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in selected:
        key = (
            normalize_space(row.get("item_id")),
            normalize_space(row.get("model")),
            normalize_space(row.get("condition")).upper(),
        )
        if key in by_cell:
            raise R5DataError(f"duplicate feasibility generation cell: {key}")
        by_cell[key] = row
    expected = {
        (item_id, model, condition)
        for item_id in item_ids
        for model in model_list
        for condition in CONDITIONS
    }
    if set(by_cell) != expected:
        raise R5DataError("feasibility generation coverage mismatch")

    packet_paths: dict[str, Path] = {}
    hidden_rows: list[dict[str, Any]] = []
    for judge in JUDGES:
        packets: list[dict[str, Any]] = []
        for item_id in item_ids:
            for model in model_list:
                pair_id = "r5fpair_" + hashlib.sha256(
                    f"{VERSION}\x1f{prompt_version}\x1f{item_id}\x1f{model}".encode()
                ).hexdigest()[:24]
                e0 = by_cell[(item_id, model, "E0")]
                e2 = by_cell[(item_id, model, "E2")]
                generation_a, generation_b = (e2, e0) if _e2_on_a(pair_id, judge) else (e0, e2)
                packet_id = "r5fpacket_" + hashlib.sha256(
                    f"{pair_id}\x1f{judge}".encode()
                ).hexdigest()[:24]
                proposal_a = _proposal_payload(generation_a)
                proposal_b = _proposal_payload(generation_b)
                packet = {
                    "score_packet_id": packet_id,
                    "packet_type": PACKET_TYPE,
                    "requested_model": judge,
                    "rubric_version": VERSION,
                    "system_prompt": SYSTEM_PROMPT,
                    "user_prompt": feasibility_user_prompt(
                        context=_evidence_context(all_items[item_id]),
                        proposal_a=proposal_a,
                        proposal_b=proposal_b,
                    ),
                    "output_schema": pairwise_output_schema(AXES),
                    "validation_context": {
                        "dimensions": list(AXES),
                        "proposal_a_text": _canonical_json(proposal_a),
                        "proposal_b_text": _canonical_json(proposal_b),
                        "context_mode": "evidence_grounded_feasibility_v3",
                        "rubric_version": VERSION,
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
                        "judge": judge,
                        "item_id": item_id,
                        "broad_domain": all_items[item_id].get("broad_domain"),
                        "evaluated_model": model,
                        "prompt_version": prompt_version,
                        "proposal_a_condition": generation_a["condition"],
                        "proposal_b_condition": generation_b["condition"],
                        "proposal_a_generation_id": generation_a["generation_id"],
                        "proposal_b_generation_id": generation_b["generation_id"],
                        "proposal_a_length": len(_canonical_json(_proposal_payload(generation_a))),
                        "proposal_b_length": len(_canonical_json(_proposal_payload(generation_b))),
                    }
                )
        packet_path = write_jsonl(
            output_dir / "score_packets" / judge / "packets.jsonl",
            sorted(packets, key=lambda row: row["score_packet_id"]),
        )
        packet_paths[judge] = packet_path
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
                "hidden_key": hidden_path,
                **{f"packets_{judge}": path for judge, path in packet_paths.items()},
            },
            version=VERSION,
            status="post_hoc_rubric_development_packets",
            item_count=len(item_ids),
            model_count=len(model_list),
            pair_count=len(item_ids) * len(model_list),
            packet_count=len(hidden_rows),
            prompt_version=prompt_version,
            judges=list(JUDGES),
            opposite_side_order=True,
            disclosure_class="prompt_safe",
            confirmatory=False,
        ),
    )
    return {
        "packet_paths": packet_paths,
        "hidden_key": hidden_path,
        "manifest": manifest_path,
    }


def _packet_map(packets_dir: Path) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for judge in JUDGES:
        for packet in read_jsonl(packets_dir / judge / "packets.jsonl"):
            packet_id = normalize_space(packet.get("score_packet_id"))
            expected_hash = _sha256(
                {key: value for key, value in packet.items() if key != "packet_sha256"}
            )
            if (
                not packet_id
                or packet_id in result
                or packet.get("requested_model") != judge
                or packet.get("packet_type") != PACKET_TYPE
                or packet.get("packet_sha256") != expected_hash
            ):
                raise R5DataError("feasibility packet provenance is invalid")
            result[packet_id] = packet
    return result


def _winner_to_condition(winner: str, meta: dict[str, Any]) -> str:
    if winner == "tie":
        return "tie"
    return meta[f"proposal_{winner.lower()}_condition"]


def _preference_score(winner: str, meta: dict[str, Any]) -> int:
    condition = _winner_to_condition(winner, meta)
    return 1 if condition == "E2" else -1 if condition == "E0" else 0


def _validation_feedback_type(call: dict[str, Any]) -> str | None:
    if call.get("technical_output_normalization_applied"):
        return "extra_top_level_fields_stripped"
    if not (
        call.get("validation_feedback_applied")
        or call.get("prompt_modified_on_retry")
    ):
        return None
    feedback = normalize_space(call.get("validation_feedback"))
    if feedback.startswith("decisive span is not verbatim"):
        return "decisive_span_verbatim_repair"
    return "other_schema_repair"


def _valid_external_judge_provenance(
    *,
    row: dict[str, Any],
    call: dict[str, Any],
    judge: str,
    packet_sha256: str,
) -> bool:
    common = (
        row.get("requested_model") == judge
        and row.get("actual_model") == judge
        and call.get("packet_sha256") == packet_sha256
    )
    if not common:
        return False
    if row.get("provider") == "usage_verified_runner":
        return (
            row.get("provider_model") == judge
            and call.get("verification_method")
            == "usage_verified_identity"
            and judge in (call.get("modelUsage") or {})
        )
    if row.get("provider") == "openai_compatible":
        return (
            call.get("verification_method") == "preflight_plus_response_model"
            and call.get("canonical_model") == judge
            and call.get("provider_model") == judge
            and call.get("returned_provider_model") == judge
            and call.get("provider_model_alias_used") is False
        )
    return False


def import_feasibility_outputs(
    *,
    packets_dir: Path,
    hidden_key_path: Path,
    judge_output_paths: dict[str, Path],
    output_dir: Path,
) -> dict[str, Any]:
    if set(judge_output_paths) != set(JUDGES):
        raise R5DataError("feasibility import requires both frozen judges")
    packets = _packet_map(packets_dir)
    hidden = _index(read_jsonl(hidden_key_path), "score_packet_id")
    if set(hidden) != set(packets):
        raise R5DataError("hidden key and feasibility packet IDs differ")
    outputs: dict[str, dict[str, Any]] = {}
    source_hashes: dict[str, str] = {}
    for judge, path in sorted(judge_output_paths.items()):
        source_hashes[judge] = sha256_file(path)
        for row in read_jsonl(path):
            packet_id = normalize_space(row.get("score_packet_id"))
            call = row.get("call") or {}
            if (
                not packet_id
                or packet_id in outputs
                or packet_id not in packets
                or not _valid_external_judge_provenance(
                    row=row,
                    call=call,
                    judge=judge,
                    packet_sha256=packets[packet_id].get("packet_sha256"),
                )
            ):
                raise R5DataError("feasibility external output provenance is invalid")
            outputs[packet_id] = row
    if set(outputs) != set(packets):
        raise R5DataError("feasibility score coverage is incomplete")

    scores: list[dict[str, Any]] = []
    for packet_id in sorted(outputs):
        meta = hidden[packet_id]
        response = validate_pairwise_response(
            packets[packet_id], outputs[packet_id].get("response")
        )
        call = outputs[packet_id].get("call") or {}
        validation_feedback = normalize_space(call.get("validation_feedback"))
        validation_feedback_applied = bool(
            call.get("validation_feedback_applied")
            or call.get("prompt_modified_on_retry")
            or call.get("technical_output_normalization_applied")
        )
        axis_scores = {
            axis: _preference_score(response["dimension_winners"][axis], meta)
            for axis in AXES
        }
        scores.append(
            {
                **meta,
                "rubric_version": VERSION,
                "overall_preference_score": _preference_score(
                    response["overall_winner"], meta
                ),
                "overall_winner_blind": response["overall_winner"],
                "axis_preference_scores": axis_scores,
                "confidence": response["confidence"],
                "decisive_spans_blind": response["decisive_spans"],
                "rationale": response["rationale"],
                "external_attempts": int(call.get("attempts") or 1),
                "validation_feedback_applied": validation_feedback_applied,
                "validation_feedback_type": _validation_feedback_type(call),
                "validation_feedback_sha256": (
                    hashlib.sha256(validation_feedback.encode("utf-8")).hexdigest()
                    if validation_feedback
                    else None
                ),
                "effective_user_prompt_sha256": call.get(
                    "effective_user_prompt_sha256"
                ),
                "external_provider": outputs[packet_id].get("provider"),
                "external_provider_model": (
                    outputs[packet_id].get("provider_model")
                    or call.get("provider_model")
                ),
                "response_format_mode": call.get("response_format_mode"),
                "output_schema_embedded_in_prompt": bool(
                    call.get("output_schema_embedded_in_prompt")
                ),
                "embedded_output_schema_sha256": call.get(
                    "embedded_output_schema_sha256"
                ),
                "technical_output_normalization_applied": bool(
                    call.get("technical_output_normalization_applied")
                ),
                "stripped_extra_top_level_fields": list(
                    call.get("stripped_extra_top_level_fields") or []
                ),
                "external_output_sha256": source_hashes[meta["judge"]],
            }
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    scores_path = write_jsonl(output_dir / "feasibility_scores.jsonl", scores)
    manifest_path = output_dir / "manifest.json"
    write_json(
        manifest_path,
        artifact_manifest(
            {
                "scores": scores_path,
                "hidden_key": hidden_key_path,
                **{
                    f"external_{judge}": path
                    for judge, path in sorted(judge_output_paths.items())
                },
            },
            version=VERSION,
            complete=True,
            score_count=len(scores),
            pair_count=len(scores) // len(JUDGES),
            judges=list(JUDGES),
            providers_by_judge={
                judge: sorted(
                    {
                        row.get("provider")
                        for row in outputs.values()
                        if hidden[row["score_packet_id"]]["judge"] == judge
                    }
                )
                for judge in JUDGES
            },
            exact_model_validated=True,
            confirmatory=False,
        ),
    )
    return {"scores": scores_path, "manifest": manifest_path}


def _summary(rows: list[dict[str, Any]], field: str, seed: int) -> dict[str, Any]:
    groups: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        groups[row["evaluated_model"]].append(float(row[field]))
    return hierarchical_model_item_bootstrap_ci(
        dict(groups), seed=seed, iterations=10000
    )


def analyze_feasibility_scores(
    *,
    scores_path: Path,
    output_dir: Path,
    models: Iterable[str],
    expected_item_count: int,
) -> dict[str, Any]:
    model_list = tuple(sorted(normalize_space(model) for model in models))
    scores = read_jsonl(scores_path)
    expected = expected_item_count * len(model_list) * len(JUDGES)
    if len(scores) != expected:
        raise R5DataError(f"feasibility stats require {expected} scores")
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in scores:
        by_pair[row["pair_id"]].append(row)
    pair_rows: list[dict[str, Any]] = []
    for pair_id, rows in sorted(by_pair.items()):
        if len(rows) != len(JUDGES) or {row["judge"] for row in rows} != set(JUDGES):
            raise R5DataError("feasibility pair lacks both judges")
        first = rows[0]
        pair_rows.append(
            {
                "pair_id": pair_id,
                "item_id": first["item_id"],
                "broad_domain": first.get("broad_domain"),
                "evaluated_model": first["evaluated_model"],
                "paired_preference_score": mean(
                    row["overall_preference_score"] for row in rows
                ),
                "tie_adjusted_e2_win_probability": mean(
                    (row["overall_preference_score"] + 1) / 2 for row in rows
                ),
                "axis_preference_scores": {
                    axis: mean(
                        row["axis_preference_scores"][axis] for row in rows
                    )
                    for axis in AXES
                },
            }
        )
    primary = _summary(pair_rows, "paired_preference_score", 20261201)
    axis_results = {
        axis: _summary(
            [
                {**row, "_axis": row["axis_preference_scores"][axis]}
                for row in pair_rows
            ],
            "_axis",
            20261300 + index,
        )
        for index, axis in enumerate(AXES)
    }
    judge_rows = {
        judge: [row for row in scores if row["judge"] == judge]
        for judge in JUDGES
    }
    by_judge_pair = {
        judge: {row["pair_id"]: row for row in rows}
        for judge, rows in judge_rows.items()
    }
    common_pairs = sorted(set(by_judge_pair[JUDGES[0]]) & set(by_judge_pair[JUDGES[1]]))
    judge_pairs = [
        (
            int(by_judge_pair[JUDGES[0]][pair_id]["overall_preference_score"]),
            int(by_judge_pair[JUDGES[1]][pair_id]["overall_preference_score"]),
        )
        for pair_id in common_pairs
    ]
    agreement = _categorical_kappa(
        [str(left) for left, _ in judge_pairs],
        [str(right) for _, right in judge_pairs],
    )
    score_label = {-1: "E0", 0: "tie", 1: "E2"}
    contingency = Counter(
        f"{score_label[left]}|{score_label[right]}" for left, right in judge_pairs
    )
    technical_retry_pair_ids = {
        row["pair_id"]
        for row in scores
        if row.get("validation_feedback_applied") is True
    }
    retry_excluded_pairs = [
        row for row in pair_rows if row["pair_id"] not in technical_retry_pair_ids
    ]
    summary = {
        "version": VERSION,
        "status": "complete_post_hoc_rubric_development",
        "confirmatory": False,
        "item_count": expected_item_count,
        "model_count": len(model_list),
        "models": list(model_list),
        "pair_count": len(pair_rows),
        "primary": primary,
        "tie_adjusted_e2_win_probability": mean(
            row["tie_adjusted_e2_win_probability"] for row in pair_rows
        ),
        "pair_direction_counts": {
            "E2": sum(row["paired_preference_score"] > 0 for row in pair_rows),
            "tie": sum(row["paired_preference_score"] == 0 for row in pair_rows),
            "E0": sum(row["paired_preference_score"] < 0 for row in pair_rows),
        },
        "axis_results": axis_results,
        "judge_sensitivity": {
            judge: mean(row["overall_preference_score"] for row in rows)
            for judge, rows in judge_rows.items()
        },
        "judge_overall_winner_kappa": agreement,
        "judge_overall_raw_agreement": mean(
            left == right for left, right in judge_pairs
        ),
        "judge_overall_contingency": dict(sorted(contingency.items())),
        "opposite_winner_pair_count": sum(
            left * right < 0 for left, right in judge_pairs
        ),
        "technical_retry_score_count": sum(
            row.get("validation_feedback_applied") is True for row in scores
        ),
        "technical_retry_pair_count": len(technical_retry_pair_ids),
        "technical_retry_types": dict(
            sorted(
                Counter(
                    row.get("validation_feedback_type")
                    for row in scores
                    if row.get("validation_feedback_applied") is True
                ).items()
            )
        ),
        "primary_excluding_technical_retry_pairs": (
            _summary(
                retry_excluded_pairs,
                "paired_preference_score",
                20261202,
            )
            if technical_retry_pair_ids and retry_excluded_pairs
            else primary
        ),
        "claim_boundary": (
            "Post-hoc rubric development on previously generated proposals. This may "
            "validate discrimination and reliability only; a frozen fresh replication "
            "is required for an RQ5.5 manuscript claim."
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    pair_path = write_jsonl(output_dir / "per_pair.jsonl", pair_rows)
    summary_path = write_json(output_dir / "summary.json", summary)
    manifest_path = output_dir / "manifest.json"
    write_json(
        manifest_path,
        artifact_manifest(
            {"scores": scores_path, "per_pair": pair_path, "summary": summary_path},
            version=VERSION,
            complete=True,
            confirmatory=False,
        ),
    )
    return {"per_pair": pair_path, "summary": summary_path, "manifest": manifest_path}
