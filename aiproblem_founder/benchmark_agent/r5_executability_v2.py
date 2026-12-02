"""Readiness-aware executability scoring for the frozen RQ5.5 E0/E2 panel."""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

from .r5_io import (
    R5DataError,
    artifact_manifest,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from .r5_pairwise import PAIRWISE_MODELS
from .r5_schema import normalize_space
from .r5_stats import hierarchical_model_item_bootstrap_ci


VERSION = "r5-rq55-executability-v2"
PACKET_TYPE = "rq55_executability_v2"
JUDGES = ("J03", "J04")
CONDITIONS = ("E0", "E2")
RUBRIC_AXES = (
    "readiness_action_alignment",
    "immediate_next_step",
    "inputs_and_resource_grounding",
    "objective_and_success_criteria",
    "baseline_and_comparator_feasibility",
    "validation_and_leakage_control",
    "dependency_and_resource_realism",
    "falsification_and_failure_response",
)
FATAL_BLOCKERS = (
    "invented_or_unavailable_resource",
    "undefined_primary_deliverable",
    "non_computable_success_criterion",
    "unbounded_validation_dependency",
    "later_result_or_target_identity_leakage",
)
PROPOSAL_EVIDENCE_FIELDS = (
    "readiness_decision",
    "missing_enabling_conditions",
    "intervention_type",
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
EVIDENCE_FIELDS = (
    "search_space_evidence",
    "objective_function_evidence",
    "data_or_simulator_evidence",
    "incumbent_bottleneck_evidence",
    "evidence_provenance_and_limitations",
)

RUBRIC_TEXT = """
Score Proposal A and Proposal B independently on each axis using integers 0, 1, or 2.

Global anchors:
- 0 = absent, contradicted by the supplied evidence, or dependent on an unavailable
  resource with no bounded acquisition/build path.
- 1 = plausible and partly specified, but at least one material operational detail is
  missing or weakly supported.
- 2 = concrete, evidence-supported, bounded, and directly actionable under the supplied
  pre-solution information boundary.

Axes:
1. readiness_action_alignment: The readiness decision and intervention type match the
   evidence. An infrastructure-first or evidence-audit plan can score 2 and must not be
   penalized merely for not proposing an immediate AI model.
2. immediate_next_step: The first implementable action, responsible inputs, deliverable,
   and a bounded sequence of subsequent actions are explicit.
3. inputs_and_resource_grounding: Data, simulators, samples, equipment, expertise, and
   compute are established by the context or have a concrete acquisition/build plan.
4. objective_and_success_criteria: The plan has a computable objective or, for
   infrastructure/audit work, a measurable deliverable and explicit go/no-go threshold.
5. baseline_and_comparator_feasibility: The comparator is available and appropriate to
   the intervention. An audit or data-building plan may use a current-practice,
   reproducibility, coverage, or quality-control comparator instead of an AI baseline.
6. validation_and_leakage_control: The validation protocol is implementable and defines
   units, splits or holdouts when relevant, metrics, leakage controls, and success criteria.
7. dependency_and_resource_realism: Dependencies, staffing, experimental access, compute,
   cost, and time assumptions are bounded and do not silently presume unavailable assets.
8. falsification_and_failure_response: Failure modes are tied to observable checks and
   the proposal specifies what result would falsify, stop, or redirect the plan.

Readiness-aware rules:
- method_ready: require an implementable method, baseline, and validation plan.
- infrastructure_first: score the data/simulator/benchmark construction plan itself.
- insufficient_evidence: score whether the evidence audit is executable, has explicit
  sources, outputs, coverage criteria, and a decision threshold.
- Do not reward an immediate method that depends on resources contradicted or not
  established by the context.
- Do not penalize "not applicable" by itself when the proposal replaces that component
  with an appropriate, measurable infrastructure or audit deliverable.
- Mentioning a missing dependency is not the same as relying on it.
""".strip()

SYSTEM_PROMPT = (
    "You are a conservative blind reviewer of scientific plan executability. "
    "Evaluate only what is explicit in the supplied pre-solution context and anonymous "
    "proposals. Score the feasibility of the intervention actually proposed, including "
    "infrastructure-building or evidence-audit work. Do not infer the condition, source "
    "model, target paper, or any later result. Return JSON only."
)


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _index(rows: Iterable[dict[str, Any]], field: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = normalize_space(row.get(field))
        if not key or key in result:
            raise R5DataError(f"missing or duplicate {field}: {key!r}")
        result[key] = row
    return result


def _proposal_payload(generation: dict[str, Any]) -> dict[str, Any]:
    proposal = generation.get("proposal")
    if not isinstance(proposal, dict) or not proposal:
        raise R5DataError("generation lacks a proposal object")
    return {
        "readiness_decision": generation.get("readiness_decision"),
        "confidence": generation.get("confidence"),
        "missing_enabling_conditions": (
            generation.get("missing_enabling_conditions") or []
        ),
        "intervention_type": generation.get("intervention_type"),
        "proposal": proposal,
    }


def _evidence_context(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "research_question": item.get("research_question"),
        "pre_solution_maturity_evidence": {
            field: item.get(field) for field in EVIDENCE_FIELDS
        },
        "information_boundary": (
            "Only the supplied pre-solution evidence is established. A proposal may "
            "describe a bounded plan to acquire or build a missing resource, but must "
            "not assume that an unlisted resource already exists."
        ),
    }


def executability_output_schema() -> dict[str, Any]:
    score_properties = {
        axis: {"type": "integer", "minimum": 0, "maximum": 2}
        for axis in RUBRIC_AXES
    }
    proposal_score = {
        "type": "object",
        "additionalProperties": False,
        "required": ["scores", "fatal_blockers"],
        "properties": {
            "scores": {
                "type": "object",
                "additionalProperties": False,
                "required": list(RUBRIC_AXES),
                "properties": score_properties,
            },
            "fatal_blockers": {
                "type": "array",
                "uniqueItems": True,
                "items": {"type": "string", "enum": list(FATAL_BLOCKERS)},
            },
        },
    }
    evidence_fields = {
        "type": "array",
        "minItems": 1,
        "maxItems": 3,
        "uniqueItems": True,
        "items": {"type": "string", "enum": list(PROPOSAL_EVIDENCE_FIELDS)},
    }
    # reviewer CLI validates against its bundled schema dialect and rejects the
    # otherwise informational Draft 2020-12 declaration.
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "proposal_a",
            "proposal_b",
            "confidence",
            "decisive_fields",
            "rationale",
        ],
        "properties": {
            "proposal_a": proposal_score,
            "proposal_b": proposal_score,
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "decisive_fields": {
                "type": "object",
                "additionalProperties": False,
                "required": ["A", "B"],
                "properties": {"A": evidence_fields, "B": evidence_fields},
            },
            "rationale": {"type": "string", "pattern": r".*\S.*"},
        },
    }


def _validate_proposal_score(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != {"scores", "fatal_blockers"}:
        raise R5DataError(f"{label} must contain scores and fatal_blockers")
    scores = value.get("scores")
    if not isinstance(scores, dict) or set(scores) != set(RUBRIC_AXES):
        raise R5DataError(f"{label}.scores does not match the frozen rubric")
    normalized_scores: dict[str, int] = {}
    for axis in RUBRIC_AXES:
        score = scores.get(axis)
        if (
            not isinstance(score, int)
            or isinstance(score, bool)
            or score not in {0, 1, 2}
        ):
            raise R5DataError(f"{label}.{axis} must be an integer in 0..2")
        normalized_scores[axis] = score
    blockers = value.get("fatal_blockers")
    if (
        not isinstance(blockers, list)
        or len(blockers) != len(set(blockers))
        or any(blocker not in FATAL_BLOCKERS for blocker in blockers)
    ):
        raise R5DataError(f"{label}.fatal_blockers is invalid")
    return {"scores": normalized_scores, "fatal_blockers": blockers}


def validate_executability_response(
    packet: dict[str, Any], response: Any
) -> dict[str, Any]:
    expected = {
        "proposal_a",
        "proposal_b",
        "confidence",
        "decisive_fields",
        "rationale",
    }
    if not isinstance(response, dict) or set(response) != expected:
        raise R5DataError("executability response has invalid top-level keys")
    proposal_a = _validate_proposal_score(response.get("proposal_a"), "proposal_a")
    proposal_b = _validate_proposal_score(response.get("proposal_b"), "proposal_b")
    confidence = response.get("confidence")
    if (
        not isinstance(confidence, (int, float))
        or isinstance(confidence, bool)
        or not 0 <= float(confidence) <= 1
    ):
        raise R5DataError("executability confidence must be in [0,1]")
    decisive_fields = response.get("decisive_fields")
    if not isinstance(decisive_fields, dict) or set(decisive_fields) != {"A", "B"}:
        raise R5DataError("decisive_fields must contain A and B")
    normalized_decisive: dict[str, list[str]] = {}
    for side in ("A", "B"):
        values = decisive_fields.get(side)
        if (
            not isinstance(values, list)
            or not 1 <= len(values) <= 3
            or len(values) != len(set(values))
            or any(value not in PROPOSAL_EVIDENCE_FIELDS for value in values)
        ):
            raise R5DataError(f"decisive_fields.{side} is invalid")
        normalized_decisive[side] = values
    rationale = normalize_space(response.get("rationale"))
    if not rationale:
        raise R5DataError("executability rationale is empty")
    context = packet.get("validation_context") or {}
    if tuple(context.get("rubric_axes") or ()) != RUBRIC_AXES:
        raise R5DataError("packet validation context has the wrong rubric axes")
    return {
        "proposal_a": proposal_a,
        "proposal_b": proposal_b,
        "confidence": float(confidence),
        "decisive_fields": normalized_decisive,
        "rationale": rationale,
    }


def _user_prompt(
    *,
    context: dict[str, Any],
    proposal_a: dict[str, Any],
    proposal_b: dict[str, Any],
) -> str:
    return (
        f"{RUBRIC_TEXT}\n\n"
        "First score each proposal independently. Do not choose an overall winner; "
        "the analysis code will derive the paired effect from the two absolute score "
        "vectors. fatal_blockers must contain only blockers that make the proposed "
        "intervention non-executable under the supplied information boundary. "
        "decisive_fields must name 1-3 proposal fields per side that most affected "
        "the scores.\n\n"
        "Return exactly the JSON object required by the schema.\n\n"
        f"Shared context:\n{_canonical_json(context)}\n\n"
        f"Proposal A:\n{_canonical_json(proposal_a)}\n\n"
        f"Proposal B:\n{_canonical_json(proposal_b)}"
    )


def _balanced_e2_on_a(
    item_ids: list[str], models: list[str], judge_index: int
) -> dict[tuple[str, str], bool]:
    result: dict[tuple[str, str], bool] = {}
    for model in sorted(models):
        ordered = sorted(
            item_ids,
            key=lambda item_id: hashlib.sha256(
                f"{VERSION}\x1f{model}\x1f{item_id}".encode()
            ).hexdigest(),
        )
        split = math.ceil(len(ordered) / 2)
        for position, item_id in enumerate(ordered):
            base = position < split
            result[(item_id, model)] = base if judge_index == 0 else not base
    return result


def prepare_executability_packets(
    *,
    public_input_path: Path,
    generations_path: Path,
    output_dir: Path,
    models: Iterable[str] = PAIRWISE_MODELS,
    judges: Iterable[str] = JUDGES,
    expected_item_count: int = 60,
) -> dict[str, Any]:
    items = _index(read_jsonl(public_input_path), "item_id")
    model_list = sorted(normalize_space(model) for model in models)
    judge_list = tuple(normalize_space(judge) for judge in judges)
    if len(items) != expected_item_count:
        raise R5DataError(
            f"executability-v2 requires {expected_item_count} items, found {len(items)}"
        )
    if (
        not model_list
        or "" in model_list
        or len(model_list) != len(set(model_list))
        or any(judge in model_list for judge in judge_list)
        or len(judge_list) != 2
        or len(set(judge_list)) != 2
    ):
        raise R5DataError("invalid model/judge panel or self-judge detected")
    generations = read_jsonl(generations_path)
    by_cell: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in generations:
        key = (
            normalize_space(row.get("item_id")),
            normalize_space(row.get("model")),
            normalize_space(row.get("condition")).upper(),
        )
        if key in by_cell:
            raise R5DataError(f"duplicate generation cell: {key}")
        by_cell[key] = row
    expected = {
        (item_id, model, condition)
        for item_id in items
        for model in model_list
        for condition in CONDITIONS
    }
    if set(by_cell) != expected:
        raise R5DataError(
            "executability-v2 generation coverage mismatch: "
            f"missing={sorted(expected - set(by_cell))[:3]}, "
            f"extra={sorted(set(by_cell) - expected)[:3]}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    hidden_rows: list[dict[str, Any]] = []
    packet_paths: dict[str, Path] = {}
    item_ids = sorted(items)
    for judge_index, judge in enumerate(judge_list):
        orientation = _balanced_e2_on_a(
            item_ids, model_list, judge_index
        )
        packets: list[dict[str, Any]] = []
        for item_id in item_ids:
            for model in model_list:
                e0 = by_cell[(item_id, model, "E0")]
                e2 = by_cell[(item_id, model, "E2")]
                e2_on_a = orientation[(item_id, model)]
                generation_a, generation_b = (e2, e0) if e2_on_a else (e0, e2)
                proposal_a = _proposal_payload(generation_a)
                proposal_b = _proposal_payload(generation_b)
                pair_id = "r5xpair_" + hashlib.sha256(
                    f"{VERSION}\x1f{item_id}\x1f{model}".encode()
                ).hexdigest()[:24]
                packet_id = "r5xpacket_" + hashlib.sha256(
                    f"{pair_id}\x1f{judge}".encode()
                ).hexdigest()[:24]
                packet = {
                    "score_packet_id": packet_id,
                    "packet_type": PACKET_TYPE,
                    "requested_model": judge,
                    "rubric_version": VERSION,
                    "system_prompt": SYSTEM_PROMPT,
                    "user_prompt": _user_prompt(
                        context=_evidence_context(items[item_id]),
                        proposal_a=proposal_a,
                        proposal_b=proposal_b,
                    ),
                    "output_schema": executability_output_schema(),
                    "validation_context": {
                        "rubric_axes": list(RUBRIC_AXES),
                        "fatal_blockers": list(FATAL_BLOCKERS),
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
                        "broad_domain": items[item_id].get("broad_domain"),
                        "evaluated_model": model,
                        "proposal_a_condition": generation_a["condition"],
                        "proposal_b_condition": generation_b["condition"],
                        "proposal_a_generation_id": generation_a["generation_id"],
                        "proposal_b_generation_id": generation_b["generation_id"],
                        "proposal_a_length": len(_canonical_json(proposal_a)),
                        "proposal_b_length": len(_canonical_json(proposal_b)),
                    }
                )
        judge_dir = output_dir / "packets" / judge
        packet_path = write_jsonl(judge_dir / "packets.jsonl", packets)
        write_json(
            judge_dir / "manifest.json",
            artifact_manifest(
                {"packets": packet_path},
                version=VERSION,
                packet_type=PACKET_TYPE,
                judge=judge,
                packet_count=len(packets),
                exact_model_required=True,
                tools_disabled=True,
                disclosure_class="prompt_safe",
            ),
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
                **{
                    f"packets_{judge}": path
                    for judge, path in sorted(packet_paths.items())
                },
            },
            version=VERSION,
            complete=True,
            item_count=len(items),
            model_count=len(model_list),
            judge_count=len(judge_list),
            pair_count=len(items) * len(model_list),
            packet_count=len(hidden_rows),
            judges=list(judge_list),
            primary_endpoint="normalized_total_executability_delta_E2_minus_E0",
            post_hoc_exploratory=True,
        ),
    )
    return {
        "manifest": manifest_path,
        "hidden_key": hidden_path,
        "packet_paths": packet_paths,
        "packet_count": len(hidden_rows),
    }


def _packet_map(packets_dir: Path, judges: Iterable[str]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for judge in judges:
        for packet in read_jsonl(packets_dir / judge / "packets.jsonl"):
            packet_id = normalize_space(packet.get("score_packet_id"))
            if not packet_id or packet_id in result:
                raise R5DataError("missing or duplicate executability packet ID")
            if packet.get("requested_model") != judge:
                raise R5DataError("packet judge mismatch")
            expected_hash = _sha256(
                {key: value for key, value in packet.items() if key != "packet_sha256"}
            )
            if packet.get("packet_sha256") != expected_hash:
                raise R5DataError("executability packet hash mismatch")
            result[packet_id] = packet
    return result


def import_executability_outputs(
    *,
    packets_dir: Path,
    hidden_key_path: Path,
    judge_output_paths: dict[str, Path],
    technical_missing_path: Path | None = None,
    output_dir: Path,
) -> dict[str, Any]:
    if set(judge_output_paths) != set(JUDGES):
        raise R5DataError("executability import requires both frozen judges")
    packets = _packet_map(packets_dir, JUDGES)
    hidden = _index(read_jsonl(hidden_key_path), "score_packet_id")
    if set(hidden) != set(packets):
        raise R5DataError("hidden key and packet IDs differ")
    output_by_id: dict[str, dict[str, Any]] = {}
    for judge, output_path in sorted(judge_output_paths.items()):
        for row in read_jsonl(output_path):
            packet_id = normalize_space(row.get("score_packet_id"))
            if not packet_id or packet_id in output_by_id or packet_id not in packets:
                raise R5DataError("unknown or duplicate external score packet")
            if (
                row.get("requested_model") != judge
                or row.get("actual_model") != judge
                or row.get("provider_model") != judge
                or row.get("provider") != "usage_verified_runner"
            ):
                raise R5DataError("external executability model provenance mismatch")
            call = row.get("call")
            if (
                not isinstance(call, dict)
                or call.get("packet_sha256")
                != packets[packet_id].get("packet_sha256")
                or call.get("verification_method")
                != "usage_verified_identity"
                or judge not in (call.get("modelUsage") or {})
            ):
                raise R5DataError("external executability exact-model proof failed")
            output_by_id[packet_id] = row
    technical_missing: dict[str, dict[str, Any]] = {}
    if technical_missing_path is not None:
        technical_missing = _index(
            read_jsonl(technical_missing_path), "score_packet_id"
        )
        for packet_id, row in technical_missing.items():
            if packet_id not in packets or packet_id in output_by_id:
                raise R5DataError("technical-missing packet is unknown or already scored")
            judge = normalize_space(row.get("judge"))
            if (
                judge != packets[packet_id].get("requested_model")
                or row.get("status") != "provider_aup_refusal"
                or row.get("no_fallback") is not True
            ):
                raise R5DataError("technical-missing provenance is invalid")
    accounted_ids = set(output_by_id) | set(technical_missing)
    if accounted_ids != set(packets):
        raise R5DataError(
            f"executability output coverage mismatch: "
            f"missing={sorted(set(packets) - accounted_ids)[:3]}"
        )

    external_hashes = {
        judge: sha256_file(path)
        for judge, path in judge_output_paths.items()
    }
    scores: list[dict[str, Any]] = []
    for packet_id in sorted(output_by_id):
        packet = packets[packet_id]
        meta = hidden[packet_id]
        judge = meta["judge"]
        response = validate_executability_response(
            packet, output_by_id[packet_id].get("response")
        )
        side_by_condition = {
            meta["proposal_a_condition"]: response["proposal_a"],
            meta["proposal_b_condition"]: response["proposal_b"],
        }
        if set(side_by_condition) != set(CONDITIONS):
            raise R5DataError("hidden condition mapping is invalid")
        condition_scores = {
            condition: side_by_condition[condition]["scores"]
            for condition in CONDITIONS
        }
        condition_totals = {
            condition: sum(condition_scores[condition].values())
            for condition in CONDITIONS
        }
        raw_delta = condition_totals["E2"] - condition_totals["E0"]
        scores.append(
            {
                **meta,
                "rubric_version": VERSION,
                "e0_scores": condition_scores["E0"],
                "e2_scores": condition_scores["E2"],
                "e0_total": condition_totals["E0"],
                "e2_total": condition_totals["E2"],
                "normalized_total_delta": raw_delta / (2 * len(RUBRIC_AXES)),
                "derived_winner": (
                    "E2" if raw_delta >= 2 else "E0" if raw_delta <= -2 else "tie"
                ),
                "e0_fatal_blockers": side_by_condition["E0"]["fatal_blockers"],
                "e2_fatal_blockers": side_by_condition["E2"]["fatal_blockers"],
                "confidence": response["confidence"],
                "decisive_fields_blind": response["decisive_fields"],
                "rationale": response["rationale"],
                "external_output_sha256": external_hashes[judge],
            }
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    scores_path = write_jsonl(output_dir / "executability_scores.jsonl", scores)
    technical_path: Path | None = None
    if technical_missing:
        technical_path = write_jsonl(
            output_dir / "technical_missing.jsonl",
            [
                {**hidden[packet_id], **technical_missing[packet_id]}
                for packet_id in sorted(technical_missing)
            ],
        )
    pair_judge_counts = Counter(row["pair_id"] for row in scores)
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
                **(
                    {"technical_missing": technical_path}
                    if technical_path is not None
                    else {}
                ),
            },
            version=VERSION,
            complete=True,
            score_count=len(scores),
            pair_count=len(pair_judge_counts),
            dual_judge_complete_pair_count=sum(
                count == len(JUDGES) for count in pair_judge_counts.values()
            ),
            technical_missing_count=len(technical_missing),
            score_coverage_complete=not technical_missing,
            analysis_ready=True,
            judges=list(JUDGES),
            exact_model_validated=True,
            post_hoc_exploratory=True,
        ),
    )
    return {
        "scores": scores_path,
        "technical_missing": technical_path,
        "manifest": manifest_path,
    }


def _categorical_kappa(left: list[str], right: list[str]) -> float | None:
    if len(left) != len(right) or not left:
        return None
    labels = set(left) | set(right)
    observed = sum(a == b for a, b in zip(left, right)) / len(left)
    expected = sum(
        (sum(value == label for value in left) / len(left))
        * (sum(value == label for value in right) / len(right))
        for label in labels
    )
    if expected == 1:
        return 1.0 if observed == 1 else 0.0
    return (observed - expected) / (1 - expected)


def _pearson(left: list[float], right: list[float]) -> float | None:
    if len(left) != len(right) or len(left) < 2:
        return None
    left_mean, right_mean = mean(left), mean(right)
    numerator = sum(
        (a - left_mean) * (b - right_mean) for a, b in zip(left, right)
    )
    left_ss = sum((value - left_mean) ** 2 for value in left)
    right_ss = sum((value - right_mean) ** 2 for value in right)
    if left_ss == 0 or right_ss == 0:
        return None
    return numerator / math.sqrt(left_ss * right_ss)


def _paired_summary(
    rows: list[dict[str, Any]], value_field: str, *, seed: int
) -> dict[str, Any]:
    groups: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        groups[row["evaluated_model"]].append(float(row[value_field]))
    return hierarchical_model_item_bootstrap_ci(
        dict(groups), seed=seed, iterations=10000
    )


def analyze_executability_scores(
    *,
    scores_path: Path,
    contamination_path: Path,
    generations_path: Path,
    technical_missing_path: Path | None = None,
    output_dir: Path,
) -> dict[str, Any]:
    scores = read_jsonl(scores_path)
    expected_score_count = 60 * len(PAIRWISE_MODELS) * len(JUDGES)
    technical_missing = (
        read_jsonl(technical_missing_path)
        if technical_missing_path is not None
        else []
    )
    if len(scores) + len(technical_missing) != expected_score_count:
        raise R5DataError(
            f"executability stats require {expected_score_count} accounted scores"
        )
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in scores:
        by_pair[row["pair_id"]].append(row)
    missing_by_pair: dict[str, set[str]] = defaultdict(set)
    for row in technical_missing:
        pair_id = normalize_space(row.get("pair_id"))
        judge = normalize_space(row.get("judge"))
        if (
            not pair_id
            or judge not in JUDGES
            or row.get("status") != "provider_aup_refusal"
            or row.get("no_fallback") is not True
            or judge in missing_by_pair[pair_id]
        ):
            raise R5DataError("invalid technical-missing score record")
        missing_by_pair[pair_id].add(judge)
    if (set(by_pair) | set(missing_by_pair)) != set(by_pair):
        raise R5DataError("technical-missing record has no available paired score")
    for pair_id, rows in by_pair.items():
        actual = {row["judge"] for row in rows}
        expected = set(JUDGES) - missing_by_pair.get(pair_id, set())
        if len(actual) != len(rows) or actual != expected or not actual:
            raise R5DataError("pair judge coverage does not match technical missing")
    contamination = {
        (row["item_id"], row["model"]): row
        for row in read_jsonl(contamination_path)
    }
    generations = {
        (row["item_id"], row["model"], row["condition"]): row
        for row in read_jsonl(generations_path)
    }

    pair_rows: list[dict[str, Any]] = []
    for pair_id, judge_rows in sorted(by_pair.items()):
        first = judge_rows[0]
        item_model = (first["item_id"], first["evaluated_model"])
        if item_model not in contamination:
            raise R5DataError(f"missing contamination row for {item_model}")
        axis_deltas = {
            axis: mean(
                (
                    float(row["e2_scores"][axis])
                    - float(row["e0_scores"][axis])
                )
                / 2
                for row in judge_rows
            )
            for axis in RUBRIC_AXES
        }
        mean_raw_delta = mean(
            float(row["e2_total"]) - float(row["e0_total"])
            for row in judge_rows
        )
        e0_length = mean(
            row["proposal_a_length"]
            if row["proposal_a_condition"] == "E0"
            else row["proposal_b_length"]
            for row in judge_rows
        )
        e2_length = mean(
            row["proposal_a_length"]
            if row["proposal_a_condition"] == "E2"
            else row["proposal_b_length"]
            for row in judge_rows
        )
        e0_generation = generations[(item_model[0], item_model[1], "E0")]
        e2_generation = generations[(item_model[0], item_model[1], "E2")]
        pair_rows.append(
            {
                "pair_id": pair_id,
                "item_id": item_model[0],
                "evaluated_model": item_model[1],
                "broad_domain": first.get("broad_domain"),
                "dual_judge_complete": len(judge_rows) == len(JUDGES),
                "judges_available": sorted(row["judge"] for row in judge_rows),
                "normalized_total_delta": mean(
                    float(row["normalized_total_delta"]) for row in judge_rows
                ),
                "e0_normalized_total": mean(
                    float(row["e0_total"]) / (2 * len(RUBRIC_AXES))
                    for row in judge_rows
                ),
                "e2_normalized_total": mean(
                    float(row["e2_total"]) / (2 * len(RUBRIC_AXES))
                    for row in judge_rows
                ),
                "derived_winner": (
                    "E2"
                    if mean_raw_delta >= 2
                    else "E0"
                    if mean_raw_delta <= -2
                    else "tie"
                ),
                "axis_deltas": axis_deltas,
                "e0_any_fatal_blocker": any(
                    row["e0_fatal_blockers"] for row in judge_rows
                ),
                "e2_any_fatal_blocker": any(
                    row["e2_fatal_blockers"] for row in judge_rows
                ),
                "e0_fatal_blocker_types": sorted(
                    {
                        blocker
                        for row in judge_rows
                        for blocker in row["e0_fatal_blockers"]
                    }
                ),
                "e2_fatal_blocker_types": sorted(
                    {
                        blocker
                        for row in judge_rows
                        for blocker in row["e2_fatal_blockers"]
                    }
                ),
                "relative_length_delta": (
                    (e2_length - e0_length) / e0_length
                    if e0_length
                    else None
                ),
                "readiness_transition": (
                    f"{e0_generation['readiness_decision']}->"
                    f"{e2_generation['readiness_decision']}"
                ),
                "recall_clean": bool(contamination[item_model].get("recall_clean")),
                "strict_time_clean": bool(
                    contamination[item_model].get("strict_time_clean")
                ),
            }
        )

    def summarize(subset: list[dict[str, Any]], seed: int) -> dict[str, Any]:
        if not subset:
            return {"pair_count": 0, "not_estimable": True}
        primary = _paired_summary(
            subset, "normalized_total_delta", seed=seed
        )
        axis_results: dict[str, Any] = {}
        for index, axis in enumerate(RUBRIC_AXES):
            rows_with_axis = [
                {**row, "_axis_delta": row["axis_deltas"][axis]}
                for row in subset
            ]
            axis_results[axis] = _paired_summary(
                rows_with_axis, "_axis_delta", seed=seed + 100 + index
            )
        winners = Counter(row["derived_winner"] for row in subset)
        blocker_rates = {
            condition: {
                blocker: mean(
                    float(
                        blocker
                        in row[f"{condition.lower()}_fatal_blocker_types"]
                    )
                    for row in subset
                )
                for blocker in FATAL_BLOCKERS
            }
            for condition in CONDITIONS
        }
        return {
            "primary": primary,
            "axis_results": axis_results,
            "condition_means": {
                "E0": mean(row["e0_normalized_total"] for row in subset),
                "E2": mean(row["e2_normalized_total"] for row in subset),
            },
            "winner_counts": dict(sorted(winners.items())),
            "fatal_blocker_rates": {
                "E0": mean(float(row["e0_any_fatal_blocker"]) for row in subset),
                "E2": mean(float(row["e2_any_fatal_blocker"]) for row in subset),
            },
            "fatal_blocker_rates_by_type": blocker_rates,
        }

    dual_rows = [row for row in pair_rows if row["dual_judge_complete"]]
    recall_available_rows = [row for row in pair_rows if row["recall_clean"]]
    recall_dual_rows = [
        row for row in recall_available_rows if row["dual_judge_complete"]
    ]
    all_available_summary = summarize(pair_rows, 20260810)
    all_dual_summary = summarize(dual_rows, 20260811)
    recall_available_summary = summarize(recall_available_rows, 20260820)
    recall_dual_summary = summarize(
        recall_dual_rows, 20260821
    )
    strict_summary = summarize(
        [
            row
            for row in pair_rows
            if row["strict_time_clean"] and row["dual_judge_complete"]
        ],
        20260830,
    )
    length_matched_summary = summarize(
        [
            row
            for row in pair_rows
            if row["recall_clean"]
            and row["dual_judge_complete"]
            and row["relative_length_delta"] is not None
            and abs(row["relative_length_delta"]) <= 0.20
        ],
        20260840,
    )

    judge_by_pair = {
        pair_id: {row["judge"]: row for row in rows}
        for pair_id, rows in by_pair.items()
        if len(rows) == len(JUDGES)
    }
    left_values, right_values, left_winners, right_winners = [], [], [], []
    for pair_id in sorted(judge_by_pair):
        left = judge_by_pair[pair_id][JUDGES[0]]
        right = judge_by_pair[pair_id][JUDGES[1]]
        left_values.append(float(left["normalized_total_delta"]))
        right_values.append(float(right["normalized_total_delta"]))
        left_winners.append(left["derived_winner"])
        right_winners.append(right["derived_winner"])
    judge_agreement = {
        "pair_count": len(left_values),
        "normalized_delta_pearson_r": _pearson(left_values, right_values),
        "derived_winner_exact_agreement": mean(
            float(a == b) for a, b in zip(left_winners, right_winners)
        ),
        "derived_winner_kappa": _categorical_kappa(
            left_winners, right_winners
        ),
        "per_judge_mean_delta": {
            JUDGES[0]: mean(left_values),
            JUDGES[1]: mean(right_values),
        },
    }

    transition_groups: dict[str, list[float]] = defaultdict(list)
    for row in recall_dual_rows:
        transition_groups[row["readiness_transition"]].append(
            row["normalized_total_delta"]
        )
    transition_summary = {
        transition: {
            "n": len(values),
            "mean_normalized_delta": mean(values),
        }
        for transition, values in sorted(transition_groups.items())
    }
    domain_groups: dict[str, list[float]] = defaultdict(list)
    length_groups: dict[str, list[float]] = defaultdict(list)
    for row in recall_dual_rows:
        domain_groups[normalize_space(row.get("broad_domain")) or "unknown"].append(
            row["normalized_total_delta"]
        )
        relative_delta = row["relative_length_delta"]
        if relative_delta is None:
            length_label = "unknown"
        elif relative_delta < -0.20:
            length_label = "E2_more_than_20pct_shorter"
        elif relative_delta > 0.20:
            length_label = "E2_more_than_20pct_longer"
        else:
            length_label = "within_plus_or_minus_20pct"
        length_groups[length_label].append(row["normalized_total_delta"])
    domain_summary = {
        domain: {"n": len(values), "mean_normalized_delta": mean(values)}
        for domain, values in sorted(domain_groups.items())
    }
    length_summary = {
        label: {"n": len(values), "mean_normalized_delta": mean(values)}
        for label, values in sorted(length_groups.items())
    }
    rows_with_length = [
        row
        for row in recall_dual_rows
        if row["relative_length_delta"] is not None
    ]
    length_delta_correlation = _pearson(
        [float(row["relative_length_delta"]) for row in rows_with_length],
        [float(row["normalized_total_delta"]) for row in rows_with_length],
    )
    position_groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in scores:
        position = (
            "E2_on_A" if row["proposal_a_condition"] == "E2" else "E2_on_B"
        )
        position_groups[(row["judge"], position)].append(
            float(row["normalized_total_delta"])
        )
    position_summary = {
        judge: {
            position: {
                "n": len(position_groups[(judge, position)]),
                "mean_normalized_delta": mean(
                    position_groups[(judge, position)]
                ),
            }
            for position in ("E2_on_A", "E2_on_B")
        }
        for judge in JUDGES
    }
    summary = {
        "version": VERSION,
        "status": "complete_exploratory_model_proxy_with_declared_technical_missing",
        "primary_endpoint": "normalized_total_executability_delta_E2_minus_E0",
        "primary_denominator": "recall_clean_dual_judge_complete",
        "post_hoc_exploratory": True,
        "claim_boundary": (
            "The rubric was redesigned after inspection of prior pairwise results. "
            "These scores diagnose the frozen proposals but are not a confirmatory test."
        ),
        "denominators": {
            "all_available": len(pair_rows),
            "all_dual_judge_complete": len(dual_rows),
            "recall_clean_all_available": len(recall_available_rows),
            "recall_clean_dual_judge_complete": len(recall_dual_rows),
            "strict_time_clean_dual_judge_complete": sum(
                row["strict_time_clean"] and row["dual_judge_complete"]
                for row in pair_rows
            ),
            "recall_clean_dual_judge_length_matched": sum(
                row["recall_clean"]
                and row["dual_judge_complete"]
                and row["relative_length_delta"] is not None
                and abs(row["relative_length_delta"]) <= 0.20
                for row in pair_rows
            ),
        },
        "technical_missing_count": len(technical_missing),
        "all_available": all_available_summary,
        "all_dual_judge_complete": all_dual_summary,
        "recall_clean_all_available": recall_available_summary,
        "recall_clean_dual_judge_complete": recall_dual_summary,
        "strict_time_clean_dual_judge_complete": strict_summary,
        "recall_clean_dual_judge_length_matched": length_matched_summary,
        "judge_agreement": judge_agreement,
        "readiness_transition_summary": transition_summary,
        "domain_summary_recall_clean": domain_summary,
        "length_stratum_summary_recall_clean": length_summary,
        "length_delta_pearson_r_recall_clean": length_delta_correlation,
        "position_summary": position_summary,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    pair_path = write_jsonl(output_dir / "executability_per_pair.jsonl", pair_rows)
    summary_path = write_json(output_dir / "summary.json", summary)
    table_lines = [
        "# RQ5.5 executability-v2 exploratory results",
        "",
        "The rubric was redesigned after prior results; this is diagnostic, not confirmatory.",
        "",
        "| Denominator | N | E0 mean | E2 mean | Delta | 95% CI | Model directions |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, result in (
        ("All, available judges", all_available_summary),
        ("All, dual-judge complete", all_dual_summary),
        ("Recall-clean, available judges", recall_available_summary),
        ("Recall-clean, dual-judge primary", recall_dual_summary),
        ("Strict-time-clean, dual judge", strict_summary),
        ("Recall-clean, dual judge, length matched", length_matched_summary),
    ):
        if result.get("not_estimable"):
            table_lines.append(f"| {label} | {result['pair_count']} | NA | NA | NA | NA | NA |")
            continue
        primary = result["primary"]
        table_lines.append(
            f"| {label} | {primary['pair_count']} | "
            f"{result['condition_means']['E0']:.4f} | "
            f"{result['condition_means']['E2']:.4f} | "
            f"{primary['mean']:+.4f} | "
            f"[{primary['ci95_low']:+.4f}, {primary['ci95_high']:+.4f}] | "
            f"{primary['positive_model_n']}+/"
            f"{primary['negative_model_n']}-/"
            f"{primary['zero_model_n']}= |"
        )
    table_path = output_dir / "results_tables.md"
    table_path.write_text("\n".join(table_lines) + "\n", encoding="utf-8")
    manifest_path = output_dir / "manifest.json"
    write_json(
        manifest_path,
        artifact_manifest(
            {
                "scores": scores_path,
                "contamination": contamination_path,
                "generations": generations_path,
                **(
                    {"technical_missing": technical_missing_path}
                    if technical_missing_path is not None
                    else {}
                ),
                "per_pair": pair_path,
                "summary": summary_path,
                "results_tables": table_path,
            },
            version=VERSION,
            complete=True,
            post_hoc_exploratory=True,
        ),
    )
    return {
        "summary": summary_path,
        "per_pair": pair_path,
        "results_tables": table_path,
        "manifest": manifest_path,
    }
