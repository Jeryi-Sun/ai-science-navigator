"""Blind third-model robustness audit for Dataset B proposal scores.

This module does not implement a human-validity experiment. It creates an
independent model-proxy review of all material dual-judge disagreements plus a
deterministic, stratified sample of agreements, then reports how the additional
proxy changes the score conclusions.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from .r5_external_scoring import rubric_output_schema
from .r5_io import (
    R5DataError,
    artifact_manifest,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from .r5_schema import normalize_space
from .r5_score import RUBRIC_FIELDS, SYSTEM_PROMPT, _judge_prompt, validate_judge_output


VERSION = "r5-dataset-b-third-model-proxy-validity-v1"
SELECTION_SEED = "r5-dataset-b-third-model-proxy-validity-20260728-v1"
FOCUS_FIELDS = (
    "overall_actionability",
    "unsupported_dependency",
    "no_invented_dependencies",
)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _hash_json(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _index(rows: Iterable[dict[str, Any]], field: str, source: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = normalize_space(row.get(field))
        if not key or key in result:
            raise R5DataError(f"{source}: missing or duplicate {field}: {key!r}")
        result[key] = row
    return result


def _score_pairs(scores: list[dict[str, Any]]) -> dict[str, tuple[dict[str, Any], dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in scores:
        generation_id = normalize_space(row.get("generation_id"))
        if not generation_id:
            raise R5DataError("judge score lacks generation_id")
        validate_judge_output(row)
        grouped[generation_id].append(row)
    pairs: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for generation_id, rows in grouped.items():
        if len(rows) != 2:
            raise R5DataError(f"{generation_id}: expected exactly two judge scores")
        ordered = sorted(rows, key=lambda row: normalize_space(row.get("judge")))
        judges = [normalize_space(row.get("judge")) for row in ordered]
        if not all(judges) or judges[0] == judges[1]:
            raise R5DataError(f"{generation_id}: dual judges must be distinct")
        pairs[generation_id] = (ordered[0], ordered[1])
    return pairs


def _focus_disagreements(
    first: dict[str, Any], second: dict[str, Any]
) -> list[str]:
    disagreements: list[str] = []
    if first["overall_actionability"] != second["overall_actionability"]:
        disagreements.append("overall_actionability")
    if first["unsupported_dependency"] != second["unsupported_dependency"]:
        disagreements.append("unsupported_dependency")
    if (
        first["rubric"]["no_invented_dependencies"]
        != second["rubric"]["no_invented_dependencies"]
    ):
        disagreements.append("no_invented_dependencies")
    return disagreements


def _stratified_agreement_sample(
    rows: list[dict[str, Any]], *, fraction: float, seed: str
) -> list[dict[str, Any]]:
    if not 0 <= fraction <= 1:
        raise R5DataError("agreement_sample_fraction must be in [0, 1]")
    if not rows or fraction == 0:
        return []
    strata: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            normalize_space(row.get("evaluated_model")),
            normalize_space(row.get("condition")).upper(),
        )
        if not all(key):
            raise R5DataError("agreement sampling requires model and condition")
        strata[key].append(row)

    target = int(math.floor(len(rows) * fraction + 0.5))
    allocations = {key: int(math.floor(len(values) * fraction)) for key, values in strata.items()}
    remainder = target - sum(allocations.values())
    ranked = sorted(
        strata,
        key=lambda key: (
            -((len(strata[key]) * fraction) - allocations[key]),
            key,
        ),
    )
    for key in ranked[:remainder]:
        allocations[key] += 1

    selected: list[dict[str, Any]] = []
    for key in sorted(strata):
        candidates = sorted(
            strata[key],
            key=lambda row: hashlib.sha256(
                f"{seed}|{key[0]}|{key[1]}|{row['generation_id']}".encode()
            ).hexdigest(),
        )
        selected.extend(candidates[: allocations[key]])
    if len(selected) != target:
        raise R5DataError("stratified agreement sample allocation failed")
    return selected


def export_dataset_b_proxy_validity_packets(
    *,
    generations_path: Path,
    scores_path: Path,
    dataset_path: Path,
    output_dir: Path,
    requested_model: str,
    agreement_sample_fraction: float = 0.25,
    seed: str = SELECTION_SEED,
) -> dict[str, Any]:
    """Freeze blind third-model packets and a restricted selection key."""
    requested_model = normalize_space(requested_model)
    if not requested_model:
        raise R5DataError("requested_model must be non-empty")
    generations = _index(read_jsonl(generations_path), "generation_id", "Dataset B generations")
    pairs = _score_pairs(read_jsonl(scores_path))
    dataset = _index(read_jsonl(dataset_path), "item_id", "Dataset B public input")
    if set(generations) != set(pairs):
        raise R5DataError("generation and dual-score coverage differ")

    disagreements: list[dict[str, Any]] = []
    agreements: list[dict[str, Any]] = []
    for generation_id, generation in generations.items():
        item_id = normalize_space(generation.get("item_id"))
        if item_id not in dataset:
            raise R5DataError(f"{generation_id}: unknown item_id {item_id!r}")
        first, second = pairs[generation_id]
        reasons = _focus_disagreements(first, second)
        row = {
            "generation_id": generation_id,
            "item_id": item_id,
            "evaluated_model": normalize_space(
                generation.get("model") or generation.get("evaluated_model")
            ),
            "condition": normalize_space(generation.get("condition")).upper(),
            "disagreement_fields": reasons,
        }
        if not row["evaluated_model"] or not row["condition"]:
            raise R5DataError(f"{generation_id}: generation lacks model or condition")
        (disagreements if reasons else agreements).append(row)

    sampled_agreements = _stratified_agreement_sample(
        agreements, fraction=agreement_sample_fraction, seed=seed
    )
    selected = sorted(
        [
            *({**row, "selection_stratum": "dual_judge_disagreement"} for row in disagreements),
            *({**row, "selection_stratum": "stratified_agreement_sample"} for row in sampled_agreements),
        ],
        key=lambda row: row["generation_id"],
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    packets: list[dict[str, Any]] = []
    key_rows: list[dict[str, Any]] = []
    for selected_row in selected:
        generation_id = selected_row["generation_id"]
        generation = generations[generation_id]
        first, second = pairs[generation_id]
        packet_id = "r5dbv_" + hashlib.sha256(
            f"{seed}|{generation_id}".encode()
        ).hexdigest()[:24]
        packet = {
            "score_packet_id": packet_id,
            "packet_type": "rq55_score",
            "response_kind": "rubric",
            "requested_model": requested_model,
            "system_prompt": (
                SYSTEM_PROMPT
                + "\nThis is an independent third-model robustness audit. "
                "Do not infer or discuss prior judges."
            ),
            "user_prompt": _judge_prompt(dataset[selected_row["item_id"]], generation),
            "output_schema": rubric_output_schema(),
            "validation_context": {"blind_audit_id": packet_id},
        }
        packet["packet_sha256"] = _hash_json(packet)
        packets.append(packet)
        key_rows.append(
            {
                "score_packet_id": packet_id,
                **selected_row,
                "judge_a": {
                    "judge": first["judge"],
                    "rubric": first["rubric"],
                    "overall_actionability": first["overall_actionability"],
                    "unsupported_dependency": first["unsupported_dependency"],
                },
                "judge_b": {
                    "judge": second["judge"],
                    "rubric": second["rubric"],
                    "overall_actionability": second["overall_actionability"],
                    "unsupported_dependency": second["unsupported_dependency"],
                },
            }
        )

    packets_path = write_jsonl(output_dir / "packets.prompt_safe.jsonl", packets)
    key_path = write_jsonl(output_dir / "selection_key.restricted.jsonl", key_rows)
    schema_path = write_json(output_dir / "output_schema.json", rubric_output_schema())
    disagreement_counts = Counter(
        field for row in disagreements for field in row["disagreement_fields"]
    )
    selected_by_cell = Counter(
        f"{row['evaluated_model']}|{row['condition']}" for row in selected
    )
    manifest = artifact_manifest(
        {
            "generations": generations_path,
            "dual_judge_scores": scores_path,
            "public_dataset": dataset_path,
            "packets": packets_path,
            "selection_key": key_path,
            "output_schema": schema_path,
        },
        version=VERSION,
        complete=True,
        reviewer_kind="independent_third_model_proxy",
        requested_model=requested_model,
        generation_count=len(generations),
        dual_judge_disagreement_union_count=len(disagreements),
        agreement_universe_count=len(agreements),
        agreement_sample_fraction=agreement_sample_fraction,
        agreement_sample_count=len(sampled_agreements),
        packet_count=len(packets),
        disagreement_field_counts=dict(sorted(disagreement_counts.items())),
        selected_by_model_condition=dict(sorted(selected_by_cell.items())),
        selection_seed=seed,
        prompt_safe_packet_excludes=[
            "evaluated_model",
            "condition",
            "prior_judge_identity",
            "prior_judge_scores",
            "hidden_labels",
        ],
        human_validity_claim_eligible=False,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def _kappa(left: list[Any], right: list[Any]) -> float | None:
    if len(left) != len(right) or not left:
        return None
    categories = sorted(set(left) | set(right), key=str)
    observed = sum(a == b for a, b in zip(left, right)) / len(left)
    left_counts = Counter(left)
    right_counts = Counter(right)
    expected = sum(
        (left_counts[value] / len(left)) * (right_counts[value] / len(right))
        for value in categories
    )
    if expected == 1:
        return 1.0 if observed == 1 else None
    return (observed - expected) / (1 - expected)


def _field_value(row: dict[str, Any], field: str) -> Any:
    if field in RUBRIC_FIELDS:
        return row["rubric"][field]
    return row[field]


def _resolved_ordinal(first: int, second: int, third: int) -> int:
    return sorted((first, second, third))[1]


def _resolved_bool(first: bool, second: bool, third: bool) -> bool:
    return sum((first, second, third)) >= 2


def _paired_effects(rows: list[dict[str, Any]]) -> dict[str, Any]:
    cells = {
        (row["evaluated_model"], row["item_id"], row["condition"]): row[
            "executability_score"
        ]
        for row in rows
    }
    contrasts: dict[str, dict[str, Any]] = {}
    for left, right in (("E2", "E0"), ("E2", "E1"), ("E2", "E3")):
        by_model: dict[str, list[float]] = defaultdict(list)
        for model, item_id, condition in list(cells):
            if condition != left:
                continue
            left_key = (model, item_id, left)
            right_key = (model, item_id, right)
            if right_key in cells:
                by_model[model].append(cells[left_key] - cells[right_key])
        effects = {
            model: sum(values) / len(values)
            for model, values in sorted(by_model.items())
            if values
        }
        contrasts[f"{left}-{right}"] = {
            "mean_model_effect": (
                sum(effects.values()) / len(effects) if effects else None
            ),
            "positive_model_count": sum(value > 0 for value in effects.values()),
            "model_count": len(effects),
            "per_model_effect": effects,
        }
    return contrasts


def import_dataset_b_proxy_validity_outputs(
    *,
    packets_path: Path,
    selection_key_path: Path,
    external_outputs_path: Path,
    generations_path: Path,
    scores_path: Path,
    output_dir: Path,
    requested_model: str,
) -> dict[str, Any]:
    """Validate third-model outputs and compute proxy-only sensitivity results."""
    requested_model = normalize_space(requested_model)
    packets = _index(read_jsonl(packets_path), "score_packet_id", "third-model packets")
    key = _index(read_jsonl(selection_key_path), "score_packet_id", "third-model selection key")
    outputs = _index(read_jsonl(external_outputs_path), "score_packet_id", "third-model outputs")
    generations = _index(read_jsonl(generations_path), "generation_id", "Dataset B generations")
    pairs = _score_pairs(read_jsonl(scores_path))
    if set(packets) != set(key) or set(packets) != set(outputs):
        raise R5DataError("third-model packet, key, and output coverage differ")
    if set(generations) != set(pairs):
        raise R5DataError("generation and dual-score coverage differ")

    third_by_generation: dict[str, dict[str, Any]] = {}
    selected_rows: list[dict[str, Any]] = []
    for packet_id in sorted(packets):
        output = outputs[packet_id]
        if output.get("requested_model") != requested_model or output.get("actual_model") != requested_model:
            raise R5DataError(f"{packet_id}: third-model provenance mismatch")
        call = output.get("call")
        if not isinstance(call, dict) or call.get("packet_sha256") != packets[packet_id].get("packet_sha256"):
            raise R5DataError(f"{packet_id}: third-model packet hash mismatch")
        response = validate_judge_output(output.get("response") or {})
        generation_id = normalize_space(key[packet_id].get("generation_id"))
        if generation_id not in generations or generation_id in third_by_generation:
            raise R5DataError(f"{packet_id}: invalid or duplicate generation_id")
        third_by_generation[generation_id] = response
        selected_rows.append(
            {
                **key[packet_id],
                "third_model": requested_model,
                "third_model_score": response,
                "third_model_call": call,
            }
        )

    audit_agreement: dict[str, dict[str, Any]] = {}
    agreement_sample = [
        row for row in selected_rows
        if row["selection_stratum"] == "stratified_agreement_sample"
    ]
    for field in (*RUBRIC_FIELDS, "overall_actionability", "unsupported_dependency"):
        consensus = [_field_value(row["judge_a"], field) for row in agreement_sample]
        third = [_field_value(row["third_model_score"], field) for row in agreement_sample]
        audit_agreement[field] = {
            "n": len(consensus),
            "exact_agreement": (
                sum(a == b for a, b in zip(consensus, third)) / len(consensus)
                if consensus
                else None
            ),
            "cohen_kappa": _kappa(consensus, third),
        }

    resolved_rows: list[dict[str, Any]] = []
    resolution_counts: Counter[str] = Counter()
    original_rows: list[dict[str, Any]] = []
    for generation_id, generation in generations.items():
        first, second = pairs[generation_id]
        third = third_by_generation.get(generation_id)
        rubric: dict[str, float | int] = {}
        original_rubric = {
            field: (first["rubric"][field] + second["rubric"][field]) / 2
            for field in RUBRIC_FIELDS
        }
        if third is None:
            rubric = original_rubric
            overall: float | int = (
                first["overall_actionability"] + second["overall_actionability"]
            ) / 2
            unsupported_rate = (
                int(first["unsupported_dependency"])
                + int(second["unsupported_dependency"])
            ) / 2
            resolution_method = "dual_judge_mean_unreviewed_agreement"
        else:
            rubric = {
                field: _resolved_ordinal(
                    first["rubric"][field],
                    second["rubric"][field],
                    third["rubric"][field],
                )
                for field in RUBRIC_FIELDS
            }
            overall = _resolved_ordinal(
                first["overall_actionability"],
                second["overall_actionability"],
                third["overall_actionability"],
            )
            unsupported_rate = float(
                _resolved_bool(
                    first["unsupported_dependency"],
                    second["unsupported_dependency"],
                    third["unsupported_dependency"],
                )
            )
            resolution_method = "three_model_fieldwise_median_or_majority"
            resolution_counts.update(
                field
                for field in (*RUBRIC_FIELDS, "overall_actionability", "unsupported_dependency")
                if _field_value(first, field) != _field_value(second, field)
            )
        item_id = normalize_space(generation.get("item_id"))
        model = normalize_space(generation.get("model") or generation.get("evaluated_model"))
        condition = normalize_space(generation.get("condition")).upper()
        resolved_rows.append(
            {
                "generation_id": generation_id,
                "item_id": item_id,
                "evaluated_model": model,
                "condition": condition,
                "executability_score": sum(float(value) for value in rubric.values())
                / (2 * len(RUBRIC_FIELDS)),
                "overall_actionability": overall,
                "unsupported_dependency_rate": unsupported_rate,
                "rubric": rubric,
                "resolution_method": resolution_method,
            }
        )
        original_rows.append(
            {
                "generation_id": generation_id,
                "item_id": item_id,
                "evaluated_model": model,
                "condition": condition,
                "executability_score": sum(original_rubric.values())
                / (2 * len(RUBRIC_FIELDS)),
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    selected_path = write_jsonl(output_dir / "selected_third_model_reviews.jsonl", selected_rows)
    resolved_path = write_jsonl(output_dir / "proxy_resolved_generation_metrics.jsonl", resolved_rows)
    agreement_path = write_json(output_dir / "agreement_sample_summary.json", audit_agreement)
    effects = {
        "original_dual_judge": _paired_effects(original_rows),
        "third_model_proxy_resolved": _paired_effects(resolved_rows),
    }
    effects_path = write_json(output_dir / "contrast_sensitivity.json", effects)
    manifest = artifact_manifest(
        {
            "packets": packets_path,
            "selection_key": selection_key_path,
            "external_outputs": external_outputs_path,
            "generations": generations_path,
            "dual_judge_scores": scores_path,
            "selected_third_model_reviews": selected_path,
            "proxy_resolved_generation_metrics": resolved_path,
            "agreement_sample_summary": agreement_path,
            "contrast_sensitivity": effects_path,
        },
        version=VERSION,
        complete=True,
        reviewer_kind="independent_third_model_proxy",
        third_model=requested_model,
        selected_review_count=len(selected_rows),
        agreement_sample_count=len(agreement_sample),
        disagreement_review_count=len(selected_rows) - len(agreement_sample),
        resolved_disagreement_field_counts=dict(sorted(resolution_counts.items())),
        human_validity_claim_eligible=False,
        analysis_role="model_proxy_robustness_sensitivity_only",
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest

