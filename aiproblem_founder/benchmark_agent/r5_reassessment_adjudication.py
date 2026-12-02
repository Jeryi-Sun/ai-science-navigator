"""Agreement, adjudication, and application of blind R5 model reviews."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Callable

from .r5_family_dedup import materialize_family_assignments
from .r5_io import (
    R5DataError,
    artifact_manifest,
    read_json,
    read_jsonl,
    write_json,
    write_jsonl,
)
from .r5_reassessment import (
    ENABLING_DIMENSIONS,
    aggregate_reassessment_by_role,
    classify_reassessment,
)
from .r5_schema import normalize_space


ADJUDICATION_VERSION = "r5-blind-model-review-adjudication-v2"
AUDIT_TYPES = ("breakthrough", "duplicates", "ordinary_stratified")
_LABEL_FIELDS = {
    "breakthrough": (
        "human_scientific_problem_solvedness",
        "human_ai_solvedness",
        "human_breakthrough_is_exact_solution",
        "human_disposition",
        "human_evidence_urls",
    ),
    "duplicates": (
        "human_same_family",
        "human_matched_objective",
        "human_matched_endpoint",
        "human_matched_evaluation_protocol",
    ),
    "ordinary_stratified": (
        "human_scientific_problem_solvedness",
        "human_ai_solvedness",
        "human_enabling_conditions",
        "human_maturity_class",
        "human_primary_bottleneck",
    ),
}


def _index(rows: list[dict[str, Any]], *, source: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        annotation_id = normalize_space(row.get("annotation_id"))
        if not annotation_id or annotation_id in result:
            raise R5DataError(
                f"{source}: missing or duplicate annotation ID {annotation_id!r}"
            )
        result[annotation_id] = row
    return result


def _visible_fields(row: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in row.items()
        if not key.startswith("human_") and key != "notes"
    }


def _labels(audit_type: str, row: dict[str, Any]) -> dict[str, Any]:
    return {field: row.get(field) for field in _LABEL_FIELDS[audit_type]}


def _provider_decisions(
    *, audit_root: Path, audit_type: str
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    packet_dir = audit_root / audit_type
    path = packet_dir / "provider_refusals.jsonl"
    if not path.exists():
        return {}, {}
    records = _index(read_jsonl(path), source="provider refusal records")
    source_ids = {
        row["annotation_id"]
        for row in read_jsonl(packet_dir / "source_snapshot.jsonl")
    }
    unknown = set(records) - source_ids
    if unknown:
        raise R5DataError(f"provider refusal records reference unknown IDs: {sorted(unknown)}")

    fallback_records: dict[str, dict[str, Any]] = {}
    exclusion_records: dict[str, dict[str, Any]] = {}
    for annotation_id, record in records.items():
        if record.get("benchmark_disposition") or record.get("exclusion_reason"):
            exclusion_records[annotation_id] = record
            continue
        if record.get("audit_type") != audit_type:
            raise R5DataError(f"{annotation_id}: fallback audit type is inconsistent")
        if not normalize_space(record.get("provider")):
            raise R5DataError(f"{annotation_id}: fallback provider is missing")
        if not normalize_space(record.get("refusal_class")):
            raise R5DataError(f"{annotation_id}: fallback refusal class is missing")
        if not normalize_space(record.get("handling")):
            raise R5DataError(f"{annotation_id}: fallback handling is missing")
        refusals = record.get("refusals")
        if not isinstance(refusals, list) or not refusals:
            raise R5DataError(f"{annotation_id}: fallback refusals are missing")
        refused_models: set[str] = set()
        for refusal in refusals:
            if not isinstance(refusal, dict):
                raise R5DataError(f"{annotation_id}: malformed fallback refusal")
            model = normalize_space(refusal.get("model"))
            request_id = normalize_space(refusal.get("request_id"))
            if not model or not request_id or model in refused_models:
                raise R5DataError(f"{annotation_id}: invalid fallback refusal provenance")
            refused_models.add(model)
        fallback_records[annotation_id] = record

    if not exclusion_records:
        return {}, fallback_records
    if audit_type != "breakthrough":
        raise R5DataError("provider-policy exclusions are allowed only for breakthrough audit")
    keys = _index(
        read_jsonl(packet_dir / "annotation_key.hidden.jsonl"),
        source="breakthrough hidden key",
    )
    unknown = set(exclusion_records) - set(keys)
    if unknown:
        raise R5DataError(f"provider refusal records reference unknown IDs: {sorted(unknown)}")

    acceptance = read_json(audit_root.parent / "acceptance_report.json")
    mandatory_ids = set(
        (acceptance.get("diagnostics") or {}).get(
            "extension2_breakthrough_item_ids"
        ) or []
    )
    if len(mandatory_ids) != 15:
        raise R5DataError(
            "provider exclusions require the frozen 15-item extension-2 diagnostic"
        )
    reassessments = {
        normalize_space(row.get("item_id")): row
        for row in read_jsonl(audit_root.parent / "assessment/reassessments.jsonl")
    }
    output: dict[str, dict[str, Any]] = {}
    for annotation_id, record in exclusion_records.items():
        if record.get("exclusion_reason") != "provider_policy_refusal":
            raise R5DataError(f"{annotation_id}: unsupported exclusion reason")
        if record.get("benchmark_disposition") != "exclude_from_benchmark":
            raise R5DataError(f"{annotation_id}: provider refusal must exclude benchmark item")
        item_id = normalize_space(keys[annotation_id].get("item_id"))
        if item_id in mandatory_ids:
            raise R5DataError(
                f"{annotation_id}: mandatory extension-2 breakthrough cannot be excluded"
            )
        item = reassessments.get(item_id)
        if not item or item.get("sample_role") != "enrichment":
            raise R5DataError(
                f"{annotation_id}: only an enrichment item may be provider-excluded"
            )
        refusals = record.get("reviewer_refusals")
        if not isinstance(refusals, dict) or set(refusals) != {"a", "b"}:
            raise R5DataError(f"{annotation_id}: both reviewer refusals are required")
        for reviewer, refusal in refusals.items():
            if not isinstance(refusal, dict):
                raise R5DataError(f"{annotation_id}: malformed reviewer {reviewer} refusal")
            for field in ("requested_model", "actual_model", "request_id"):
                if not normalize_space(refusal.get(field)):
                    raise R5DataError(
                        f"{annotation_id}: reviewer {reviewer} refusal lacks {field}"
                    )
        if refusals["a"]["actual_model"] == refusals["b"]["actual_model"]:
            raise R5DataError(f"{annotation_id}: refusal models must be distinct")
        output[annotation_id] = {**record, "item_id": item_id}
    return output, fallback_records


def _provider_exclusions(
    *, audit_root: Path, audit_type: str
) -> dict[str, dict[str, Any]]:
    exclusions, _ = _provider_decisions(
        audit_root=audit_root, audit_type=audit_type
    )
    return exclusions


def _validate_reviewer_packet(
    *,
    audit_type: str,
    source_rows: list[dict[str, Any]],
    reviewer_rows: list[dict[str, Any]],
    reviewer_name: str,
    label_validator: Callable[[str, list[dict[str, Any]], dict[str, Any]], Any],
) -> dict[str, dict[str, Any]]:
    source_by_id = _index(source_rows, source=f"{audit_type} source snapshot")
    reviewer_by_id = _index(
        reviewer_rows, source=f"{audit_type} reviewer {reviewer_name}"
    )
    if set(reviewer_by_id) != set(source_by_id):
        raise R5DataError(
            f"{audit_type} reviewer {reviewer_name} coverage does not match snapshot"
        )
    translated: list[dict[str, Any]] = []
    for source in source_rows:
        annotation_id = source["annotation_id"]
        reviewer = reviewer_by_id[annotation_id]
        if _visible_fields(reviewer) != source:
            raise R5DataError(
                f"{audit_type} reviewer {reviewer_name} altered frozen source "
                f"{annotation_id}"
            )
        if audit_type == "breakthrough":
            translated.append({
                "annotation_id": annotation_id,
                "scientific_problem_solvedness": reviewer.get(
                    "human_scientific_problem_solvedness"
                ),
                "ai_solvedness": reviewer.get("human_ai_solvedness"),
                "breakthrough_is_exact_solution": reviewer.get(
                    "human_breakthrough_is_exact_solution"
                ),
                "disposition": reviewer.get("human_disposition"),
                "evidence_urls": reviewer.get("human_evidence_urls"),
                "confidence": reviewer.get("human_confidence"),
                "notes": reviewer.get("notes"),
            })
        elif audit_type == "duplicates":
            translated.append({
                "annotation_id": annotation_id,
                "same_family": reviewer.get("human_same_family"),
                "matched_objective": reviewer.get("human_matched_objective"),
                "matched_endpoint": reviewer.get("human_matched_endpoint"),
                "matched_evaluation_protocol": reviewer.get(
                    "human_matched_evaluation_protocol"
                ),
                "confidence": reviewer.get("human_confidence"),
                "notes": reviewer.get("notes"),
            })
        else:
            enabling_conditions = reviewer.get("human_enabling_conditions")
            if isinstance(enabling_conditions, dict):
                enabling_conditions = {
                    dimension: enabling_conditions.get(dimension)
                    for dimension in ENABLING_DIMENSIONS
                    if dimension != "evidence_quality"
                }
            translated.append({
                "annotation_id": annotation_id,
                "scientific_problem_solvedness": reviewer.get(
                    "human_scientific_problem_solvedness"
                ),
                "ai_solvedness": reviewer.get("human_ai_solvedness"),
                "enabling_conditions": enabling_conditions,
                "primary_bottleneck": reviewer.get("human_primary_bottleneck"),
                "confidence": reviewer.get("human_confidence"),
                "notes": reviewer.get("notes"),
            })
    label_validator(audit_type, source_rows, {"reviews": translated})
    return reviewer_by_id


def build_review_agreement(
    *,
    audit_root: Path,
    audit_type: str,
    label_validator: Callable[[str, list[dict[str, Any]], dict[str, Any]], Any],
) -> dict[str, Any]:
    if audit_type not in AUDIT_TYPES:
        raise R5DataError(f"unknown audit type {audit_type!r}")
    packet_dir = audit_root / audit_type
    all_source_rows = read_jsonl(packet_dir / "source_snapshot.jsonl")
    all_source_annotation_ids = {
        row["annotation_id"] for row in all_source_rows
    }
    exclusions, provider_fallbacks = _provider_decisions(
        audit_root=audit_root, audit_type=audit_type
    )
    exclusion_ids = set(exclusions)
    reviewed_annotation_ids = all_source_annotation_ids - exclusion_ids
    if not reviewed_annotation_ids:
        raise R5DataError(f"{audit_type}: no independently reviewed items remain")
    reviewer_manifests = {
        reviewer: read_json(packet_dir / f"reviewer_{reviewer}.run_manifest.json")
        for reviewer in ("a", "b")
    }
    for reviewer, manifest in reviewer_manifests.items():
        skipped = set(manifest.get("intentionally_skipped_annotation_ids") or [])
        if skipped != exclusion_ids:
            raise R5DataError(
                f"{audit_type} reviewer {reviewer} skipped IDs do not match "
                "documented provider refusals"
            )
        if manifest.get("complete") is not True and not exclusions:
            raise R5DataError(f"{audit_type} reviewer {reviewer} run is incomplete")
        completed_items = manifest.get("completed_items")
        if completed_items is not None and int(completed_items) != len(
            reviewed_annotation_ids
        ):
            raise R5DataError(
                f"{audit_type} reviewer {reviewer} completed-item count is inconsistent"
            )
        if manifest.get("reviewer_kind") != "independent_model_review":
            raise R5DataError(f"{audit_type} reviewer {reviewer} has wrong provenance")
    reviewer_models = {
        reviewer: normalize_space(manifest.get("requested_model"))
        for reviewer, manifest in reviewer_manifests.items()
    }
    if not all(reviewer_models.values()) or len(set(reviewer_models.values())) != 2:
        raise R5DataError(
            f"{audit_type} requires two distinct reviewer models: {reviewer_models}"
        )
    reviewer_primary_models = {
        reviewer: tuple(manifest.get("primary_model_ids") or [])
        for reviewer, manifest in reviewer_manifests.items()
    }
    if any(not models for models in reviewer_primary_models.values()):
        raise R5DataError(
            f"{audit_type} requires verified primary models per reviewer: "
            f"{reviewer_primary_models}"
        )
    annotation_models = {
        reviewer: manifest.get("annotation_primary_models") or {}
        for reviewer, manifest in reviewer_manifests.items()
    }
    if any(
        set(values) != reviewed_annotation_ids
        for values in annotation_models.values()
    ):
        raise R5DataError(
            f"{audit_type} per-item model provenance is incomplete"
        )
    for annotation_id, exclusion in exclusions.items():
        for reviewer, refusal in exclusion["reviewer_refusals"].items():
            manifest = reviewer_manifests[reviewer]
            if refusal["requested_model"] != manifest.get("requested_model"):
                raise R5DataError(
                    f"{annotation_id}: refusal requested model conflicts with manifest"
                )
            if refusal["actual_model"] not in set(
                manifest.get("primary_model_ids") or []
            ):
                raise R5DataError(
                    f"{annotation_id}: refusal actual model conflicts with manifest"
                )
    same_model_items = sorted(
        annotation_id
        for annotation_id in reviewed_annotation_ids
        if annotation_models["a"][annotation_id]
        == annotation_models["b"][annotation_id]
    )
    if same_model_items:
        raise R5DataError(
            f"{audit_type} uses the same model for both reviewers on "
            f"{same_model_items[:5]}"
        )
    if provider_fallbacks:
        reviewer_calls = {
            reviewer: read_jsonl(packet_dir / f"reviewer_{reviewer}.model_calls.jsonl")
            for reviewer in ("a", "b")
        }
        for annotation_id, record in provider_fallbacks.items():
            for refusal in record["refusals"]:
                refused_model = normalize_space(refusal.get("model"))
                matching_reviewers = [
                    reviewer
                    for reviewer, models in reviewer_primary_models.items()
                    if refused_model in models
                ]
                if len(matching_reviewers) != 1:
                    raise R5DataError(
                        f"{annotation_id}: refused model {refused_model!r} does not "
                        "identify exactly one reviewer"
                    )
                reviewer = matching_reviewers[0]
                replacement_model = annotation_models[reviewer][annotation_id]
                if replacement_model == refused_model:
                    raise R5DataError(
                        f"{annotation_id}: refusal was not replaced by a distinct model"
                    )
                fallback_calls = [
                    call
                    for call in reviewer_calls[reviewer]
                    if annotation_id in (call.get("annotation_ids") or [])
                    and call.get("fallback_reason")
                    == "provider_policy_refusal"
                ]
                if len(fallback_calls) != 1:
                    raise R5DataError(
                        f"{annotation_id}: expected one recorded fallback model call"
                    )
                fallback_call = fallback_calls[0]
                if normalize_space(fallback_call.get("requested_model")) != replacement_model:
                    raise R5DataError(
                        f"{annotation_id}: fallback call model conflicts with manifest"
                    )
                actual_models = set(
                    (fallback_call.get("actual_model_usage") or {}).keys()
                )
                if actual_models != {replacement_model}:
                    raise R5DataError(
                        f"{annotation_id}: fallback actual model provenance is invalid"
                    )
    source_rows = [
        row for row in all_source_rows
        if row["annotation_id"] in reviewed_annotation_ids
    ]
    reviewer_rows = {
        reviewer: [
            row
            for row in read_jsonl(packet_dir / f"reviewer_{reviewer}.jsonl")
            if row.get("annotation_id") in reviewed_annotation_ids
        ]
        for reviewer in ("a", "b")
    }
    reviewer_a = _validate_reviewer_packet(
        audit_type=audit_type,
        source_rows=source_rows,
        reviewer_rows=reviewer_rows["a"],
        reviewer_name="a",
        label_validator=label_validator,
    )
    reviewer_b = _validate_reviewer_packet(
        audit_type=audit_type,
        source_rows=source_rows,
        reviewer_rows=reviewer_rows["b"],
        reviewer_name="b",
        label_validator=label_validator,
    )
    agreements: list[dict[str, Any]] = []
    disagreements: list[dict[str, Any]] = []
    field_agreements = Counter()
    for source in source_rows:
        annotation_id = source["annotation_id"]
        labels_a = _labels(audit_type, reviewer_a[annotation_id])
        labels_b = _labels(audit_type, reviewer_b[annotation_id])
        matching_fields = {
            field: labels_a[field] == labels_b[field]
            for field in _LABEL_FIELDS[audit_type]
        }
        field_agreements.update(
            field for field, matches in matching_fields.items() if matches
        )
        entry = {
            "annotation_id": annotation_id,
            "exact_label_agreement": all(matching_fields.values()),
            "field_agreement": matching_fields,
        }
        if entry["exact_label_agreement"]:
            agreements.append({
                **entry,
                **labels_a,
                "human_confidence": min(
                    float(reviewer_a[annotation_id]["human_confidence"]),
                    float(reviewer_b[annotation_id]["human_confidence"]),
                ),
                "notes": (
                    "Reviewer A: " + normalize_space(reviewer_a[annotation_id]["notes"])
                    + " Reviewer B: "
                    + normalize_space(reviewer_b[annotation_id]["notes"])
                ),
                "decision_source": "independent_review_agreement",
            })
        else:
            disagreements.append({
                **source,
                "reviewer_a_labels": {
                    **labels_a,
                    "human_confidence": reviewer_a[annotation_id]["human_confidence"],
                    "notes": reviewer_a[annotation_id]["notes"],
                },
                "reviewer_b_labels": {
                    **labels_b,
                    "human_confidence": reviewer_b[annotation_id]["human_confidence"],
                    "notes": reviewer_b[annotation_id]["notes"],
                },
                **{field: None for field in _LABEL_FIELDS[audit_type]},
                "human_confidence": None,
                "notes": "",
            })
    agreement_path = write_jsonl(packet_dir / "agreed_labels.jsonl", agreements)
    disagreement_path = write_jsonl(
        packet_dir / "adjudicator_source_snapshot.jsonl", disagreements
    )
    exclusion_path = write_jsonl(
        packet_dir / "excluded_items.jsonl", list(exclusions.values())
    )
    reviewed_n = len(source_rows)
    report = {
        "adjudication_version": ADJUDICATION_VERSION,
        "audit_type": audit_type,
        "total_items": len(all_source_rows),
        "reviewed_items": reviewed_n,
        "excluded_items": len(exclusions),
        "provider_fallback_items": len(provider_fallbacks),
        "provider_fallback_annotation_ids": sorted(provider_fallbacks),
        "exact_agreement_items": len(agreements),
        "disagreement_items": len(disagreements),
        "exact_agreement_rate": len(agreements) / reviewed_n,
        "field_agreement_rates": {
            field: field_agreements[field] / reviewed_n
            for field in _LABEL_FIELDS[audit_type]
        },
        "reviewer_models": reviewer_models,
        "reviewer_primary_models": reviewer_primary_models,
    }
    write_json(packet_dir / "agreement_report.json", report)
    agreement_artifacts = {
        "source_snapshot": packet_dir / "source_snapshot.jsonl",
        "reviewer_a": packet_dir / "reviewer_a.jsonl",
        "reviewer_b": packet_dir / "reviewer_b.jsonl",
        "agreed_labels": agreement_path,
        "adjudicator_source_snapshot": disagreement_path,
        "excluded_items": exclusion_path,
    }
    refusal_path = packet_dir / "provider_refusals.jsonl"
    if refusal_path.exists():
        agreement_artifacts["provider_refusals"] = refusal_path
    write_json(
        packet_dir / "agreement_manifest.json",
        artifact_manifest(
            agreement_artifacts,
            **report,
            adjudication_pending=bool(disagreements),
        ),
    )
    return report


def _final_labels(
    *, audit_root: Path, audit_type: str
) -> list[dict[str, Any]]:
    packet_dir = audit_root / audit_type
    agreements = read_jsonl(packet_dir / "agreed_labels.jsonl")
    disagreement_sources = read_jsonl(
        packet_dir / "adjudicator_source_snapshot.jsonl"
    )
    if not disagreement_sources:
        return agreements
    adjudicator_path = packet_dir / "adjudicator.jsonl"
    if not adjudicator_path.exists():
        raise R5DataError(
            f"{audit_type}: {len(disagreement_sources)} disagreements remain unadjudicated"
        )
    source_by_id = _index(
        disagreement_sources, source=f"{audit_type} adjudicator source"
    )
    adjudicated = _index(
        read_jsonl(adjudicator_path), source=f"{audit_type} adjudicator output"
    )
    if set(adjudicated) != set(source_by_id):
        raise R5DataError(f"{audit_type}: adjudicator coverage is incomplete")
    final = list(agreements)
    for annotation_id in source_by_id:
        row = adjudicated[annotation_id]
        visible = {
            key: value
            for key, value in row.items()
            if not key.startswith("human_") and key != "notes"
        }
        if visible != {
            key: value
            for key, value in source_by_id[annotation_id].items()
            if not key.startswith("human_") and key != "notes"
        }:
            raise R5DataError(
                f"{audit_type}: adjudicator altered frozen disagreement {annotation_id}"
            )
        if any(row.get(field) is None for field in _LABEL_FIELDS[audit_type]):
            raise R5DataError(f"{audit_type}: incomplete adjudication {annotation_id}")
        if row.get("human_confidence") is None or not normalize_space(row.get("notes")):
            raise R5DataError(f"{audit_type}: incomplete adjudication {annotation_id}")
        final.append({
            "annotation_id": annotation_id,
            **_labels(audit_type, row),
            "human_confidence": row["human_confidence"],
            "notes": row["notes"],
            "decision_source": "independent_model_adjudication",
        })
    return final


def _source_ai_urls(source: dict[str, Any]) -> set[str]:
    return {
        normalize_space(row.get("url"))
        for row in source.get("sources") or []
        if isinstance(row, dict)
        and normalize_space(row.get("ai_primary_method")).lower() == "yes"
        and normalize_space(row.get("url"))
    }


def _apply_breakthrough_labels(
    *,
    reassessments: list[dict[str, Any]],
    audit_root: Path,
    final_labels: list[dict[str, Any]],
    exclusions: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    packet_dir = audit_root / "breakthrough"
    keys = _index(
        read_jsonl(packet_dir / "annotation_key.hidden.jsonl"),
        source="breakthrough hidden key",
    )
    sources = _index(
        read_jsonl(packet_dir / "source_snapshot.jsonl"),
        source="breakthrough source snapshot",
    )
    labels = _index(final_labels, source="breakthrough final labels")
    exclusion_ids = set(exclusions)
    if set(labels) & exclusion_ids:
        raise R5DataError("breakthrough item cannot be both reviewed and excluded")
    if set(labels) | exclusion_ids != set(keys) or set(keys) != set(sources):
        raise R5DataError("breakthrough final labels do not cover the blinded audit")
    labels_by_item = {
        normalize_space(keys[annotation_id].get("item_id")): (
            annotation_id,
            labels[annotation_id],
            sources[annotation_id],
        )
        for annotation_id in labels
    }
    exclusions_by_item = {
        normalize_space(keys[annotation_id].get("item_id")): exclusion
        for annotation_id, exclusion in exclusions.items()
    }
    output: list[dict[str, Any]] = []
    for row in reassessments:
        item_id = normalize_space(row.get("item_id"))
        if item_id in exclusions_by_item:
            exclusion = exclusions_by_item[item_id]
            output.append({
                **row,
                "blind_review_excluded": True,
                "benchmark_eligible": False,
                "exclusion_reason": exclusion["exclusion_reason"],
                "exclusion_annotation_id": exclusion["annotation_id"],
            })
            continue
        if item_id not in labels_by_item:
            output.append(row)
            continue
        annotation_id, label, source = labels_by_item[item_id]
        scientific_level = int(label["human_scientific_problem_solvedness"])
        ai_level = int(label["human_ai_solvedness"])
        evidence_urls = list(label["human_evidence_urls"])
        ai_urls = sorted(set(evidence_urls) & _source_ai_urls(source))
        confidence = float(label["human_confidence"])
        reviewed = {
            **row,
            "scientific_problem_solvedness": {
                **row["scientific_problem_solvedness"],
                "level": scientific_level,
                "key_evidence_urls": evidence_urls if scientific_level > 1 else [],
                "reasoning": label["notes"],
                "confidence": confidence,
            },
            "ai_solvedness": {
                **row["ai_solvedness"],
                "level": ai_level,
                "key_evidence_urls": ai_urls if ai_level > 1 else [],
                "reasoning": label["notes"],
                "confidence": confidence,
            },
            "blind_review_adjudication": {
                "annotation_id": annotation_id,
                "version": ADJUDICATION_VERSION,
                "decision_source": label["decision_source"],
                "breakthrough_is_exact_solution": label[
                    "human_breakthrough_is_exact_solution"
                ],
                "disposition": label["human_disposition"],
            },
        }
        reviewed.update(classify_reassessment(reviewed))
        output.append(reviewed)
    if set(labels_by_item) != {
        row["item_id"] for row in output if row["item_id"] in labels_by_item
    }:
        raise R5DataError("breakthrough hidden key references unknown reassessment items")
    if set(exclusions_by_item) != {
        row["item_id"] for row in output if row["item_id"] in exclusions_by_item
    }:
        raise R5DataError("provider exclusion references unknown reassessment item")
    return output


def _ordinary_validation_report(
    *,
    reassessments: list[dict[str, Any]],
    audit_root: Path,
    final_labels: list[dict[str, Any]],
) -> dict[str, Any]:
    packet_dir = audit_root / "ordinary_stratified"
    keys = _index(
        read_jsonl(packet_dir / "annotation_key.hidden.jsonl"),
        source="ordinary hidden key",
    )
    labels = _index(final_labels, source="ordinary final labels")
    by_item = {row["item_id"]: row for row in reassessments}
    if set(labels) != set(keys):
        raise R5DataError("ordinary final labels do not cover the blinded sample")
    science_matches = 0
    ai_matches = 0
    maturity_matches = 0
    condition_matches = Counter()
    pairs: list[dict[str, Any]] = []
    for annotation_id, label in labels.items():
        item_id = normalize_space(keys[annotation_id].get("item_id"))
        if item_id not in by_item:
            raise R5DataError(f"ordinary audit references unknown item {item_id}")
        machine = by_item[item_id]
        science_match = int(machine["scientific_problem_solvedness"]["level"]) == int(
            label["human_scientific_problem_solvedness"]
        )
        ai_match = int(machine["ai_solvedness"]["level"]) == int(
            label["human_ai_solvedness"]
        )
        maturity_match = machine["maturity_class"] == label["human_maturity_class"]
        science_matches += science_match
        ai_matches += ai_match
        maturity_matches += maturity_match
        per_condition = {}
        for dimension in ENABLING_DIMENSIONS:
            matches = (
                machine["enabling_conditions"][dimension]["status"]
                == label["human_enabling_conditions"][dimension]
            )
            condition_matches[dimension] += matches
            per_condition[dimension] = matches
        pairs.append({
            "annotation_id": annotation_id,
            "item_id": item_id,
            "sample_role": machine["sample_role"],
            "scientific_solvedness_exact_match": science_match,
            "ai_solvedness_exact_match": ai_match,
            "maturity_class_exact_match": maturity_match,
            "enabling_condition_exact_match": per_condition,
        })
    total = len(labels)
    return {
        "audit_sample_size": total,
        "scientific_solvedness_exact_agreement": science_matches / total,
        "ai_solvedness_exact_agreement": ai_matches / total,
        "maturity_class_exact_agreement": maturity_matches / total,
        "enabling_condition_exact_agreement": {
            dimension: condition_matches[dimension] / total
            for dimension in ENABLING_DIMENSIONS
        },
        "pairwise": pairs,
        "interpretation": (
            "Validation of machine labels on a stratified audit sample; these labels "
            "are not substituted into the full dataset or used as prevalence weights."
        ),
    }


def finalize_blind_reviews(
    *,
    reassessments_path: Path,
    machine_candidate_pairs_path: Path,
    audit_root: Path,
    output_dir: Path,
    label_validator: Callable[[str, list[dict[str, Any]], dict[str, Any]], Any],
    merge_confidence: float = 0.0,
) -> dict[str, Any]:
    exclusions_by_type = {
        audit_type: _provider_exclusions(
            audit_root=audit_root, audit_type=audit_type
        )
        for audit_type in AUDIT_TYPES
    }
    final_by_type = {
        audit_type: _final_labels(audit_root=audit_root, audit_type=audit_type)
        for audit_type in AUDIT_TYPES
    }
    for audit_type, final_labels in final_by_type.items():
        excluded_ids = set(exclusions_by_type[audit_type])
        source_rows = [
            row
            for row in read_jsonl(audit_root / audit_type / "source_snapshot.jsonl")
            if row["annotation_id"] not in excluded_ids
        ]
        source_by_id = _index(source_rows, source=f"{audit_type} final source")
        labels_by_id = _index(final_labels, source=f"{audit_type} final labels")
        if set(source_by_id) != set(labels_by_id):
            raise R5DataError(f"{audit_type}: final label coverage is incomplete")
        reviewer_rows = [
            {
                **source,
                **{
                    field: labels_by_id[source["annotation_id"]][field]
                    for field in _LABEL_FIELDS[audit_type]
                },
                "human_confidence": labels_by_id[source["annotation_id"]][
                    "human_confidence"
                ],
                "notes": labels_by_id[source["annotation_id"]]["notes"],
            }
            for source in source_rows
        ]
        _validate_reviewer_packet(
            audit_type=audit_type,
            source_rows=source_rows,
            reviewer_rows=reviewer_rows,
            reviewer_name="final",
            label_validator=label_validator,
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    for audit_type, labels in final_by_type.items():
        write_jsonl(output_dir / f"{audit_type}_final_labels.jsonl", labels)

    reassessments = _apply_breakthrough_labels(
        reassessments=read_jsonl(reassessments_path),
        audit_root=audit_root,
        final_labels=final_by_type["breakthrough"],
        exclusions=exclusions_by_type["breakthrough"],
    )
    reassessment_output = write_jsonl(
        output_dir / "adjudicated_reassessments.jsonl", reassessments
    )

    duplicate_keys = _index(
        read_jsonl(audit_root / "duplicates/annotation_key.hidden.jsonl"),
        source="duplicate hidden key",
    )
    duplicate_labels = _index(
        final_by_type["duplicates"], source="duplicate final labels"
    )
    candidates = {
        tuple(sorted((row["left_item_id"], row["right_item_id"]))): row
        for row in read_jsonl(machine_candidate_pairs_path)
    }
    if set(duplicate_labels) != set(duplicate_keys):
        raise R5DataError("duplicate final labels do not cover hidden keys")
    decisions: list[dict[str, Any]] = []
    for annotation_id, label in duplicate_labels.items():
        key = duplicate_keys[annotation_id]
        pair = tuple(sorted((key["left_item_id"], key["right_item_id"])))
        if pair not in candidates:
            raise R5DataError(f"duplicate hidden key references unknown pair {pair}")
        same_family = bool(label["human_same_family"])
        facets = (
            bool(label["human_matched_objective"]),
            bool(label["human_matched_endpoint"]),
            bool(label["human_matched_evaluation_protocol"]),
        )
        if same_family and not all(facets):
            raise R5DataError(f"same-family final decision has deficient facets: {pair}")
        decisions.append({
            **candidates[pair],
            "same_family": same_family,
            "matched_objective": facets[0],
            "matched_endpoint": facets[1],
            "matched_evaluation_protocol": facets[2],
            "confidence": float(label["human_confidence"]),
            "reasoning": label["notes"],
            "adjudication_backend": label["decision_source"],
            "annotation_id": annotation_id,
        })
    if len(decisions) != len(candidates):
        raise R5DataError("final duplicate decisions do not cover machine candidates")
    family = materialize_family_assignments(
        reassessments, decisions, merge_confidence=merge_confidence
    )
    family_dir = output_dir / "family_dedup"
    family_dir.mkdir(parents=True, exist_ok=True)
    decision_path = write_jsonl(family_dir / "final_pair_decisions.jsonl", decisions)
    all_path = write_jsonl(family_dir / "all_items_with_family.jsonl", family["all_items"])
    retained_path = write_jsonl(
        family_dir / "deduplicated_items.jsonl", family["retained_items"]
    )
    merged_path = write_jsonl(
        family_dir / "merged_duplicates.jsonl", family["merged_duplicates"]
    )
    write_json(
        family_dir / "manifest.json",
        artifact_manifest(
            {
                "adjudicated_reassessments": reassessment_output,
                "final_pair_decisions": decision_path,
                "all_items_with_family": all_path,
                "deduplicated_items": retained_path,
                "merged_duplicates": merged_path,
            },
            adjudication_version=ADJUDICATION_VERSION,
            human_duplicate_audit_pending=False,
            **{
                key: family[key]
                for key in (
                    "merged_family_count",
                    "merged_duplicate_item_count",
                    "retained_item_count",
                    "exact_duplicates_remaining",
                    "prevalence_duplicate_family_count",
                    "prevalence_design_repair_required",
                    "family_split_leak_count",
                )
            },
        ),
    )
    aggregate = aggregate_reassessment_by_role(
        reassessments_path=retained_path,
        output_dir=output_dir / "role_aggregation",
    )
    ordinary_report = _ordinary_validation_report(
        reassessments=reassessments,
        audit_root=audit_root,
        final_labels=final_by_type["ordinary_stratified"],
    )
    write_json(output_dir / "ordinary_validation_report.json", ordinary_report)

    blockers: list[str] = []
    if family["prevalence_design_repair_required"]:
        blockers.append(
            "At least one adjudicated duplicate family contains multiple prevalence "
            "draws; family-level weighting or a replacement draw is required."
        )
    manifest = artifact_manifest(
        {
            "adjudicated_reassessments": reassessment_output,
            "deduplicated_items": retained_path,
            "final_pair_decisions": decision_path,
            "ordinary_validation_report": output_dir / "ordinary_validation_report.json",
            "role_aggregation_manifest": output_dir / "role_aggregation/manifest.json",
        },
        adjudication_version=ADJUDICATION_VERSION,
        blind_review_complete=True,
        publication_ready=not blockers,
        publication_blockers=blockers,
        provider_policy_excluded_items=sum(
            len(values) for values in exclusions_by_type.values()
        ),
        reassessment_items=len(reassessments),
        retained_items=family["retained_item_count"],
        role_counts=aggregate["role_counts"],
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest
