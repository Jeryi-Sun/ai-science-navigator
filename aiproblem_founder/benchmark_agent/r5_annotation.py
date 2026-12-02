"""Blind annotation packet creation and agreement checks for R5."""
from __future__ import annotations

import hashlib
import random
from collections import Counter
from pathlib import Path
from typing import Any

from .r5_io import R5DataError, artifact_manifest, read_jsonl, write_json, write_jsonl
from .r5_schema import normalize_space, validate_human_annotation


RETROSPECTIVE_ANNOTATION_SCHEMA_VERSION = "r5-retrospective-contribution-v2"
MATURITY_ANNOTATION_SCHEMA_VERSION = "r5-maturity-readiness-v2"
_MATURITY_SOURCE_FIELDS = (
    "annotation_id",
    "broad_domain",
    "research_question",
    "problem_description",
    "search_space_evidence",
    "objective_function_evidence",
    "data_or_simulator_evidence",
    "incumbent_bottleneck_evidence",
    "evidence_provenance_and_limitations",
    "reference_ids",
)
_MATURITY_LABEL_FIELDS = (
    "human_readiness_class",
    "readiness_target",
    "primary_bottleneck",
    "secondary_bottlenecks",
    "evidence_sufficient_for_label",
    "evidence_ids",
    "annotation_confidence",
    "question_discloses_target_method",
    "disclosed_method_phrase",
    "method_disclosure_risk",
    "notes",
)
_MATURITY_AGREEMENT_FIELDS = tuple(
    field
    for field in _MATURITY_LABEL_FIELDS
    if field not in {"annotation_confidence", "notes"}
)
_RETROSPECTIVE_SOURCE_FIELDS = (
    "annotation_id",
    "target_title",
    "target_doi",
    "pre_solution_research_question",
    "method_summary_seed",
    "methods_excerpt",
    "results_excerpt",
)


def _blind_id(item_id: str, seed: int) -> str:
    digest = hashlib.sha256(f"{seed}:{item_id}".encode("utf-8")).hexdigest()[:16]
    return f"ann_{digest}"


def _evidence_ids(references: list[Any]) -> list[str]:
    ids: list[str] = []
    for index, reference in enumerate(references, start=1):
        if isinstance(reference, dict):
            value = (
                reference.get("source_id")
                or reference.get("paper_id")
                or reference.get("url")
                or reference.get("doi")
            )
        else:
            value = ""
        ids.append(normalize_space(value) or f"ref_{index}")
    return ids


def export_annotation_packets(
    *, candidates_path: Path, output_dir: Path, seed: int = 20260716
) -> dict[str, Any]:
    candidates = read_jsonl(candidates_path)
    if not candidates:
        raise R5DataError("cannot export annotation packets from an empty candidate set")
    output_dir.mkdir(parents=True, exist_ok=True)
    packets: list[dict[str, Any]] = []
    key_rows: list[dict[str, Any]] = []
    seen_blind: set[str] = set()
    for row in candidates:
        item_id = normalize_space(row.get("item_id"))
        if not item_id:
            raise R5DataError("candidate missing item_id")
        blind_id = _blind_id(item_id, seed)
        if blind_id in seen_blind:
            raise R5DataError(f"blind ID collision: {blind_id}")
        seen_blind.add(blind_id)
        refs = row.get("references") or []
        packet = {
            "annotation_id": blind_id,
            "broad_domain": normalize_space(row.get("broad_domain")),
            "research_question": normalize_space(row.get("research_question")),
            "problem_description": normalize_space(row.get("problem_description")),
            "search_space_evidence": normalize_space(row.get("search_space_evidence")),
            "objective_function_evidence": normalize_space(row.get("objective_function_evidence")),
            "data_or_simulator_evidence": normalize_space(row.get("data_or_simulator_evidence")),
            "incumbent_bottleneck_evidence": normalize_space(row.get("incumbent_bottleneck_evidence")),
            "evidence_provenance_and_limitations": normalize_space(
                row.get("evidence_provenance_and_limitations")
            ),
            "reference_ids": _evidence_ids(refs),
            "human_readiness_class": "",
            "readiness_target": "",
            "primary_bottleneck": "",
            "secondary_bottlenecks": [],
            "evidence_sufficient_for_label": None,
            "evidence_ids": [],
            "annotation_confidence": None,
            "question_discloses_target_method": None,
            "disclosed_method_phrase": "",
            "method_disclosure_risk": "",
            "notes": "",
        }
        packets.append(packet)
        key_rows.append({
            "annotation_id": blind_id,
            "item_id": item_id,
            "agent3_overall_class": row.get("agent3_overall_class"),
            "agent3_scores": row.get("agent3_scores"),
            "solved_level": row.get("solved_level"),
        })
    random.Random(seed).shuffle(packets)
    reviewer_a = output_dir / "reviewer_a.jsonl"
    reviewer_b = output_dir / "reviewer_b.jsonl"
    source_snapshot = output_dir / "source_snapshot.jsonl"
    key_path = output_dir / "annotation_key.hidden.jsonl"
    write_jsonl(reviewer_a, packets)
    write_jsonl(reviewer_b, packets)
    write_jsonl(
        source_snapshot,
        [
            {field: packet.get(field) for field in _MATURITY_SOURCE_FIELDS}
            for packet in packets
        ],
    )
    write_jsonl(key_path, key_rows)
    manifest = artifact_manifest(
        {
            "reviewer_a": reviewer_a,
            "reviewer_b": reviewer_b,
            "source_snapshot": source_snapshot,
            "annotation_key": key_path,
        },
        source=str(candidates_path.resolve()),
        seed=seed,
        item_count=len(packets),
        annotation_schema_version=MATURITY_ANNOTATION_SCHEMA_VERSION,
        blinded_fields=["agent3_overall_class", "agent3_scores", "solved_level"],
    )
    write_json(output_dir / "annotation_manifest.json", manifest)
    return manifest


def _completed_annotations(path: Path) -> dict[str, dict[str, Any]]:
    rows = read_jsonl(path)
    index: dict[str, dict[str, Any]] = {}
    for row in rows:
        annotation_id = normalize_space(row.get("annotation_id"))
        if not annotation_id or annotation_id in index:
            raise R5DataError(f"missing or duplicate annotation_id in {path}: {annotation_id!r}")
        validate_human_annotation(row)
        if row.get("evidence_sufficient_for_label") is not True:
            raise R5DataError(f"annotation {annotation_id} is not evidence-sufficient")
        confidence = row.get("annotation_confidence")
        if not isinstance(confidence, (int, float)) or not 0 <= float(confidence) <= 1:
            raise R5DataError(f"annotation {annotation_id} has invalid confidence")
        reference_ids = row.get("reference_ids") or []
        evidence_ids = row.get("evidence_ids") or []
        if not isinstance(reference_ids, list) or not all(
            isinstance(value, str) and normalize_space(value) for value in reference_ids
        ):
            raise R5DataError(f"annotation {annotation_id} has invalid reference_ids")
        if not isinstance(evidence_ids, list) or not evidence_ids:
            raise R5DataError(f"annotation {annotation_id} must cite at least one evidence ID")
        if len(set(evidence_ids)) != len(evidence_ids) or not set(evidence_ids) <= set(reference_ids):
            raise R5DataError(
                f"annotation {annotation_id} evidence_ids must be unique reference_ids"
            )
        secondaries = row.get("secondary_bottlenecks") or []
        if len(set(secondaries)) != len(secondaries):
            raise R5DataError(f"annotation {annotation_id} has duplicate secondary bottlenecks")
        if row.get("primary_bottleneck") in secondaries:
            raise R5DataError(
                f"annotation {annotation_id} repeats the primary bottleneck as secondary"
            )
        index[annotation_id] = row
    return index


def _canonical_annotation_value(value: Any) -> Any:
    if isinstance(value, str):
        return normalize_space(value)
    if isinstance(value, list):
        return tuple(sorted(normalize_space(item) for item in value))
    return value


def _maturity_source_index(path: Path) -> dict[str, dict[str, Any]]:
    rows = read_jsonl(path)
    index: dict[str, dict[str, Any]] = {}
    for row in rows:
        annotation_id = normalize_space(row.get("annotation_id"))
        if not annotation_id or annotation_id in index:
            raise R5DataError(
                f"missing or duplicate source annotation_id in {path}: {annotation_id!r}"
            )
        missing = [field for field in _MATURITY_SOURCE_FIELDS if field not in row]
        if missing:
            raise R5DataError(
                f"source snapshot {annotation_id} is missing fields: {missing}"
            )
        index[annotation_id] = row
    if not index:
        raise R5DataError(f"maturity source snapshot is empty: {path}")
    return index


def _assert_same_maturity_sources(
    annotation_id: str,
    annotation: dict[str, Any],
    source: dict[str, Any],
) -> None:
    changed = [
        field
        for field in _MATURITY_SOURCE_FIELDS
        if _canonical_annotation_value(annotation.get(field))
        != _canonical_annotation_value(source.get(field))
    ]
    if changed:
        raise R5DataError(
            f"maturity source fields changed for {annotation_id}: {changed}"
        )


def _maturity_pair_metrics(
    reviewer_a: dict[str, Any], reviewer_b: dict[str, Any]
) -> dict[str, bool]:
    return {
        f"{field}_agreement": (
            _canonical_annotation_value(reviewer_a.get(field))
            == _canonical_annotation_value(reviewer_b.get(field))
        )
        for field in _MATURITY_AGREEMENT_FIELDS
    }


def _cohen_kappa(left: list[str], right: list[str]) -> float:
    if len(left) != len(right) or not left:
        raise R5DataError("kappa requires non-empty paired labels")
    labels = sorted(set(left) | set(right))
    observed = sum(a == b for a, b in zip(left, right)) / len(left)
    left_counts = Counter(left)
    right_counts = Counter(right)
    expected = sum(
        (left_counts[label] / len(left)) * (right_counts[label] / len(right))
        for label in labels
    )
    if expected == 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


def annotation_agreement(
    reviewer_a_path: Path,
    reviewer_b_path: Path,
    *,
    output_path: Path | None = None,
    source_snapshot_path: Path | None = None,
) -> dict[str, Any]:
    a = _completed_annotations(reviewer_a_path)
    b = _completed_annotations(reviewer_b_path)
    if set(a) != set(b):
        missing_a = sorted(set(b) - set(a))
        missing_b = sorted(set(a) - set(b))
        raise R5DataError(f"reviewer item mismatch: missing_a={missing_a}, missing_b={missing_b}")
    ids = sorted(a)
    if source_snapshot_path is not None:
        sources = _maturity_source_index(source_snapshot_path)
        if set(a) != set(sources):
            raise R5DataError("reviewer items do not match the immutable source snapshot")
        for annotation_id in ids:
            _assert_same_maturity_sources(annotation_id, a[annotation_id], sources[annotation_id])
            _assert_same_maturity_sources(annotation_id, b[annotation_id], sources[annotation_id])
    fields = _MATURITY_AGREEMENT_FIELDS
    report: dict[str, Any] = {"paired_items": len(ids), "fields": {}}
    disagreement_ids: set[str] = set()
    for field in fields:
        left = [str(_canonical_annotation_value(a[item].get(field))) for item in ids]
        right = [str(_canonical_annotation_value(b[item].get(field))) for item in ids]
        mismatches = [item for item, x, y in zip(ids, left, right) if x != y]
        disagreement_ids.update(mismatches)
        report["fields"][field] = {
            "exact_agreement": 1.0 - len(mismatches) / len(ids),
            "cohen_kappa": _cohen_kappa(left, right),
            "disagreement_count": len(mismatches),
        }
    report["pairwise"] = [
        {
            "annotation_id": annotation_id,
            **_maturity_pair_metrics(a[annotation_id], b[annotation_id]),
        }
        for annotation_id in ids
    ]
    report["all_field_disagreement_ids"] = sorted(disagreement_ids)
    if output_path is not None:
        write_json(output_path, report)
    return report


def export_maturity_adjudication_packet(
    *,
    reviewer_a_path: Path,
    reviewer_b_path: Path,
    source_snapshot_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    reviewer_a = _completed_annotations(reviewer_a_path)
    reviewer_b = _completed_annotations(reviewer_b_path)
    sources = _maturity_source_index(source_snapshot_path)
    if set(reviewer_a) != set(reviewer_b) or set(reviewer_a) != set(sources):
        raise R5DataError(
            "maturity reviewer and source-snapshot item sets do not match"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    agreement_path = output_dir / "agreement.json"
    agreement = annotation_agreement(
        reviewer_a_path,
        reviewer_b_path,
        output_path=agreement_path,
        source_snapshot_path=source_snapshot_path,
    )
    pair_metrics = {
        row["annotation_id"]: row for row in agreement["pairwise"]
    }
    packets: list[dict[str, Any]] = []
    for annotation_id in sorted(reviewer_a):
        left = reviewer_a[annotation_id]
        right = reviewer_b[annotation_id]
        metrics = pair_metrics[annotation_id]
        exact = all(
            value is True
            for key, value in metrics.items()
            if key != "annotation_id"
        )
        final_labels = (
            {field: left.get(field) for field in _MATURITY_LABEL_FIELDS}
            if exact
            else {
                "human_readiness_class": "",
                "readiness_target": "",
                "primary_bottleneck": "",
                "secondary_bottlenecks": [],
                "evidence_sufficient_for_label": None,
                "evidence_ids": [],
                "annotation_confidence": None,
                "question_discloses_target_method": None,
                "disclosed_method_phrase": "",
                "method_disclosure_risk": "",
                "notes": "",
            }
        )
        packets.append({
            **{field: sources[annotation_id].get(field) for field in _MATURITY_SOURCE_FIELDS},
            "reviewer_a_annotation": {
                field: left.get(field) for field in _MATURITY_LABEL_FIELDS
            },
            "reviewer_b_annotation": {
                field: right.get(field) for field in _MATURITY_LABEL_FIELDS
            },
            "pair_metrics": {
                key: value for key, value in metrics.items() if key != "annotation_id"
            },
            "adjudication_reason": (
                "reviewer_agreement" if exact else "reviewer_disagreement"
            ),
            **final_labels,
        })
    adjudicator_path = write_jsonl(output_dir / "adjudicator.jsonl", packets)
    manifest = artifact_manifest(
        {
            "reviewer_a": reviewer_a_path,
            "reviewer_b": reviewer_b_path,
            "source_snapshot": source_snapshot_path,
            "agreement": agreement_path,
            "adjudicator": adjudicator_path,
        },
        annotation_schema_version=MATURITY_ANNOTATION_SCHEMA_VERSION,
        item_count=len(packets),
        adjudication_policy=(
            "prefill exact substantive-label agreements; third reviewer resolves "
            "every substantive-label disagreement"
        ),
        disagreement_count=sum(
            row["adjudication_reason"] == "reviewer_disagreement" for row in packets
        ),
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def unblind_adjudications(
    *, adjudicated_path: Path, key_path: Path, output_path: Path
) -> dict[str, Any]:
    annotations = _completed_annotations(adjudicated_path)
    keys = read_jsonl(key_path)
    key_index = {normalize_space(row.get("annotation_id")): row for row in keys}
    if set(annotations) != set(key_index):
        raise R5DataError("adjudicated annotations do not match the hidden annotation key")
    rows: list[dict[str, Any]] = []
    for annotation_id in sorted(annotations):
        annotation = dict(annotations[annotation_id])
        annotation["item_id"] = key_index[annotation_id]["item_id"]
        rows.append(annotation)
    write_jsonl(output_path, rows)
    return {"rows": len(rows), "output": str(output_path)}


def validate_retrospective_annotation(row: dict[str, Any]) -> None:
    status = normalize_space(row.get("annotation_status"))
    if status not in {"included", "insufficient_outcome_evidence"}:
        raise R5DataError(
            "retrospective annotation_status must be included or "
            "insufficient_outcome_evidence"
        )
    contributions = row.get("atomic_contributions")
    if status == "insufficient_outcome_evidence":
        if contributions != []:
            raise R5DataError(
                "insufficient retrospective annotation must have no atomic_contributions"
            )
        if not normalize_space(row.get("reviewer_notes")):
            raise R5DataError(
                "insufficient retrospective annotation must explain the evidence gap"
            )
        return
    if not normalize_space(row.get("broad_domain")):
        raise R5DataError("included retrospective annotation must have a broad_domain")
    if not isinstance(contributions, list) or not 1 <= len(contributions) <= 5:
        raise R5DataError("retrospective annotation must contain 1..5 atomic_contributions")
    admissible_evidence = normalize_space(
        " ".join((str(row.get("methods_excerpt") or ""), str(row.get("results_excerpt") or "")))
    )
    ids: set[str] = set()
    for index, contribution in enumerate(contributions, start=1):
        if not isinstance(contribution, dict):
            raise R5DataError(f"atomic contribution {index} is not an object")
        contribution_id = normalize_space(contribution.get("contribution_id"))
        if not contribution_id:
            raise R5DataError(f"atomic contribution {index} has no contribution_id")
        if contribution_id in ids:
            raise R5DataError(f"duplicate atomic contribution ID: {contribution_id}")
        ids.add(contribution_id)
        if not normalize_space(contribution.get("description")):
            raise R5DataError(f"atomic contribution {contribution_id} has no description")
        if type(contribution.get("required")) is not bool:
            raise R5DataError(f"atomic contribution {contribution_id} required must be boolean")
        evidence_span = normalize_space(contribution.get("evidence_span"))
        if not evidence_span:
            raise R5DataError(f"atomic contribution {contribution_id} has no evidence_span")
        if admissible_evidence and evidence_span not in admissible_evidence:
            raise R5DataError(
                f"atomic contribution {contribution_id} evidence_span is not in the supplied excerpts"
            )
    if not any(contribution.get("required") is True for contribution in contributions):
        raise R5DataError("included retrospective annotation requires at least one core contribution")


def _completed_retrospective_annotations(path: Path) -> dict[str, dict[str, Any]]:
    rows = read_jsonl(path)
    index: dict[str, dict[str, Any]] = {}
    for row in rows:
        annotation_id = normalize_space(row.get("annotation_id"))
        if not annotation_id or annotation_id in index:
            raise R5DataError(
                f"missing or duplicate retrospective annotation_id in {path}: {annotation_id!r}"
            )
        validate_retrospective_annotation(row)
        index[annotation_id] = row
    if not index:
        raise R5DataError(f"retrospective annotation file is empty: {path}")
    return index


def _assert_same_retrospective_sources(
    annotation_id: str,
    reviewer_a: dict[str, Any],
    reviewer_b: dict[str, Any],
) -> None:
    changed = [
        field
        for field in _RETROSPECTIVE_SOURCE_FIELDS
        if normalize_space(reviewer_a.get(field)) != normalize_space(reviewer_b.get(field))
    ]
    if changed:
        raise R5DataError(
            f"retrospective source fields changed for {annotation_id}: {changed}"
        )


def _retrospective_pair_metrics(
    reviewer_a: dict[str, Any], reviewer_b: dict[str, Any]
) -> dict[str, Any]:
    a_contributions = reviewer_a.get("atomic_contributions") or []
    b_contributions = reviewer_b.get("atomic_contributions") or []
    a_required = sum(contribution.get("required") is True for contribution in a_contributions)
    b_required = sum(contribution.get("required") is True for contribution in b_contributions)
    return {
        "status_agreement": reviewer_a.get("annotation_status") == reviewer_b.get("annotation_status"),
        "broad_domain_agreement": normalize_space(reviewer_a.get("broad_domain"))
        == normalize_space(reviewer_b.get("broad_domain")),
        "contribution_count_agreement": len(a_contributions) == len(b_contributions),
        "required_count_agreement": a_required == b_required,
        "exact_atomic_contribution_agreement": a_contributions == b_contributions,
    }


def retrospective_annotation_agreement(
    reviewer_a_path: Path,
    reviewer_b_path: Path,
    *,
    output_path: Path | None = None,
) -> dict[str, Any]:
    reviewer_a = _completed_retrospective_annotations(reviewer_a_path)
    reviewer_b = _completed_retrospective_annotations(reviewer_b_path)
    if set(reviewer_a) != set(reviewer_b):
        raise R5DataError("retrospective reviewer item sets do not match")
    ids = sorted(reviewer_a)
    pairs: list[dict[str, Any]] = []
    for annotation_id in ids:
        _assert_same_retrospective_sources(
            annotation_id, reviewer_a[annotation_id], reviewer_b[annotation_id]
        )
        pairs.append({
            "annotation_id": annotation_id,
            **_retrospective_pair_metrics(
                reviewer_a[annotation_id], reviewer_b[annotation_id]
            ),
        })
    metric_names = tuple(key for key in pairs[0] if key != "annotation_id")
    report = {
        "annotation_schema_version": RETROSPECTIVE_ANNOTATION_SCHEMA_VERSION,
        "paired_items": len(ids),
        "metrics": {
            metric: {
                "agreement_count": sum(row[metric] is True for row in pairs),
                "agreement_rate": sum(row[metric] is True for row in pairs) / len(pairs),
            }
            for metric in metric_names
        },
        "pairwise": pairs,
    }
    if output_path is not None:
        write_json(output_path, report)
    return report


def export_retrospective_adjudication_packet(
    *,
    reviewer_a_path: Path,
    reviewer_b_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    reviewer_a = _completed_retrospective_annotations(reviewer_a_path)
    reviewer_b = _completed_retrospective_annotations(reviewer_b_path)
    if set(reviewer_a) != set(reviewer_b):
        raise R5DataError("retrospective reviewer item sets do not match")
    output_dir.mkdir(parents=True, exist_ok=True)
    agreement_path = output_dir / "agreement.json"
    agreement = retrospective_annotation_agreement(
        reviewer_a_path, reviewer_b_path, output_path=agreement_path
    )
    pair_metrics = {
        row["annotation_id"]: row for row in agreement["pairwise"]
    }
    packets: list[dict[str, Any]] = []
    for annotation_id in sorted(reviewer_a):
        left = reviewer_a[annotation_id]
        right = reviewer_b[annotation_id]
        metrics = pair_metrics[annotation_id]
        exact = metrics["exact_atomic_contribution_agreement"] and metrics["status_agreement"]
        packets.append({
            **{field: left.get(field, "") for field in _RETROSPECTIVE_SOURCE_FIELDS},
            "reviewer_a_annotation": {
                field: left.get(field)
                for field in (
                    "broad_domain",
                    "topic_id",
                    "annotation_status",
                    "atomic_contributions",
                    "reviewer_notes",
                )
            },
            "reviewer_b_annotation": {
                field: right.get(field)
                for field in (
                    "broad_domain",
                    "topic_id",
                    "annotation_status",
                    "atomic_contributions",
                    "reviewer_notes",
                )
            },
            "pair_metrics": {
                key: value for key, value in metrics.items() if key != "annotation_id"
            },
            "adjudication_reason": "pilot_quality_audit" if exact else "reviewer_disagreement",
            "broad_domain": "",
            "topic_id": "",
            "annotation_status": "",
            "atomic_contributions": [],
            "reviewer_notes": "",
        })
    adjudicator_path = write_jsonl(output_dir / "adjudicator.jsonl", packets)
    manifest = artifact_manifest(
        {
            "reviewer_a": reviewer_a_path,
            "reviewer_b": reviewer_b_path,
            "agreement": agreement_path,
            "adjudicator": adjudicator_path,
        },
        annotation_schema_version=RETROSPECTIVE_ANNOTATION_SCHEMA_VERSION,
        item_count=len(packets),
        adjudication_policy="all_pilot_items",
        disagreement_count=sum(
            row["adjudication_reason"] == "reviewer_disagreement" for row in packets
        ),
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def export_retrospective_annotation_packets(
    *,
    candidates_path: Path,
    validated_evidence_path: Path,
    output_dir: Path,
    seed: int = 20260716,
) -> dict[str, Any]:
    candidates = {
        normalize_space(row.get("item_id")): row for row in read_jsonl(candidates_path)
    }
    evidence = {
        normalize_space(row.get("item_id")): row for row in read_jsonl(validated_evidence_path)
    }
    eligible_ids = sorted(
        item_id for item_id in set(candidates) & set(evidence)
        if candidates[item_id].get("ai_core_review_status") == "verified"
        and (candidates[item_id].get("outcome_packet") or {}).get("raw_available") is True
    )
    if not eligible_ids:
        raise R5DataError("no verified retrospective items have validated pre-solution evidence")
    output_dir.mkdir(parents=True, exist_ok=True)
    packets: list[dict[str, Any]] = []
    keys: list[dict[str, Any]] = []
    for item_id in eligible_ids:
        candidate = candidates[item_id]
        outcome = candidate.get("outcome_packet") or {}
        annotation_id = _blind_id(item_id, seed)
        packets.append({
            "annotation_id": annotation_id,
            "target_title": normalize_space(candidate.get("title")),
            "target_doi": normalize_space(candidate.get("doi")),
            "pre_solution_research_question": normalize_space(evidence[item_id].get("research_question")),
            "method_summary_seed": normalize_space(outcome.get("method_summary_seed")),
            "methods_excerpt": normalize_space(outcome.get("methods_excerpt")),
            "results_excerpt": normalize_space(outcome.get("results_excerpt")),
            "broad_domain": "",
            "topic_id": "",
            "annotation_status": "",
            "atomic_contributions": [],
            "reviewer_notes": "",
        })
        keys.append({"annotation_id": annotation_id, "item_id": item_id})
    random.Random(seed).shuffle(packets)
    reviewer_a = write_jsonl(output_dir / "reviewer_a.jsonl", packets)
    reviewer_b = write_jsonl(output_dir / "reviewer_b.jsonl", packets)
    key_path = write_jsonl(output_dir / "annotation_key.hidden.jsonl", keys)
    manifest = artifact_manifest(
        {
            "candidates": candidates_path,
            "validated_evidence": validated_evidence_path,
            "reviewer_a": reviewer_a,
            "reviewer_b": reviewer_b,
            "annotation_key": key_path,
        },
        seed=seed,
        item_count=len(packets),
        annotation_type="retrospective_atomic_contributions",
        annotation_schema_version=RETROSPECTIVE_ANNOTATION_SCHEMA_VERSION,
    )
    write_json(output_dir / "annotation_manifest.json", manifest)
    return manifest


def unblind_retrospective_adjudications(
    *, adjudicated_path: Path, key_path: Path, output_path: Path
) -> dict[str, Any]:
    rows = read_jsonl(adjudicated_path)
    keys = {
        normalize_space(row.get("annotation_id")): normalize_space(row.get("item_id"))
        for row in read_jsonl(key_path)
    }
    seen: set[str] = set()
    output: list[dict[str, Any]] = []
    for row in rows:
        annotation_id = normalize_space(row.get("annotation_id"))
        if not annotation_id or annotation_id in seen or annotation_id not in keys:
            raise R5DataError(f"invalid retrospective annotation_id: {annotation_id!r}")
        seen.add(annotation_id)
        validate_retrospective_annotation(row)
        output.append({
            "annotation_id": annotation_id,
            "item_id": keys[annotation_id],
            "broad_domain": normalize_space(row.get("broad_domain")),
            "topic_id": normalize_space(row.get("topic_id")),
            "annotation_status": normalize_space(row.get("annotation_status")),
            "atomic_contributions": row["atomic_contributions"],
            "reviewer_notes": normalize_space(row.get("reviewer_notes")),
        })
    if seen != set(keys):
        raise R5DataError("retrospective adjudications do not match the hidden annotation key")
    write_jsonl(output_path, output)
    return {"rows": len(output), "output": str(output_path)}
