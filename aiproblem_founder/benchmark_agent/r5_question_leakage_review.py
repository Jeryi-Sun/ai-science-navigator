"""Blind question-only target-method leakage review for the R5 benchmark."""
from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Any

from .r5_io import (
    R5DataError,
    artifact_manifest,
    read_json,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from .r5_schema import normalize_space


VERSION = "r5-question-only-leakage-review-v1"
LABEL_FIELDS = (
    "question_discloses_target_method",
    "disclosed_method_phrase",
    "method_disclosure_risk",
)


def _blind_id(item_id: str, seed: int) -> str:
    digest = hashlib.sha256(f"{seed}:{item_id}".encode()).hexdigest()[:16]
    return f"ql_{digest}"


def _candidate_item_id(row: dict[str, Any]) -> str:
    metadata = row.get("_r5") or {}
    return normalize_space(
        row.get("item_id")
        or metadata.get("stable_problem_id")
        or row.get("stable_problem_id")
    )


def _candidate_question(row: dict[str, Any]) -> str:
    return normalize_space(row.get("research_question") or row.get("canonical_problem"))


def _index(rows: list[dict[str, Any]], *, source: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        annotation_id = normalize_space(row.get("annotation_id"))
        if not annotation_id or annotation_id in result:
            raise R5DataError(f"{source}: missing or duplicate annotation ID")
        result[annotation_id] = row
    return result


def export_question_only_packet(
    *, candidates_path: Path, output_dir: Path, seed: int = 20260716,
    exclude_item_ids: set[str] | None = None,
) -> dict[str, Any]:
    candidates = read_jsonl(candidates_path)
    excluded = {normalize_space(value) for value in (exclude_item_ids or set())}
    candidates = [row for row in candidates if _candidate_item_id(row) not in excluded]
    item_ids = [_candidate_item_id(row) for row in candidates]
    if not candidates or any(not item_id for item_id in item_ids):
        raise R5DataError("question-only audit candidates are empty or lack item IDs")
    if len(item_ids) != len(set(item_ids)):
        raise R5DataError("question-only audit candidates repeat item IDs")
    source_rows = []
    key_rows = []
    for row, item_id in zip(candidates, item_ids):
        question = _candidate_question(row)
        if not question:
            raise R5DataError(f"{item_id}: question-only audit lacks a question")
        annotation_id = _blind_id(item_id, seed)
        source_rows.append({
            "annotation_id": annotation_id,
            "research_question": question,
        })
        key_rows.append({"annotation_id": annotation_id, "item_id": item_id})
    random.Random(seed).shuffle(source_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "source_snapshot": write_jsonl(
            output_dir / "source_snapshot.jsonl", source_rows
        ),
        "annotation_key": write_jsonl(
            output_dir / "annotation_key.hidden.jsonl", key_rows
        ),
    }
    manifest = artifact_manifest(
        paths,
        version=VERSION,
        seed=seed,
        item_count=len(source_rows),
        question_only=True,
        reviewer_a_pending=True,
        reviewer_b_pending=True,
        hidden_keys_exposed=False,
        excluded_previously_reviewed_item_count=len(excluded),
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def merge_question_only_final_labels(
    *, candidates_path: Path, label_paths: list[Path], output_dir: Path
) -> dict[str, Any]:
    candidates = read_jsonl(candidates_path)
    candidate_ids = [_candidate_item_id(row) for row in candidates]
    if not candidates or any(not item_id for item_id in candidate_ids):
        raise R5DataError("question-only merge candidates are empty or lack item IDs")
    if len(candidate_ids) != len(set(candidate_ids)):
        raise R5DataError("question-only merge candidates repeat item IDs")
    if not label_paths:
        raise R5DataError("question-only merge requires at least one label part")
    labels: dict[str, dict[str, Any]] = {}
    for path in label_paths:
        for row in read_jsonl(path):
            item_id = normalize_space(row.get("item_id"))
            if not item_id or item_id in labels:
                raise R5DataError(f"question-only label parts repeat item {item_id!r}")
            disclosure = row.get("question_discloses_target_method")
            phrase = normalize_space(row.get("disclosed_method_phrase"))
            risk = normalize_space(row.get("method_disclosure_risk")).lower()
            if type(disclosure) is not bool:
                raise R5DataError(f"{item_id}: final disclosure must be boolean")
            if disclosure and (risk not in {"medium", "high"} or not phrase):
                raise R5DataError(f"{item_id}: invalid disclosed-method final label")
            if not disclosure and (risk not in {"none", "low"} or phrase):
                raise R5DataError(f"{item_id}: invalid retained final label")
            if row.get("question_only_review") is not True:
                raise R5DataError(f"{item_id}: final label is not question-only")
            labels[item_id] = row
    if set(labels) != set(candidate_ids):
        missing = sorted(set(candidate_ids) - set(labels))
        unknown = sorted(set(labels) - set(candidate_ids))
        raise R5DataError(
            f"question-only merged coverage mismatch; missing={missing[:5]}, "
            f"unknown={unknown[:5]}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = write_jsonl(
        output_dir / "final_labels.jsonl", [labels[item_id] for item_id in candidate_ids]
    )
    manifest = artifact_manifest(
        {
            "candidates": candidates_path,
            "final_labels": output_path,
            **{f"label_part_{index:03d}": path for index, path in enumerate(label_paths, 1)},
        },
        version=VERSION,
        item_count=len(candidate_ids),
        label_part_count=len(label_paths),
        question_only=True,
        complete=True,
    )
    write_json(output_dir / "final_manifest.json", manifest)
    return manifest


def _validate_label(source: dict[str, Any], row: dict[str, Any]) -> None:
    if row.get("annotation_id") != source.get("annotation_id"):
        raise R5DataError("question-only review changed annotation ID")
    if normalize_space(row.get("research_question")) != source["research_question"]:
        raise R5DataError(f"{source['annotation_id']}: review changed the question")
    disclosure = row.get("question_discloses_target_method")
    phrase = normalize_space(row.get("disclosed_method_phrase"))
    risk = normalize_space(row.get("method_disclosure_risk")).lower()
    if type(disclosure) is not bool:
        raise R5DataError(f"{source['annotation_id']}: disclosure must be boolean")
    if disclosure and (risk not in {"medium", "high"} or not phrase):
        raise R5DataError(
            f"{source['annotation_id']}: disclosed method needs phrase and medium/high risk"
        )
    if not disclosure and (risk not in {"none", "low"} or phrase):
        raise R5DataError(
            f"{source['annotation_id']}: retained question has inconsistent fields"
        )
    confidence = row.get("confidence")
    if not isinstance(confidence, (int, float)) or not 0 <= float(confidence) <= 1:
        raise R5DataError(f"{source['annotation_id']}: confidence must be in [0,1]")
    if not normalize_space(row.get("rationale")):
        raise R5DataError(f"{source['annotation_id']}: rationale is required")


def validate_question_only_reviews(
    source_rows: list[dict[str, Any]], review_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    source_by_id = _index(source_rows, source="question-only source")
    review_by_id = _index(review_rows, source="question-only reviews")
    if set(review_by_id) != set(source_by_id):
        raise R5DataError("question-only review coverage mismatch")
    for annotation_id, row in review_by_id.items():
        _validate_label(source_by_id[annotation_id], row)
    return [review_by_id[row["annotation_id"]] for row in source_rows]


def _validated_model_output(
    *,
    source_rows: list[dict[str, Any]],
    source_path: Path,
    output_path: Path,
    manifest_path: Path,
    reviewer_kind: str,
) -> tuple[dict[str, dict[str, Any]], str]:
    manifest = read_json(manifest_path)
    model_id = normalize_space(manifest.get("actual_model_id"))
    if (
        manifest.get("complete") is not True
        or manifest.get("question_only") is not True
        or manifest.get("reviewer_kind") != reviewer_kind
        or not model_id
    ):
        raise R5DataError(f"invalid question-only review manifest: {manifest_path}")
    if manifest.get("source_sha256") != sha256_file(source_path):
        raise R5DataError("question-only review source hash mismatch")
    if manifest.get("output_sha256") != sha256_file(output_path):
        raise R5DataError("question-only review output hash mismatch")
    rows = read_jsonl(output_path)
    if int(manifest.get("total_items") or -1) != len(rows):
        raise R5DataError("question-only review item count mismatch")
    validated = validate_question_only_reviews(source_rows, rows)
    return _index(validated, source="question-only model output"), model_id


def build_question_only_agreement(
    *, audit_dir: Path, reviewer_a_path: Path, reviewer_b_path: Path,
    reviewer_a_manifest_path: Path, reviewer_b_manifest_path: Path,
) -> dict[str, Any]:
    source_path = audit_dir / "source_snapshot.jsonl"
    source_rows = read_jsonl(source_path)
    reviewer_a, model_a = _validated_model_output(
        source_rows=source_rows,
        source_path=source_path,
        output_path=reviewer_a_path,
        manifest_path=reviewer_a_manifest_path,
        reviewer_kind="question_only_model_proxy_review",
    )
    reviewer_b, model_b = _validated_model_output(
        source_rows=source_rows,
        source_path=source_path,
        output_path=reviewer_b_path,
        manifest_path=reviewer_b_manifest_path,
        reviewer_kind="question_only_model_proxy_review",
    )
    if model_a == model_b:
        raise R5DataError("question-only reviewers must use distinct models")
    agreed = []
    disagreements = []
    for source in source_rows:
        annotation_id = source["annotation_id"]
        left = reviewer_a[annotation_id]
        right = reviewer_b[annotation_id]
        if all(left[field] == right[field] for field in LABEL_FIELDS):
            agreed.append({
                **left,
                "decision_source": "independent_model_agreement",
                "review_model_ids": [model_a, model_b],
            })
        else:
            disagreements.append(source)
    paths = {
        "agreed_labels": write_jsonl(audit_dir / "agreed_labels.jsonl", agreed),
        "adjudicator_source_snapshot": write_jsonl(
            audit_dir / "adjudicator_source_snapshot.jsonl", disagreements
        ),
    }
    manifest = artifact_manifest(
        {
            **paths,
            "reviewer_a": reviewer_a_path,
            "reviewer_b": reviewer_b_path,
        },
        version=VERSION,
        reviewer_models=[model_a, model_b],
        total_items=len(source_rows),
        agreed_items=len(agreed),
        disagreement_items=len(disagreements),
        complete=True,
    )
    write_json(audit_dir / "agreement_manifest.json", manifest)
    return manifest


def finalize_question_only_review(
    *, audit_dir: Path, adjudicator_path: Path | None = None,
    adjudicator_manifest_path: Path | None = None,
) -> dict[str, Any]:
    source_rows = read_jsonl(audit_dir / "source_snapshot.jsonl")
    source_by_id = _index(source_rows, source="question-only source")
    key_by_id = _index(
        read_jsonl(audit_dir / "annotation_key.hidden.jsonl"),
        source="question-only hidden key",
    )
    agreed = _index(
        read_jsonl(audit_dir / "agreed_labels.jsonl"),
        source="question-only agreements",
    )
    disagreement_rows = read_jsonl(audit_dir / "adjudicator_source_snapshot.jsonl")
    adjudicated: dict[str, dict[str, Any]] = {}
    adjudicator_model = ""
    if disagreement_rows:
        if adjudicator_path is None or adjudicator_manifest_path is None:
            raise R5DataError("question-only disagreements require adjudication")
        adjudicated, adjudicator_model = _validated_model_output(
            source_rows=disagreement_rows,
            source_path=audit_dir / "adjudicator_source_snapshot.jsonl",
            output_path=adjudicator_path,
            manifest_path=adjudicator_manifest_path,
            reviewer_kind="question_only_model_proxy_adjudication",
        )
    if (set(agreed) | set(adjudicated)) != set(source_by_id):
        raise R5DataError("question-only final label coverage mismatch")
    agreement_manifest = read_json(audit_dir / "agreement_manifest.json")
    reviewer_models = agreement_manifest.get("reviewer_models") or []
    final_rows = []
    for source in source_rows:
        annotation_id = source["annotation_id"]
        label = agreed.get(annotation_id) or adjudicated[annotation_id]
        models = list(label.get("review_model_ids") or reviewer_models)
        if annotation_id in adjudicated:
            models.append(adjudicator_model)
        final_rows.append({
            "item_id": key_by_id[annotation_id]["item_id"],
            **{field: label[field] for field in LABEL_FIELDS},
            "question_only_review": True,
            "review_model_ids": models,
            "decision_source": (
                "independent_model_adjudication"
                if annotation_id in adjudicated
                else "independent_model_agreement"
            ),
            "confidence": label["confidence"],
            "rationale": label["rationale"],
        })
    final_path = write_jsonl(audit_dir / "final_labels.jsonl", final_rows)
    manifest = artifact_manifest(
        {"final_labels": final_path},
        version=VERSION,
        item_count=len(final_rows),
        agreement_count=len(agreed),
        adjudicated_count=len(adjudicated),
        reviewer_models=reviewer_models,
        adjudicator_model=adjudicator_model or None,
        question_only=True,
        complete=True,
        hidden_keys_exposed=False,
    )
    write_json(audit_dir / "final_manifest.json", manifest)
    return manifest
