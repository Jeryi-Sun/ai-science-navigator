"""Build the independent confirmation audit from screen-positive R5 candidates."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Callable

from .r5_io import (
    R5DataError,
    artifact_manifest,
    read_json,
    read_jsonl,
    write_json,
    write_jsonl,
)
from .r5_schema import normalize_space
from .r5_reassessment_adjudication import (
    _final_labels,
    _validate_reviewer_packet,
)


OPEN_CANDIDATE_CONFIRMATION_VERSION = "r5-open-candidate-confirmation-v1"
AUDIT_TYPE = "ordinary_stratified"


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


def export_open_candidate_confirmation(
    *,
    screen_root: Path,
    output_root: Path,
) -> dict[str, Any]:
    screen_dir = screen_root / AUDIT_TYPE
    source_rows = read_jsonl(screen_dir / "source_snapshot.jsonl")
    reviewer_a_rows = read_jsonl(screen_dir / "reviewer_a.jsonl")
    reviewer_b_templates = read_jsonl(screen_dir / "reviewer_b.jsonl")
    key_rows = read_jsonl(screen_dir / "annotation_key.hidden.jsonl")
    source_by_id = _index(source_rows, source="screen source snapshot")
    reviewer_a_by_id = _index(reviewer_a_rows, source="screen reviewer A")
    reviewer_b_by_id = _index(reviewer_b_templates, source="screen reviewer B template")
    key_by_id = _index(key_rows, source="screen hidden key")
    expected_ids = set(source_by_id)
    for name, rows_by_id in (
        ("reviewer A", reviewer_a_by_id),
        ("reviewer B template", reviewer_b_by_id),
        ("hidden key", key_by_id),
    ):
        if set(rows_by_id) != expected_ids:
            raise R5DataError(f"screen {name} coverage does not match source snapshot")

    run_manifest = read_json(screen_dir / "reviewer_a.run_manifest.json")
    if run_manifest.get("complete") is not True:
        raise R5DataError("screen reviewer A run is incomplete")
    if run_manifest.get("reviewer_kind") != "independent_model_review":
        raise R5DataError("screen reviewer A provenance is invalid")
    if int(run_manifest.get("completed_items") or 0) != len(source_rows):
        raise R5DataError("screen reviewer A completed-item count is inconsistent")
    annotation_models = run_manifest.get("annotation_primary_models") or {}
    if set(annotation_models) != expected_ids:
        raise R5DataError("screen reviewer A per-item model provenance is incomplete")

    selected_ids: set[str] = set()
    for annotation_id, row in reviewer_a_by_id.items():
        if _visible_fields(row) != source_by_id[annotation_id]:
            raise R5DataError(
                f"screen reviewer A altered frozen source {annotation_id}"
            )
        scientific = row.get("human_scientific_problem_solvedness")
        maturity = normalize_space(row.get("human_maturity_class"))
        if type(scientific) is not int or maturity not in {"A", "B", "C", "D"}:
            raise R5DataError(f"screen reviewer A label is incomplete: {annotation_id}")
        if maturity in {"A", "B"} and scientific < 4:
            selected_ids.add(annotation_id)
    if not selected_ids:
        raise R5DataError("screen produced no A/B open candidates for confirmation")

    ordered_ids = [
        row["annotation_id"] for row in source_rows
        if row["annotation_id"] in selected_ids
    ]
    selected_source = [source_by_id[annotation_id] for annotation_id in ordered_ids]
    selected_a = [reviewer_a_by_id[annotation_id] for annotation_id in ordered_ids]
    selected_b = [reviewer_b_by_id[annotation_id] for annotation_id in ordered_ids]
    selected_keys = [key_by_id[annotation_id] for annotation_id in ordered_ids]
    for annotation_id, row in zip(ordered_ids, selected_b):
        if _visible_fields(row) != source_by_id[annotation_id]:
            raise R5DataError(
                f"screen reviewer B template altered frozen source {annotation_id}"
            )
        if type(row.get("human_scientific_problem_solvedness")) is int:
            raise R5DataError("screen reviewer B template is not blank")

    source_calls = read_jsonl(screen_dir / "reviewer_a.model_calls.jsonl")
    selected_calls: list[dict[str, Any]] = []
    covered_call_ids: list[str] = []
    for call in source_calls:
        upstream_ids = list(call.get("annotation_ids") or [])
        retained_ids = [value for value in upstream_ids if value in selected_ids]
        if not retained_ids:
            continue
        selected_calls.append({
            **call,
            "annotation_ids": retained_ids,
            "upstream_annotation_ids": upstream_ids,
            "provenance_filter_applied": True,
            "usage_is_shared_with_upstream_screen_batch": True,
        })
        covered_call_ids.extend(retained_ids)
    if Counter(covered_call_ids) != Counter(ordered_ids):
        raise R5DataError("selected reviewer A model-call provenance is incomplete")

    output_dir = output_root / AUDIT_TYPE
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "source_snapshot": write_jsonl(
            output_dir / "source_snapshot.jsonl", selected_source
        ),
        "reviewer_a": write_jsonl(output_dir / "reviewer_a.jsonl", selected_a),
        "reviewer_b": write_jsonl(output_dir / "reviewer_b.jsonl", selected_b),
        "annotation_key": write_jsonl(
            output_dir / "annotation_key.hidden.jsonl", selected_keys
        ),
        "reviewer_a_calls": write_jsonl(
            output_dir / "reviewer_a.model_calls.jsonl", selected_calls
        ),
    }
    selected_annotation_models = {
        annotation_id: annotation_models[annotation_id]
        for annotation_id in ordered_ids
    }
    selected_run_manifest = artifact_manifest(
        {
            "source_snapshot": paths["source_snapshot"],
            "reviewer_output": paths["reviewer_a"],
            "model_calls": paths["reviewer_a_calls"],
        },
        audit_runner_version=run_manifest.get("audit_runner_version")
        or run_manifest.get("adjudication_runner_version"),
        confirmation_builder_version=OPEN_CANDIDATE_CONFIRMATION_VERSION,
        audit_type=AUDIT_TYPE,
        reviewer="a",
        reviewer_kind="independent_model_review",
        requested_model=run_manifest.get("requested_model"),
        actual_model_ids=run_manifest.get("actual_model_ids") or [],
        primary_model_ids=run_manifest.get("primary_model_ids") or [],
        annotation_primary_models=selected_annotation_models,
        total_items=len(ordered_ids),
        completed_items=len(ordered_ids),
        complete=True,
        intentionally_skipped_annotation_ids=[],
        inherited_from_complete_screen=True,
        upstream_screen_item_count=len(source_rows),
        hidden_keys_exposed=False,
        tools_disabled=True,
    )
    write_json(output_dir / "reviewer_a.run_manifest.json", selected_run_manifest)

    screen_class_counts = Counter(
        row["human_maturity_class"] for row in reviewer_a_rows
    )
    selected_class_counts = Counter(
        row["human_maturity_class"] for row in selected_a
    )
    domain_counts = Counter(
        normalize_space(row.get("broad_domain")) or "Unknown"
        for row in selected_source
    )
    packet_manifest = artifact_manifest(
        paths,
        confirmation_builder_version=OPEN_CANDIDATE_CONFIRMATION_VERSION,
        audit_type="screen_positive_independent_confirmation",
        item_count=len(ordered_ids),
        independent_reviewers=2,
        reviewer_a_inherited_from_screen=True,
        reviewer_b_pending=True,
        selection_definition=(
            "screen reviewer A maturity in A/B and scientific solvedness <4"
        ),
    )
    write_json(output_dir / "manifest.json", packet_manifest)
    manifest = artifact_manifest(
        {
            **paths,
            "reviewer_a_run_manifest": output_dir / "reviewer_a.run_manifest.json",
        },
        confirmation_builder_version=OPEN_CANDIDATE_CONFIRMATION_VERSION,
        screen_item_count=len(source_rows),
        confirmation_item_count=len(ordered_ids),
        screen_positive_rate=len(ordered_ids) / len(source_rows),
        screen_class_counts=dict(sorted(screen_class_counts.items())),
        confirmation_class_counts=dict(sorted(selected_class_counts.items())),
        confirmation_broad_domain_counts=dict(sorted(domain_counts.items())),
        reviewer_b_pending=True,
        disagreement_adjudication_pending=True,
        final_benchmark_lock_pending=True,
    )
    output_root.mkdir(parents=True, exist_ok=True)
    write_json(output_root / "manifest.json", manifest)
    return manifest


def export_confirmed_open_candidates(
    *,
    confirmation_root: Path,
    output_dir: Path,
    label_validator: Callable[[str, list[dict[str, Any]], dict[str, Any]], Any],
) -> dict[str, Any]:
    packet_dir = confirmation_root / AUDIT_TYPE
    agreement_report = read_json(packet_dir / "agreement_report.json")
    source_rows = read_jsonl(packet_dir / "source_snapshot.jsonl")
    key_rows = read_jsonl(packet_dir / "annotation_key.hidden.jsonl")
    source_by_id = _index(source_rows, source="confirmation source snapshot")
    key_by_id = _index(key_rows, source="confirmation hidden key")
    if set(source_by_id) != set(key_by_id):
        raise R5DataError("confirmation hidden key does not match source snapshot")

    final_labels = _final_labels(
        audit_root=confirmation_root,
        audit_type=AUDIT_TYPE,
    )
    final_by_id = _index(final_labels, source="confirmation final labels")
    if set(final_by_id) != set(source_by_id):
        raise R5DataError("confirmation final-label coverage is incomplete")
    final_packet = [
        {
            **source,
            **{
                key: value
                for key, value in final_by_id[source["annotation_id"]].items()
                if key.startswith("human_") or key == "notes"
            },
        }
        for source in source_rows
    ]
    _validate_reviewer_packet(
        audit_type=AUDIT_TYPE,
        source_rows=source_rows,
        reviewer_rows=final_packet,
        reviewer_name="confirmed-final",
        label_validator=label_validator,
    )

    reviewer_manifests = {
        reviewer: read_json(packet_dir / f"reviewer_{reviewer}.run_manifest.json")
        for reviewer in ("a", "b")
    }
    reviewer_annotation_models = {
        reviewer: manifest.get("annotation_primary_models") or {}
        for reviewer, manifest in reviewer_manifests.items()
    }
    for reviewer, annotation_models in reviewer_annotation_models.items():
        if set(annotation_models) != set(source_by_id):
            raise R5DataError(
                f"confirmation reviewer {reviewer} model provenance is incomplete"
            )

    disagreement_ids = {
        row["annotation_id"]
        for row in read_jsonl(packet_dir / "adjudicator_source_snapshot.jsonl")
    }
    adjudicator_models: dict[str, str] = {}
    if disagreement_ids:
        adjudicator_manifest = read_json(packet_dir / "adjudicator.run_manifest.json")
        if adjudicator_manifest.get("complete") is not True:
            raise R5DataError("confirmation adjudicator run is incomplete")
        if adjudicator_manifest.get("reviewer_kind") != "independent_model_adjudication":
            raise R5DataError("confirmation adjudicator provenance is invalid")
        if int(adjudicator_manifest.get("completed_items") or 0) != len(
            disagreement_ids
        ):
            raise R5DataError("confirmation adjudicator item count is inconsistent")
        adjudicator_models = adjudicator_manifest.get(
            "annotation_primary_models"
        ) or {}
        if set(adjudicator_models) != disagreement_ids:
            raise R5DataError(
                "confirmation adjudicator per-item model provenance is incomplete"
            )
        same_model = sorted(
            annotation_id
            for annotation_id, model in adjudicator_models.items()
            if model
            in {
                reviewer_annotation_models["a"][annotation_id],
                reviewer_annotation_models["b"][annotation_id],
            }
        )
        if same_model:
            raise R5DataError(
                "confirmation adjudicator reuses a reviewer model for "
                f"{same_model[:5]}"
            )
    elif int(agreement_report.get("disagreement_items") or 0) != 0:
        raise R5DataError("confirmation disagreement report is inconsistent")

    combined_rows: list[dict[str, Any]] = []
    confirmed_rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []
    for source in source_rows:
        annotation_id = source["annotation_id"]
        label = final_by_id[annotation_id]
        scientific = int(label["human_scientific_problem_solvedness"])
        maturity = normalize_space(label["human_maturity_class"])
        eligible = maturity in {"A", "B"} and scientific < 4
        row = {
            **source,
            **key_by_id[annotation_id],
            **label,
            "confirmed_open_eligible": eligible,
            "review_model_ids": {
                "reviewer_a": reviewer_annotation_models["a"][annotation_id],
                "reviewer_b": reviewer_annotation_models["b"][annotation_id],
                "adjudicator": adjudicator_models.get(annotation_id),
            },
        }
        combined_rows.append(row)
        (confirmed_rows if eligible else rejected_rows).append(row)
    if not confirmed_rows:
        raise R5DataError("independent confirmation produced no final open candidates")

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "all_final_labels": write_jsonl(
            output_dir / "all_final_labels.jsonl", combined_rows
        ),
        "confirmed_open_candidates": write_jsonl(
            output_dir / "confirmed_open_candidates.jsonl", confirmed_rows
        ),
        "rejected_or_non_open_candidates": write_jsonl(
            output_dir / "rejected_or_non_open_candidates.jsonl", rejected_rows
        ),
    }
    class_counts = Counter(
        row["human_maturity_class"] for row in confirmed_rows
    )
    domain_counts = Counter(
        normalize_space(row.get("broad_domain")) or "Unknown"
        for row in confirmed_rows
    )
    manifest = artifact_manifest(
        paths,
        confirmation_builder_version=OPEN_CANDIDATE_CONFIRMATION_VERSION,
        confirmation_reviewed_count=len(combined_rows),
        confirmed_open_count=len(confirmed_rows),
        rejected_or_non_open_count=len(rejected_rows),
        confirmed_open_rate=len(confirmed_rows) / len(combined_rows),
        confirmed_class_counts=dict(sorted(class_counts.items())),
        confirmed_broad_domain_counts=dict(sorted(domain_counts.items())),
        eligibility_definition=(
            "final independent-review maturity in A/B and scientific solvedness <4"
        ),
        agreement_report=agreement_report,
        final_benchmark_lock_pending=True,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest
