"""Build a blind top-up packet for an under-capacity domain/class cell."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from .r5_io import R5DataError, artifact_manifest, read_json, read_jsonl, write_json, write_jsonl
from .r5_schema import normalize_space


VERSION = "r5-domain-pair-topup-v1"
AUDIT_TYPE = "ordinary_stratified"


def _index(rows: list[dict[str, Any]], field: str, source: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = normalize_space(row.get(field))
        if not key or key in result:
            raise R5DataError(f"{source} has missing or duplicate {field}: {key!r}")
        result[key] = row
    return result


def _visible(row: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in row.items()
        if not key.startswith("human_") and key != "notes"
    }


def export_domain_pair_topup(
    *,
    screen_roots: list[Path],
    retrieval_queue_paths: list[Path],
    output_root: Path,
    target_domains: set[str],
    target_n: int,
    exclude_item_ids: set[str] | None = None,
) -> dict[str, Any]:
    if not screen_roots or len(screen_roots) != len(retrieval_queue_paths):
        raise R5DataError("screen roots and retrieval queues must be aligned and non-empty")
    if not target_domains or target_n <= 0:
        raise R5DataError("target domains must be non-empty and target_n positive")
    excluded = exclude_item_ids or set()
    candidates: list[dict[str, Any]] = []
    source_artifacts: dict[str, Path] = {}

    for index, (screen_root, queue_path) in enumerate(
        zip(screen_roots, retrieval_queue_paths), start=1
    ):
        packet = screen_root / AUDIT_TYPE
        source = read_jsonl(packet / "source_snapshot.jsonl")
        reviewer_a = _index(
            read_jsonl(packet / "reviewer_a.jsonl"), "annotation_id", "reviewer A"
        )
        reviewer_b = _index(
            read_jsonl(packet / "reviewer_b.jsonl"), "annotation_id", "reviewer B"
        )
        keys = _index(
            read_jsonl(packet / "annotation_key.hidden.jsonl"),
            "annotation_id",
            "annotation key",
        )
        source_by_id = _index(source, "annotation_id", "source snapshot")
        expected = set(source_by_id)
        if set(reviewer_a) != expected or set(reviewer_b) != expected or set(keys) != expected:
            raise R5DataError("screen packet coverage differs across frozen layers")

        run_manifest = read_json(packet / "reviewer_a.run_manifest.json")
        if run_manifest.get("complete") is not True:
            raise R5DataError("reviewer A screen is incomplete")
        annotation_models = run_manifest.get("annotation_primary_models") or {}
        if set(annotation_models) != expected:
            raise R5DataError("reviewer A model provenance is incomplete")
        calls = read_jsonl(packet / "reviewer_a.model_calls.jsonl")
        call_by_annotation: dict[str, dict[str, Any]] = {}
        for call in calls:
            for annotation_id in call.get("annotation_ids") or []:
                if annotation_id in call_by_annotation:
                    raise R5DataError("reviewer A call provenance overlaps")
                call_by_annotation[annotation_id] = call
        if set(call_by_annotation) != expected:
            raise R5DataError("reviewer A calls do not cover the screen")

        queue = _index(read_jsonl(queue_path), "item_id", "retrieval queue")
        for annotation_id, source_row in source_by_id.items():
            review = reviewer_a[annotation_id]
            key = keys[annotation_id]
            item_id = normalize_space(key.get("item_id"))
            if _visible(review) != source_row:
                raise R5DataError(f"reviewer A altered frozen source {annotation_id}")
            if item_id not in queue:
                raise R5DataError(f"retrieval queue misses {item_id}")
            leakage = (
                (queue[item_id].get("selection_provenance") or {})
                .get("question_leakage_review")
                or {}
            )
            if leakage.get("complete") is not True:
                raise R5DataError(f"question-only review is incomplete for {item_id}")
            if leakage.get("question_discloses_target_method") is not False:
                continue
            conditions = review.get("human_enabling_conditions") or {}
            if (
                item_id in excluded
                or normalize_space(source_row.get("broad_domain")) not in target_domains
                or review.get("human_maturity_class") != "C"
                or not isinstance(review.get("human_scientific_problem_solvedness"), int)
                or review["human_scientific_problem_solvedness"] >= 4
                or not isinstance(conditions, dict)
            ):
                continue
            non_sufficient = sorted(
                dimension for dimension, status in conditions.items()
                if status != "sufficient"
            )
            candidates.append({
                "item_id": item_id,
                "annotation_id": annotation_id,
                "source": source_row,
                "reviewer_a": review,
                "reviewer_b": reviewer_b[annotation_id],
                "key": key,
                "model": annotation_models[annotation_id],
                "call": call_by_annotation[annotation_id],
                "non_sufficient": non_sufficient,
                "confidence": float(review.get("human_confidence") or 0.0),
                "leakage": leakage,
                "screen_root": str(screen_root),
            })
        source_artifacts[f"screen_{index}"] = packet / "source_snapshot.jsonl"
        source_artifacts[f"retrieval_queue_{index}"] = queue_path

    candidates.sort(key=lambda row: (
        len(row["non_sufficient"]),
        -row["confidence"],
        row["item_id"],
    ))
    selected = candidates[:target_n]
    if len(selected) != target_n:
        raise R5DataError(
            f"domain-pair top-up found {len(selected)} candidates; need {target_n}"
        )
    annotation_ids = [row["annotation_id"] for row in selected]
    if len(annotation_ids) != len(set(annotation_ids)):
        raise R5DataError("selected annotation IDs overlap across screens")

    output_dir = output_root / AUDIT_TYPE
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "source_snapshot": write_jsonl(
            output_dir / "source_snapshot.jsonl", [row["source"] for row in selected]
        ),
        "reviewer_a": write_jsonl(
            output_dir / "reviewer_a.jsonl", [row["reviewer_a"] for row in selected]
        ),
        "reviewer_b": write_jsonl(
            output_dir / "reviewer_b.jsonl", [row["reviewer_b"] for row in selected]
        ),
        "annotation_key": write_jsonl(
            output_dir / "annotation_key.hidden.jsonl", [row["key"] for row in selected]
        ),
    }
    selected_calls: list[dict[str, Any]] = []
    for row in selected:
        selected_calls.append({
            **row["call"],
            "annotation_ids": [row["annotation_id"]],
            "upstream_annotation_ids": row["call"].get("annotation_ids") or [],
            "provenance_filter_applied": True,
            "usage_is_shared_with_upstream_screen_batch": True,
        })
    paths["reviewer_a_calls"] = write_jsonl(
        output_dir / "reviewer_a.model_calls.jsonl", selected_calls
    )
    annotation_models = {
        row["annotation_id"]: row["model"] for row in selected
    }
    models = sorted(set(annotation_models.values()))
    run_manifest = artifact_manifest(
        {
            "source_snapshot": paths["source_snapshot"],
            "reviewer_output": paths["reviewer_a"],
            "model_calls": paths["reviewer_a_calls"],
        },
        audit_runner_version=VERSION,
        audit_type=AUDIT_TYPE,
        reviewer="a",
        reviewer_kind="independent_model_review",
        requested_model=(models[0] if len(models) == 1 else None),
        requested_models=models,
        actual_model_ids=models,
        primary_model_ids=models,
        annotation_primary_models=annotation_models,
        total_items=len(selected),
        completed_items=len(selected),
        complete=True,
        hidden_keys_exposed=False,
        tools_disabled=True,
        evidence_access_policy="frozen_source_snapshot_only",
        model_proxy_not_human=True,
    )
    write_json(output_dir / "reviewer_a.run_manifest.json", run_manifest)
    manifest = artifact_manifest(
        {**source_artifacts, **paths},
        version=VERSION,
        target_domains=sorted(target_domains),
        target_n=target_n,
        eligible_candidate_count=len(candidates),
        selected_item_count=len(selected),
        selected_non_sufficient_counts=dict(sorted(Counter(
            len(row["non_sufficient"]) for row in selected
        ).items())),
        selection_rule=(
            "question-leakage-clean reviewer-A class C with scientific solvedness <4; "
            "rank by fewest non-sufficient conditions, confidence, and item ID"
        ),
        use_for_prevalence=False,
        reviewer_b_pending=True,
        disagreement_adjudication_required=True,
    )
    output_root.mkdir(parents=True, exist_ok=True)
    write_json(output_root / "manifest.json", manifest)
    return manifest
