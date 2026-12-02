"""Adapt independently reviewed R5 labels and freeze the maturity benchmark."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from .r5_freeze import freeze_maturity_dataset
from .r5_io import (
    R5DataError,
    artifact_manifest,
    read_jsonl,
    write_json,
    write_jsonl,
)
from .r5_reassessment import ENABLING_DIMENSIONS, classify_reassessment
from .r5_schema import normalize_space


HUMAN_REVIEW_FREEZE_VERSION = "r5-independent-review-freeze-adapter-v2"


def _by_item(rows: list[dict[str, Any]], *, source: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        item_id = normalize_space(row.get("item_id"))
        if not item_id or item_id in result:
            raise R5DataError(f"{source}: missing or duplicate item ID {item_id!r}")
        result[item_id] = row
    return result


def _reviewed_classification(row: dict[str, Any]) -> dict[str, Any]:
    conditions = row.get("human_enabling_conditions") or {}
    if set(conditions) != set(ENABLING_DIMENSIONS):
        raise R5DataError(f"{row.get('item_id')}: reviewed enabling conditions incomplete")
    classification = classify_reassessment({
        "scientific_problem_solvedness": {
            "level": row["human_scientific_problem_solvedness"]
        },
        "enabling_conditions": {
            dimension: {"status": conditions[dimension]}
            for dimension in ENABLING_DIMENSIONS
        },
    })
    if classification["maturity_class"] != row.get("human_maturity_class"):
        raise R5DataError(f"{row.get('item_id')}: reviewed maturity is inconsistent")
    return classification


def _evidence_limitations(row: dict[str, Any]) -> str:
    sources = [source for source in row.get("sources") or [] if isinstance(source, dict)]
    exact = sum(
        normalize_space(source.get("relevance")).lower() == "exact"
        for source in sources
    )
    status = row["human_enabling_conditions"]["evidence_quality"]
    return (
        f"Frozen evidence contains {exact} exact source(s); independent review "
        f"rated evidence quality {status}."
    )


def _question_leakage_labels(
    path: Path | None,
    *,
    expected_item_ids: set[str],
) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    labels = _by_item(read_jsonl(path), source="question-only leakage review")
    if set(labels) != expected_item_ids:
        missing = sorted(expected_item_ids - set(labels))[:5]
        extra = sorted(set(labels) - expected_item_ids)[:5]
        raise R5DataError(
            f"question-only leakage coverage mismatch: missing={missing}, extra={extra}"
        )
    for item_id, label in labels.items():
        disclosure = label.get("question_discloses_target_method")
        phrase = normalize_space(label.get("disclosed_method_phrase"))
        risk = normalize_space(label.get("method_disclosure_risk")).lower()
        if type(disclosure) is not bool:
            raise R5DataError(f"{item_id}: leakage disclosure must be boolean")
        if disclosure and (risk not in {"medium", "high"} or not phrase):
            raise R5DataError(f"{item_id}: disclosed method requires phrase and medium/high risk")
        if not disclosure and (risk not in {"none", "low"} or phrase):
            raise R5DataError(f"{item_id}: retained question has inconsistent leakage fields")
        if label.get("question_only_review") is not True:
            raise R5DataError(f"{item_id}: leakage review was not question-only")
        models = label.get("review_model_ids") or []
        if not isinstance(models, list) or not models or any(
            not normalize_space(model) for model in models
        ):
            raise R5DataError(f"{item_id}: leakage review model provenance is incomplete")
    return labels


def assemble_human_reviewed_maturity_inputs(
    *,
    deduplicated_items_path: Path,
    prevalence_final_items_path: Path,
    confirmed_open_candidate_paths: list[Path],
    output_dir: Path,
    question_leakage_labels_path: Path | None = None,
) -> dict[str, Any]:
    deduplicated = _by_item(
        read_jsonl(deduplicated_items_path), source="deduplicated reassessments"
    )
    prevalence_rows = _by_item(
        read_jsonl(prevalence_final_items_path), source="reviewed prevalence items"
    )
    invalid_prevalence = [
        item_id
        for item_id, row in prevalence_rows.items()
        if row.get("sample_role") != "prevalence"
        or float(row.get("prevalence_inclusion_probability") or 0.0) <= 0
    ]
    if invalid_prevalence:
        raise R5DataError(
            f"reviewed prevalence rows violate probability design: {invalid_prevalence[:5]}"
        )
    open_rows: dict[str, dict[str, Any]] = {}
    for path in confirmed_open_candidate_paths:
        for item_id, row in _by_item(
            read_jsonl(path), source=f"confirmed open candidates {path}"
        ).items():
            if item_id in open_rows:
                raise R5DataError(f"confirmed open candidate repeated: {item_id}")
            open_rows[item_id] = row
    invalid_open = [
        item_id
        for item_id, row in open_rows.items()
        if row.get("confirmed_open_eligible") is not True
        or row.get("human_maturity_class") not in {"A", "B"}
        or int(row.get("human_scientific_problem_solvedness") or 0) >= 4
    ]
    if invalid_open:
        raise R5DataError(f"invalid confirmed open rows: {invalid_open[:5]}")

    missing = (set(prevalence_rows) | set(open_rows)) - set(deduplicated)
    if missing:
        raise R5DataError(f"reviewed rows missing from deduplicated input: {sorted(missing)[:5]}")
    # Prevalence labels are the single source of truth for probability-sample items.
    ignored_duplicate_prevalence_ids = sorted(set(open_rows) & set(prevalence_rows))
    reviewed = dict(prevalence_rows)
    for item_id, row in open_rows.items():
        if item_id in prevalence_rows:
            continue
        if deduplicated[item_id].get("sample_role") != "enrichment":
            raise R5DataError(f"non-prevalence open candidate is not enrichment: {item_id}")
        reviewed[item_id] = row
    leakage_labels = _question_leakage_labels(
        question_leakage_labels_path,
        expected_item_ids=set(reviewed),
    )

    candidates: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    family_ids: set[str] = set()
    for item_id in sorted(reviewed):
        row = reviewed[item_id]
        machine = deduplicated[item_id]
        classification = _reviewed_classification(row)
        family_id = normalize_space(machine.get("deduplicated_problem_family_id"))
        if not family_id or family_id in family_ids:
            raise R5DataError(f"reviewed benchmark family is missing or repeated: {family_id!r}")
        family_ids.add(family_id)
        role = machine["sample_role"]
        prevalence_probability = float(
            machine.get("prevalence_inclusion_probability") or 0.0
        )
        scientific = int(row["human_scientific_problem_solvedness"])
        ai_solvedness = int((machine.get("ai_solvedness") or {}).get("level") or 0)
        if ai_solvedness not in {1, 2, 3, 4, 5}:
            raise R5DataError(f"{item_id}: AI solvedness level is invalid")
        enabling_statuses = dict(row["human_enabling_conditions"])
        balanced_eligible = scientific < 4
        roles = (["prevalence"] if role == "prevalence" else []) + (
            ["balanced_candidate"] if balanced_eligible else []
        )
        dossier = row.get("evidence_dossier") or {}
        sources = [source for source in row.get("sources") or [] if isinstance(source, dict)]
        candidates.append({
            "item_id": item_id,
            "broad_domain": row.get("broad_domain") or machine.get("broad_domain"),
            "topic_id": row.get("domain") or machine.get("domain"),
            "problem_description": dossier.get("problem_description")
            or row.get("research_question"),
            "research_question": row.get("research_question"),
            "search_space_evidence": dossier.get("search_space_evidence") or "",
            "objective_function_evidence": dossier.get("objective_function_evidence")
            or "",
            "data_or_simulator_evidence": dossier.get("data_or_simulator_evidence")
            or "",
            "incumbent_bottleneck_evidence": dossier.get("current_bottlenecks")
            or "",
            "evidence_provenance_and_limitations": _evidence_limitations(row),
            "solved_level": scientific,
            "solved_confidence": float(row["human_confidence"]),
            "solved_assessed_at": "independent_model_proxy_review",
            "problem_family_id": family_id,
            "references": [
                normalize_space(source.get("url"))
                for source in sources
                if normalize_space(source.get("url"))
            ],
            "search_trace": [],
            "source_run_ids": ["dual_solvedness_sufficiency_v3"],
            "source_cluster_ids": [],
            "exclusion_history": [],
            "_r5_sampling": {
                "roles": roles,
                "prevalence_inclusion_probability": prevalence_probability,
                "balanced_candidate_conditional_probability": 0.0,
            },
        })
        bottlenecks = list(classification["bottlenecks"])
        primary = normalize_space(row.get("human_primary_bottleneck"))
        leakage = leakage_labels.get(item_id)
        annotations.append({
            "item_id": item_id,
            "human_readiness_class": classification["maturity_class"],
            "readiness_target": classification["readiness_target"],
            "primary_bottleneck": primary,
            "secondary_bottlenecks": [
                bottleneck for bottleneck in bottlenecks if bottleneck != primary
            ],
            "evidence_sufficient_for_label": True,
            "annotation_confidence": float(row["human_confidence"]),
            "question_discloses_target_method": (
                leakage["question_discloses_target_method"] if leakage else False
            ),
            "disclosed_method_phrase": (
                normalize_space(leakage.get("disclosed_method_phrase"))
                if leakage else ""
            ),
            "method_disclosure_risk": (
                normalize_space(leakage.get("method_disclosure_risk")).lower()
                if leakage else "none"
            ),
            "agent3_overall_class": machine["maturity_class"],
            "agent3_scores": {},
            "solved_level": scientific,
            "solved_confidence": float(row["human_confidence"]),
            "scientific_problem_solvedness_level": scientific,
            "ai_solvedness_level": ai_solvedness,
            "enabling_condition_statuses": enabling_statuses,
            "label_provenance": "independent_model_proxy_review",
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "candidates": write_jsonl(output_dir / "candidates.jsonl", candidates),
        "annotations": write_jsonl(output_dir / "annotations.jsonl", annotations),
    }
    if question_leakage_labels_path is not None:
        paths["question_leakage_labels"] = question_leakage_labels_path
    class_counts = Counter(row["human_readiness_class"] for row in annotations)
    balanced_ids = {
        row["item_id"]
        for row in candidates
        if "balanced_candidate" in row["_r5_sampling"]["roles"]
    }
    balanced_class_counts = Counter(
        row["human_readiness_class"]
        for row in annotations
        if row["item_id"] in balanced_ids
    )
    balanced_retained_class_counts = Counter(
        row["human_readiness_class"]
        for row in annotations
        if row["item_id"] in balanced_ids
        and row["question_discloses_target_method"] is False
    )
    balanced_excluded_class_counts = Counter(
        row["human_readiness_class"]
        for row in annotations
        if row["item_id"] in balanced_ids
        and row["question_discloses_target_method"] is True
    )
    manifest = artifact_manifest(
        paths,
        human_review_freeze_version=HUMAN_REVIEW_FREEZE_VERSION,
        reviewed_item_count=len(reviewed),
        prevalence_item_count=len(prevalence_rows),
        enrichment_open_item_count=len(reviewed) - len(prevalence_rows),
        ignored_duplicate_prevalence_ids=ignored_duplicate_prevalence_ids,
        class_counts=dict(sorted(class_counts.items())),
        balanced_candidate_class_counts=dict(sorted(balanced_class_counts.items())),
        balanced_candidate_retained_class_counts=dict(
            sorted(balanced_retained_class_counts.items())
        ),
        balanced_candidate_method_disclosure_excluded_class_counts=dict(
            sorted(balanced_excluded_class_counts.items())
        ),
        method_disclosure_excluded_item_count=sum(
            row["question_discloses_target_method"] is True for row in annotations
        ),
        probability_and_enrichment_kept_separate=True,
        prevalence_estimand_policy=(
            "only rows with sample_role=prevalence and positive frozen inclusion "
            "probability enter prevalence estimates; enrichment rows may only enter "
            "the balanced benchmark"
        ),
        balanced_overlap_with_prevalence_allowed=True,
        solvedness_contract=(
            "solved_level is a compatibility alias for scientific_problem_solvedness_level; "
            "ai_solvedness_level is stored separately and never defines open status"
        ),
        question_leakage_review_complete=bool(leakage_labels),
        question_leakage_review_item_count=len(leakage_labels),
        final_freeze_pending=True,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def freeze_human_reviewed_maturity_benchmark(
    *,
    deduplicated_items_path: Path,
    prevalence_final_items_path: Path,
    confirmed_open_candidate_paths: list[Path],
    question_leakage_labels_path: Path,
    staging_dir: Path,
    output_dir: Path,
    dataset_version: str,
    per_class: int = 40,
    prevalence_sample_size: int = 383,
    min_domains_per_class: int = 4,
    max_e3_token_ratio_delta: float = 0.20,
    seed: int = 20260716,
) -> dict[str, Any]:
    assemble_human_reviewed_maturity_inputs(
        deduplicated_items_path=deduplicated_items_path,
        prevalence_final_items_path=prevalence_final_items_path,
        confirmed_open_candidate_paths=confirmed_open_candidate_paths,
        output_dir=staging_dir,
        question_leakage_labels_path=question_leakage_labels_path,
    )
    return freeze_maturity_dataset(
        candidates_path=staging_dir / "candidates.jsonl",
        annotations_path=staging_dir / "annotations.jsonl",
        output_dir=output_dir,
        dataset_version=dataset_version,
        per_class=per_class,
        prevalence_sample_size=prevalence_sample_size,
        screening_pool_path=staging_dir / "candidates.jsonl",
        min_domains_per_class=min_domains_per_class,
        max_e3_token_ratio_delta=max_e3_token_ratio_delta,
        seed=seed,
    )
