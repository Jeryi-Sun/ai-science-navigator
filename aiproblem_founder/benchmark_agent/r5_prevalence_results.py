"""Export publication-facing R2 prevalence results from completed blind reviews."""
from __future__ import annotations

from collections import Counter, defaultdict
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
from .r5_reassessment import ENABLING_DIMENSIONS, classify_reassessment
from .r5_reassessment_adjudication import _final_labels, _validate_reviewer_packet
from .r5_schema import normalize_space


PREVALENCE_RESULTS_VERSION = "r5-human-reviewed-prevalence-results-v2"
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


def _weighted_distribution(
    rows: list[dict[str, Any]], key_fn
) -> dict[str, dict[str, float | int]]:
    counts = Counter(str(key_fn(row)) for row in rows)
    weights: defaultdict[str, float] = defaultdict(float)
    for row in rows:
        weights[str(key_fn(row))] += float(row["analysis_weight"])
    total_weight = sum(weights.values())
    return {
        key: {
            "count": counts[key],
            "weighted_proportion": weights[key] / total_weight,
        }
        for key in sorted(counts)
    }


def _review_model_provenance(
    *, packet_dir: Path, source_ids: set[str]
) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    reviewer_models: dict[str, dict[str, str]] = {}
    for reviewer in ("a", "b"):
        manifest = read_json(packet_dir / f"reviewer_{reviewer}.run_manifest.json")
        if manifest.get("complete") is not True:
            raise R5DataError(f"prevalence reviewer {reviewer} run is incomplete")
        if manifest.get("reviewer_kind") != "independent_model_review":
            raise R5DataError(f"prevalence reviewer {reviewer} provenance is invalid")
        models = manifest.get("annotation_primary_models") or {}
        if set(models) != source_ids:
            raise R5DataError(
                f"prevalence reviewer {reviewer} per-item model provenance is incomplete"
            )
        reviewer_models[reviewer] = models
    same_model = sorted(
        annotation_id
        for annotation_id in source_ids
        if reviewer_models["a"][annotation_id]
        == reviewer_models["b"][annotation_id]
    )
    if same_model:
        raise R5DataError(
            f"prevalence reviewers reuse the same model for {same_model[:5]}"
        )

    disagreement_ids = {
        row["annotation_id"]
        for row in read_jsonl(packet_dir / "adjudicator_source_snapshot.jsonl")
    }
    adjudicator_models: dict[str, str] = {}
    if disagreement_ids:
        manifest = read_json(packet_dir / "adjudicator.run_manifest.json")
        if manifest.get("complete") is not True:
            raise R5DataError("prevalence adjudicator run is incomplete")
        if manifest.get("reviewer_kind") != "independent_model_adjudication":
            raise R5DataError("prevalence adjudicator provenance is invalid")
        if int(manifest.get("completed_items") or 0) != len(disagreement_ids):
            raise R5DataError("prevalence adjudicator item count is inconsistent")
        adjudicator_models = manifest.get("annotation_primary_models") or {}
        if set(adjudicator_models) != disagreement_ids:
            raise R5DataError(
                "prevalence adjudicator per-item model provenance is incomplete"
            )
        reused = sorted(
            annotation_id
            for annotation_id, model in adjudicator_models.items()
            if model
            in {
                reviewer_models["a"][annotation_id],
                reviewer_models["b"][annotation_id],
            }
        )
        if reused:
            raise R5DataError(
                f"prevalence adjudicator reuses a reviewer model for {reused[:5]}"
            )
    return reviewer_models, adjudicator_models


def export_prevalence_results(
    *,
    audit_root: Path,
    output_dir: Path,
    label_validator: Callable[[str, list[dict[str, Any]], dict[str, Any]], Any],
) -> dict[str, Any]:
    packet_dir = audit_root / AUDIT_TYPE
    source_rows = read_jsonl(packet_dir / "source_snapshot.jsonl")
    key_rows = read_jsonl(packet_dir / "annotation_key.hidden.jsonl")
    source_by_id = _index(source_rows, source="prevalence source snapshot")
    key_by_id = _index(key_rows, source="prevalence hidden key")
    if set(source_by_id) != set(key_by_id):
        raise R5DataError("prevalence hidden key does not match source snapshot")
    invalid_keys = [
        annotation_id
        for annotation_id, row in key_by_id.items()
        if row.get("sample_role") != "prevalence"
        or float(row.get("prevalence_inclusion_probability") or 0.0) <= 0
    ]
    if invalid_keys:
        raise R5DataError(
            f"prevalence audit contains non-probability rows: {invalid_keys[:5]}"
        )

    final_labels = _final_labels(audit_root=audit_root, audit_type=AUDIT_TYPE)
    labels_by_id = _index(final_labels, source="prevalence final labels")
    if set(labels_by_id) != set(source_by_id):
        raise R5DataError("prevalence final-label coverage is incomplete")
    final_packet = [
        {
            **source,
            **{
                key: value
                for key, value in labels_by_id[source["annotation_id"]].items()
                if key.startswith("human_") or key == "notes"
            },
        }
        for source in source_rows
    ]
    _validate_reviewer_packet(
        audit_type=AUDIT_TYPE,
        source_rows=source_rows,
        reviewer_rows=final_packet,
        reviewer_name="prevalence-final",
        label_validator=label_validator,
    )
    reviewer_models, adjudicator_models = _review_model_provenance(
        packet_dir=packet_dir,
        source_ids=set(source_by_id),
    )

    rows: list[dict[str, Any]] = []
    for source in source_rows:
        annotation_id = source["annotation_id"]
        key = key_by_id[annotation_id]
        label = labels_by_id[annotation_id]
        conditions = label["human_enabling_conditions"]
        classification = classify_reassessment({
            "scientific_problem_solvedness": {
                "level": label["human_scientific_problem_solvedness"]
            },
            "enabling_conditions": {
                dimension: {"status": conditions[dimension]}
                for dimension in ENABLING_DIMENSIONS
            },
        })
        if classification["maturity_class"] != label["human_maturity_class"]:
            raise R5DataError(
                f"{annotation_id}: final maturity class is inconsistent"
            )
        probability = float(key["prevalence_inclusion_probability"])
        rows.append({
            **source,
            **key,
            **label,
            "human_opportunity_category": classification["opportunity_category"],
            "human_readiness_target": classification["readiness_target"],
            "human_bottlenecks": classification["bottlenecks"],
            "analysis_weight": 1.0 / probability,
            "review_model_ids": {
                "reviewer_a": reviewer_models["a"][annotation_id],
                "reviewer_b": reviewer_models["b"][annotation_id],
                "adjudicator": adjudicator_models.get(annotation_id),
            },
        })

    total_weight = sum(row["analysis_weight"] for row in rows)
    sufficiency: dict[str, dict[str, dict[str, float | int]]] = {}
    for dimension in ENABLING_DIMENSIONS:
        sufficiency[dimension] = _weighted_distribution(
            rows,
            lambda row, dimension=dimension: row["human_enabling_conditions"][
                dimension
            ],
        )
    not_mature = [row for row in rows if row["human_maturity_class"] in {"C", "D"}]
    bottleneck_prevalence: dict[str, dict[str, float | int]] = {}
    not_mature_weight = sum(row["analysis_weight"] for row in not_mature)
    for dimension in ENABLING_DIMENSIONS:
        affected = [
            row for row in not_mature
            if row["human_enabling_conditions"][dimension] != "sufficient"
        ]
        bottleneck_prevalence[dimension] = {
            "count": len(affected),
            "weighted_proportion_among_C_D": (
                sum(row["analysis_weight"] for row in affected) / not_mature_weight
                if not_mature_weight
                else 0.0
            ),
        }

    domain_bottleneck_rows: list[dict[str, Any]] = []
    for domain in sorted({normalize_space(row.get("broad_domain")) for row in rows}):
        domain_rows = [
            row for row in not_mature
            if normalize_space(row.get("broad_domain")) == domain
        ]
        domain_weight = sum(row["analysis_weight"] for row in domain_rows)
        for dimension in ENABLING_DIMENSIONS:
            affected = [
                row for row in domain_rows
                if row["human_enabling_conditions"][dimension] != "sufficient"
            ]
            domain_bottleneck_rows.append({
                "broad_domain": domain,
                "bottleneck": dimension,
                "C_D_item_count": len(domain_rows),
                "affected_count": len(affected),
                "weighted_proportion_among_domain_C_D": (
                    sum(row["analysis_weight"] for row in affected) / domain_weight
                    if domain_weight
                    else None
                ),
            })
    roadmap_rows = [
        {
            "item_id": row["item_id"],
            "broad_domain": row.get("broad_domain"),
            "domain": row.get("domain"),
            "research_question": row.get("research_question"),
            "primary_bottleneck": row["human_primary_bottleneck"],
            "all_bottlenecks": row["human_bottlenecks"],
            "annotation_confidence": row["human_confidence"],
        }
        for row in rows
        if row["human_maturity_class"] == "C"
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "prevalence_final_items": write_jsonl(
            output_dir / "prevalence_final_items.jsonl", rows
        ),
        "domain_bottleneck_matrix": write_jsonl(
            output_dir / "domain_bottleneck_matrix.jsonl", domain_bottleneck_rows
        ),
        "near_mature_roadmap": write_jsonl(
            output_dir / "near_mature_roadmap.jsonl", roadmap_rows
        ),
    }
    raw_probabilities = {
        float(row["prevalence_inclusion_probability"]) for row in rows
    }
    sum_weight_sq = sum(row["analysis_weight"] ** 2 for row in rows)
    adjudication_strata: dict[str, dict[str, Any]] = {}
    for model_id in sorted({
        row["review_model_ids"].get("adjudicator") or "reviewer_agreement"
        for row in rows
    }):
        model_rows = [
            row for row in rows
            if (row["review_model_ids"].get("adjudicator") or "reviewer_agreement")
            == model_id
        ]
        adjudication_strata[model_id] = {
            "item_count": len(model_rows),
            "maturity_class": _weighted_distribution(
                model_rows, lambda row: row["human_maturity_class"]
            ),
        }
    summary = {
        "prevalence_results_version": PREVALENCE_RESULTS_VERSION,
        "probability_sample": True,
        "enrichment_included": False,
        "reviewed_item_count": len(rows),
        "inclusion_probabilities": sorted(raw_probabilities),
        "total_analysis_weight": total_weight,
        "effective_sample_size": total_weight ** 2 / sum_weight_sq,
        "maturity_class": _weighted_distribution(
            rows, lambda row: row["human_maturity_class"]
        ),
        "opportunity_category": _weighted_distribution(
            rows, lambda row: row["human_opportunity_category"]
        ),
        "scientific_problem_solvedness": _weighted_distribution(
            rows, lambda row: row["human_scientific_problem_solvedness"]
        ),
        "ai_solvedness": _weighted_distribution(
            rows, lambda row: row["human_ai_solvedness"]
        ),
        "enabling_condition_sufficiency": sufficiency,
        "bottleneck_prevalence_among_C_D": bottleneck_prevalence,
        "near_mature_roadmap_count": len(roadmap_rows),
        "reviewer_type": "independent_model_proxy_human_review",
        "adjudication_model_sensitivity": {
            "assignment_randomized": False,
            "comparison_is_descriptive_only": True,
            "strata": adjudication_strata,
        },
        "publication_prevalence_valid": True,
    }
    write_json(output_dir / "prevalence_summary.json", summary)
    manifest = artifact_manifest(
        {**paths, "prevalence_summary": output_dir / "prevalence_summary.json"},
        **summary,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest
