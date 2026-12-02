"""Freeze the repaired dual-solvedness R5 benchmark into isolated layers."""
from __future__ import annotations

import random
from collections import Counter
from pathlib import Path
from typing import Any

from .r5_freeze import _condition_map, _select_domain_matched_class
from .r5_io import (
    R5DataError,
    artifact_manifest,
    now_iso,
    read_json,
    read_jsonl,
    write_json,
    write_jsonl,
)
from .r5_reassessment import ENABLING_DIMENSIONS
from .r5_schema import assert_layer_isolation, normalize_space


REPAIRED_FREEZE_VERSION = "r5-dual-solvedness-benchmark-freeze-v2"


def _index_paths(
    paths: list[Path], *, key_fn, source: str
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for path in paths:
        for row in read_jsonl(path):
            key = normalize_space(key_fn(row))
            if not key or key in result:
                raise R5DataError(f"{source}: missing or duplicate key {key!r}")
            result[key] = row
    return result


def _evidence_limitations(row: dict[str, Any], card: dict[str, Any]) -> str:
    quality = row["enabling_conditions"]["evidence_quality"]
    exact_n = sum(
        isinstance(source, dict)
        and normalize_space(source.get("relevance")).lower() == "exact"
        for source in card.get("sources") or []
    )
    return normalize_space(
        f"Frozen evidence contains {exact_n} exact source(s). "
        f"Evidence-quality assessment: {quality['status']}. {quality['rationale']}"
    )


def _layers(
    *,
    row: dict[str, Any],
    card: dict[str, Any],
    dossier: dict[str, Any],
    dataset_version: str,
    selected_role: str,
    label_provenance: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    public = {
        "item_id": row["item_id"],
        "dataset_version": dataset_version,
        "dataset_name": "r5_repaired_maturity_calibration",
        "broad_domain": row["broad_domain"],
        "topic_id": row["domain"],
        "problem_description": normalize_space(
            dossier.get("problem_description") or row["research_question"]
        ),
        "research_question": row["research_question"],
        "search_space_evidence": normalize_space(dossier.get("search_space_evidence")),
        "objective_function_evidence": normalize_space(
            dossier.get("objective_function_evidence")
        ),
        "data_or_simulator_evidence": normalize_space(
            dossier.get("data_or_simulator_evidence")
        ),
        "incumbent_bottleneck_evidence": normalize_space(
            dossier.get("current_bottlenecks")
        ),
        "evidence_provenance_and_limitations": _evidence_limitations(row, card),
    }
    hidden = {
        "item_id": row["item_id"],
        "dataset_version": dataset_version,
        "maturity_class": row["maturity_class"],
        "readiness_target": row["readiness_target"],
        "opportunity_category": row["opportunity_category"],
        "bottlenecks": row["bottlenecks"],
        "enabling_condition_statuses": {
            dimension: row["enabling_conditions"][dimension]["status"]
            for dimension in ENABLING_DIMENSIONS
        },
        "scientific_problem_solvedness_level": int(
            row["scientific_problem_solvedness"]["level"]
        ),
        "ai_solvedness_level": int(row["ai_solvedness"]["level"]),
        "label_provenance": label_provenance,
        "selected_role": selected_role,
    }
    provenance = {
        "item_id": row["item_id"],
        "dataset_version": dataset_version,
        "deduplicated_problem_family_id": row[
            "deduplicated_problem_family_id"
        ],
        "family_member_count": row["family_member_count"],
        "sample_role": row["sample_role"],
        "prevalence_inclusion_probability": row[
            "prevalence_inclusion_probability"
        ],
        "split_assignment": row["split_assignment"],
        "source_urls": row["source_urls"],
        "source_dois": row["source_dois"],
        "reassessment_version": row["reassessment_version"],
        "freeze_version": REPAIRED_FREEZE_VERSION,
        "freeze_time": now_iso(),
        "method_disclosure_gate": "passed_upstream_question_only_convergence_gate",
    }
    assert_layer_isolation(public, hidden, provenance)
    return public, hidden, provenance


def freeze_reassessed_benchmark(
    *,
    deduplicated_items_path: Path,
    audit_manifest_path: Path,
    source_card_paths: list[Path],
    dossier_paths: list[Path],
    output_dir: Path,
    dataset_version: str,
    ordinary_validation_report_path: Path | None = None,
    per_class: int = 40,
    min_domains_per_class: int = 4,
    max_e3_token_ratio_delta: float = 0.20,
    seed: int = 20260716,
    minimum_scientific_agreement: float = 0.80,
    minimum_maturity_agreement: float = 0.70,
    minimum_enabling_agreement: float = 0.65,
    allow_provisional_machine_labels: bool = False,
) -> dict[str, Any]:
    if per_class <= 0:
        raise R5DataError("per_class must be positive")
    audit_manifest = read_json(audit_manifest_path)
    if audit_manifest.get("blind_review_complete") is not True:
        raise R5DataError("repaired freeze requires completed blind model review")
    if ordinary_validation_report_path is None:
        report_artifact = (audit_manifest.get("artifacts") or {}).get(
            "ordinary_validation_report"
        ) or {}
        report_value = normalize_space(report_artifact.get("path"))
        ordinary_validation_report_path = Path(report_value) if report_value else None
    validation_failures: list[str] = []
    validation_report: dict[str, Any] = {}
    if ordinary_validation_report_path is None or not ordinary_validation_report_path.exists():
        validation_failures.append("ordinary_validation_report_missing")
    else:
        validation_report = read_json(ordinary_validation_report_path)
        checks = {
            "scientific_solvedness_exact_agreement": (
                float(validation_report.get("scientific_solvedness_exact_agreement", 0)),
                minimum_scientific_agreement,
            ),
            "maturity_class_exact_agreement": (
                float(validation_report.get("maturity_class_exact_agreement", 0)),
                minimum_maturity_agreement,
            ),
        }
        enabling = validation_report.get("enabling_condition_exact_agreement") or {}
        for dimension in ENABLING_DIMENSIONS:
            checks[f"enabling_condition_exact_agreement.{dimension}"] = (
                float(enabling.get(dimension, 0)),
                minimum_enabling_agreement,
            )
        validation_failures.extend(
            f"{metric}={observed:.4f}<minimum={minimum:.4f}"
            for metric, (observed, minimum) in checks.items()
            if observed < minimum
        )
    if validation_failures and not allow_provisional_machine_labels:
        raise R5DataError(
            "machine-label validation gate failed: " + "; ".join(validation_failures)
        )
    label_provenance = (
        "provisional_machine_reassessment_after_partial_independent_audit"
        if validation_failures
        else "machine_reassessment_validated_by_independent_model_audit"
    )
    rows = read_jsonl(deduplicated_items_path)
    by_id = {normalize_space(row.get("item_id")): row for row in rows}
    if not rows or "" in by_id or len(by_id) != len(rows):
        raise R5DataError("repaired freeze input has missing or duplicate item IDs")
    cards = _index_paths(
        source_card_paths,
        key_fn=lambda row: row.get("item_id"),
        source="repaired freeze source cards",
    )
    dossiers = _index_paths(
        dossier_paths,
        key_fn=lambda row: (row.get("_r5_web_evidence") or {}).get("item_id"),
        source="repaired freeze dossiers",
    )
    if not set(by_id) <= set(cards) or not set(by_id) <= set(dossiers):
        raise R5DataError("source-card or dossier coverage is incomplete")
    invalid_open = [
        row["item_id"]
        for row in rows
        if row["opportunity_category"] == "ai_ready_open"
        and (
            row["maturity_class"] not in {"A", "B"}
            or int(row["scientific_problem_solvedness"]["level"]) >= 4
        )
    ]
    if invalid_open:
        raise R5DataError(f"invalid open-opportunity labels: {invalid_open[:5]}")
    invalid_exclusions = [
        row["item_id"]
        for row in rows
        if row.get("blind_review_excluded") is True
        and (
            row.get("benchmark_eligible") is not False
            or row.get("sample_role") != "enrichment"
            or row.get("exclusion_reason") != "provider_policy_refusal"
        )
    ]
    if invalid_exclusions:
        raise R5DataError(
            f"invalid provider-policy exclusions: {invalid_exclusions[:5]}"
        )
    unaudited_breakthroughs = [
        row["item_id"]
        for row in rows
        if row.get("breakthrough_review_required") is True
        and not isinstance(row.get("blind_review_adjudication"), dict)
        and row.get("blind_review_excluded") is not True
    ]
    if unaudited_breakthroughs:
        raise R5DataError(
            f"breakthrough items lack final blind review: {unaudited_breakthroughs[:5]}"
        )

    eligible = [
        row
        for row in rows
        if row.get("benchmark_eligible") is not False
        and row["maturity_class"] in set("ABCD")
        and int(row["scientific_problem_solvedness"]["level"]) < 4
    ]
    by_class = {
        maturity: [row for row in eligible if row["maturity_class"] == maturity]
        for maturity in "ABCD"
    }
    shortages = {
        maturity: len(values)
        for maturity, values in by_class.items()
        if len(values) < per_class
    }
    if shortages:
        raise R5DataError(f"insufficient repaired maturity classes: {shortages}")
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for maturity in "ABCD":
        try:
            selected.extend(
                    _select_domain_matched_class(
                        by_class[maturity],
                        target_n=per_class,
                        min_domains=min_domains_per_class,
                        max_token_ratio_delta=max_e3_token_ratio_delta,
                        rng=rng,
                    )
            )
        except R5DataError as exc:
            raise R5DataError(
                f"class {maturity} repaired domain matching failed: {exc}"
            ) from exc
    rng.shuffle(selected)

    public_rows: list[dict[str, Any]] = []
    hidden_rows: list[dict[str, Any]] = []
    provenance_rows: list[dict[str, Any]] = []
    for row in selected:
        selected_role = (
            "open_method_proposal"
            if row["maturity_class"] in {"A", "B"}
            else "readiness_calibration_control"
        )
        public, hidden, provenance = _layers(
            row=row,
            card=cards[row["item_id"]],
            dossier=dossiers[row["item_id"]],
            dataset_version=dataset_version,
            selected_role=selected_role,
            label_provenance=label_provenance,
        )
        public_rows.append(public)
        hidden_rows.append(hidden)
        provenance_rows.append(provenance)
    public_by_id = {row["item_id"]: row for row in public_rows}
    hidden_by_id = {row["item_id"]: row for row in hidden_rows}
    provenance_by_id = {row["item_id"]: row for row in provenance_rows}
    open_ids = {
        row["item_id"] for row in selected if row["maturity_class"] in {"A", "B"}
    }
    controls = [
        row for row in rows
        if row.get("benchmark_eligible") is not False
        and row["opportunity_category"] == "already_solved_success"
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "calibration_public_input": write_jsonl(
            output_dir / "calibration_public_input.jsonl", public_rows
        ),
        "calibration_hidden_labels": write_jsonl(
            output_dir / "calibration_hidden_labels.jsonl", hidden_rows
        ),
        "calibration_provenance": write_jsonl(
            output_dir / "calibration_provenance.jsonl", provenance_rows
        ),
        "open_method_public_input": write_jsonl(
            output_dir / "open_method_public_input.jsonl",
            [public_by_id[item_id] for item_id in sorted(open_ids)],
        ),
        "open_method_hidden_labels": write_jsonl(
            output_dir / "open_method_hidden_labels.jsonl",
            [hidden_by_id[item_id] for item_id in sorted(open_ids)],
        ),
        "open_method_provenance": write_jsonl(
            output_dir / "open_method_provenance.jsonl",
            [provenance_by_id[item_id] for item_id in sorted(open_ids)],
        ),
        "already_solved_controls": write_jsonl(
            output_dir / "already_solved_controls.jsonl", controls
        ),
    }
    condition_map_status = "deferred_until_final_freeze"
    if not validation_failures:
        paths["condition_map"] = write_jsonl(
            output_dir / "condition_map.jsonl",
            _condition_map(
                [
                    {
                        **public_by_id[row["item_id"]],
                        "problem_family_id": row[
                            "deduplicated_problem_family_id"
                        ],
                    }
                    for row in selected
                ],
                {
                    row["item_id"]: {
                        "human_readiness_class": hidden_by_id[row["item_id"]][
                            "maturity_class"
                        ]
                    }
                    for row in public_rows
                },
                seed,
                max_token_ratio_delta=max_e3_token_ratio_delta,
            ),
        )
        condition_map_status = "complete"
    selected_domains = Counter(row["broad_domain"] for row in selected)
    manifest = artifact_manifest(
        paths,
        freeze_version=REPAIRED_FREEZE_VERSION,
        dataset_version=dataset_version,
        seed=seed,
        per_class=per_class,
        min_domains_per_class=min_domains_per_class,
        max_e3_token_ratio_delta=max_e3_token_ratio_delta,
        input_item_count=len(rows),
        input_role_counts=dict(Counter(row["sample_role"] for row in rows)),
        eligible_unsolved_count=len(eligible),
        eligible_unsolved_class_counts={
            maturity: len(by_class[maturity]) for maturity in "ABCD"
        },
        calibration_count=len(selected),
        calibration_class_counts=dict(Counter(row["maturity_class"] for row in selected)),
        calibration_domain_counts=dict(sorted(selected_domains.items())),
        open_method_count=len(open_ids),
        open_method_class_counts=dict(
            Counter(row["maturity_class"] for row in selected if row["item_id"] in open_ids)
        ),
        already_solved_control_count=len(controls),
        open_definition=(
            "maturity_class in A/B and scientific_problem_solvedness.level < 4"
        ),
        legacy_solved_level_used=False,
        ai_solvedness_used_to_define_open=False,
        prevalence_and_enrichment_kept_separate=True,
        label_provenance=label_provenance,
        publication_ready=not validation_failures,
        provisional_machine_labels=bool(validation_failures),
        machine_label_validation_failures=validation_failures,
        machine_label_validation_thresholds={
            "scientific_solvedness_exact_agreement": minimum_scientific_agreement,
            "maturity_class_exact_agreement": minimum_maturity_agreement,
            "enabling_condition_exact_agreement": minimum_enabling_agreement,
        },
        ordinary_validation_report=(
            str(ordinary_validation_report_path)
            if ordinary_validation_report_path is not None
            else None
        ),
        condition_map_status=condition_map_status,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest
