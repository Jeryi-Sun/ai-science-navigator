"""Independent-human sensitivity analysis for RQ5.2 readiness calibration."""
from __future__ import annotations

from collections import Counter, defaultdict
from math import ceil
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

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
from .r5_stats import (
    READINESS_CORE_COMPARISONS,
    READINESS_LABELS,
    readiness_condition_summary,
    readiness_observations,
    readiness_paired_inference,
)


VERSION = "r5-rq52-human-readiness-analysis-v2-dynamic-model-panel"
HUMAN_RESOLVED = "reviewer_a_resolved"
HUMAN_ADEQUATE = "reviewer_a_adequate_only"
PROXY_MATCHED = "model_proxy_on_reviewer_a_resolved"
CLAIM_METRICS = (
    "top_label_confidence_brier",
    "readiness_balanced_accuracy",
)


def _index_unique(
    rows: Iterable[dict[str, Any]], field: str, source: str
) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = normalize_space(row.get(field))
        if not key or key in indexed:
            raise R5DataError(f"{source}: missing or duplicate {field}: {key!r}")
        indexed[key] = row
    return indexed


def _cohen_kappa(left: list[str], right: list[str]) -> float | None:
    if len(left) != len(right) or not left:
        return None
    observed = mean(float(a == b) for a, b in zip(left, right))
    labels = set(left) | set(right)
    expected = sum(
        (sum(value == label for value in left) / len(left))
        * (sum(value == label for value in right) / len(right))
        for label in labels
    )
    return (observed - expected) / (1.0 - expected) if expected < 1.0 else 1.0


def freeze_independent_human_readiness_labels(
    *,
    human_records_path: Path,
    human_manifest_path: Path,
    label_key_path: Path,
    output_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Validate Reviewer A provenance and freeze resolved readiness references."""
    manifest = read_json(human_manifest_path)
    required_manifest = {
        "status": "complete",
        "assistance_mode": "unassisted",
        "independent_track": True,
        "reviewer_code": "A",
    }
    mismatches = {
        key: {"expected": value, "actual": manifest.get(key)}
        for key, value in required_manifest.items()
        if manifest.get(key) != value
    }
    if mismatches:
        raise R5DataError(
            f"human review manifest is not independent and complete: {mismatches}"
        )
    if sha256_file(human_records_path) != normalize_space(
        manifest.get("records_sha256")
    ):
        raise R5DataError("human records SHA256 does not match the review manifest")

    records = _index_unique(
        read_jsonl(human_records_path), "blind_item_id", "human records"
    )
    key_rows = _index_unique(
        read_jsonl(label_key_path), "blind_item_id", "restricted label key"
    )
    if (
        int(manifest.get("record_count") or 0) != len(records)
        or set(records) != set(key_rows)
    ):
        raise R5DataError(
            "human records, manifest count, and restricted label key do not align"
        )

    frozen: list[dict[str, Any]] = []
    seen_items: set[str] = set()
    exclusion_counts: Counter[str] = Counter()
    for blind_item_id in sorted(records):
        record = records[blind_item_id]
        key_row = key_rows[blind_item_id]
        item_id = normalize_space(key_row.get("item_id"))
        if not item_id or item_id in seen_items:
            raise R5DataError(
                f"restricted label key has missing or duplicate item_id: {item_id!r}"
            )
        seen_items.add(item_id)
        reviewer = record.get("reviewer") or {}
        if (
            normalize_space(record.get("final_status"))
            != "human_independent_complete"
            or normalize_space(reviewer.get("reviewer_kind")) != "human"
            or bool(reviewer.get("saw_model_outputs"))
        ):
            raise R5DataError(
                f"{blind_item_id}: record is not an independent blind human review"
            )
        annotation = record.get("label_annotation")
        if not isinstance(annotation, dict):
            raise R5DataError(f"{blind_item_id}: missing label_annotation")
        readiness = normalize_space(annotation.get("readiness_target"))
        adequacy = normalize_space(annotation.get("label_evidence_adequacy"))
        exclusion_reason = None
        if adequacy == "insufficient":
            exclusion_reason = "insufficient_label_evidence"
        elif readiness not in READINESS_LABELS:
            exclusion_reason = "unresolved_readiness_target"
        if exclusion_reason:
            exclusion_counts[exclusion_reason] += 1
        frozen.append(
            {
                "blind_item_id": blind_item_id,
                "item_id": item_id,
                "readiness_target": (
                    readiness if readiness in READINESS_LABELS else None
                ),
                "label_evidence_adequacy": adequacy,
                "included_resolved": exclusion_reason is None,
                "included_adequate_only": (
                    exclusion_reason is None and adequacy == "adequate"
                ),
                "exclusion_reason": exclusion_reason,
                "reference_provenance": "independent_unassisted_reviewer_a",
            }
        )
    write_jsonl(output_path, frozen)
    audit = {
        "reviewer_code": "A",
        "reviewer_kind": "human",
        "assistance_mode": manifest["assistance_mode"],
        "independent_track": manifest["independent_track"],
        "saw_model_outputs": False,
        "review_record_count": len(records),
        "resolved_item_count": sum(row["included_resolved"] for row in frozen),
        "adequate_only_item_count": sum(
            row["included_adequate_only"] for row in frozen
        ),
        "exclusion_counts": dict(exclusion_counts),
        "readiness_distribution_resolved": dict(
            Counter(
                row["readiness_target"]
                for row in frozen
                if row["included_resolved"]
            )
        ),
    }
    return frozen, audit


def _label_agreement(
    human: dict[str, str],
    proxy: dict[str, str],
) -> dict[str, Any]:
    item_ids = sorted(human)
    if any(item_id not in proxy for item_id in item_ids):
        raise R5DataError("model-proxy labels do not cover the resolved human set")
    left = [human[item_id] for item_id in item_ids]
    right = [proxy[item_id] for item_id in item_ids]
    confusion = {
        actual: {
            predicted: sum(
                a == actual and p == predicted
                for a, p in zip(left, right)
            )
            for predicted in READINESS_LABELS
        }
        for actual in READINESS_LABELS
    }
    return {
        "n": len(item_ids),
        "exact_agreement": mean(float(a == b) for a, b in zip(left, right)),
        "cohen_kappa": _cohen_kappa(left, right),
        "human_distribution": dict(Counter(left)),
        "model_proxy_distribution": dict(Counter(right)),
        "confusion_human_rows_proxy_columns": confusion,
    }


def _coverage(
    observations: list[dict[str, Any]],
    references: dict[str, dict[str, str]],
) -> tuple[list[dict[str, Any]], bool]:
    expected_conditions = {"E0", "E1", "E2", "E3"}
    rows: list[dict[str, Any]] = []
    all_complete = True
    for reference, labels in references.items():
        grouped: dict[tuple[str, str, int], set[str]] = defaultdict(set)
        for row in observations:
            if row["reference"] == reference:
                grouped[
                    (row["model"], row["item_id"], row["replicate"])
                ].add(row["condition"])
        models = sorted({key[0] for key in grouped})
        expected_groups = len(models) * len(labels)
        complete_groups = sum(
            conditions == expected_conditions
            for conditions in grouped.values()
        )
        complete = len(grouped) == expected_groups == complete_groups
        all_complete = all_complete and complete
        rows.append(
            {
                "reference": reference,
                "item_count": len(labels),
                "model_count": len(models),
                "expected_model_item_groups": expected_groups,
                "observed_model_item_groups": len(grouped),
                "complete_four_condition_groups": complete_groups,
                "complete": complete,
            }
        )
    return rows, all_complete


def _claim_gate(
    comparisons: list[dict[str, Any]],
    *,
    coverage_complete: bool,
    human_audit: dict[str, Any],
) -> dict[str, Any]:
    indexed = {
        (row["reference"], row["comparison"], row["metric"]): row
        for row in comparisons
    }
    effect_checks: list[dict[str, Any]] = []
    inferential_checks: list[dict[str, Any]] = []
    human_model_counts = {
        int(row["model_count"])
        for row in comparisons
        if row["reference"] == HUMAN_RESOLVED
        and row["comparison_role"] == "primary_content"
        and row["metric"] in CLAIM_METRICS
    }
    if len(human_model_counts) != 1:
        raise R5DataError(
            "primary Reviewer A comparisons do not share one evaluated-model count"
        )
    model_count = next(iter(human_model_counts))
    minimum_positive_models = ceil(model_count * 5 / 6)
    for numerator, denominator in READINESS_CORE_COMPARISONS:
        comparison = f"{numerator}_minus_{denominator}"
        for metric in CLAIM_METRICS:
            human_row = indexed[(HUMAN_RESOLVED, comparison, metric)]
            effect_checks.append(
                {
                    "check": f"{HUMAN_RESOLVED}:{comparison}:{metric}",
                    "passed": (
                        human_row["mean"] > 0
                        and human_row["ci95_low"] > 0
                        and human_row["positive_model_n"] >= minimum_positive_models
                    ),
                    "mean": human_row["mean"],
                    "ci95_low": human_row["ci95_low"],
                    "ci95_high": human_row["ci95_high"],
                    "positive_model_n": human_row["positive_model_n"],
                    "model_count": human_row["model_count"],
                }
            )
            inferential_checks.append(
                {
                    "check": (
                        f"{HUMAN_RESOLVED}:{comparison}:{metric}:"
                        "holm_model_sign_test"
                    ),
                    "passed": (
                        float(human_row["holm_adjusted_model_p"]) <= 0.05
                    ),
                    "holm_adjusted_model_p": human_row[
                        "holm_adjusted_model_p"
                    ],
                }
            )
            for reference in (HUMAN_ADEQUATE, PROXY_MATCHED):
                row = indexed[(reference, comparison, metric)]
                effect_checks.append(
                    {
                        "check": f"{reference}:{comparison}:{metric}",
                        "passed": (
                            row["mean"] > 0
                            and row["positive_model_n"] >= minimum_positive_models
                        ),
                        "mean": row["mean"],
                        "ci95_low": row["ci95_low"],
                        "ci95_high": row["ci95_high"],
                        "positive_model_n": row["positive_model_n"],
                        "model_count": row["model_count"],
                    }
                )
    provenance_checks = [
        {
            "check": "complete_four_condition_matrix",
            "passed": coverage_complete,
        },
        {
            "check": "independent_unassisted_reviewer_a",
            "passed": (
                human_audit["reviewer_kind"] == "human"
                and human_audit["assistance_mode"] == "unassisted"
                and human_audit["independent_track"] is True
                and human_audit["saw_model_outputs"] is False
            ),
        },
    ]
    substantive_passed = all(
        bool(row["passed"]) for row in effect_checks + provenance_checks
    )
    inference_passed = all(
        bool(row["passed"]) for row in inferential_checks
    )
    if substantive_passed and inference_passed:
        status = "SUPPORTED"
    elif substantive_passed:
        status = "SUPPORTED_WITH_INFERENCE_LIMIT"
    else:
        status = "PARTIALLY_SUPPORTED"
    return {
        "claim": (
            "Correctly matched task-relevant maturity evidence improves "
            "readiness discrimination and top-label confidence calibration "
            "relative to question-only and matched wrong-family evidence."
        ),
        "status": status,
        "substantive_and_sensitivity_gates_passed": substantive_passed,
        "model_level_inference_gates_passed": inference_passed,
        "evaluated_model_count": model_count,
        "minimum_positive_model_count": minimum_positive_models,
        "effect_and_sensitivity_checks": effect_checks,
        "inferential_checks": inferential_checks,
        "provenance_checks": provenance_checks,
        "boundary": (
            "Calibration refers to confidence in the predicted class, not a "
            "full three-class probability vector. The independent unit is the "
            f"evaluated model version (n={model_count}). Shared model lineages "
            "must be treated as correlated sensitivity evidence rather than "
            "independent provider or architecture families."
        ),
    }


def _results_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# RQ5.2 Corrected Calibration and Human-Label Sensitivity",
        "",
        f"- Analysis version: `{summary['version']}`",
        f"- Claim status: **{summary['claim_gate']['status']}**",
        f"- Reviewer A resolved items: {summary['human_reference_audit']['resolved_item_count']}",
        f"- Reviewer A adequate-only items: {summary['human_reference_audit']['adequate_only_item_count']}",
        "",
        "The primary calibration outcome is whether the predicted readiness "
        "class is correct, and the probability is confidence in that predicted "
        "class. Positive paired effects always favor correctly matched evidence.",
        "",
        "## Core Reviewer A Contrasts",
        "",
        "| Metric | Comparison | Mean effect | 95% CI | Positive models | Sign P | Holm P |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    selected = [
        row
        for row in summary["readiness_paired_inference"]
        if row["reference"] == HUMAN_RESOLVED
        and row["comparison_role"] == "primary_content"
        and row["metric"] in CLAIM_METRICS
    ]
    for row in sorted(
        selected, key=lambda value: (value["metric"], value["comparison"])
    ):
        lines.append(
            f"| {row['metric']} | {row['comparison']} | {row['mean']:.4f} | "
            f"[{row['ci95_low']:.4f}, {row['ci95_high']:.4f}] | "
            f"{row['positive_model_n']}/{row['model_count']} | "
            f"{row['two_sided_model_sign_test_p']:.4f} | "
            f"{row['holm_adjusted_model_p']:.4f} |"
        )
    agreement = summary["human_proxy_label_agreement"]
    lines.extend(
        [
            "",
            "## Reference Sensitivity",
            "",
            f"Reviewer A versus model-proxy readiness labels: exact agreement "
            f"{agreement['exact_agreement']:.3f}, Cohen's kappa "
            f"{agreement['cohen_kappa']:.3f} (n={agreement['n']}).",
            "",
            "## Boundary",
            "",
            summary["claim_gate"]["boundary"],
            "",
        ]
    )
    return "\n".join(lines)


def analyse_human_readiness_calibration(
    *,
    generations_path: Path,
    human_records_path: Path,
    human_manifest_path: Path,
    label_key_path: Path,
    proxy_hidden_labels_path: Path,
    output_dir: Path,
    seed: int = 20260730,
    bootstrap_iterations: int = 2000,
) -> dict[str, Any]:
    """Run corrected RQ5.2 inference against Reviewer A and proxy references."""
    output_dir.mkdir(parents=True, exist_ok=True)
    human_labels_path = output_dir / "reviewer_a_readiness_labels.jsonl"
    frozen, human_audit = freeze_independent_human_readiness_labels(
        human_records_path=human_records_path,
        human_manifest_path=human_manifest_path,
        label_key_path=label_key_path,
        output_path=human_labels_path,
    )
    human_resolved = {
        row["item_id"]: row["readiness_target"]
        for row in frozen
        if row["included_resolved"]
    }
    human_adequate = {
        row["item_id"]: row["readiness_target"]
        for row in frozen
        if row["included_adequate_only"]
    }
    proxy_all = {
        item_id: normalize_space(row.get("readiness_target"))
        for item_id, row in _index_unique(
            read_jsonl(proxy_hidden_labels_path),
            "item_id",
            "model-proxy hidden labels",
        ).items()
    }
    invalid_proxy = sorted(
        {
            label
            for label in proxy_all.values()
            if label not in READINESS_LABELS
        }
    )
    if invalid_proxy:
        raise R5DataError(f"invalid model-proxy readiness labels: {invalid_proxy}")
    proxy_matched = {
        item_id: proxy_all[item_id] for item_id in human_resolved
    }
    references = {
        HUMAN_RESOLVED: human_resolved,
        HUMAN_ADEQUATE: human_adequate,
        PROXY_MATCHED: proxy_matched,
    }

    generations = read_jsonl(generations_path)
    observations = [
        observation
        for reference, labels in references.items()
        for observation in readiness_observations(
            generations, labels, reference=reference
        )
    ]
    coverage, coverage_complete = _coverage(observations, references)
    condition_metrics = readiness_condition_summary(observations)
    inference = readiness_paired_inference(
        observations,
        seed=seed,
        iterations=bootstrap_iterations,
    )
    observations_path = write_jsonl(
        output_dir / "readiness_per_generation_metrics.jsonl",
        observations,
    )
    summary = {
        "version": VERSION,
        "analysis_scope": (
            "post-hoc corrective reanalysis frozen before Reviewer A effect inspection"
        ),
        "human_reference_audit": human_audit,
        "human_proxy_label_agreement": _label_agreement(
            human_resolved, proxy_matched
        ),
        "coverage": coverage,
        "condition_metrics": condition_metrics,
        "readiness_paired_inference": inference,
        "claim_gate": _claim_gate(
            inference,
            coverage_complete=coverage_complete,
            human_audit=human_audit,
        ),
    }
    summary_path = output_dir / "summary.json"
    write_json(summary_path, summary)
    markdown_path = output_dir / "results_tables.md"
    markdown_path.write_text(_results_markdown(summary), encoding="utf-8")
    manifest = artifact_manifest(
        {
            "generations": generations_path,
            "human_records": human_records_path,
            "human_manifest": human_manifest_path,
            "restricted_label_key": label_key_path,
            "model_proxy_hidden_labels": proxy_hidden_labels_path,
            "frozen_reviewer_a_readiness_labels": human_labels_path,
            "readiness_per_generation_metrics": observations_path,
            "summary": summary_path,
            "results_tables": markdown_path,
        },
        version=VERSION,
        seed=seed,
        bootstrap_iterations=bootstrap_iterations,
        generation_rows=len(generations),
        resolved_human_items=len(human_resolved),
        adequate_only_human_items=len(human_adequate),
        analysis_rows=len(observations),
        paired_inference_rows=len(inference),
    )
    write_json(output_dir / "manifest.json", manifest)
    return summary
