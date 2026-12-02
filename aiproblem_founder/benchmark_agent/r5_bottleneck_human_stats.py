"""Human-reference paired statistics for RQ5.3 bottleneck diagnosis."""
from __future__ import annotations

from collections import Counter, defaultdict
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
    PRIMARY_COMPARISONS,
    hierarchical_model_item_bootstrap_ci,
)


VERSION = "r5-rq53-human-bottleneck-analysis-v2"
BOTTLENECKS = (
    "data_or_simulator",
    "objective_or_benchmark",
    "search_space",
    "incumbent_bottleneck",
    "validation_path",
    "evidence_quality",
)
SUFFICIENCY_STATUSES = {"absent", "partial_or_weak", "sufficient"}
PAIR_METRICS = ("instance_f1", "jaccard", "exact_match", "hamming_accuracy")
HUMAN_PRIORITIZED = "human_prioritized"
HUMAN_STATUS_DERIVED = "human_status_derived"
PROXY_PRIORITIZED = "model_proxy_prioritized"
PROXY_STATUS_DERIVED = "model_proxy_status_derived"
PREDICTION_ALIASES = {
    "data": "data_or_simulator",
    "simulator_or_verifier": "data_or_simulator",
}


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


def _normalize_bottleneck_set(
    primary: Any, secondary: Any, *, source: str
) -> set[str]:
    values = [
        normalize_space(primary),
        *(normalize_space(value) for value in (secondary or [])),
    ]
    result = {value for value in values if value not in {"", "none"}}
    invalid = sorted(result - set(BOTTLENECKS))
    if invalid:
        raise R5DataError(f"{source}: invalid bottlenecks: {invalid}")
    return result


def _status_bottleneck_set(statuses: Any, *, source: str) -> set[str]:
    if not isinstance(statuses, dict) or set(statuses) != set(BOTTLENECKS):
        raise R5DataError(f"{source}: enabling-condition keys must be the frozen six")
    normalized = {
        key: normalize_space(value) for key, value in statuses.items()
    }
    invalid = {
        key: value
        for key, value in normalized.items()
        if value not in SUFFICIENCY_STATUSES
    }
    if invalid:
        raise R5DataError(f"{source}: unresolved or invalid sufficiency labels: {invalid}")
    return {
        key for key, value in normalized.items() if value != "sufficient"
    }


def freeze_independent_human_bottleneck_labels(
    *,
    human_records_path: Path,
    human_manifest_path: Path,
    label_key_path: Path,
    output_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Validate Reviewer A provenance and freeze item-addressable human references."""
    manifest = read_json(human_manifest_path)
    required_manifest = {
        "status": "complete",
        "assistance_mode": "unassisted",
        "independent_track": True,
    }
    mismatches = {
        key: {"expected": value, "actual": manifest.get(key)}
        for key, value in required_manifest.items()
        if manifest.get(key) != value
    }
    if mismatches:
        raise R5DataError(f"human review manifest is not independent and complete: {mismatches}")
    records_sha = sha256_file(human_records_path)
    if records_sha != normalize_space(manifest.get("records_sha256")):
        raise R5DataError("human records SHA256 does not match the review manifest")

    records = _index_unique(
        read_jsonl(human_records_path), "blind_item_id", "human records"
    )
    key_rows = _index_unique(
        read_jsonl(label_key_path), "blind_item_id", "restricted label key"
    )
    expected_count = int(manifest.get("record_count") or 0)
    if expected_count != len(records) or set(records) != set(key_rows):
        raise R5DataError(
            "human records, manifest count, and restricted label key do not align"
        )

    frozen: list[dict[str, Any]] = []
    excluded: list[dict[str, str]] = []
    mismatch_count = 0
    item_ids: set[str] = set()
    for blind_item_id in sorted(records):
        record = records[blind_item_id]
        key_row = key_rows[blind_item_id]
        item_id = normalize_space(key_row.get("item_id"))
        if not item_id or item_id in item_ids:
            raise R5DataError(f"restricted label key has missing or duplicate item_id: {item_id!r}")
        item_ids.add(item_id)
        annotation = record.get("label_annotation")
        if not isinstance(annotation, dict):
            raise R5DataError(f"{blind_item_id}: missing label_annotation")

        unresolved_reasons: list[str] = []
        if normalize_space(annotation.get("label_evidence_adequacy")) == "insufficient":
            unresolved_reasons.append("insufficient_label_evidence")
        if normalize_space(annotation.get("primary_bottleneck")) == "unresolved":
            unresolved_reasons.append("unresolved_primary_bottleneck")
        statuses = annotation.get("enabling_conditions")
        if not isinstance(statuses, dict) or any(
            normalize_space(statuses.get(label)) not in SUFFICIENCY_STATUSES
            for label in BOTTLENECKS
        ):
            unresolved_reasons.append("unresolved_enabling_condition")
        if unresolved_reasons:
            reason = ",".join(sorted(set(unresolved_reasons)))
            excluded.append(
                {
                    "blind_item_id": blind_item_id,
                    "item_id": item_id,
                    "reason": reason,
                }
            )
            frozen.append(
                {
                    "blind_item_id": blind_item_id,
                    "item_id": item_id,
                    "included": False,
                    "exclusion_reason": reason,
                    "reference_provenance": "independent_unassisted_reviewer_a",
                }
            )
            continue

        prioritized = _normalize_bottleneck_set(
            annotation.get("primary_bottleneck"),
            annotation.get("secondary_bottlenecks"),
            source=f"human record {blind_item_id}",
        )
        status_derived = _status_bottleneck_set(
            statuses, source=f"human record {blind_item_id}"
        )
        mismatch_count += int(prioritized != status_derived)
        frozen.append(
            {
                "blind_item_id": blind_item_id,
                "item_id": item_id,
                "included": True,
                "exclusion_reason": None,
                "prioritized_bottlenecks": sorted(prioritized),
                "status_derived_bottlenecks": sorted(status_derived),
                "enabling_condition_statuses": {
                    label: normalize_space(statuses[label]) for label in BOTTLENECKS
                },
                "reference_provenance": "independent_unassisted_reviewer_a",
            }
        )
    write_jsonl(output_path, frozen)
    audit = {
        "reviewer_code": normalize_space(manifest.get("reviewer_code")),
        "assistance_mode": manifest["assistance_mode"],
        "independent_track": manifest["independent_track"],
        "review_record_count": len(records),
        "included_item_count": sum(bool(row["included"]) for row in frozen),
        "excluded_item_count": len(excluded),
        "excluded_items": excluded,
        "prioritized_status_set_mismatch_count": mismatch_count,
    }
    return frozen, audit


def _proxy_references(path: Path) -> dict[str, dict[str, set[str]]]:
    result: dict[str, dict[str, set[str]]] = {}
    for item_id, row in _index_unique(
        read_jsonl(path), "item_id", "model-proxy hidden labels"
    ).items():
        prioritized = _normalize_bottleneck_set(
            row.get("primary_bottleneck"),
            row.get("secondary_bottlenecks"),
            source=f"model-proxy label {item_id}",
        )
        statuses = row.get("enabling_condition_statuses")
        result[item_id] = {
            "prioritized": prioritized,
            "status_derived": _status_bottleneck_set(
                statuses, source=f"model-proxy label {item_id}"
            ),
        }
    return result


def set_overlap_metrics(actual: set[str], predicted: set[str]) -> dict[str, float]:
    """Return paired multilabel metrics with an explicit empty-empty convention."""
    intersection = len(actual & predicted)
    union = len(actual | predicted)
    denominator = len(actual) + len(predicted)
    return {
        "instance_precision": (
            intersection / len(predicted)
            if predicted
            else float(not actual)
        ),
        "instance_recall": (
            intersection / len(actual)
            if actual
            else float(not predicted)
        ),
        "instance_f1": 2.0 * intersection / denominator if denominator else 1.0,
        "jaccard": intersection / union if union else 1.0,
        "exact_match": float(actual == predicted),
        "hamming_loss": len(actual ^ predicted) / len(BOTTLENECKS),
        "hamming_accuracy": 1.0 - len(actual ^ predicted) / len(BOTTLENECKS),
    }


def canonicalize_predicted_bottlenecks(
    values: Any,
) -> tuple[set[str], Counter[str]]:
    """Map only frozen, semantically exact legacy aliases to the six-label ontology."""
    predicted: set[str] = set()
    alias_counts: Counter[str] = Counter()
    for raw_value in values or []:
        raw = normalize_space(raw_value)
        if raw in {"", "none"}:
            continue
        canonical = PREDICTION_ALIASES.get(raw, raw)
        if canonical not in BOTTLENECKS:
            raise R5DataError(f"invalid predicted bottleneck: {raw!r}")
        predicted.add(canonical)
        if canonical != raw:
            alias_counts[f"{raw}->{canonical}"] += 1
    return predicted, alias_counts


def _aggregate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise R5DataError("cannot aggregate an empty bottleneck metric group")
    actual_sets = [set(row["actual_bottlenecks"]) for row in rows]
    predicted_sets = [set(row["predicted_bottlenecks"]) for row in rows]
    per_label: dict[str, dict[str, float | int]] = {}
    macro_f1: list[float] = []
    micro_tp = micro_fp = micro_fn = 0
    for label in BOTTLENECKS:
        tp = sum(label in actual and label in predicted for actual, predicted in zip(actual_sets, predicted_sets))
        fp = sum(label not in actual and label in predicted for actual, predicted in zip(actual_sets, predicted_sets))
        fn = sum(label in actual and label not in predicted for actual, predicted in zip(actual_sets, predicted_sets))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_label[label] = {
            "support": sum(label in actual for actual in actual_sets),
            "predicted_positive": sum(label in predicted for predicted in predicted_sets),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
        macro_f1.append(f1)
        micro_tp += tp
        micro_fp += fp
        micro_fn += fn
    micro_precision = micro_tp / (micro_tp + micro_fp) if micro_tp + micro_fp else 0.0
    micro_recall = micro_tp / (micro_tp + micro_fn) if micro_tp + micro_fn else 0.0
    micro_f1 = (
        2.0 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if micro_precision + micro_recall
        else 0.0
    )
    return {
        "n": len(rows),
        **{
            metric: mean(float(row[metric]) for row in rows)
            for metric in (
                "instance_precision",
                "instance_recall",
                "instance_f1",
                "jaccard",
                "exact_match",
                "hamming_loss",
                "hamming_accuracy",
            )
        },
        "macro_f1": mean(macro_f1),
        "micro_f1": micro_f1,
        "per_label": per_label,
    }


def _holm_adjust(rows: list[dict[str, Any]]) -> None:
    ordered = sorted(
        enumerate(rows),
        key=lambda pair: float(pair[1]["two_sided_model_sign_test_p"]),
    )
    running = 0.0
    total = len(ordered)
    for rank, (index, row) in enumerate(ordered):
        running = max(
            running,
            min(
                1.0,
                (total - rank) * float(row["two_sided_model_sign_test_p"]),
            ),
        )
        rows[index]["holm_adjusted_model_p"] = running


def _claim_gate(
    comparisons: list[dict[str, Any]],
    *,
    coverage_complete: bool,
    human_audit: dict[str, Any],
) -> dict[str, Any]:
    indexed = {
        (row["reference"], row["metric"], row["comparison"]): row
        for row in comparisons
    }
    checks: list[dict[str, Any]] = []

    def add_effect_check(
        reference: str,
        comparison: str,
        *,
        require_positive_ci: bool,
    ) -> None:
        row = indexed[(reference, "instance_f1", comparison)]
        passed = (
            row["mean"] > 0
            and row["positive_model_n"] >= 5
            and (not require_positive_ci or row["ci95_low"] > 0)
        )
        checks.append(
            {
                "check": f"{reference}:{comparison}",
                "passed": passed,
                "mean": row["mean"],
                "ci95_low": row["ci95_low"],
                "ci95_high": row["ci95_high"],
                "positive_model_n": row["positive_model_n"],
                "model_count": row["model_count"],
                "require_positive_ci": require_positive_ci,
            }
        )

    for comparison in ("E2_minus_E0", "E2_minus_E3"):
        add_effect_check(HUMAN_PRIORITIZED, comparison, require_positive_ci=True)
        add_effect_check(HUMAN_STATUS_DERIVED, comparison, require_positive_ci=True)
        add_effect_check(PROXY_PRIORITIZED, comparison, require_positive_ci=False)
    checks.extend(
        [
            {
                "check": "complete_paired_generation_matrix",
                "passed": coverage_complete,
            },
            {
                "check": "independent_unassisted_human_reference",
                "passed": (
                    human_audit["assistance_mode"] == "unassisted"
                    and human_audit["independent_track"] is True
                ),
            },
            {
                "check": "only_preexisting_unresolved_human_exclusions",
                "passed": all(
                    "unresolved" in row["reason"]
                    or "insufficient_label_evidence" in row["reason"]
                    for row in human_audit["excluded_items"]
                ),
                "excluded_item_count": human_audit["excluded_item_count"],
            },
        ]
    )
    passed = all(bool(row["passed"]) for row in checks)
    return {
        "claim": (
            "Task-relevant maturity evidence improves missing-enabling-condition "
            "diagnosis relative to question-only and matched cross-family evidence."
        ),
        "status": "SUPPORTED" if passed else "PARTIALLY_SUPPORTED",
        "all_gates_passed": passed,
        "checks": checks,
        "boundary": (
            "This is a relative diagnostic-improvement claim. It does not imply "
            "perfect bottleneck recovery or empirical method validity."
        ),
    }


def _results_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# RQ5.3 Human-Reference Bottleneck Diagnosis Results",
        "",
        f"- Analysis version: `{summary['version']}`",
        f"- Claim status: **{summary['claim_gate']['status']}**",
        f"- Independent human items: {summary['human_reference_audit']['included_item_count']} included, "
        f"{summary['human_reference_audit']['excluded_item_count']} excluded as unresolved.",
        "",
        "## Claim Gate",
        "",
        "| Check | Pass | Effect | 95% CI | Positive models |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summary["claim_gate"]["checks"]:
        effect = f"{row['mean']:.4f}" if "mean" in row else ""
        ci = (
            f"[{row['ci95_low']:.4f}, {row['ci95_high']:.4f}]"
            if "ci95_low" in row
            else ""
        )
        directions = (
            f"{row['positive_model_n']}/{row['model_count']}"
            if "positive_model_n" in row
            else ""
        )
        lines.append(
            f"| `{row['check']}` | {'yes' if row['passed'] else 'no'} | "
            f"{effect} | {ci} | {directions} |"
        )
    lines.extend(
        [
            "",
            "## Human Prioritized-Reference Contrasts",
            "",
            "| Metric | Comparison | Mean delta | Hierarchical 95% CI | Positive models | Exact sign P | Holm P |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    selected = [
        row
        for row in summary["cross_model_paired_comparisons"]
        if row["reference"] == HUMAN_PRIORITIZED
        and row["metric"] == "instance_f1"
    ]
    for row in sorted(selected, key=lambda value: value["comparison"]):
        lines.append(
            f"| instance-F1 | {row['comparison']} | {row['mean']:.4f} | "
            f"[{row['ci95_low']:.4f}, {row['ci95_high']:.4f}] | "
            f"{row['positive_model_n']}/{row['model_count']} | "
            f"{row['two_sided_model_sign_test_p']:.4f} | "
            f"{row.get('holm_adjusted_model_p', float('nan')):.4f} |"
        )

    e2_rows = [
        row
        for row in summary["model_condition_metrics"]
        if row["reference"] == HUMAN_PRIORITIZED and row["condition"] == "E2"
    ]
    lines.extend(
        [
            "",
            "## E2 Label-Level Performance",
            "",
            "Values are unweighted means across the six evaluated models.",
            "",
            "| Bottleneck | Precision | Recall | F1 |",
            "|---|---:|---:|---:|",
        ]
    )
    for label in BOTTLENECKS:
        lines.append(
            f"| {label} | "
            f"{mean(row['per_label'][label]['precision'] for row in e2_rows):.4f} | "
            f"{mean(row['per_label'][label]['recall'] for row in e2_rows):.4f} | "
            f"{mean(row['per_label'][label]['f1'] for row in e2_rows):.4f} |"
        )
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            summary["claim_gate"]["boundary"],
            "",
        ]
    )
    return "\n".join(lines)


def analyse_human_bottleneck_diagnosis(
    *,
    generations_path: Path,
    human_records_path: Path,
    human_manifest_path: Path,
    label_key_path: Path,
    proxy_hidden_labels_path: Path,
    output_dir: Path,
    seed: int = 20260730,
) -> dict[str, Any]:
    """Run the frozen RQ5.3 human-reference and proxy-sensitivity analysis."""
    output_dir.mkdir(parents=True, exist_ok=True)
    human_labels_path = output_dir / "human_bottleneck_labels.jsonl"
    human_rows, human_audit = freeze_independent_human_bottleneck_labels(
        human_records_path=human_records_path,
        human_manifest_path=human_manifest_path,
        label_key_path=label_key_path,
        output_path=human_labels_path,
    )
    included_human = {
        row["item_id"]: {
            "prioritized": set(row["prioritized_bottlenecks"]),
            "status_derived": set(row["status_derived_bottlenecks"]),
        }
        for row in human_rows
        if row["included"]
    }
    proxy = _proxy_references(proxy_hidden_labels_path)
    references = {
        HUMAN_PRIORITIZED: {
            item_id: value["prioritized"] for item_id, value in included_human.items()
        },
        HUMAN_STATUS_DERIVED: {
            item_id: value["status_derived"] for item_id, value in included_human.items()
        },
        PROXY_PRIORITIZED: {
            item_id: value["prioritized"] for item_id, value in proxy.items()
        },
        PROXY_STATUS_DERIVED: {
            item_id: value["status_derived"] for item_id, value in proxy.items()
        },
    }

    generations = read_jsonl(generations_path)
    generation_keys: set[tuple[str, str, str, int]] = set()
    per_generation: list[dict[str, Any]] = []
    prediction_alias_counts: Counter[str] = Counter()
    for generation in generations:
        item_id = normalize_space(generation.get("item_id"))
        model = normalize_space(generation.get("model"))
        condition = normalize_space(generation.get("condition")).upper()
        replicate = int(generation.get("replicate") or 1)
        key = (model, item_id, condition, replicate)
        if not all((item_id, model, condition)) or key in generation_keys:
            raise R5DataError(f"missing or duplicate generation cell: {key}")
        generation_keys.add(key)
        try:
            predicted, aliases = canonicalize_predicted_bottlenecks(
                generation.get("missing_enabling_conditions")
            )
        except R5DataError as exc:
            raise R5DataError(
                f"{normalize_space(generation.get('generation_id'))}: {exc}"
            ) from exc
        prediction_alias_counts.update(aliases)
        for reference, actual_by_item in references.items():
            if item_id not in actual_by_item:
                continue
            actual = actual_by_item[item_id]
            metrics = set_overlap_metrics(actual, predicted)
            per_generation.append(
                {
                    "generation_id": normalize_space(generation.get("generation_id")),
                    "reference": reference,
                    "item_id": item_id,
                    "model": model,
                    "condition": condition,
                    "replicate": replicate,
                    "actual_bottlenecks": sorted(actual),
                    "predicted_bottlenecks": sorted(predicted),
                    **metrics,
                }
            )

    expected_conditions = {"E0", "E1", "E2", "E3"}
    coverage_complete = True
    coverage_rows: list[dict[str, Any]] = []
    for reference, actual_by_item in references.items():
        grouped: dict[tuple[str, str, int], set[str]] = defaultdict(set)
        for row in per_generation:
            if row["reference"] == reference:
                grouped[(row["model"], row["item_id"], row["replicate"])].add(
                    row["condition"]
                )
        models = sorted({key[0] for key in grouped})
        expected_group_count = len(models) * len(actual_by_item)
        valid_groups = sum(conditions == expected_conditions for conditions in grouped.values())
        current_complete = (
            len(grouped) == expected_group_count and valid_groups == expected_group_count
        )
        coverage_complete = coverage_complete and current_complete
        coverage_rows.append(
            {
                "reference": reference,
                "item_count": len(actual_by_item),
                "model_count": len(models),
                "expected_model_item_groups": expected_group_count,
                "observed_model_item_groups": len(grouped),
                "complete_four_condition_groups": valid_groups,
                "complete": current_complete,
            }
        )
    if not coverage_complete:
        raise R5DataError("RQ5.3 human-reference generation matrix is incomplete")

    metrics_path = write_jsonl(
        output_dir / "per_generation_metrics.jsonl", per_generation
    )
    condition_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in per_generation:
        condition_groups[(row["reference"], row["model"], row["condition"])].append(row)
    model_condition_metrics = [
        {
            "reference": key[0],
            "model": key[1],
            "condition": key[2],
            **_aggregate_metrics(rows),
        }
        for key, rows in sorted(condition_groups.items())
    ]

    pair_rows: list[dict[str, Any]] = []
    by_cell: dict[
        tuple[str, str, str, int], dict[str, dict[str, Any]]
    ] = defaultdict(dict)
    for row in per_generation:
        by_cell[
            (row["reference"], row["model"], row["item_id"], row["replicate"])
        ][row["condition"]] = row
    for key, conditions in by_cell.items():
        for numerator, denominator in PRIMARY_COMPARISONS:
            if numerator not in conditions or denominator not in conditions:
                raise R5DataError(f"incomplete paired conditions for {key}")
            left, right = conditions[numerator], conditions[denominator]
            for metric in PAIR_METRICS:
                pair_rows.append(
                    {
                        "reference": key[0],
                        "model": key[1],
                        "item_id": key[2],
                        "replicate": key[3],
                        "comparison": f"{numerator}_minus_{denominator}",
                        "metric": metric,
                        "delta": float(left[metric]) - float(right[metric]),
                    }
                )
    deltas_path = write_jsonl(output_dir / "paired_deltas.jsonl", pair_rows)

    cross_groups: dict[
        tuple[str, str, str], dict[str, list[float]]
    ] = defaultdict(lambda: defaultdict(list))
    for row in pair_rows:
        cross_groups[(row["reference"], row["metric"], row["comparison"])][
            row["model"]
        ].append(float(row["delta"]))
    comparisons = [
        {
            "reference": key[0],
            "metric": key[1],
            "comparison": key[2],
            **hierarchical_model_item_bootstrap_ci(
                dict(model_values), seed=seed + index, iterations=2000
            ),
        }
        for index, (key, model_values) in enumerate(sorted(cross_groups.items()))
    ]
    instance_families: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in comparisons:
        if row["metric"] == "instance_f1":
            instance_families[row["reference"]].append(row)
    for rows in instance_families.values():
        _holm_adjust(rows)

    claim_gate = _claim_gate(
        comparisons,
        coverage_complete=coverage_complete,
        human_audit=human_audit,
    )
    summary = {
        "version": VERSION,
        "seed": seed,
        "generation_row_count": len(generations),
        "prediction_ontology": {
            "canonical_labels": list(BOTTLENECKS),
            "frozen_aliases": PREDICTION_ALIASES,
            "applied_alias_counts": dict(sorted(prediction_alias_counts.items())),
        },
        "human_reference_audit": human_audit,
        "coverage": coverage_rows,
        "model_condition_metrics": model_condition_metrics,
        "cross_model_paired_comparisons": comparisons,
        "claim_gate": claim_gate,
    }
    summary_path = write_json(output_dir / "summary.json", summary)
    results_path = output_dir / "results_tables.md"
    results_path.write_text(_results_markdown(summary), encoding="utf-8")
    manifest = artifact_manifest(
        {
            "generations": generations_path,
            "human_records": human_records_path,
            "human_review_manifest": human_manifest_path,
            "restricted_label_key": label_key_path,
            "model_proxy_hidden_labels": proxy_hidden_labels_path,
            "human_bottleneck_labels": human_labels_path,
            "per_generation_metrics": metrics_path,
            "paired_deltas": deltas_path,
            "summary": summary_path,
            "results_tables": results_path,
        },
        version=VERSION,
        analysis_seed=seed,
        primary_metric="instance_f1",
        primary_reference=HUMAN_PRIORITIZED,
        robustness_reference=HUMAN_STATUS_DERIVED,
        comparisons=[f"{left}_minus_{right}" for left, right in PRIMARY_COMPARISONS],
        prediction_alias_counts=dict(sorted(prediction_alias_counts.items())),
        claim_status=claim_gate["status"],
    )
    write_json(output_dir / "manifest.json", manifest)
    return summary
