"""Stage-aware RQ5.1/RQ5.4 analysis for the frozen Dataset B proposals."""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

from .r5_io import R5DataError, artifact_manifest, read_jsonl, write_json, write_jsonl
from .r5_schema import normalize_space
from .r5_stats import hierarchical_model_item_bootstrap_ci


VERSION = "r5-stage-aware-planning-v1"
CONDITIONS = ("E0", "E1", "E2", "E3")
CONTENT_COMPARISONS = (("E2", "E0"), ("E2", "E3"))
REFERENCE_STAGES = (
    "method_ready",
    "infrastructure_first",
    "insufficient_evidence",
)
INTERVENTIONS = (
    "ai_method",
    "data_building",
    "simulator_building",
    "benchmark_design",
    "problem_reformulation",
    "evidence_audit",
)


def _index_unique(
    rows: Iterable[dict[str, Any]], field: str, label: str
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = normalize_space(row.get(field))
        if not key or key in result:
            raise R5DataError(f"{label}: missing or duplicate {field}: {key!r}")
        result[key] = row
    return result


def _quantile(sorted_values: list[float], probability: float) -> float:
    if not sorted_values:
        raise R5DataError("cannot compute a quantile for an empty sample")
    index = min(
        len(sorted_values) - 1,
        max(0, math.ceil(probability * len(sorted_values)) - 1),
    )
    return sorted_values[index]


def _exact_sign_test(values: Iterable[float]) -> dict[str, float | int]:
    values = list(values)
    positive = sum(value > 0 for value in values)
    negative = sum(value < 0 for value in values)
    nonzero = positive + negative
    if not nonzero:
        return {
            "positive_n": 0,
            "negative_n": 0,
            "zero_n": len(values),
            "two_sided_sign_test_p": 1.0,
        }
    tail = min(positive, negative)
    probability = min(
        1.0,
        2.0
        * sum(math.comb(nonzero, index) for index in range(tail + 1))
        / (2**nonzero),
    )
    return {
        "positive_n": positive,
        "negative_n": negative,
        "zero_n": len(values) - nonzero,
        "two_sided_sign_test_p": probability,
    }


def _holm_adjust(rows: list[dict[str, Any]], source_field: str) -> None:
    ordered = sorted(
        enumerate(rows), key=lambda pair: float(pair[1][source_field])
    )
    running = 0.0
    total = len(ordered)
    for rank, (index, row) in enumerate(ordered):
        running = max(
            running,
            min(1.0, (total - rank) * float(row[source_field])),
        )
        rows[index]["holm_adjusted_model_p"] = running


def _validate_complete_rows(
    rows: list[dict[str, Any]],
    *,
    expected_item_count: int,
    expected_model_count: int,
) -> tuple[list[str], list[str]]:
    if not rows:
        raise R5DataError("stage-aware planning analysis has no scored generations")
    models = sorted({normalize_space(row.get("model")) for row in rows})
    items = sorted({normalize_space(row.get("item_id")) for row in rows})
    if "" in models or len(models) != expected_model_count:
        raise R5DataError(
            f"expected {expected_model_count} models, found {len(models)}"
        )
    if "" in items or len(items) != expected_item_count:
        raise R5DataError(
            f"expected {expected_item_count} items, found {len(items)}"
        )
    by_cell: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    for row in rows:
        condition = normalize_space(row.get("condition")).upper()
        intervention = normalize_space(row.get("intervention_type"))
        readiness = normalize_space(row.get("readiness_decision"))
        domain = normalize_space(row.get("broad_domain"))
        if condition not in CONDITIONS:
            raise R5DataError(f"invalid condition: {condition!r}")
        if intervention not in INTERVENTIONS:
            raise R5DataError(f"invalid intervention type: {intervention!r}")
        if readiness not in REFERENCE_STAGES:
            raise R5DataError(f"invalid readiness decision: {readiness!r}")
        if not domain:
            raise R5DataError(f"missing broad_domain for {row.get('item_id')}")
        key = (
            normalize_space(row.get("model")),
            normalize_space(row.get("item_id")),
            condition,
            int(row.get("replicate") or 1),
        )
        if key in by_cell:
            raise R5DataError(f"duplicate complete generation cell: {key}")
        by_cell[key] = row
    expected = {
        (model, item, condition, 1)
        for model in models
        for item in items
        for condition in CONDITIONS
    }
    if set(by_cell) != expected:
        missing = sorted(expected - set(by_cell))
        extra = sorted(set(by_cell) - expected)
        raise R5DataError(
            f"generation coverage mismatch: missing={missing[:3]}, extra={extra[:3]}"
        )
    return models, items


def _resolved_reference_labels(
    rows: list[dict[str, Any]], valid_items: set[str]
) -> dict[str, str]:
    labels: dict[str, str] = {}
    for row in rows:
        if not bool(row.get("included_resolved")):
            continue
        item_id = normalize_space(row.get("item_id"))
        target = normalize_space(row.get("readiness_target"))
        if item_id not in valid_items:
            raise R5DataError(f"reference label contains unknown item: {item_id}")
        if not item_id or item_id in labels or target not in REFERENCE_STAGES:
            raise R5DataError(
                f"invalid or duplicate resolved reference label: {item_id!r}, {target!r}"
            )
        labels[item_id] = target
    if not labels:
        raise R5DataError("no resolved Reviewer A labels were available")
    return labels


def _direct_ai_policy_alignment(reference_stage: str, intervention: str) -> float:
    """Score only the defensible direct-AI versus enabling-work policy boundary."""
    if reference_stage == "method_ready":
        return float(intervention == "ai_method")
    return float(intervention != "ai_method")


def _internal_ai_decision_consistency(readiness: str, intervention: str) -> float:
    return float((readiness == "method_ready") == (intervention == "ai_method"))


def _intervention_distributions(
    rows: list[dict[str, Any]], labels: dict[str, str]
) -> dict[str, list[dict[str, Any]]]:
    overall: dict[str, Counter[str]] = defaultdict(Counter)
    by_stage: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for row in rows:
        condition = normalize_space(row.get("condition")).upper()
        intervention = normalize_space(row.get("intervention_type"))
        overall[condition][intervention] += 1
        item_id = normalize_space(row.get("item_id"))
        if item_id in labels:
            by_stage[(condition, labels[item_id])][intervention] += 1

    def flatten(
        groups: dict[Any, Counter[str]], *, staged: bool
    ) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for key, counts in sorted(groups.items()):
            total = sum(counts.values())
            for intervention in INTERVENTIONS:
                row: dict[str, Any] = {
                    "condition": key[0] if staged else key,
                    "intervention_type": intervention,
                    "count": counts[intervention],
                    "rate": counts[intervention] / total,
                    "denominator": total,
                }
                if staged:
                    row["reference_stage"] = key[1]
                result.append(row)
        return result

    return {
        "all_72_items": flatten(overall, staged=False),
        "reviewer_a_resolved_by_stage": flatten(by_stage, staged=True),
    }


def _paired_rows(
    rows: list[dict[str, Any]], labels: dict[str, str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str, int], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        key = (
            normalize_space(row.get("model")),
            normalize_space(row.get("item_id")),
            int(row.get("replicate") or 1),
        )
        grouped[key][normalize_space(row.get("condition")).upper()] = row
    all_pairs: list[dict[str, Any]] = []
    resolved_pairs: list[dict[str, Any]] = []
    for (model, item_id, replicate), conditions in sorted(grouped.items()):
        for numerator, denominator in CONTENT_COMPARISONS:
            if numerator not in conditions or denominator not in conditions:
                raise R5DataError(
                    f"missing paired condition for {(model, item_id, replicate)}"
                )
            left = conditions[numerator]
            right = conditions[denominator]
            base = {
                "dataset_name": normalize_space(left.get("dataset_name")),
                "model": model,
                "item_id": item_id,
                "broad_domain": normalize_space(left.get("broad_domain")),
                "replicate": replicate,
                "comparison": f"{numerator}_minus_{denominator}",
                "numerator_condition": numerator,
                "denominator_condition": denominator,
                "numerator_readiness": normalize_space(
                    left.get("readiness_decision")
                ),
                "denominator_readiness": normalize_space(
                    right.get("readiness_decision")
                ),
                "numerator_intervention": normalize_space(
                    left.get("intervention_type")
                ),
                "denominator_intervention": normalize_space(
                    right.get("intervention_type")
                ),
                "executability_delta": float(left["executability_score"])
                - float(right["executability_score"]),
                "unsupported_dependency_delta": float(
                    right["unsupported_dependency_rate"]
                )
                - float(left["unsupported_dependency_rate"]),
            }
            all_pairs.append(base)
            if item_id not in labels:
                continue
            reference = labels[item_id]
            left_alignment = _direct_ai_policy_alignment(
                reference, base["numerator_intervention"]
            )
            right_alignment = _direct_ai_policy_alignment(
                reference, base["denominator_intervention"]
            )
            resolved_pairs.append(
                {
                    **base,
                    "reference_stage": reference,
                    "numerator_readiness_correct": float(
                        base["numerator_readiness"] == reference
                    ),
                    "denominator_readiness_correct": float(
                        base["denominator_readiness"] == reference
                    ),
                    "readiness_correct_delta": float(
                        base["numerator_readiness"] == reference
                    )
                    - float(base["denominator_readiness"] == reference),
                    "numerator_direct_ai_policy_alignment": left_alignment,
                    "denominator_direct_ai_policy_alignment": right_alignment,
                    "direct_ai_policy_alignment_delta": left_alignment
                    - right_alignment,
                    "numerator_internal_ai_decision_consistency": (
                        _internal_ai_decision_consistency(
                            base["numerator_readiness"],
                            base["numerator_intervention"],
                        )
                    ),
                    "denominator_internal_ai_decision_consistency": (
                        _internal_ai_decision_consistency(
                            base["denominator_readiness"],
                            base["denominator_intervention"],
                        )
                    ),
                }
            )
    return all_pairs, resolved_pairs


def _hierarchical_effect(
    rows: list[dict[str, Any]], metric: str, *, seed: int, iterations: int
) -> dict[str, Any]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[row["model"]].append(float(row[metric]))
    return hierarchical_model_item_bootstrap_ci(
        dict(grouped), seed=seed, iterations=iterations
    )


def _stage_inference(
    rows: list[dict[str, Any]], *, seed: int, iterations: int
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    metrics = (
        "readiness_correct_delta",
        "direct_ai_policy_alignment_delta",
        "executability_delta",
        "unsupported_dependency_delta",
    )
    for comparison_index, comparison in enumerate(
        f"{left}_minus_{right}" for left, right in CONTENT_COMPARISONS
    ):
        comparison_rows = [row for row in rows if row["comparison"] == comparison]
        for metric_index, metric in enumerate(metrics):
            metric_rows = comparison_rows
            result = {
                "comparison": comparison,
                "reference_stage": "all_resolved",
                "metric": metric,
                **_hierarchical_effect(
                    metric_rows,
                    metric,
                    seed=seed + 1000 * comparison_index + 100 * metric_index,
                    iterations=iterations,
                ),
            }
            results.append(result)
        for stage_index, stage in enumerate(REFERENCE_STAGES):
            stage_rows = [
                row for row in comparison_rows if row["reference_stage"] == stage
            ]
            results.append(
                {
                    "comparison": comparison,
                    "reference_stage": stage,
                    "metric": "executability_delta",
                    **_hierarchical_effect(
                        stage_rows,
                        "executability_delta",
                        seed=seed
                        + 1000 * comparison_index
                        + 500
                        + stage_index,
                        iterations=iterations,
                    ),
                }
            )
    primary = [
        row
        for row in results
        if row["reference_stage"] == "all_resolved"
        and row["metric"]
        in {"readiness_correct_delta", "direct_ai_policy_alignment_delta"}
    ]
    for metric in {row["metric"] for row in primary}:
        family = [row for row in primary if row["metric"] == metric]
        for row in family:
            row["raw_model_sign_p"] = row["two_sided_model_sign_test_p"]
        _holm_adjust(family, "raw_model_sign_p")
    return results


def _transition_summary(
    rows: list[dict[str, Any]], field: str
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for comparison in sorted({row["comparison"] for row in rows}):
        comparison_rows = [row for row in rows if row["comparison"] == comparison]
        numerator_field = f"numerator_{field}"
        denominator_field = f"denominator_{field}"
        for stage in ("all_resolved", *REFERENCE_STAGES):
            stage_rows = (
                comparison_rows
                if stage == "all_resolved"
                else [
                    row
                    for row in comparison_rows
                    if row["reference_stage"] == stage
                ]
            )
            counts = Counter(
                (row[denominator_field], row[numerator_field]) for row in stage_rows
            )
            for (source, target), count in sorted(counts.items()):
                result.append(
                    {
                        "comparison": comparison,
                        "reference_stage": stage,
                        "transition_field": field,
                        "from": source,
                        "to": target,
                        "count": count,
                        "rate": count / len(stage_rows),
                        "denominator": len(stage_rows),
                    }
                )
    return result


def _domain_balanced_bootstrap(
    rows: list[dict[str, Any]], *, seed: int, iterations: int
) -> dict[str, Any]:
    nested: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        nested[row["broad_domain"]][row["model"]].append(
            float(row["executability_delta"])
        )
    if not nested or any(not models for models in nested.values()):
        raise R5DataError("domain-balanced bootstrap requires non-empty domains")
    domain_effects = {
        domain: mean(mean(values) for values in models.values())
        for domain, models in nested.items()
    }
    estimate = mean(domain_effects.values())
    rng = random.Random(seed)
    domains = sorted(nested)
    draws: list[float] = []
    for _ in range(iterations):
        sampled_domain_effects: list[float] = []
        for domain in (rng.choice(domains) for _ in domains):
            models = sorted(nested[domain])
            sampled_model_effects: list[float] = []
            for model in (rng.choice(models) for _ in models):
                values = nested[domain][model]
                sampled_model_effects.append(
                    mean(rng.choice(values) for _ in range(len(values)))
                )
            sampled_domain_effects.append(mean(sampled_model_effects))
        draws.append(mean(sampled_domain_effects))
    draws.sort()
    return {
        "domain_count": len(domains),
        "pair_count": len(rows),
        "mean": estimate,
        "ci95_low": _quantile(draws, 0.025),
        "ci95_high": _quantile(draws, 0.975),
        "per_domain_effects": domain_effects,
        **_exact_sign_test(domain_effects.values()),
    }


def _generalization_analysis(
    rows: list[dict[str, Any]], *, seed: int, iterations: int
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for comparison_index, comparison in enumerate(
        f"{left}_minus_{right}" for left, right in CONTENT_COMPARISONS
    ):
        current = [row for row in rows if row["comparison"] == comparison]
        overall = _hierarchical_effect(
            current,
            "executability_delta",
            seed=seed + 10000 * comparison_index,
            iterations=iterations,
        )
        models = sorted({row["model"] for row in current})
        domains = sorted({row["broad_domain"] for row in current})
        per_model = {
            model: mean(
                float(row["executability_delta"])
                for row in current
                if row["model"] == model
            )
            for model in models
        }
        per_domain = {
            domain: mean(
                float(row["executability_delta"])
                for row in current
                if row["broad_domain"] == domain
            )
            for domain in domains
        }
        model_domain_effects = {
            f"{model} | {domain}": mean(
                float(row["executability_delta"])
                for row in current
                if row["model"] == model and row["broad_domain"] == domain
            )
            for model in models
            for domain in domains
            if any(
                row["model"] == model and row["broad_domain"] == domain
                for row in current
            )
        }
        leave_one_model_out = {
            omitted: _hierarchical_effect(
                [row for row in current if row["model"] != omitted],
                "executability_delta",
                seed=seed + 11000 * comparison_index + index,
                iterations=iterations,
            )
            for index, omitted in enumerate(models)
        }
        leave_one_domain_out = {
            omitted: _hierarchical_effect(
                [row for row in current if row["broad_domain"] != omitted],
                "executability_delta",
                seed=seed + 12000 * comparison_index + index,
                iterations=iterations,
            )
            for index, omitted in enumerate(domains)
        }
        results.append(
            {
                "comparison": comparison,
                "overall_hierarchical": overall,
                "domain_balanced": _domain_balanced_bootstrap(
                    current,
                    seed=seed + 13000 * comparison_index,
                    iterations=iterations,
                ),
                "per_model_effects": per_model,
                "per_domain_effects": per_domain,
                "model_direction_counts": _exact_sign_test(per_model.values()),
                "domain_direction_counts": _exact_sign_test(per_domain.values()),
                "model_domain_direction_counts": _exact_sign_test(
                    model_domain_effects.values()
                ),
                "leave_one_model_out": leave_one_model_out,
                "leave_one_domain_out": leave_one_domain_out,
            }
        )
    for row in results:
        row["raw_model_sign_p"] = row["overall_hierarchical"][
            "two_sided_model_sign_test_p"
        ]
    _holm_adjust(results, "raw_model_sign_p")
    return results


def _results_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# RQ5.1/RQ5.4 Stage-aware Planning Analysis",
        "",
        f"Version: `{summary['version']}`",
        "",
        "## Scope",
        "",
        f"- Frozen items: {summary['coverage']['all_item_count']}",
        f"- Reviewer A resolved items: {summary['coverage']['resolved_item_count']}",
        f"- Evaluated models: {summary['coverage']['model_count']}",
        f"- Complete scored generations: {summary['coverage']['complete_generation_count']}",
        "",
        "## Stage-linked paired effects",
        "",
        "| Comparison | Reference stage | Metric | Mean delta | 95% CI | Positive models |",
        "|---|---|---|---:|---:|---:|",
    ]
    for row in summary["stage_linked_inference"]:
        lines.append(
            f"| {row['comparison']} | {row['reference_stage']} | {row['metric']} | "
            f"{row['mean']:+.4f} | [{row['ci95_low']:+.4f}, {row['ci95_high']:+.4f}] | "
            f"{row['positive_model_n']}/{row['model_count']} |"
        )
    lines.extend(
        [
            "",
            "## Cross-model and cross-domain robustness",
            "",
            "| Comparison | Hierarchical effect | Domain-balanced effect | Positive models | Positive domains | Positive model-domain cells | Holm model-sign p |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summary["generalization"]:
        overall = row["overall_hierarchical"]
        balanced = row["domain_balanced"]
        model_sign = row["model_direction_counts"]
        domain_sign = row["domain_direction_counts"]
        cell_sign = row["model_domain_direction_counts"]
        lines.append(
            f"| {row['comparison']} | {overall['mean']:+.4f} "
            f"[{overall['ci95_low']:+.4f}, {overall['ci95_high']:+.4f}] | "
            f"{balanced['mean']:+.4f} [{balanced['ci95_low']:+.4f}, "
            f"{balanced['ci95_high']:+.4f}] | "
            f"{model_sign['positive_n']}/{overall['model_count']} | "
            f"{domain_sign['positive_n']}/{balanced['domain_count']} | "
            f"{cell_sign['positive_n']}/{cell_sign['positive_n'] + cell_sign['negative_n'] + cell_sign['zero_n']} | "
            f"{row['holm_adjusted_model_p']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Claim boundary",
            "",
            summary["claim_boundary"],
            "",
        ]
    )
    return "\n".join(lines)


def analyse_stage_aware_planning(
    *,
    complete_scores_path: Path,
    reviewer_a_labels_path: Path,
    output_dir: Path,
    expected_item_count: int = 72,
    expected_model_count: int = 6,
    seed: int = 20260808,
    bootstrap_iterations: int = 20_000,
) -> dict[str, Any]:
    """Analyse stage choice, intervention transitions, and planning robustness."""
    if bootstrap_iterations < 100:
        raise R5DataError("bootstrap_iterations must be at least 100")
    complete = read_jsonl(complete_scores_path)
    models, items = _validate_complete_rows(
        complete,
        expected_item_count=expected_item_count,
        expected_model_count=expected_model_count,
    )
    labels = _resolved_reference_labels(
        read_jsonl(reviewer_a_labels_path), set(items)
    )
    distributions = _intervention_distributions(complete, labels)
    all_pairs, resolved_pairs = _paired_rows(complete, labels)
    intervention_transitions = _transition_summary(
        resolved_pairs, "intervention"
    )
    readiness_transitions = _transition_summary(resolved_pairs, "readiness")
    stage_inference = _stage_inference(
        resolved_pairs, seed=seed, iterations=bootstrap_iterations
    )
    generalization = _generalization_analysis(
        all_pairs, seed=seed + 100_000, iterations=bootstrap_iterations
    )
    internal_consistency = {
        condition: mean(
            _internal_ai_decision_consistency(
                normalize_space(row.get("readiness_decision")),
                normalize_space(row.get("intervention_type")),
            )
            for row in complete
            if normalize_space(row.get("condition")).upper() == condition
        )
        for condition in CONDITIONS
    }
    summary = {
        "version": VERSION,
        "estimand": (
            "total effect of task-relevant maturity evidence on stage-aware "
            "scientific intervention planning"
        ),
        "coverage": {
            "all_item_count": len(items),
            "resolved_item_count": len(labels),
            "excluded_unresolved_item_count": len(items) - len(labels),
            "model_count": len(models),
            "complete_generation_count": len(complete),
            "all_content_pair_count": len(all_pairs),
            "resolved_content_pair_count": len(resolved_pairs),
            "reference_stage_counts": dict(Counter(labels.values())),
        },
        "intervention_distribution": distributions,
        "internal_ai_decision_consistency_by_condition": internal_consistency,
        "stage_linked_inference": stage_inference,
        "generalization": generalization,
        "claim_boundary": (
            "This analysis evaluates whether maturity evidence improves selection and "
            "executability of stage-appropriate scientific interventions. It does not "
            "claim that every problem should receive an AI method, that generated methods "
            "work in execution, or that they are novel or competitive with field SOTA."
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    all_pairs_path = write_jsonl(
        output_dir / "all_content_pairs.jsonl", all_pairs
    )
    resolved_pairs_path = write_jsonl(
        output_dir / "reviewer_a_resolved_pair_metrics.jsonl", resolved_pairs
    )
    distributions_path = write_jsonl(
        output_dir / "intervention_distribution.jsonl",
        [
            {"scope": scope, **row}
            for scope, rows in distributions.items()
            for row in rows
        ],
    )
    transitions_path = write_jsonl(
        output_dir / "stage_and_intervention_transitions.jsonl",
        [*intervention_transitions, *readiness_transitions],
    )
    stage_inference_path = write_jsonl(
        output_dir / "stage_linked_inference.jsonl", stage_inference
    )
    generalization_path = write_jsonl(
        output_dir / "generalization_robustness.jsonl", generalization
    )
    summary_path = output_dir / "summary.json"
    write_json(summary_path, summary)
    results_path = output_dir / "results_tables.md"
    results_path.write_text(_results_markdown(summary), encoding="utf-8")
    manifest = artifact_manifest(
        {
            "complete_scores": complete_scores_path,
            "reviewer_a_labels": reviewer_a_labels_path,
            "all_content_pairs": all_pairs_path,
            "reviewer_a_resolved_pair_metrics": resolved_pairs_path,
            "intervention_distribution": distributions_path,
            "stage_and_intervention_transitions": transitions_path,
            "stage_linked_inference": stage_inference_path,
            "generalization_robustness": generalization_path,
            "summary": summary_path,
            "results_tables": results_path,
        },
        version=VERSION,
        seed=seed,
        bootstrap_iterations=bootstrap_iterations,
        expected_item_count=expected_item_count,
        expected_model_count=expected_model_count,
        complete_generation_count=len(complete),
        resolved_item_count=len(labels),
    )
    write_json(output_dir / "manifest.json", manifest)
    return summary
