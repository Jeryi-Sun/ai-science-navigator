"""Paired, denominator-safe summaries for the redesigned R5 benchmark."""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

from .r5_io import R5DataError, artifact_manifest, read_jsonl, write_json, write_jsonl
from .r5_schema import normalize_space


PRIMARY_COMPARISONS = (("E2", "E0"), ("E2", "E1"), ("E2", "E3"))
READINESS_LABELS = (
    "method_ready",
    "infrastructure_first",
    "insufficient_evidence",
)
READINESS_CORE_COMPARISONS = (("E2", "E0"), ("E2", "E3"))
READINESS_SECONDARY_COMPARISONS = (("E2", "E1"),)
READINESS_METRICS = (
    "readiness_accuracy",
    "readiness_balanced_accuracy",
    "readiness_macro_f1",
    "top_label_confidence_brier",
    "top_label_confidence_ece_5bin",
    "top_label_confidence_ece_10bin",
)
READINESS_LOSS_METRICS = {
    "top_label_confidence_brier",
    "top_label_confidence_ece_5bin",
    "top_label_confidence_ece_10bin",
}


def bootstrap_mean_ci(values: list[float], *, seed: int, iterations: int = 2000) -> dict[str, float | int]:
    if not values:
        raise R5DataError("cannot bootstrap an empty sample")
    rng = random.Random(seed)
    draws = sorted(
        mean(rng.choice(values) for _ in range(len(values)))
        for _ in range(iterations)
    )
    lower = draws[max(0, math.floor(0.025 * iterations))]
    upper = draws[min(iterations - 1, math.ceil(0.975 * iterations) - 1)]
    return {"n": len(values), "mean": mean(values), "ci95_low": lower, "ci95_high": upper}


def hierarchical_model_item_bootstrap_ci(
    model_values: dict[str, list[float]],
    *,
    seed: int,
    iterations: int = 2000,
) -> dict[str, Any]:
    """Bootstrap models first and paired items second for cross-model inference."""
    if not model_values or any(not values for values in model_values.values()):
        raise R5DataError("hierarchical bootstrap requires non-empty model groups")
    models = sorted(model_values)
    effects = {model: mean(model_values[model]) for model in models}
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(iterations):
        sampled_models = [rng.choice(models) for _ in models]
        sampled_effects = []
        for model in sampled_models:
            values = model_values[model]
            sampled_effects.append(
                mean(rng.choice(values) for _ in range(len(values)))
            )
        draws.append(mean(sampled_effects))
    draws.sort()
    lower = draws[max(0, math.floor(0.025 * iterations))]
    upper = draws[min(iterations - 1, math.ceil(0.975 * iterations) - 1)]
    model_effects = [effects[model] for model in models]
    sign = _exact_sign_test(model_effects)
    return {
        "model_count": len(models),
        "pair_count": sum(len(values) for values in model_values.values()),
        "mean": mean(model_effects),
        "ci95_low": lower,
        "ci95_high": upper,
        "model_effect_sd": pstdev(model_effects),
        "per_model_effects": effects,
        "positive_model_n": sign["positive_n"],
        "negative_model_n": sign["negative_n"],
        "zero_model_n": sign["zero_n"],
        "positive_model_fraction_nonzero": sign["positive_fraction_nonzero"],
        "two_sided_model_sign_test_p": sign["two_sided_sign_test_p"],
    }


def _macro_f1(
    actual: list[str],
    predicted: list[str],
    *,
    labels: tuple[str, ...] | list[str] | None = None,
) -> float:
    labels = list(labels) if labels is not None else sorted(set(actual) | set(predicted))
    if not labels:
        return 0.0
    values = []
    for label in labels:
        tp = sum(a == label and p == label for a, p in zip(actual, predicted))
        fp = sum(a != label and p == label for a, p in zip(actual, predicted))
        fn = sum(a == label and p != label for a, p in zip(actual, predicted))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        values.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return mean(values)


def _balanced_accuracy(
    actual: list[str],
    predicted: list[str],
    *,
    labels: tuple[str, ...] | list[str],
) -> float:
    recalls = []
    for label in labels:
        support = sum(value == label for value in actual)
        if support:
            recalls.append(
                sum(
                    a == label and p == label
                    for a, p in zip(actual, predicted)
                )
                / support
            )
    if not recalls:
        raise R5DataError("balanced accuracy requires at least one supported class")
    return mean(recalls)


def _expected_calibration_error(
    probabilities: list[float], outcomes: list[float], *, bins: int = 10
) -> float:
    if len(probabilities) != len(outcomes) or not probabilities:
        raise R5DataError("ECE requires aligned non-empty probabilities and outcomes")
    if bins <= 0:
        raise R5DataError("ECE bins must be positive")
    total = len(probabilities)
    error = 0.0
    for index in range(bins):
        lower = index / bins
        upper = (index + 1) / bins
        members = [
            position
            for position, probability in enumerate(probabilities)
            if lower <= probability < upper
            or (index == bins - 1 and probability == 1.0)
        ]
        if not members:
            continue
        confidence = mean(probabilities[position] for position in members)
        accuracy = mean(outcomes[position] for position in members)
        error += len(members) / total * abs(confidence - accuracy)
    return error


def _readiness_vectors(
    rows: list[dict[str, Any]],
) -> tuple[list[str], list[str], list[float], list[float]]:
    if not rows:
        raise R5DataError("readiness metrics require a non-empty sample")
    actual = [normalize_space(row.get("actual_readiness")) for row in rows]
    predicted = [normalize_space(row.get("predicted_readiness")) for row in rows]
    invalid_actual = sorted(set(actual) - set(READINESS_LABELS))
    invalid_predicted = sorted(set(predicted) - set(READINESS_LABELS))
    if invalid_actual or invalid_predicted:
        raise R5DataError(
            "invalid readiness labels: "
            f"actual={invalid_actual}, predicted={invalid_predicted}"
        )
    confidence = [float(row.get("top_label_confidence")) for row in rows]
    if any(not 0.0 <= value <= 1.0 for value in confidence):
        raise R5DataError("top-label confidence must be within [0, 1]")
    correct = [float(a == p) for a, p in zip(actual, predicted)]
    return actual, predicted, confidence, correct


def _readiness_metric(rows: list[dict[str, Any]], metric: str) -> float:
    actual, predicted, confidence, correct = _readiness_vectors(rows)
    if metric == "readiness_accuracy":
        return mean(correct)
    if metric == "readiness_balanced_accuracy":
        return _balanced_accuracy(actual, predicted, labels=READINESS_LABELS)
    if metric == "readiness_macro_f1":
        return _macro_f1(actual, predicted, labels=READINESS_LABELS)
    if metric == "top_label_confidence_brier":
        return mean(
            (probability - outcome) ** 2
            for probability, outcome in zip(confidence, correct)
        )
    if metric == "top_label_confidence_ece_5bin":
        return _expected_calibration_error(confidence, correct, bins=5)
    if metric == "top_label_confidence_ece_10bin":
        return _expected_calibration_error(confidence, correct, bins=10)
    raise R5DataError(f"unsupported readiness metric: {metric}")


def readiness_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Compute valid three-class discrimination and top-label calibration metrics."""
    return {
        metric: _readiness_metric(rows, metric)
        for metric in READINESS_METRICS
    }


def readiness_observations(
    generations: list[dict[str, Any]],
    readiness_by_item: dict[str, str],
    *,
    reference: str,
) -> list[dict[str, Any]]:
    """Bind predictions to an item-addressable readiness reference."""
    observations: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str, int]] = set()
    for row in generations:
        item_id = normalize_space(row.get("item_id"))
        if item_id not in readiness_by_item:
            continue
        predicted = normalize_space(row.get("readiness_decision"))
        actual = normalize_space(readiness_by_item[item_id])
        confidence = float(row.get("confidence"))
        dataset_name = normalize_space(row.get("dataset_name")) or "dataset_b"
        model = normalize_space(row.get("model"))
        condition = normalize_space(row.get("condition")).upper()
        replicate = int(row.get("replicate") or 1)
        key = (reference, model, item_id, condition, replicate)
        if not all((model, item_id, condition)) or key in seen:
            raise R5DataError(f"missing or duplicate readiness generation cell: {key}")
        seen.add(key)
        observations.append(
            {
                "generation_id": normalize_space(row.get("generation_id")),
                "reference": reference,
                "dataset_name": dataset_name,
                "model": model,
                "item_id": item_id,
                "condition": condition,
                "replicate": replicate,
                "actual_readiness": actual,
                "predicted_readiness": predicted,
                "top_label_confidence": confidence,
                "top_label_correct": float(actual == predicted),
                "top_label_squared_error": (confidence - float(actual == predicted)) ** 2,
            }
        )
    return observations


def readiness_condition_summary(
    observations: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in observations:
        groups[
            (
                row["reference"],
                row["dataset_name"],
                row["model"],
                row["condition"],
            )
        ].append(row)
    return [
        {
            "reference": key[0],
            "dataset_name": key[1],
            "model": key[2],
            "condition": key[3],
            "n": len(rows),
            **readiness_metrics(rows),
        }
        for key, rows in sorted(groups.items())
    ]


def _readiness_metric_effect(
    left: list[dict[str, Any]],
    right: list[dict[str, Any]],
    metric: str,
) -> float:
    left_value = _readiness_metric(left, metric)
    right_value = _readiness_metric(right, metric)
    if metric in READINESS_LOSS_METRICS:
        return right_value - left_value
    return left_value - right_value


def hierarchical_paired_readiness_bootstrap_ci(
    model_pairs: dict[
        str, list[tuple[dict[str, Any], dict[str, Any]]]
    ],
    *,
    metric: str,
    seed: int,
    iterations: int = 2000,
) -> dict[str, Any]:
    """Resample model and paired-item units while recomputing nonlinear metrics."""
    if metric not in READINESS_METRICS:
        raise R5DataError(f"unsupported readiness metric: {metric}")
    if not model_pairs or any(not pairs for pairs in model_pairs.values()):
        raise R5DataError("paired readiness bootstrap requires non-empty model groups")
    models = sorted(model_pairs)

    def effect(pairs: list[tuple[dict[str, Any], dict[str, Any]]]) -> float:
        return _readiness_metric_effect(
            [pair[0] for pair in pairs],
            [pair[1] for pair in pairs],
            metric,
        )

    effects = {model: effect(model_pairs[model]) for model in models}
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(iterations):
        sampled_models = [rng.choice(models) for _ in models]
        sampled_effects = []
        for model in sampled_models:
            pairs = model_pairs[model]
            sampled_pairs = [rng.choice(pairs) for _ in range(len(pairs))]
            sampled_effects.append(effect(sampled_pairs))
        draws.append(mean(sampled_effects))
    draws.sort()
    lower = draws[max(0, math.floor(0.025 * iterations))]
    upper = draws[min(iterations - 1, math.ceil(0.975 * iterations) - 1)]
    model_effects = [effects[model] for model in models]
    sign = _exact_sign_test(model_effects)
    return {
        "model_count": len(models),
        "pair_count": sum(len(pairs) for pairs in model_pairs.values()),
        "mean": mean(model_effects),
        "ci95_low": lower,
        "ci95_high": upper,
        "model_effect_sd": pstdev(model_effects),
        "per_model_effects": effects,
        "positive_model_n": sign["positive_n"],
        "negative_model_n": sign["negative_n"],
        "zero_model_n": sign["zero_n"],
        "positive_model_fraction_nonzero": sign["positive_fraction_nonzero"],
        "two_sided_model_sign_test_p": sign["two_sided_sign_test_p"],
    }


def readiness_paired_inference(
    observations: list[dict[str, Any]],
    *,
    seed: int,
    iterations: int = 2000,
) -> list[dict[str, Any]]:
    """Estimate the two content contrasts plus the secondary format control."""
    grouped: dict[
        tuple[str, str, str, str, int], dict[str, dict[str, Any]]
    ] = defaultdict(dict)
    for row in observations:
        key = (
            row["reference"],
            row["dataset_name"],
            row["model"],
            row["item_id"],
            row["replicate"],
        )
        grouped[key][row["condition"]] = row

    results: list[dict[str, Any]] = []
    comparisons = [
        *((left, right, "primary_content") for left, right in READINESS_CORE_COMPARISONS),
        *((left, right, "secondary_format_control") for left, right in READINESS_SECONDARY_COMPARISONS),
    ]
    references = sorted({row["reference"] for row in observations})
    datasets = sorted({row["dataset_name"] for row in observations})
    for reference in references:
        for dataset_name in datasets:
            for comparison_index, (numerator, denominator, role) in enumerate(comparisons):
                model_pairs: dict[
                    str, list[tuple[dict[str, Any], dict[str, Any]]]
                ] = defaultdict(list)
                for key, conditions in grouped.items():
                    if key[0] != reference or key[1] != dataset_name:
                        continue
                    if numerator in conditions and denominator in conditions:
                        model_pairs[key[2]].append(
                            (conditions[numerator], conditions[denominator])
                        )
                if not model_pairs:
                    continue
                for metric_index, metric in enumerate(READINESS_METRICS):
                    results.append(
                        {
                            "reference": reference,
                            "dataset_name": dataset_name,
                            "comparison": f"{numerator}_minus_{denominator}",
                            "comparison_role": role,
                            "metric": metric,
                            "positive_effect_means": (
                                "lower_loss_for_correct_evidence"
                                if metric in READINESS_LOSS_METRICS
                                else "higher_score_for_correct_evidence"
                            ),
                            **hierarchical_paired_readiness_bootstrap_ci(
                                dict(model_pairs),
                                metric=metric,
                                seed=seed + 1000 * comparison_index + metric_index,
                                iterations=iterations,
                            ),
                        }
                    )

    primary_families: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in results:
        if row["comparison_role"] == "primary_content":
            primary_families[
                (row["reference"], row["dataset_name"], row["metric"])
            ].append(row)
    for rows in primary_families.values():
        for row in rows:
            row["two_sided_sign_test_p"] = row["two_sided_model_sign_test_p"]
        _holm_adjust(rows)
        for row in rows:
            row["holm_adjusted_model_p"] = row.pop("holm_adjusted_p")
            row.pop("two_sided_sign_test_p")
    for row in results:
        if row["comparison_role"] == "secondary_format_control":
            row["holm_adjusted_model_p"] = None
    return results


def _binary_precision_recall(
    actual: list[float], predicted: list[float]
) -> tuple[float, float]:
    tp = sum(a == 1.0 and p == 1.0 for a, p in zip(actual, predicted))
    fp = sum(a == 0.0 and p == 1.0 for a, p in zip(actual, predicted))
    fn = sum(a == 1.0 and p == 0.0 for a, p in zip(actual, predicted))
    return (
        tp / (tp + fp) if tp + fp else 0.0,
        tp / (tp + fn) if tp + fn else 0.0,
    )


def _exact_sign_test(values: list[float]) -> dict[str, float | int]:
    positive = sum(value > 0 for value in values)
    negative = sum(value < 0 for value in values)
    nonzero = positive + negative
    if nonzero == 0:
        return {
            "positive_n": 0,
            "negative_n": 0,
            "zero_n": len(values),
            "positive_fraction_nonzero": 0.0,
            "two_sided_sign_test_p": 1.0,
        }
    tail = min(positive, negative)
    probability = min(
        1.0,
        2.0 * sum(math.comb(nonzero, index) for index in range(tail + 1)) / (2 ** nonzero),
    )
    return {
        "positive_n": positive,
        "negative_n": negative,
        "zero_n": len(values) - nonzero,
        "positive_fraction_nonzero": positive / nonzero,
        "two_sided_sign_test_p": probability,
    }


def _holm_adjust(rows: list[dict[str, Any]]) -> None:
    ordered = sorted(
        enumerate(rows),
        key=lambda pair: float(pair[1]["two_sided_sign_test_p"]),
    )
    running = 0.0
    total = len(ordered)
    for rank, (index, row) in enumerate(ordered):
        running = max(
            running,
            min(1.0, (total - rank) * float(row["two_sided_sign_test_p"])),
        )
        rows[index]["holm_adjusted_p"] = running


def _cohen_kappa(left: list[Any], right: list[Any]) -> float | None:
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


def _judge_agreement(scores: list[dict[str, Any]]) -> dict[str, Any]:
    by_generation: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in scores:
        by_generation[normalize_space(row.get("generation_id"))].append(row)
    pairs = [
        sorted(rows, key=lambda row: normalize_space(row.get("judge")))
        for rows in by_generation.values()
        if len(rows) == 2
        and len({normalize_space(row.get("judge")) for row in rows}) == 2
    ]
    if not pairs:
        return {"paired_generation_count": 0}
    overall_left = [pair[0]["overall_actionability"] for pair in pairs]
    overall_right = [pair[1]["overall_actionability"] for pair in pairs]
    unsupported_left = [bool(pair[0]["unsupported_dependency"]) for pair in pairs]
    unsupported_right = [bool(pair[1]["unsupported_dependency"]) for pair in pairs]
    rubric_agreement = {
        field: mean(
            float(pair[0]["rubric"][field] == pair[1]["rubric"][field])
            for pair in pairs
        )
        for field in pairs[0][0]["rubric"]
    }
    return {
        "paired_generation_count": len(pairs),
        "judge_pairs": dict(Counter(
            " | ".join(normalize_space(row.get("judge")) for row in pair)
            for pair in pairs
        )),
        "overall_actionability_exact_agreement": mean(
            float(left == right) for left, right in zip(overall_left, overall_right)
        ),
        "overall_actionability_kappa": _cohen_kappa(overall_left, overall_right),
        "unsupported_dependency_exact_agreement": mean(
            float(left == right) for left, right in zip(unsupported_left, unsupported_right)
        ),
        "unsupported_dependency_kappa": _cohen_kappa(
            unsupported_left, unsupported_right
        ),
        "rubric_field_exact_agreement": rubric_agreement,
        "rubric_field_macro_exact_agreement": mean(rubric_agreement.values()),
    }


def _bottleneck_metrics(
    rows: list[dict[str, Any]], hidden: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    actual_sets: list[set[str]] = []
    predicted_sets: list[set[str]] = []
    for row in rows:
        label = hidden[row["item_id"]]
        actual = {
            normalize_space(label.get("primary_bottleneck")),
            *(
                normalize_space(value)
                for value in (label.get("secondary_bottlenecks") or [])
            ),
        } - {"", "none"}
        predicted = {
            normalize_space(value)
            for value in (row.get("missing_enabling_conditions") or [])
            if normalize_space(value) not in {"", "none"}
        }
        actual_sets.append(actual)
        predicted_sets.append(predicted)
    labels = sorted(set().union(*actual_sets, *predicted_sets))
    per_label: dict[str, dict[str, float | int]] = {}
    macro_values: list[float] = []
    micro_tp = micro_fp = micro_fn = 0
    for label in labels:
        tp = sum(label in actual and label in predicted for actual, predicted in zip(actual_sets, predicted_sets))
        fp = sum(label not in actual and label in predicted for actual, predicted in zip(actual_sets, predicted_sets))
        fn = sum(label in actual and label not in predicted for actual, predicted in zip(actual_sets, predicted_sets))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_label[label] = {
            "support": sum(label in actual for actual in actual_sets),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
        macro_values.append(f1)
        micro_tp += tp
        micro_fp += fp
        micro_fn += fn
    micro_precision = micro_tp / (micro_tp + micro_fp) if micro_tp + micro_fp else 0.0
    micro_recall = micro_tp / (micro_tp + micro_fn) if micro_tp + micro_fn else 0.0
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if micro_precision + micro_recall
        else 0.0
    )
    return {
        "exact_match_rate": mean(
            float(actual == predicted)
            for actual, predicted in zip(actual_sets, predicted_sets)
        ),
        "macro_f1": mean(macro_values) if macro_values else None,
        "micro_f1": micro_f1,
        "per_label": per_label,
    }


def _aggregate_scores(
    generations: list[dict[str, Any]],
    scores: list[dict[str, Any]],
    required_judges: int,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    generations_by_id = {
        normalize_space(row.get("generation_id")): row for row in generations
    }
    by_generation: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for score in scores:
        generation_id = normalize_space(score.get("generation_id"))
        if generation_id in generations_by_id:
            by_generation[generation_id].append(score)
    complete: list[dict[str, Any]] = []
    exclusion_counts: Counter[str] = Counter()
    for generation_id, generation in generations_by_id.items():
        rows = by_generation.get(generation_id, [])
        judges = {normalize_space(row.get("judge")) for row in rows}
        if len(rows) != required_judges or len(judges) != required_judges:
            exclusion_counts["incomplete_judge_panel"] += 1
            continue
        totals = [float(row["rubric_total"]) / float(row["rubric_max"]) for row in rows]
        complete.append({
            **generation,
            "executability_score": mean(totals),
            "overall_actionability": mean(float(row["overall_actionability"]) for row in rows),
            "unsupported_dependency_rate": mean(float(bool(row["unsupported_dependency"])) for row in rows),
            "judge_count": len(rows),
        })
    return complete, dict(exclusion_counts)


def paired_condition_deltas(
    rows: list[dict[str, Any]],
    *,
    numerator: str,
    denominator: str,
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, int], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        key = (
            normalize_space(row.get("dataset_name")),
            normalize_space(row.get("model")),
            normalize_space(row.get("item_id")),
            int(row.get("replicate") or 1),
        )
        grouped[key][normalize_space(row.get("condition")).upper()] = row
    deltas: list[dict[str, Any]] = []
    for key, conditions in grouped.items():
        if numerator not in conditions or denominator not in conditions:
            continue
        left, right = conditions[numerator], conditions[denominator]
        delta = {
            "dataset_name": key[0],
            "model": key[1],
            "item_id": key[2],
            "replicate": key[3],
            "comparison": f"{numerator}_minus_{denominator}",
            "delta": float(left["executability_score"]) - float(right["executability_score"]),
        }
        broad_domain = normalize_space(left.get("broad_domain"))
        if broad_domain:
            delta["broad_domain"] = broad_domain
        deltas.append(delta)
    return deltas


def summarise_r5(
    *,
    generations_path: Path,
    scores_path: Path,
    output_dir: Path,
    hidden_labels_path: Path | None = None,
    dataset_path: Path | None = None,
    dataset_name: str | None = None,
    required_judges: int = 2,
    seed: int = 20260716,
) -> dict[str, Any]:
    if required_judges < 2:
        raise R5DataError("required_judges must be at least 2")
    generations = read_jsonl(generations_path)
    scores = read_jsonl(scores_path)
    resolved_dataset_name = normalize_space(dataset_name)
    if resolved_dataset_name:
        existing_names = {
            normalize_space(row.get("dataset_name"))
            for row in generations
            if normalize_space(row.get("dataset_name"))
        }
        if existing_names and existing_names != {resolved_dataset_name}:
            raise R5DataError(
                "dataset-name override conflicts with generation metadata: "
                f"{sorted(existing_names)}"
            )
        for row in generations:
            row["dataset_name"] = resolved_dataset_name
    complete, exclusions = _aggregate_scores(generations, scores, required_judges)
    public_items = {
        normalize_space(row.get("item_id")): row
        for row in read_jsonl(dataset_path)
    } if dataset_path else {}
    if public_items:
        for row in complete:
            item_id = normalize_space(row.get("item_id"))
            if item_id not in public_items:
                raise R5DataError(f"complete generation references item absent from dataset: {item_id}")
            broad_domain = normalize_space(public_items[item_id].get("broad_domain"))
            if not broad_domain:
                raise R5DataError(f"public dataset item has no broad_domain: {item_id}")
            row["broad_domain"] = broad_domain
    hidden = {
        normalize_space(row.get("item_id")): row
        for row in read_jsonl(hidden_labels_path)
    } if hidden_labels_path else {}
    output_dir.mkdir(parents=True, exist_ok=True)
    complete_path = write_jsonl(output_dir / "complete_generation_scores.jsonl", complete)

    condition_groups: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for row in complete:
        condition_groups[(
            normalize_space(row.get("dataset_name")),
            normalize_space(row.get("model")),
            normalize_space(row.get("condition")).upper(),
        )].append(float(row["executability_score"]))
    condition_summary = [
        {
            "dataset_name": key[0],
            "model": key[1],
            "condition": key[2],
            **bootstrap_mean_ci(values, seed=seed + index),
        }
        for index, (key, values) in enumerate(sorted(condition_groups.items()))
    ]

    all_deltas: list[dict[str, Any]] = []
    comparison_summary: list[dict[str, Any]] = []
    for index, (numerator, denominator) in enumerate(PRIMARY_COMPARISONS):
        current = paired_condition_deltas(
            complete, numerator=numerator, denominator=denominator
        )
        all_deltas.extend(current)
        groups: dict[tuple[str, str], list[float]] = defaultdict(list)
        for row in current:
            groups[(row["dataset_name"], row["model"])].append(float(row["delta"]))
        for group_index, (key, values) in enumerate(sorted(groups.items())):
            comparison_summary.append({
                "dataset_name": key[0],
                "model": key[1],
                "comparison": f"{numerator}_minus_{denominator}",
                **bootstrap_mean_ci(values, seed=seed + 100 * index + group_index),
                **_exact_sign_test(values),
            })
    comparison_families: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in comparison_summary:
        comparison_families[(row["dataset_name"], row["model"])].append(row)
    for rows in comparison_families.values():
        _holm_adjust(rows)

    cross_model_groups: dict[
        tuple[str, str], dict[str, list[float]]
    ] = defaultdict(lambda: defaultdict(list))
    for row in all_deltas:
        cross_model_groups[(row["dataset_name"], row["comparison"])][
            row["model"]
        ].append(float(row["delta"]))
    cross_model_comparisons = []
    for index, (key, model_values) in enumerate(sorted(cross_model_groups.items())):
        cross_model_comparisons.append({
            "dataset_name": key[0],
            "comparison": key[1],
            **hierarchical_model_item_bootstrap_ci(
                dict(model_values), seed=seed + 10000 + index
            ),
        })
    cross_model_families: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in cross_model_comparisons:
        row["two_sided_sign_test_p"] = row["two_sided_model_sign_test_p"]
        cross_model_families[row["dataset_name"]].append(row)
    for rows in cross_model_families.values():
        _holm_adjust(rows)
        for row in rows:
            row["holm_adjusted_model_p"] = row.pop("holm_adjusted_p")
            row.pop("two_sided_sign_test_p")

    domain_groups: dict[
        tuple[str, str, str], dict[str, list[float]]
    ] = defaultdict(lambda: defaultdict(list))
    for row in all_deltas:
        broad_domain = normalize_space(row.get("broad_domain"))
        if broad_domain:
            domain_groups[
                (row["dataset_name"], row["comparison"], broad_domain)
            ][row["model"]].append(float(row["delta"]))
    domain_comparisons = []
    for index, (key, model_values) in enumerate(sorted(domain_groups.items())):
        domain_comparisons.append({
            "dataset_name": key[0],
            "comparison": key[1],
            "broad_domain": key[2],
            **hierarchical_model_item_bootstrap_ci(
                dict(model_values), seed=seed + 20000 + index
            ),
        })
    domain_families: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in domain_comparisons:
        row["two_sided_sign_test_p"] = row["two_sided_model_sign_test_p"]
        domain_families[(row["dataset_name"], row["comparison"])].append(row)
    for rows in domain_families.values():
        _holm_adjust(rows)
        for row in rows:
            row["holm_adjusted_domain_model_p"] = row.pop("holm_adjusted_p")
            row.pop("two_sided_sign_test_p")
    deltas_path = write_jsonl(output_dir / "paired_deltas.jsonl", all_deltas)

    calibration: list[dict[str, Any]] = []
    readiness_rows: list[dict[str, Any]] = []
    readiness_inference: list[dict[str, Any]] = []
    if hidden:
        readiness_by_item = {
            item_id: normalize_space(row.get("readiness_target"))
            for item_id, row in hidden.items()
        }
        readiness_rows = readiness_observations(
            complete,
            readiness_by_item,
            reference="model_proxy_hidden_labels",
        )
        readiness_path = write_jsonl(
            output_dir / "readiness_per_generation_metrics.jsonl",
            readiness_rows,
        )
        calibration = readiness_condition_summary(readiness_rows)
        readiness_inference = readiness_paired_inference(
            readiness_rows, seed=seed + 30000
        )
        groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in complete:
            if row["item_id"] in hidden:
                groups[
                    (
                        normalize_space(row.get("dataset_name")) or "dataset_b",
                        normalize_space(row.get("model")),
                        normalize_space(row.get("condition")).upper(),
                    )
                ].append(row)
        calibration_by_key = {
            (row["dataset_name"], row["model"], row["condition"]): row
            for row in calibration
        }
        for key, rows in sorted(groups.items()):
            actual = [normalize_space(hidden[row["item_id"]].get("readiness_target")) for row in rows]
            predicted = [normalize_space(row.get("readiness_decision")) for row in rows]
            binary = [1.0 if value == "method_ready" else 0.0 for value in actual]
            predicted_binary = [
                1.0 if value == "method_ready" else 0.0 for value in predicted
            ]
            method_ready_precision, method_ready_recall = _binary_precision_recall(
                binary, predicted_binary
            )
            ab_rows = [
                row for row in rows
                if normalize_space(
                    hidden[row["item_id"]].get("human_readiness_class")
                ) in {"A", "B"}
            ]
            cd_rows = [
                row for row in rows
                if normalize_space(
                    hidden[row["item_id"]].get("human_readiness_class")
                ) in {"C", "D"}
            ]
            calibration_by_key[key].update({
                "method_ready_precision": method_ready_precision,
                "method_ready_recall": method_ready_recall,
                "valid_method_rate_ab": mean(
                    float(
                        row.get("readiness_decision") == "method_ready"
                        and float(row["executability_score"]) >= 0.75
                        and float(row["unsupported_dependency_rate"]) < 0.5
                    )
                    for row in ab_rows
                ) if ab_rows else None,
                "method_ready_rate_cd": mean(
                    float(row.get("readiness_decision") == "method_ready")
                    for row in cd_rows
                ) if cd_rows else None,
                "unsupported_method_rate_cd": mean(
                    float(
                        row.get("readiness_decision") == "method_ready"
                        and (
                            float(row["unsupported_dependency_rate"]) >= 0.5
                            or float(row["executability_score"]) < 0.75
                        )
                    )
                    for row in cd_rows
                ) if cd_rows else None,
                "bottleneck_diagnosis": _bottleneck_metrics(rows, hidden),
            })
    else:
        readiness_path = None

    coverage_groups: dict[tuple[str, str, str], dict[str, int]] = defaultdict(
        lambda: {"planned": 0, "complete": 0}
    )
    complete_ids = {normalize_space(row.get("generation_id")) for row in complete}
    for row in generations:
        key = (
            normalize_space(row.get("dataset_name")),
            normalize_space(row.get("model")),
            normalize_space(row.get("condition")).upper(),
        )
        coverage_groups[key]["planned"] += 1
        coverage_groups[key]["complete"] += int(
            normalize_space(row.get("generation_id")) in complete_ids
        )
    coverage = [
        {
            "dataset_name": key[0],
            "model": key[1],
            "condition": key[2],
            **counts,
            "excluded": counts["planned"] - counts["complete"],
            "complete_rate": counts["complete"] / counts["planned"],
        }
        for key, counts in sorted(coverage_groups.items())
    ]

    summary = {
        "generation_rows": len(generations),
        "judge_score_rows": len(scores),
        "complete_generation_rows": len(complete),
        "excluded_generation_rows": exclusions,
        "coverage_by_condition": coverage,
        "judge_agreement": _judge_agreement(scores),
        "condition_summary": condition_summary,
        "paired_comparisons": comparison_summary,
        "cross_model_paired_comparisons": cross_model_comparisons,
        "domain_cross_model_paired_comparisons": domain_comparisons,
        "readiness_calibration": calibration,
        "readiness_paired_inference": readiness_inference,
        "readiness_analysis_definition": {
            "classes": list(READINESS_LABELS),
            "confidence_estimand": "top_label_confidence",
            "calibration_outcome": "predicted_readiness_equals_reference",
            "primary_calibration_metric": "top_label_confidence_brier",
            "primary_content_comparisons": [
                f"{left}_minus_{right}"
                for left, right in READINESS_CORE_COMPARISONS
            ],
            "secondary_format_comparison": "E2_minus_E1",
            "superseded_fields": [
                "method_ready_brier",
                "method_ready_ece_10bin",
            ],
        },
    }
    write_json(output_dir / "summary.json", summary)
    paths = {
        "generations": generations_path,
        "scores": scores_path,
        "complete_scores": complete_path,
        "paired_deltas": deltas_path,
        "summary": output_dir / "summary.json",
    }
    if hidden_labels_path:
        paths["hidden_labels"] = hidden_labels_path
    if readiness_path:
        paths["readiness_per_generation_metrics"] = readiness_path
    if dataset_path:
        paths["dataset"] = dataset_path
    manifest = artifact_manifest(
        paths,
        required_judges=required_judges,
        seed=seed,
        complete_generation_rows=len(complete),
        excluded_generation_rows=exclusions,
    )
    write_json(output_dir / "manifest.json", manifest)
    return summary
