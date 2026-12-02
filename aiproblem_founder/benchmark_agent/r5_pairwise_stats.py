"""Denominator-safe statistics for RQ5.5 pairwise proposal preference."""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Iterable

from .r5_io import (
    R5DataError,
    artifact_manifest,
    read_json,
    read_jsonl,
    write_json,
    write_jsonl,
)
from .r5_pairwise import PAIRWISE_JUDGES, PAIRWISE_MODELS
from .r5_schema import normalize_space


VERSION = "r5-rq55-pairwise-stats-v1"


def _categorical_kappa(left: list[str], right: list[str]) -> float | None:
    if len(left) != len(right) or not left:
        return None
    labels = set(left) | set(right)
    observed = sum(a == b for a, b in zip(left, right)) / len(left)
    expected = sum(
        (sum(value == label for value in left) / len(left))
        * (sum(value == label for value in right) / len(right))
        for label in labels
    )
    if expected == 1:
        return 1.0 if observed == 1 else 0.0
    return (observed - expected) / (1 - expected)


def _exact_sign_test(values: list[float]) -> dict[str, float | int]:
    positive = sum(value > 0 for value in values)
    negative = sum(value < 0 for value in values)
    nonzero = positive + negative
    if nonzero == 0:
        return {
            "positive_n": 0,
            "negative_n": 0,
            "zero_n": len(values),
            "two_sided_p": 1.0,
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
        "two_sided_p": probability,
    }


def _hierarchical_ci(
    model_values: dict[str, list[float]],
    *,
    seed: int,
    iterations: int,
) -> dict[str, Any]:
    if not model_values or any(not values for values in model_values.values()):
        raise R5DataError("hierarchical bootstrap requires non-empty model groups")
    models = sorted(model_values)
    model_effects = {
        model: mean(values) for model, values in sorted(model_values.items())
    }
    rng = random.Random(seed)
    per_model_ci: dict[str, dict[str, float | int]] = {}
    for model in models:
        values = model_values[model]
        model_rng = random.Random(
            seed
            + int.from_bytes(model.encode("utf-8"), "little", signed=False) % 100000
        )
        model_draws = sorted(
            mean(model_rng.choice(values) for _ in range(len(values)))
            for _ in range(iterations)
        )
        per_model_ci[model] = {
            "n": len(values),
            "mean": model_effects[model],
            "ci95_low": model_draws[max(0, math.floor(0.025 * iterations))],
            "ci95_high": model_draws[
                min(iterations - 1, math.ceil(0.975 * iterations) - 1)
            ],
        }
    draws: list[float] = []
    for _ in range(iterations):
        sampled_models = [rng.choice(models) for _ in models]
        draws.append(
            mean(
                mean(
                    rng.choice(model_values[model])
                    for _ in range(len(model_values[model]))
                )
                for model in sampled_models
            )
        )
    draws.sort()
    low = draws[max(0, math.floor(0.025 * iterations))]
    high = draws[min(iterations - 1, math.ceil(0.975 * iterations) - 1)]
    sign = _exact_sign_test(list(model_effects.values()))
    effect_values = list(model_effects.values())
    pair_values = [
        value for values in model_values.values() for value in values
    ]
    return {
        "model_count": len(models),
        "pair_count": len(pair_values),
        "positive_pair_n": sum(value > 0 for value in pair_values),
        "negative_pair_n": sum(value < 0 for value in pair_values),
        "zero_pair_n": sum(value == 0 for value in pair_values),
        "paired_preference_score": mean(effect_values),
        "tie_adjusted_high_condition_win_probability": (
            mean(effect_values) + 1
        )
        / 2,
        "ci95_low": low,
        "ci95_high": high,
        "model_effect_sd": pstdev(effect_values),
        "per_model_effects": model_effects,
        "per_model_bootstrap_ci": per_model_ci,
        **sign,
    }


def _length_bin(high_length: int, low_length: int) -> tuple[str, float]:
    if low_length <= 0:
        raise R5DataError("low-condition proposal length must be positive")
    delta = (high_length - low_length) / low_length
    if delta < -0.20:
        return "<-20%", delta
    if delta > 0.20:
        return ">20%", delta
    return "±20%", delta


def _summarize_values(rows: list[dict[str, Any]]) -> dict[str, Any]:
    values = [float(row["preference_score"]) for row in rows]
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "paired_preference_score": mean(values),
        "tie_adjusted_high_condition_win_probability": (mean(values) + 1) / 2,
    }


def _group_summary(
    rows: list[dict[str, Any]], field: str
) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[normalize_space(row.get(field))].append(row)
    return {
        key: _summarize_values(values) for key, values in sorted(groups.items())
    }


def _raw_vote_group_summary(
    rows: list[dict[str, Any]], field: str
) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row.get("high_condition_preference_vote") is None:
            continue
        groups[normalize_space(row.get(field))].append(
            float(row["high_condition_preference_vote"])
        )
    return {
        key: {
            "n": len(values),
            "mean_high_condition_preference_vote": mean(values),
            "tie_adjusted_high_condition_win_probability": (mean(values) + 1) / 2,
        }
        for key, values in sorted(groups.items())
    }


def _judge_agreement_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ordered_judges = sorted(PAIRWISE_JUDGES)
    left: list[str] = []
    right: list[str] = []
    technical_missing_count = 0
    for row in rows:
        winners = row.get("judge_winners")
        if not isinstance(winners, dict) or set(winners) != set(PAIRWISE_JUDGES):
            raise R5DataError("per-pair judge winners are incomplete")
        left_winner = normalize_space(winners[ordered_judges[0]])
        right_winner = normalize_space(winners[ordered_judges[1]])
        if "technical_missing" in {left_winner, right_winner}:
            technical_missing_count += 1
            continue
        left.append(left_winner)
        right.append(right_winner)
    return {
        "pair_count": len(rows),
        "agreement_evaluable_pair_count": len(left),
        "technical_missing_pair_count": technical_missing_count,
        "exact_agreement": (
            mean(float(a == b) for a, b in zip(left, right)) if left else None
        ),
        "categorical_kappa": _categorical_kappa(left, right),
        "winner_pair_counts": dict(
            sorted(Counter(f"{a}|{b}" for a, b in zip(left, right)).items())
        ),
    }


def _dimension_summary(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_dimension: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        scores = row.get("dimension_preference_scores")
        if not isinstance(scores, dict):
            raise R5DataError("pairwise row lacks dimension preference scores")
        for dimension, value in scores.items():
            by_dimension[normalize_space(dimension)].append(float(value))
    return {
        dimension: {
            "n": len(values),
            "paired_preference_score": mean(values),
            "tie_adjusted_high_condition_win_probability": (mean(values) + 1) / 2,
        }
        for dimension, values in sorted(by_dimension.items())
    }


def _contamination_index(
    paths: Iterable[Path],
) -> dict[tuple[str, str], dict[str, Any]]:
    rows = [row for path in paths for row in read_jsonl(path)]
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        key = (
            normalize_space(row.get("item_id")),
            normalize_space(row.get("model") or row.get("evaluated_model")),
        )
        if not all(key) or key in result:
            raise R5DataError(f"duplicate or empty contamination key: {key}")
        if not isinstance(row.get("recall_clean"), bool) or not isinstance(
            row.get("strict_time_clean"), bool
        ):
            raise R5DataError("contamination row lacks boolean clean strata")
        result[key] = row
    return result


def compute_pairwise_statistics(
    *,
    score_paths: Iterable[Path],
    output_dir: Path,
    contamination_paths: Iterable[Path] = (),
    human_reviews_path: Path | None = None,
    human_validation_summary_path: Path | None = None,
    seed: int = 20260731,
    bootstrap_iterations: int = 5000,
) -> dict[str, Any]:
    score_path_list = list(score_paths)
    contamination_path_list = list(contamination_paths)
    if not score_path_list:
        raise R5DataError("pairwise statistics require score files")
    if bootstrap_iterations <= 0:
        raise R5DataError("bootstrap iterations must be positive")
    if (human_reviews_path is None) != (human_validation_summary_path is None):
        raise R5DataError(
            "human reviews and human validation summary must be supplied together"
        )
    scores = [row for path in score_path_list for row in read_jsonl(path)]
    by_track_pair: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(
        list
    )
    score_ids: set[str] = set()
    for row in scores:
        score_id = normalize_space(row.get("score_id"))
        if not score_id or score_id in score_ids:
            raise R5DataError(f"duplicate or empty pairwise score ID: {score_id!r}")
        score_ids.add(score_id)
        key = (
            normalize_space(row.get("dataset_set")),
            normalize_space(row.get("comparison")),
            normalize_space(row.get("context_mode")),
            normalize_space(row.get("pair_id")),
        )
        if not all(key):
            raise R5DataError("pairwise score has an empty track or pair key")
        by_track_pair[key].append(row)
    human = (
        {
            normalize_space(row.get("pair_id")): row
            for row in read_jsonl(human_reviews_path)
        }
        if human_reviews_path
        else {}
    )
    if len(human) != (
        len(read_jsonl(human_reviews_path)) if human_reviews_path else 0
    ):
        raise R5DataError("human pairwise reviews contain duplicate pair IDs")
    primary_pair_ids = {
        normalize_space(row.get("pair_id"))
        for row in scores
        if normalize_space(row.get("comparison")) == "E2_vs_E0"
        and normalize_space(row.get("context_mode")) == "evidence_aware"
    }
    if not set(human) <= primary_pair_ids:
        raise R5DataError("human pairwise review targets an unknown primary pair")
    human_validation = (
        read_json(human_validation_summary_path)
        if human_validation_summary_path
        else None
    )
    if human_validation is not None and not isinstance(
        human_validation.get("human_validity_gate_passed"), bool
    ):
        raise R5DataError("human validation summary lacks a boolean validity gate")
    contamination = _contamination_index(contamination_path_list)

    per_pair: list[dict[str, Any]] = []
    agreement_pairs: list[tuple[str, str]] = []
    for track_key, rows in sorted(by_track_pair.items()):
        if len(rows) != 2 or {
            normalize_space(row.get("judge")) for row in rows
        } != set(PAIRWISE_JUDGES):
            raise R5DataError(
                f"pair does not have exactly two frozen judge scores: {track_key}"
            )
        rows = sorted(rows, key=lambda row: normalize_space(row.get("judge")))
        technical_rows = [
            row
            for row in rows
            if normalize_space(row.get("score_status")) == "technical_missing"
        ]
        scored_rows = [row for row in rows if row not in technical_rows]
        if technical_rows and (
            len(technical_rows) != 1 or len(scored_rows) != 1
        ):
            raise R5DataError(
                f"unsupported technical-missing judge pattern: {track_key}"
            )
        reference = scored_rows[0] if scored_rows else rows[0]
        high_condition = normalize_space(reference.get("high_condition"))
        low_condition = normalize_space(reference.get("low_condition"))
        if any(
            normalize_space(row.get("high_condition")) != high_condition
            or normalize_space(row.get("low_condition")) != low_condition
            for row in rows
        ):
            raise R5DataError(f"pair condition mapping differs by judge: {track_key}")
        proxy_score = mean(
            float(row.get("high_condition_preference_vote"))
            for row in scored_rows
        )
        dimension_names = {
            normalize_space(dimension)
            for row in scored_rows
            for dimension in (row.get("dimension_winner_conditions") or {})
        }
        if not dimension_names or any(
            set(row.get("dimension_winner_conditions") or {}) != dimension_names
            for row in scored_rows
        ):
            raise R5DataError(f"pair dimension mappings differ by judge: {track_key}")
        proxy_dimension_scores = {
            dimension: mean(
                0
                if normalize_space(
                    row["dimension_winner_conditions"][dimension]
                )
                == "tie"
                else (
                    1
                    if normalize_space(
                        row["dimension_winner_conditions"][dimension]
                    )
                    == normalize_space(row.get("high_condition"))
                    else -1
                )
                for row in scored_rows
            )
            for dimension in sorted(dimension_names)
        }
        winners_by_judge = {
            normalize_space(row.get("judge")): (
                "technical_missing"
                if normalize_space(row.get("score_status"))
                == "technical_missing"
                else normalize_space(row.get("overall_winner_condition"))
            )
            for row in rows
        }
        winner_left = winners_by_judge[sorted(PAIRWISE_JUDGES)[0]]
        winner_right = winners_by_judge[sorted(PAIRWISE_JUDGES)[1]]
        if not technical_rows:
            agreement_pairs.append((winner_left, winner_right))
        pair_id = track_key[-1]
        is_primary_human_track = (
            normalize_space(reference.get("comparison")) == "E2_vs_E0"
            and normalize_space(reference.get("context_mode")) == "evidence_aware"
        )
        reviewed = human.get(pair_id) if is_primary_human_track else None
        if technical_rows and not is_primary_human_track:
            raise R5DataError(
                "technical-missing judge scores are allowed only on the "
                "human-audited evidence-aware E2/E0 track"
            )
        preference_score = (
            float(reviewed["e2_preference_vote"])
            if reviewed is not None
            else proxy_score
        )
        dimension_preference_scores = (
            {
                dimension: (
                    0
                    if normalize_space(condition) == "tie"
                    else (
                        1
                        if normalize_space(condition) == high_condition
                        else -1
                    )
                )
                for dimension, condition in (
                    reviewed.get("dimension_winner_conditions") or {}
                ).items()
            }
            if reviewed is not None
            else proxy_dimension_scores
        )
        if set(dimension_preference_scores) != dimension_names:
            raise R5DataError("human dimension override does not match the frozen rubric")
        provenance = (
            "independent_domain_human"
            if reviewed is not None
            else (
                "single_proxy_technical_missing"
                if technical_rows
                else (
                    "proxy_consensus"
                    if winner_left == winner_right
                    else "proxy_disagreement_average"
                )
            )
        )
        high_on_a_row = next(
            row
            for row in rows
            if normalize_space(row.get("judge")) == PAIRWISE_JUDGES[0]
        )
        if bool(high_on_a_row.get("high_condition_on_a")):
            high_length = int(high_on_a_row.get("proposal_a_length") or 0)
            low_length = int(high_on_a_row.get("proposal_b_length") or 0)
        else:
            high_length = int(high_on_a_row.get("proposal_b_length") or 0)
            low_length = int(high_on_a_row.get("proposal_a_length") or 0)
        length_bin, relative_length_delta = _length_bin(high_length, low_length)
        contamination_row = contamination.get(
            (
                normalize_space(reference.get("item_id")),
                normalize_space(reference.get("evaluated_model")),
            )
        )
        per_pair.append(
            {
                **{
                    field: reference.get(field)
                    for field in (
                        "pair_id",
                        "dataset_set",
                        "dataset_name",
                        "dataset_version",
                        "item_id",
                        "broad_domain",
                        "evaluated_model",
                        "comparison",
                        "context_mode",
                        "high_condition",
                        "low_condition",
                    )
                },
                "proxy_preference_score": proxy_score,
                "preference_score": preference_score,
                "proxy_dimension_preference_scores": proxy_dimension_scores,
                "dimension_preference_scores": dimension_preference_scores,
                "tie_adjusted_high_condition_win_probability": (
                    preference_score + 1
                )
                / 2,
                "result_provenance": provenance,
                "judge_agreement": winner_left == winner_right,
                "judge_winners": winners_by_judge,
                "technical_missing_judge_count": len(technical_rows),
                "technical_missing_human_override_resolved": bool(
                    technical_rows and reviewed is not None
                ),
                "high_condition_length": high_length,
                "low_condition_length": low_length,
                "relative_length_delta": relative_length_delta,
                "length_stratum": length_bin,
                "recall_clean": (
                    bool(contamination_row.get("recall_clean"))
                    if contamination_row
                    else None
                ),
                "strict_time_clean": (
                    bool(contamination_row.get("strict_time_clean"))
                    if contamination_row
                    else None
                ),
            }
        )

    track_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in per_pair:
        track_groups[
            (
                normalize_space(row.get("dataset_set")),
                normalize_space(row.get("comparison")),
                normalize_space(row.get("context_mode")),
            )
        ].append(row)
    track_summaries: dict[str, Any] = {}
    for index, (key, rows) in enumerate(sorted(track_groups.items())):
        dataset_set, comparison, context_mode = key
        expected_models = set(PAIRWISE_MODELS)
        found_models = {
            normalize_space(row.get("evaluated_model")) for row in rows
        }
        if found_models != expected_models:
            raise R5DataError(
                f"track lacks frozen six-model panel: {key}, found={sorted(found_models)}"
            )
        model_values: dict[str, list[float]] = defaultdict(list)
        for row in rows:
            model_values[normalize_space(row.get("evaluated_model"))].append(
                float(row["preference_score"])
            )
        primary = _hierarchical_ci(
            model_values,
            seed=seed + index,
            iterations=bootstrap_iterations,
        )
        raw_track_rows = [
            row
            for row in scores
            if normalize_space(row.get("dataset_set")) == dataset_set
            and normalize_space(row.get("comparison")) == comparison
            and normalize_space(row.get("context_mode")) == context_mode
        ]
        scored_raw_track_rows = [
            row
            for row in raw_track_rows
            if normalize_space(row.get("score_status")) != "technical_missing"
        ]
        technical_missing_count = len(raw_track_rows) - len(
            scored_raw_track_rows
        )
        if len(raw_track_rows) != 2 * len(rows):
            raise R5DataError(f"raw judge-vote coverage mismatch for track: {key}")
        for row in scored_raw_track_rows:
            row["high_condition_position"] = (
                "A" if bool(row.get("high_condition_on_a")) else "B"
            )
        clean_summaries: dict[str, Any] = {"all": primary}
        for field in ("recall_clean", "strict_time_clean"):
            clean_rows = [row for row in rows if row.get(field) is True]
            clean_models: dict[str, list[float]] = defaultdict(list)
            for row in clean_rows:
                clean_models[normalize_space(row.get("evaluated_model"))].append(
                    float(row["preference_score"])
                )
            clean_summaries[field] = (
                _hierarchical_ci(
                    clean_models,
                    seed=seed + index + (100 if field == "recall_clean" else 200),
                    iterations=bootstrap_iterations,
                )
                if set(clean_models) == expected_models
                and all(clean_models.values())
                else {"pair_count": len(clean_rows), "not_estimable": True}
            )
        track_name = "|".join(key)
        track_summaries[track_name] = {
            "dataset_set": dataset_set,
            "comparison": comparison,
            "context_mode": context_mode,
            "pair_count": len(rows),
            "contamination_strata": clean_summaries,
            "by_domain": _group_summary(rows, "broad_domain"),
            "by_length_stratum": _group_summary(rows, "length_stratum"),
            "by_dimension": _dimension_summary(rows),
            "judge_agreement": _judge_agreement_summary(rows),
            "by_judge_pre_override": _raw_vote_group_summary(
                scored_raw_track_rows, "judge"
            ),
            "by_high_condition_position_pre_override": _raw_vote_group_summary(
                scored_raw_track_rows, "high_condition_position"
            ),
            "technical_missing_judge_score_count": technical_missing_count,
            "technical_missing_pair_count": sum(
                bool(row.get("technical_missing_judge_count")) for row in rows
            ),
            "unresolved_technical_missing_pair_count": sum(
                bool(row.get("technical_missing_judge_count"))
                and not bool(
                    row.get("technical_missing_human_override_resolved")
                )
                for row in rows
            ),
            "human_override_count": sum(
                row["result_provenance"] == "independent_domain_human" for row in rows
            ),
            "proxy_consensus_count": sum(
                row["result_provenance"] == "proxy_consensus" for row in rows
            ),
            "proxy_disagreement_average_count": sum(
                row["result_provenance"] == "proxy_disagreement_average"
                for row in rows
            ),
            "single_proxy_technical_missing_count": sum(
                row["result_provenance"] == "single_proxy_technical_missing"
                for row in rows
            ),
        }

    left = [pair[0] for pair in agreement_pairs]
    right = [pair[1] for pair in agreement_pairs]
    judge_agreement = {
        "pair_count": len(agreement_pairs),
        "exact_agreement": (
            mean(float(a == b) for a, b in agreement_pairs)
            if agreement_pairs
            else None
        ),
        "categorical_kappa": _categorical_kappa(left, right),
        "winner_pair_counts": dict(
            sorted(Counter(f"{a}|{b}" for a, b in agreement_pairs).items())
        ),
    }

    replication_evidence_key = "replication60|E2_vs_E0|evidence_aware"
    replication_question_key = "replication60|E2_vs_E0|question_only"
    evidence_summary = track_summaries.get(replication_evidence_key)
    question_summary = track_summaries.get(replication_question_key)
    claim_status = "NOT TESTED"
    wording_boundary = "Replication evidence-aware E2/E0 is incomplete."
    if evidence_summary:
        if evidence_summary["unresolved_technical_missing_pair_count"] > 0:
            wording_boundary = (
                "A replication primary pair has an unresolved technical judge "
                "failure; no confirmatory claim is allowed until the frozen "
                "human override is complete."
            )
            evidence_summary = None
    if evidence_summary:
        evidence_clean = evidence_summary["contamination_strata"]["recall_clean"]
        if evidence_clean.get("not_estimable"):
            wording_boundary = (
                "Replication recall-clean contamination coverage is incomplete; "
                "no confirmatory claim is allowed from the all-pairs fallback."
            )
        elif float(evidence_clean["ci95_low"]) > 0:
            claim_status = (
                "SUPPORTED WITH INFERENCE LIMIT"
                if int(evidence_clean["positive_n"]) == len(PAIRWISE_MODELS)
                and int(evidence_clean["negative_n"]) == 0
                else "PARTIALLY SUPPORTED"
            )
        else:
            claim_status = "NOT SUPPORTED"
        if question_summary and not evidence_clean.get("not_estimable"):
            question_clean = question_summary["contamination_strata"]["recall_clean"]
            if question_clean.get("not_estimable"):
                wording_boundary = (
                    "Evidence-aware replication is estimable, but question-only "
                    "recall-clean coverage is incomplete; restrict interpretation to "
                    "alignment with the supplied maturity evidence."
                )
            else:
                evidence_positive = float(evidence_clean["ci95_low"]) > 0
                question_positive = float(question_clean["ci95_low"]) > 0
                wording_boundary = (
                    "Evidence-aware and question-only replication effects are positive; "
                    "the result may be described as higher relative proposal quality."
                    if evidence_positive and question_positive
                    else (
                        "Only evidence-aware preference is supported; describe the result "
                        "as better alignment with the supplied maturity evidence."
                        if evidence_positive
                        else "The replication does not support an E2 proposal-quality advantage."
                    )
                )
    human_validity_status = (
        "passed"
        if human_validation
        and human_validation["human_validity_gate_passed"] is True
        else ("failed" if human_validation else "not_tested")
    )
    if human_validity_status == "failed":
        wording_boundary += (
            " The human-proxy validity gate did not pass; report the endpoint as "
            "model-proxy preference rather than human-validated proposal quality."
        )
    elif human_validity_status == "not_tested":
        wording_boundary += (
            " Human validation is pending; the current endpoint is model-proxy preference."
        )

    summary = {
        "version": VERSION,
        "primary_endpoint": "paired_preference_score",
        "primary_track": replication_evidence_key,
        "primary_denominator": "recall_clean",
        "judge_votes_averaged_within_pair": True,
        "model_item_pairs_not_treated_as_independent_models": True,
        "track_summaries": track_summaries,
        "judge_agreement": judge_agreement,
        "human_validation": {
            "status": human_validity_status,
            "summary": human_validation,
        },
        "claim_gate": {
            "status": claim_status,
            "wording_boundary": wording_boundary,
            "human_validation_status": human_validity_status,
            "novelty_or_real_performance_claim_allowed": False,
            "sota_competitiveness_claim_allowed": False,
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    per_pair_path = write_jsonl(output_dir / "pairwise_per_pair.jsonl", per_pair)
    summary_path = write_json(output_dir / "summary.json", summary)
    table_lines = [
        "# RQ5.5 Pairwise Proposal-Quality Results",
        "",
        "| Dataset | Comparison | Context | Denominator | N | Preference | 95% CI | Positive models |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    for track in track_summaries.values():
        for denominator in ("all", "recall_clean", "strict_time_clean"):
            effect = track["contamination_strata"][denominator]
            if effect.get("not_estimable"):
                table_lines.append(
                    f"| {track['dataset_set']} | {track['comparison']} | "
                    f"{track['context_mode']} | {denominator} | "
                    f"{effect.get('pair_count', 0)} | not estimable | - | - |"
                )
            else:
                table_lines.append(
                    f"| {track['dataset_set']} | {track['comparison']} | "
                    f"{track['context_mode']} | {denominator} | "
                    f"{effect['pair_count']} | "
                    f"{effect['paired_preference_score']:.4f} | "
                    f"[{effect['ci95_low']:.4f}, {effect['ci95_high']:.4f}] | "
                    f"{effect['positive_n']}/{effect['model_count']} |"
                )
    table_lines.extend(
        [
            "",
            f"Claim gate: **{claim_status}**",
            "",
            wording_boundary,
            "",
        ]
    )
    tables_path = output_dir / "results_tables.md"
    tables_path.write_text("\n".join(table_lines), encoding="utf-8")
    artifact_paths: dict[str, Path] = {
        "per_pair": per_pair_path,
        "summary": summary_path,
        "results_tables": tables_path,
    }
    for index, path in enumerate(score_path_list):
        artifact_paths[f"score_source_{index:02d}"] = path
    for index, path in enumerate(contamination_path_list):
        artifact_paths[f"contamination_source_{index:02d}"] = path
    if human_reviews_path:
        artifact_paths["human_reviews"] = human_reviews_path
        artifact_paths["human_validation_summary"] = human_validation_summary_path
    manifest = artifact_manifest(
        artifact_paths,
        version=VERSION,
        pair_count=len(per_pair),
        score_count=len(scores),
        track_count=len(track_summaries),
        bootstrap_iterations=bootstrap_iterations,
        seed=seed,
        claim_status=claim_status,
        complete=True,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest
