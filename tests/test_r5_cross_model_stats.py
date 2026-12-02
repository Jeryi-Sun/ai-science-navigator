from __future__ import annotations

from pathlib import Path

from aiproblem_founder.benchmark_agent.r5_io import write_jsonl
from aiproblem_founder.benchmark_agent.r5_export import export_r5_results
from aiproblem_founder.benchmark_agent.r5_score import validate_judge_output
from aiproblem_founder.benchmark_agent.r5_stats import (
    hierarchical_model_item_bootstrap_ci,
    summarise_r5,
)


def _proposal() -> dict:
    return {
        "readiness_decision": "method_ready",
        "confidence": 0.8,
        "missing_enabling_conditions": [],
        "intervention_type": "ai_method",
        "proposal": {
            "approach": "Fit a constrained model.",
            "inputs": "Frozen inputs.",
            "outputs": "Predictions.",
            "training_or_search_objective": "Minimize held-out error.",
            "required_data_or_feedback": "Frozen feedback.",
            "strong_baseline": "A fixed baseline.",
            "evaluation_protocol": "A held-out split.",
            "compute_and_resource_assumptions": "One accelerator.",
            "failure_modes": ["Shift."],
            "falsification_test": "Reject if the baseline wins.",
        },
    }


def _judge(value: int) -> dict:
    return validate_judge_output({
        "rubric": {
            "valid_inputs_outputs": value,
            "feedback_source": value,
            "computable_objective": value,
            "strong_baseline": value,
            "leakage_safe_evaluation": value,
            "resource_constraints": value,
            "falsification_and_failure": value,
            "no_invented_dependencies": value,
        },
        "overall_actionability": value,
        "unsupported_dependency": value == 0,
        "rationale": "Frozen test score.",
    })


def test_hierarchical_bootstrap_treats_models_as_units() -> None:
    result = hierarchical_model_item_bootstrap_ci(
        {"a": [1.0, 1.0], "b": [-0.5, -0.5]}, seed=9, iterations=200
    )
    assert result["model_count"] == 2
    assert result["pair_count"] == 4
    assert result["mean"] == 0.25
    assert result["per_model_effects"] == {"a": 1.0, "b": -0.5}
    assert result["positive_model_n"] == 1
    assert result["negative_model_n"] == 1


def test_summary_emits_cross_model_paired_effects(tmp_path: Path) -> None:
    generations = []
    scores = []
    for model, e0, e2 in (("model-a", 0, 2), ("model-b", 1, 2)):
        for item in ("i1", "i2"):
            for condition, value in (("E0", e0), ("E2", e2)):
                generation_id = f"{model}_{item}_{condition}"
                generations.append({
                    "generation_id": generation_id,
                    "dataset_version": "v1",
                    "dataset_name": "maturity",
                    "item_id": item,
                    "model": model,
                    "condition": condition,
                    "replicate": 1,
                    **_proposal(),
                })
                for judge in ("judge-a", "judge-b"):
                    scores.append({
                        "generation_id": generation_id,
                        "judge": judge,
                        **_judge(value),
                    })
    generation_path = write_jsonl(tmp_path / "generations.jsonl", generations)
    score_path = write_jsonl(tmp_path / "scores.jsonl", scores)
    dataset_path = write_jsonl(tmp_path / "dataset.jsonl", [
        {"item_id": "i1", "broad_domain": "Physics"},
        {"item_id": "i2", "broad_domain": "Physics"},
    ])
    summary = summarise_r5(
        generations_path=generation_path,
        scores_path=score_path,
        dataset_path=dataset_path,
        output_dir=tmp_path / "stats",
        seed=11,
    )
    row = next(
        value for value in summary["cross_model_paired_comparisons"]
        if value["comparison"] == "E2_minus_E0"
    )
    assert row["model_count"] == 2
    assert row["pair_count"] == 4
    assert row["positive_model_n"] == 2
    assert row["mean"] == 0.75
    assert "holm_adjusted_model_p" in row
    domain_row = next(
        value for value in summary["domain_cross_model_paired_comparisons"]
        if value["comparison"] == "E2_minus_E0"
    )
    assert domain_row["broad_domain"] == "Physics"
    assert domain_row["model_count"] == 2
    assert "holm_adjusted_domain_model_p" in domain_row
    manifest = export_r5_results(
        stats_summary_path=tmp_path / "stats/summary.json",
        complete_scores_path=tmp_path / "stats/complete_generation_scores.jsonl",
        paired_deltas_path=tmp_path / "stats/paired_deltas.jsonl",
        output_dir=tmp_path / "export",
    )
    assert manifest["cross_model_comparison_rows"] == 1
    assert manifest["domain_cross_model_comparison_rows"] == 1
    assert (tmp_path / "export/cross_model_paired_comparisons.csv").exists()
    assert (tmp_path / "export/domain_cross_model_paired_comparisons.csv").exists()
    assert "Cross-model paired comparisons" in (
        tmp_path / "export/results_tables.md"
    ).read_text(encoding="utf-8")


def test_summary_can_label_legacy_rows_without_dataset_name(tmp_path: Path) -> None:
    generations = []
    scores = []
    for condition, value in (("E0", 0), ("E2", 2)):
        generation_id = f"g_{condition}"
        generations.append({
            "generation_id": generation_id,
            "item_id": "i1",
            "model": "model-a",
            "condition": condition,
            "replicate": 1,
            **_proposal(),
        })
        for judge in ("judge-a", "judge-b"):
            scores.append({
                "generation_id": generation_id,
                "judge": judge,
                **_judge(value),
            })
    summary = summarise_r5(
        generations_path=write_jsonl(tmp_path / "generations.jsonl", generations),
        scores_path=write_jsonl(tmp_path / "scores.jsonl", scores),
        output_dir=tmp_path / "stats",
        dataset_name="maturity_calibration",
        seed=3,
    )
    assert {row["dataset_name"] for row in summary["condition_summary"]} == {
        "maturity_calibration"
    }
    assert summary["paired_comparisons"][0]["dataset_name"] == "maturity_calibration"
    assert summary["coverage_by_condition"][0]["dataset_name"] == "maturity_calibration"
