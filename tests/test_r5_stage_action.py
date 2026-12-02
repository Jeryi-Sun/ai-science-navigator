from __future__ import annotations

from pathlib import Path

import pytest

from aiproblem_founder.benchmark_agent.r5_evidence_quality_v4 import DIMENSIONS
from aiproblem_founder.benchmark_agent.r5_io import R5DataError, read_json, read_jsonl, write_jsonl
from aiproblem_founder.benchmark_agent.r5_stage_action import (
    CRITERIA,
    GENERATION_PACKET_TYPE,
    JUDGE_PACKET_TYPE,
    build_generation_prompt,
    export_stage_action_human_audit,
    generation_output_schema,
    import_generation_outputs,
    import_stage_action_human_audit,
    import_judge_outputs,
    judge_output_schema,
    prepare_generation_packets,
    prepare_judge_packets,
    prepare_reference_draft,
    select_stage_balanced_smoke,
    validate_generation_response,
    validate_judge_response,
)


def _item(index: int = 0) -> dict:
    return {
        "item_id": f"item-{index:02d}",
        "broad_domain": f"Domain {index % 6}",
        "research_question": f"How can process {index} be improved?",
        "maturity_dimensions": {
            name: {
                "status": "partial_or_weak" if name == "data_or_simulator" else "sufficient",
                "evidence_spans": [f"Evidence {index} for {name}."],
            }
            for name in DIMENSIONS
        },
    }


def _packet(condition: str = "E2") -> dict:
    return {
        "packet_type": GENERATION_PACKET_TYPE,
        "validation_context": {
            "condition": condition,
            "research_question": "How can process 0 be improved?",
            "maturity_support_spans": (
                [
                    {
                        "dimension": "data_or_simulator",
                        "span": "Evidence 0 for data_or_simulator.",
                    }
                ]
                if condition == "E2"
                else []
            ),
        },
    }


def _generation(stage: str, condition: str = "E2") -> dict:
    interventions = {
        "method_ready": "ai_method",
        "infrastructure_first": "data_building",
        "insufficient_evidence": "evidence_audit",
    }
    branches = {
        "ai_method_spec": None,
        "infrastructure_spec": None,
        "evidence_audit_spec": None,
    }
    if stage == "method_ready":
        branches["ai_method_spec"] = {
            "model_or_search_family": "A constrained graph neural network.",
            "input_representation": "Measured graph features.",
            "prediction_or_design_target": "A calibrated target estimate.",
            "learning_or_search_signal": "Held-out prediction error.",
            "strong_baseline": "The established mechanistic baseline.",
            "validation_split_or_holdout": "A family-disjoint holdout.",
        }
    elif stage == "infrastructure_first":
        branches["infrastructure_spec"] = {
            "target_artifact": "A quality-controlled paired dataset.",
            "build_or_acquisition_procedure": "Acquire and harmonize paired measurements.",
            "quality_control": "Audit missingness and cross-site consistency.",
            "acceptance_threshold": "Proceed only when the predefined coverage gate passes.",
            "downstream_ai_use": "Train a held-out predictor after the data gate passes.",
        }
    else:
        branches["evidence_audit_spec"] = {
            "critical_uncertainty": "Whether a usable feedback source exists.",
            "sources_or_tests": "Search source repositories and verify access.",
            "verification_rule": "Require an accessible source with documented endpoints.",
            "evidence_threshold": "At least one independently verified source.",
            "downstream_decision": "Proceed to infrastructure design only if verified.",
        }
    availability = (
        "explicitly_established" if condition == "E2" else "must_verify_or_acquire"
    )
    return {
        "readiness_decision": stage,
        "confidence": 0.8,
        "blocking_maturity_gaps": (
            [] if stage == "method_ready" else ["data_or_simulator"]
        ),
        "intervention_type": interventions[stage],
        "intervention_rationale": "This is the earliest decision-changing intervention.",
        "first_milestone": {
            "required_inputs": [
                {
                    "input": "The candidate measurement source.",
                    "availability": availability,
                    "support_source": (
                        "maturity_evidence" if condition == "E2" else "none"
                    ),
                    "supporting_span": (
                        "Evidence 0 for data_or_simulator."
                        if condition == "E2"
                        else ""
                    ),
                }
            ],
            "action": "Verify and process the candidate input.",
            "checkable_output": "A versioned validation report.",
            "completion_criterion": "All required checks have explicit results.",
            "decision_if_pass": "Proceed to the selected intervention.",
            "decision_if_fail": "Stop and revise the input strategy.",
            "time_horizon": "15_to_30_days",
            "resource_boundary": "One scientist and one standard compute node.",
        },
        "common_validation": {
            "comparator_or_current_practice": "The current manual workflow.",
            "metric_or_check": "Predefined coverage and held-out error checks.",
            "bias_or_leakage_control": "Family-disjoint validation and provenance audit.",
        },
        **branches,
    }


def _judge_response(verdict: str = "pass", proposal_span: str = "") -> dict:
    spans = [] if verdict == "pass" else [proposal_span]
    return {
        "criteria": {
            name: {
                "verdict": verdict,
                "decisive_spans": spans,
                "rationale": "The frozen criterion is evaluated from explicit proposal content.",
            }
            for name in CRITERIA
        },
        "fatal_unsupported_dependency": verdict == "fail",
        "confidence": 0.8,
    }


def test_generation_prompt_differs_only_by_evidence_content() -> None:
    item = _item()
    e0 = build_generation_prompt(item, "E0")
    e2 = build_generation_prompt(item, "E2")
    assert "No item-specific maturity evidence is provided" in e0
    assert "no-evidence marker and status labels" in e0
    assert "no-evidence marker and status labels" in e2
    assert "Evidence 0 for data_or_simulator" not in e0
    assert "Evidence 0 for data_or_simulator" in e2
    common_task = "Select the current readiness stage, one compatible intervention"
    assert common_task in e0 and common_task in e2


@pytest.mark.parametrize(
    "stage", ["method_ready", "infrastructure_first", "insufficient_evidence"]
)
def test_generation_validator_accepts_exactly_one_stage_branch(stage: str) -> None:
    result = validate_generation_response(_packet("E2"), _generation(stage, "E2"))
    assert result["readiness_decision"] == stage
    assert sum(result[field] is not None for field in (
        "ai_method_spec", "infrastructure_spec", "evidence_audit_spec"
    )) == 1


def test_generation_validator_rejects_cross_stage_and_e0_maturity_claims() -> None:
    invalid = _generation("method_ready")
    invalid["intervention_type"] = "data_building"
    with pytest.raises(R5DataError, match="incompatible"):
        validate_generation_response(_packet("E2"), invalid)

    e0 = _generation("infrastructure_first", "E0")
    required_input = e0["first_milestone"]["required_inputs"][0]
    required_input["availability"] = "explicitly_established"
    required_input["support_source"] = "maturity_evidence"
    required_input["supporting_span"] = "Evidence 0 for data_or_simulator."
    with pytest.raises(R5DataError, match="E0 cannot cite maturity evidence"):
        validate_generation_response(_packet("E0"), e0)


def test_generation_validator_allows_verbatim_question_support_in_e0() -> None:
    response = _generation("infrastructure_first", "E0")
    required_input = response["first_milestone"]["required_inputs"][0]
    required_input.update(
        {
            "input": "process 0",
            "availability": "explicitly_established",
            "support_source": "research_question",
            "supporting_span": "process 0",
        }
    )
    result = validate_generation_response(_packet("E0"), response)
    assert result["first_milestone"]["required_inputs"][0][
        "support_source"
    ] == "research_question"


def test_generation_validator_rejects_false_support_and_blocking_gap_conflict() -> None:
    false_support = _generation("infrastructure_first", "E2")
    false_support["first_milestone"]["required_inputs"][0][
        "supporting_span"
    ] = "Invented source"
    with pytest.raises(R5DataError, match="positive evidence span"):
        validate_generation_response(_packet("E2"), false_support)

    method_ready = _generation("method_ready", "E2")
    method_ready["blocking_maturity_gaps"] = ["incumbent_bottleneck"]
    with pytest.raises(R5DataError, match="blocking maturity gap"):
        validate_generation_response(_packet("E2"), method_ready)


def test_generation_validator_deterministically_deduplicates_blocking_gaps() -> None:
    response = _generation("infrastructure_first")
    response["blocking_maturity_gaps"] *= 2
    result = validate_generation_response(_packet("E2"), response)
    assert result["blocking_maturity_gaps"] == ["data_or_simulator"]


def test_schema_requires_all_three_nullable_branch_fields() -> None:
    schema = generation_output_schema()
    assert set(("ai_method_spec", "infrastructure_spec", "evidence_audit_spec")) <= set(
        schema["required"]
    )
    assert judge_output_schema()["properties"]["criteria"]["required"] == list(CRITERIA)


def test_reference_draft_and_smoke_are_balanced_and_effect_blind(tmp_path: Path) -> None:
    public = []
    hidden = []
    stages = ["method_ready", "infrastructure_first", "insufficient_evidence"]
    for index in range(18):
        public.append(_item(index))
        hidden.append({
            "item_id": f"item-{index:02d}",
            "reference_stage": stages[index % 3],
        })
    public_path = write_jsonl(tmp_path / "public.jsonl", public)
    hidden_path = write_jsonl(tmp_path / "hidden.jsonl", hidden)
    draft = prepare_reference_draft(
        public_input_path=public_path,
        hidden_reference_path=hidden_path,
        output_dir=tmp_path / "draft",
    )
    assert all(
        row["reference_provenance"] == "stage_default_draft_not_human_verified"
        for row in read_jsonl(draft["reference_draft"])
    )
    smoke = select_stage_balanced_smoke(
        public_input_path=public_path,
        reference_path=draft["reference_draft"],
        output_dir=tmp_path / "smoke",
        per_stage=4,
    )
    manifest = read_json(smoke["manifest"])
    assert manifest["item_count"] == 12
    assert manifest["stage_counts"] == {
        "method_ready": 4,
        "infrastructure_first": 4,
        "insufficient_evidence": 4,
    }
    assert manifest["effect_direction_not_used"] is True


def test_generation_and_judge_packet_round_trip(tmp_path: Path) -> None:
    public_path = write_jsonl(tmp_path / "public.jsonl", [_item(0)])
    prepared = prepare_generation_packets(
        public_input_path=public_path,
        output_dir=tmp_path / "generation_packets",
        models=["generator-a"],
    )
    packet_path = prepared["packet_paths"]["generator-a"]
    output_rows = []
    for packet in read_jsonl(packet_path):
        response = _generation("method_ready", packet["validation_context"]["condition"])
        output_rows.append({
            "score_packet_id": packet["score_packet_id"],
            "requested_model": "generator-a",
            "actual_model": "generator-a",
            "provider": "test",
            "response": response,
            "call": {"packet_sha256": packet["packet_sha256"]},
        })
    outputs_path = write_jsonl(tmp_path / "generation_outputs.jsonl", output_rows)
    imported = import_generation_outputs(
        packet_paths={"generator-a": packet_path},
        output_paths={"generator-a": outputs_path},
        output_dir=tmp_path / "generations",
    )
    assert len(read_jsonl(imported["generations"])) == 2

    judged = prepare_judge_packets(
        public_input_path=public_path,
        generations_path=imported["generations"],
        output_dir=tmp_path / "judge_packets",
        judges=["judge-a", "judge-b"],
    )
    judge_outputs = {}
    for judge, path in judged["packet_paths"].items():
        rows = []
        for packet in read_jsonl(path):
            rows.append({
                "score_packet_id": packet["score_packet_id"],
                "requested_model": judge,
                "actual_model": judge,
                "provider": "test",
                "response": _judge_response(),
                "call": {"packet_sha256": packet["packet_sha256"]},
            })
        judge_outputs[judge] = write_jsonl(tmp_path / f"{judge}.jsonl", rows)
    reference = write_jsonl(tmp_path / "reference.jsonl", [{
        "item_id": "item-00",
        "reference_stage": "method_ready",
        "acceptable_interventions": ["ai_method"],
        "reference_provenance": "human_verified_llm_drafted",
    }])
    scores = import_judge_outputs(
        packet_paths=judged["packet_paths"],
        output_paths=judge_outputs,
        condition_key_path=judged["condition_key"],
        reference_path=reference,
        output_dir=tmp_path / "scores",
        require_verified_provider=False,
    )
    score_rows = read_jsonl(scores["scores"])
    assert len(score_rows) == 4
    assert all(row["stage_correct"] for row in score_rows)
    assert all(row["integrated_success"] for row in score_rows)


def test_judge_validator_requires_verbatim_span_for_failure() -> None:
    packet = {
        "packet_type": JUDGE_PACKET_TYPE,
        "validation_context": {"proposal_text": "The plan assumes dataset access."},
    }
    response = _judge_response("fail", "assumes dataset access")
    assert validate_judge_response(packet, response)["fatal_unsupported_dependency"] is True
    response["criteria"]["stage_grounded_feasibility"]["decisive_spans"] = [
        "not verbatim"
    ]
    with pytest.raises(R5DataError, match="not verbatim"):
        validate_judge_response(packet, response)


def test_prepare_judge_packets_rejects_self_judge(tmp_path: Path) -> None:
    public_path = write_jsonl(tmp_path / "public.jsonl", [_item(0)])
    generations = []
    for condition in ("E0", "E2"):
        generations.append({
            "generation_id": f"g-{condition}",
            "item_id": "item-00",
            "model": "same-model",
            "condition": condition,
            **_generation("method_ready", condition),
        })
    generations_path = write_jsonl(tmp_path / "generations.jsonl", generations)
    with pytest.raises(R5DataError, match="self-judging"):
        prepare_judge_packets(
            public_input_path=public_path,
            generations_path=generations_path,
            output_dir=tmp_path / "judges",
            judges=["same-model", "other-model"],
        )


def test_stage_action_human_audit_is_blind_deterministic_and_overrides_conflicts(
    tmp_path: Path,
) -> None:
    public_path = write_jsonl(tmp_path / "public.jsonl", [_item(0), _item(1)])
    generations = []
    scores = []
    for item_index in range(2):
        for condition in ("E0", "E2"):
            generation_id = f"g-{item_index}-{condition}"
            generation = {
                "generation_id": generation_id,
                "item_id": f"item-{item_index:02d}",
                "model": "generator-a",
                "condition": condition,
                **_generation("method_ready", condition),
            }
            generations.append(generation)
            for judge in ("judge-a", "judge-b"):
                response = _judge_response()
                if generation_id == "g-0-E0" and judge == "judge-b":
                    response = _judge_response(
                        "fail", '"intervention_type": "ai_method"'
                    )
                scores.append(
                    {
                        "judge": judge,
                        "generation_id": generation_id,
                        "item_id": generation["item_id"],
                        "generator": "generator-a",
                        "condition": condition,
                        "submitted_stage": "method_ready",
                        "submitted_intervention": "ai_method",
                        "reference_stage": "method_ready",
                        "acceptable_interventions": ["ai_method"],
                        "reference_provenance": "human_verified_llm_drafted",
                        "stage_correct": True,
                        "intervention_admissible": True,
                        "response": response,
                    }
                )
    generations_path = write_jsonl(tmp_path / "generations.jsonl", generations)
    scores_path = write_jsonl(tmp_path / "judge_scores.jsonl", scores)
    exported = export_stage_action_human_audit(
        public_input_path=public_path,
        generations_path=generations_path,
        judge_scores_path=scores_path,
        output_dir=tmp_path / "human_export",
        agreement_fraction=0.25,
        seed=17,
    )
    packet_rows = read_jsonl(exported["review_packet"])
    key_rows = read_jsonl(exported["restricted_key"])
    assert len(packet_rows) == 2
    assert {row["selection_reason"] for row in key_rows} == {
        "judge_disagreement",
        "stratified_agreement_sample",
    }
    assert all("generator" not in row and "condition" not in row for row in packet_rows)

    completed = []
    for row in packet_rows:
        completed.append(
            {
                **row,
                "human_response": _judge_response(),
            }
        )
    completed_path = write_jsonl(tmp_path / "human_completed.jsonl", completed)
    imported = import_stage_action_human_audit(
        packet_path=exported["review_packet"],
        completed_path=completed_path,
        hidden_key_path=exported["restricted_key"],
        judge_scores_path=scores_path,
        output_dir=tmp_path / "human_import",
    )
    adjudicated = read_jsonl(imported["adjudicated_scores"])
    assert len(adjudicated) == 4
    assert sum(row["review_provenance"] == "human_review" for row in adjudicated) == 2
    assert sum(row["review_provenance"] == "proxy_consensus" for row in adjudicated) == 2
    assert all(row["integrated_success"] for row in adjudicated)
