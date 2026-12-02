from __future__ import annotations

import json
from pathlib import Path

import pytest

from analysis.agent123_pipeline.agent2 import SourceSpec as Agent2SourceSpec
from analysis.agent123_pipeline.agent2 import analyze_agent2
from analysis.agent123_pipeline.agent3 import RunSpec, analyze_agent3, derive_overall_class
from analysis.agent123_pipeline.common import AnalysisError


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def _dossier(
    problem: str,
    domain: str,
    *,
    missing: list[str] | None = None,
    complete: bool = True,
    citations: str = "[S1]",
) -> dict:
    evidence = "Documented evidence " + citations if complete else ""
    return {
        "problem_name": problem,
        "domain": domain,
        "problem_description": "A concrete research problem.",
        "search_space_evidence": evidence,
        "objective_function_evidence": evidence,
        "data_or_simulator_evidence": evidence,
        "existing_ai_attempts": evidence,
        "current_bottlenecks": evidence,
        "validation_path": evidence,
        "missing_evidence": list(missing or []),
        "references": [
            {
                "source_id": "S1",
                "title": "Primary evidence",
                "url": "https://doi.org/10.1000/test",
            }
        ],
        "search_trace": [
            {
                "round": 1,
                "tool": "web_evidence",
                "criterion": "objective",
                "query": "test query",
                "thought": "find primary evidence",
                "got": 1,
            }
        ],
        "topic_id": "T1",
    }


def _queue_row(problem: str, domain: str, question_type: str, *, field: str, subfield: str) -> dict:
    return {
        "canonical_problem": problem,
        "cluster_domain": domain,
        "question_type": question_type,
        "question_type_raw": question_type,
        "openalex_field": field,
        "openalex_subfield": subfield,
        "run_subfield": subfield,
    }


def test_agent2_explicit_sources_deduplicate_join_and_profile(tmp_path: Path) -> None:
    low_path = tmp_path / "low.jsonl"
    high_path = tmp_path / "high.jsonl"
    low = _dossier("Problem A", "Physics", missing=["data"], complete=False)
    high = _dossier("  Problem  A ", "PHYSICS", citations="[S1,S2]")
    second = _dossier(
        "Problem B",
        "Biology",
        missing=["data", "No public benchmark was identified."],
    )
    failed = _dossier("Rejected record", "Physics")
    failed["status"] = "stub"
    _write_jsonl(low_path, [low])
    _write_jsonl(high_path, [high, second, failed])

    queue = [
        _queue_row("Problem A", "Physics", "empirical", field="Physical Sciences", subfield="Physics"),
        _queue_row("Problem B", "Biology", "mechanistic", field="Life Sciences", subfield="Biology"),
        _queue_row("Problem C", "Chemistry", "missing", field="Physical Sciences", subfield="Chemistry"),
    ]
    queue[2]["question_type_raw"] = ""
    result = analyze_agent2(
        tmp_path,
        [
            Agent2SourceSpec(source_id="low", path="low.jsonl", artifact_status="completed"),
            Agent2SourceSpec(source_id="high", path="high.jsonl", artifact_status="partial"),
        ],
        queue,
    )

    assert result["summary"] == {
        **result["summary"],
        "queue_count": 3,
        "raw_count": 4,
        "parsed_raw_count": 4,
        "canonical_count": 2,
        "duplicate_count": 1,
        "exclusion_count": 1,
        "pending_count": 1,
        "agent2_to_agent1_joined": 2,
        "agent2_to_agent1_orphans": 0,
        "agent2_to_agent1_join_coverage": 1.0,
    }
    by_problem = {row["problem_name"].strip(): row for row in result["canonical"]}
    selected = by_problem["Problem  A"]
    assert selected["source_id"] == "high"
    assert selected["question_type"] == "empirical"
    assert selected["field"] == "Physical Sciences"
    assert selected["citation_count"] == 2
    assert selected["closed_citation_count"] == 1
    assert selected["citation_closure"] == pytest.approx(0.5)
    assert selected["search_trace_count"] == 1

    second_row = by_problem["Problem B"]
    assert second_row["missing_flags"] == ["data_or_simulator"]
    assert second_row["missing_notes"] == ["No public benchmark was identified."]
    assert result["pending"][0]["problem_name"] == "Problem C"
    assert result["pending"][0]["question_type"] == "missing"
    assert result["exclusions"][0]["reason"] == "failed_or_stub_output"
    type_counts = {
        row["question_type"]: row["count"] for row in result["aggregates"]["by_type"]
    }
    assert type_counts == {"empirical": 1, "mechanistic": 1}


def test_agent2_requires_complete_agent1_join(tmp_path: Path) -> None:
    source = tmp_path / "dossiers.jsonl"
    _write_jsonl(source, [_dossier("Orphan", "Physics")])
    queue = [
        _queue_row("Different", "Physics", "applied", field="Physical Sciences", subfield="Physics")
    ]
    with pytest.raises(AnalysisError, match="join is not 100%"):
        analyze_agent2(
            tmp_path,
            [Agent2SourceSpec(source_id="source", path="dossiers.jsonl")],
            queue,
        )


def _ranked_row(
    run_id: str,
    item_id: str,
    klass: str,
    scores: tuple[int, int, int, int, int],
    *,
    rank: int,
) -> dict:
    search, objective, data, bottleneck, quality = scores
    return {
        "run_id": run_id,
        "rank": rank,
        "item_id": item_id,
        "overall_class": klass,
        "search_space_score": search,
        "objective_clarity_score": objective,
        "data_or_simulator_score": data,
        "incumbent_bottleneck_score": bottleneck,
        "evidence_quality_score": quality,
        "source_id": "agent2_source",
        "source_type": "source_curated",
        "agent2_model": "model-a2",
        "agent2_run_id": "agent2-run",
        "judge_provider": "openrouter",
        "judge_model": "model-a3",
        "requested_model": "model-a3",
        "prompt_version": "prompt-v1",
        "rubric_version": "rubric-v1",
    }


def _managed_run(
    root: Path,
    run_id: str,
    status: str,
    rows: list[dict],
    *,
    total: int | None = None,
    completed: int | None = None,
    unresolved: int = 0,
) -> Path:
    run_dir = root / run_id
    run_dir.mkdir(parents=True)
    manifest = {
        "run_id": run_id,
        "status": status,
        "total": len(rows) if total is None else total,
        "completed": len(rows) if completed is None else completed,
        "unresolved_failures": unresolved,
    }
    (run_dir / "run_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    if rows:
        _write_jsonl(run_dir / "ranked.jsonl", rows)
    return run_dir


def test_agent3_only_managed_complete_enters_main(tmp_path: Path) -> None:
    complete_rows = [
        _ranked_row("complete", "a3_one", "A", (4, 4, 4, 4, 4), rank=1),
        _ranked_row("complete", "a3_two", "D", (2, 2, 2, 2, 5), rank=2),
    ]
    _managed_run(tmp_path, "complete", "complete", complete_rows)
    incomplete = _managed_run(
        tmp_path,
        "partial",
        "incomplete",
        [_ranked_row("partial", "a3_partial", "C", (3, 2, 2, 2, 2), rank=1)],
        total=3,
        completed=1,
        unresolved=1,
    )
    _write_jsonl(incomplete / "assessments.jsonl", [{"item_id": "a3_partial"}])
    _write_jsonl(incomplete / "failures.jsonl", [{"item_id": "a3_failed"}])
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    _write_jsonl(legacy / "ranked.jsonl", [{"overall_class": "A"}])

    context = [
        {"item_id": "a3_one", "entity_key": "one", "question_type": "empirical", "type": "empirical", "field": "F1", "subfield": "S1"},
        {"item_id": "a3_two", "entity_key": "two", "question_type": "mechanistic", "type": "mechanistic", "field": "F2", "subfield": "S2"},
    ]
    result = analyze_agent3(
        [
            RunSpec(path="complete", source_id="production"),
            RunSpec(path="partial", source_id="partial"),
            RunSpec(path="legacy", source_id="legacy"),
        ],
        input_path=tmp_path,
        agent2_rows=context,
    )

    assert [row["item_id"] for row in result["main"]] == ["a3_one", "a3_two"]
    assert result["summary"]["managed_complete_run_count"] == 1
    assert result["summary"]["managed_incomplete_run_count"] == 1
    assert result["summary"]["legacy_excluded_run_count"] == 1
    assert result["progress"][0]["completed"] == 1
    assert result["progress"][0]["completion_rate"] == pytest.approx(1 / 3)
    assert result["progress"][0]["quarantined_ranked_count"] == 1
    assert result["legacy_exclusions"][0]["reason"] == "legacy_missing_managed_manifest"
    assert result["aggregates"]["overall"]["class_A_count"] == 1
    assert result["aggregates"]["overall"]["class_D_count"] == 1
    assert result["aggregates"]["overall"]["search_space_score_mean"] == 3.0
    by_type = {
        row["question_type"]: row for row in result["aggregates"]["by_type"]
    }
    assert by_type["empirical"]["class_A_count"] == 1
    assert result["aggregates"]["by_agent2_model"][0]["agent2_model"] == "model-a2"


def test_agent3_invalid_complete_run_is_atomically_excluded(tmp_path: Path) -> None:
    mismatched = _ranked_row("bad", "a3_bad", "A", (1, 1, 1, 1, 1), rank=1)
    _managed_run(tmp_path, "bad", "complete", [mismatched])
    result = analyze_agent3([RunSpec(path="bad")], input_path=tmp_path)
    assert result["main"] == []
    assert result["summary"]["invalid_managed_run_count"] == 1
    assert result["invalid_exclusions"][0]["reasons"] == ["invalid_ranked_rows"]
    assert result["invalid_exclusions"][0]["row_errors"][0]["errors"] == [
        "overall_class_score_mismatch"
    ]


def test_agent3_frozen_class_rule() -> None:
    assert derive_overall_class(4, 4, 4, 4, 4) == "A"
    assert derive_overall_class(4, 4, 3, 3, 3) == "B"
    assert derive_overall_class(3, 2, 2, 1, 2) == "C"
    assert derive_overall_class(2, 2, 2, 5, 5) == "D"
