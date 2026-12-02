from __future__ import annotations

import csv
import json
import sqlite3
from collections import Counter
from pathlib import Path

import pytest

from analysis.agent123_pipeline.agent1 import (
    EXPECTED_RUN_COUNT,
    build_agent1_analysis,
    load_agent1_run,
    load_filter_summary,
    load_topic_catalog,
)
from analysis.agent123_pipeline.common import AnalysisError


def _cluster(
    canonical: str,
    *,
    rank: int,
    domain: str,
    topic_id: str,
    total: int = 12,
    tractability: int = 2,
    evidence_gap: int = 3,
    novelty: int = 2,
    importance: int = 2,
    cross_paper_support: int = 3,
) -> dict:
    return {
        "rank": rank,
        "canonical_problem": canonical,
        "domain": domain,
        "topic_id": topic_id,
        "candidate_count": 1,
        "source_count": 1,
        "score": {
            "total": total,
            "novelty": novelty,
            "importance": importance,
            "tractability": tractability,
            "evidence_gap": evidence_gap,
            "cross_paper_support": cross_paper_support,
            "reasoning": "Synthetic score.",
            "backend": "openrouter",
        },
        "aliases": [],
        "supporting_source_ids": [f"source:{domain}:{rank}"],
    }


def _write_run(
    runs_root: Path,
    run_id: str,
    *,
    candidates: list[tuple[str, str | None]],
    full: list[dict],
    opened: list[dict],
    raw_count: int,
    source_count: int,
) -> None:
    run_dir = runs_root / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "ranked_clusters.json").write_text(
        json.dumps(full), encoding="utf-8"
    )
    (run_dir / "ranked_clusters.open.filtered.json").write_text(
        json.dumps(opened), encoding="utf-8"
    )
    connection = sqlite3.connect(run_dir / "problem_observatory.sqlite3")
    connection.execute(
        "CREATE TABLE candidate_problems "
        "(candidate_problem TEXT NOT NULL, question_type TEXT)"
    )
    connection.executemany(
        "INSERT INTO candidate_problems(candidate_problem, question_type) VALUES (?, ?)",
        candidates,
    )
    connection.execute(
        "CREATE TABLE runs "
        "(raw_record_count INTEGER, source_record_count INTEGER, candidate_count INTEGER)"
    )
    connection.execute(
        "INSERT INTO runs VALUES (?, ?, ?)",
        (raw_count, source_count, len(candidates)),
    )
    connection.commit()
    connection.close()


def _write_summary(path: Path, rows: list[tuple[str, str, int, int, int]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["subfield", "run_id", "total", "kept", "pct"])
        writer.writerows(rows)


def _build_fixture(tmp_path: Path) -> dict[str, Path]:
    runs_root = tmp_path / "runs/agent1"
    first_id = "20260101T000000Z-first"
    second_id = "20260102T000000Z-second"

    shared_first = _cluster(
        "How can shared task be solved?",
        rank=1,
        domain="Control",
        topic_id="T1",
    )
    invalid = _cluster(
        "Why does invalid type remain visible?",
        rank=2,
        domain="Control",
        topic_id="T2",
        total=5,
        tractability=1,
        evidence_gap=1,
        novelty=1,
        importance=1,
        cross_paper_support=1,
    )
    _write_run(
        runs_root,
        first_id,
        candidates=[
            (shared_first["canonical_problem"], "mechanistic"),
            (invalid["canonical_problem"], "thechanistic"),
        ],
        full=[shared_first, invalid],
        opened=[shared_first],
        raw_count=10,
        source_count=9,
    )

    shared_second = _cluster(
        "How can shared task be solved?",
        rank=1,
        domain="Biology",
        topic_id="T1",
    )
    missing = _cluster(
        "What remains to be measured?",
        rank=2,
        domain="Biology",
        topic_id="T3",
    )
    _write_run(
        runs_root,
        second_id,
        candidates=[
            (shared_second["canonical_problem"], "empirical"),
            (missing["canonical_problem"], None),
        ],
        full=[shared_second, missing],
        opened=[shared_second, missing],
        raw_count=20,
        source_count=20,
    )

    summary = tmp_path / "filter_summary.tsv"
    _write_summary(
        summary,
        [
            ("Control", first_id, 2, 1, 50),
            ("Biology", second_id, 2, 2, 100),
        ],
    )
    catalog = tmp_path / "topics.json"
    catalog.write_text(
        json.dumps(
            [
                {
                    "topic_id": "T1",
                    "display_name": "Control topic",
                    "field": "Engineering",
                    "subfield": "Control",
                    "domain_label": "Physical Sciences",
                },
                {
                    "topic_id": "T2",
                    "display_name": "Medical topic",
                    "field": "Medicine",
                    "subfield": "Other Medicine",
                    "domain_label": "Health Sciences",
                },
                {
                    "topic_id": "T3",
                    "display_name": "Biology topic",
                    "field": "Biology",
                    "subfield": "Biology",
                    "domain_label": "Life Sciences",
                },
            ]
        ),
        encoding="utf-8",
    )
    queue = tmp_path / "full20k_input.filtered.json"
    queue.write_text(
        json.dumps({"clusters": [shared_first, missing]}), encoding="utf-8"
    )
    return {
        "runs_root": runs_root,
        "summary": summary,
        "catalog": catalog,
        "queue": queue,
    }


def _by_value(rows: list[dict]) -> dict[str, dict]:
    return {str(row["value"]): row for row in rows}


def test_build_agent1_analysis_reconciles_scopes_types_and_retention(
    tmp_path: Path,
) -> None:
    fixture = _build_fixture(tmp_path)

    result = build_agent1_analysis(
        runs_root=fixture["runs_root"],
        filter_summary_path=fixture["summary"],
        topic_catalog_path=fixture["catalog"],
        queue_path=fixture["queue"],
        expected_run_count=None,
    )

    assert result["funnel"]["counts"] == {
        "raw_records": 30,
        "source_records": 29,
        "candidate_problems": 4,
        "clusters": 4,
        "open_clusters": 3,
        "agent2_queue": 2,
    }
    full = result["rows"]["full"]
    opened = result["rows"]["open"]
    queue = result["rows"]["queue"]
    assert [len(full), len(opened), len(queue)] == [4, 3, 2]
    assert Counter(row["question_type"] for row in full) == {
        "mechanistic": 1,
        "empirical": 1,
        "missing": 1,
        "invalid": 1,
    }
    assert all("question_form" not in row for row in full)
    assert all("why" not in row for row in full)

    # The queue generator chooses the first lexicographic source run before
    # exact canonical dedup.  The duplicate's semantic type is therefore the
    # first run's mechanistic label, not a cross-run fallback or majority.
    assert queue[0]["source_run_id"] == "20260101T000000Z-first"
    assert queue[0]["question_type"] == "mechanistic"
    assert queue[0]["queue_source_candidate_count"] == 2
    assert queue[0]["queue_source_ambiguous"] is True
    assert queue[0]["queue_source_question_types"] == [
        "empirical",
        "mechanistic",
    ]
    assert queue[0]["queue_source_type_conflict"] is True
    assert queue[0]["entity_key"] == full[0]["entity_key"]

    types = _by_value(result["tables"]["agent1_question_type"])
    assert types["mechanistic"]["full_count"] == 1
    assert types["mechanistic"]["open_count"] == 1
    assert types["mechanistic"]["queue_count"] == 1
    assert types["empirical"]["queue_count"] == 0
    assert types["invalid"]["open_retention_rate"] == 0.0
    assert types["theoretical"]["full_count"] == 0
    assert result["tables"]["agent1_rows"] == full

    # Two rows intentionally disagree with their topic-catalogue subfield:
    # the invalid T2 row and the second run's duplicate T1 row.
    assert result["qa"]["topic_mapping"][
        "run_subfield_topic_mismatch_rows"
    ] == 2
    assert result["qa"]["question_type_counts"]["invalid"] == 1
    assert result["qa"]["invalid_question_type_raw_counts"] == {
        "thechanistic": 1
    }
    assert result["qa"]["open_filter"]["eligible_full_rows"] == 3
    assert result["qa"]["open_filter"]["selected_open_rows"] == 3
    assert result["qa"]["open_filter"]["selected_failure_reason_counts"] == {}
    assert result["qa"]["open_filter"]["false_positive_rows"] == 0
    assert result["qa"]["open_filter"]["false_negative_rows"] == 0
    assert result["qa"]["queue_provenance"]["deduplicated_open_rows"] == 1
    assert result["qa"]["queue_provenance"]["semantic_type_conflict_rows"] == 1


@pytest.mark.parametrize(
    "candidate_rows",
    [
        [],
        [("Exact question?", "empirical")] * 2,
        [("Exact question? ", "empirical")],
    ],
)
def test_same_run_candidate_join_fails_on_zero_or_multiple_matches(
    tmp_path: Path,
    candidate_rows: list[tuple[str, str]],
) -> None:
    runs_root = tmp_path / "runs"
    run_id = "20260101T000000Z-test"
    cluster = _cluster(
        "Exact question?", rank=1, domain="Control", topic_id="T1"
    )
    _write_run(
        runs_root,
        run_id,
        candidates=candidate_rows,
        full=[cluster],
        opened=[cluster],
        raw_count=1,
        source_count=1,
    )
    catalog_path = tmp_path / "topics.json"
    catalog_path.write_text(
        json.dumps(
            [{"topic_id": "T1", "field": "Engineering", "subfield": "Control"}]
        ),
        encoding="utf-8",
    )
    run_spec = {
        "run_id": run_id,
        "run_subfield": "Control",
        "expected_full_count": 1,
        "expected_open_count": 1,
        "reported_open_pct": 100,
    }

    with pytest.raises(AnalysisError, match="exact candidate join"):
        load_agent1_run(
            run_spec,
            runs_root=runs_root,
            topic_catalog=load_topic_catalog(catalog_path),
        )


def test_filter_summary_requires_frozen_181_run_denominator(tmp_path: Path) -> None:
    summary = tmp_path / "filter_summary.tsv"
    _write_summary(summary, [("Control", "one", 1, 1, 100)])

    with pytest.raises(
        AnalysisError, match=f"expected exactly {EXPECTED_RUN_COUNT} frozen Agent1 runs"
    ):
        load_filter_summary(summary)

    rows = load_filter_summary(summary, expected_run_count=None)
    assert rows[0]["run_subfield"] == "Control"


def test_open_snapshot_must_exactly_reproduce_frozen_rule(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"
    run_id = "20260101T000000Z-test"
    eligible = _cluster(
        "Eligible exact question?", rank=1, domain="Control", topic_id="T1"
    )
    _write_run(
        runs_root,
        run_id,
        candidates=[(eligible["canonical_problem"], "empirical")],
        full=[eligible],
        opened=[],
        raw_count=1,
        source_count=1,
    )
    catalog_path = tmp_path / "topics.json"
    catalog_path.write_text(
        json.dumps(
            [{"topic_id": "T1", "field": "Engineering", "subfield": "Control"}]
        ),
        encoding="utf-8",
    )
    run_spec = {
        "run_id": run_id,
        "run_subfield": "Control",
        "expected_full_count": 1,
        "expected_open_count": 0,
        "reported_open_pct": 0,
    }

    with pytest.raises(AnalysisError, match="OPEN snapshot does not reproduce"):
        load_agent1_run(
            run_spec,
            runs_root=runs_root,
            topic_catalog=load_topic_catalog(catalog_path),
        )
