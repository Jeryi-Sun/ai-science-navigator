from __future__ import annotations

import json

import pytest

from analysis.agent123_pipeline.common import AnalysisError
from analysis.agent123_pipeline.pipeline import (
    _normalise_figure_metadata,
    build_tables,
)
from analysis.agent123_pipeline.snapshot import snapshot_artifact_inventory


def _agent1_row(
    question_type: str,
    *,
    field: str,
    subfield: str,
    selected: bool,
    queued: bool,
) -> dict:
    return {
        "question_type": question_type,
        "openalex_field": field,
        "openalex_subfield": subfield,
        "open_selected": selected,
        "queue_selected": queued,
    }


def test_build_tables_keeps_independent_stage_denominators() -> None:
    full = [
        _agent1_row(
            "empirical", field="Field A", subfield="Subfield A", selected=True, queued=True
        ),
        _agent1_row(
            "empirical", field="Field A", subfield="Subfield A", selected=False, queued=False
        ),
        _agent1_row(
            "mechanistic", field="Field B", subfield="Subfield B", selected=True, queued=True
        ),
        _agent1_row(
            "missing", field="Field B", subfield="Subfield B", selected=False, queued=False
        ),
    ]
    selected = [full[0], full[2]]
    queue = [full[0], full[2]]
    agent1 = {
        "rows": {"full": full, "open": selected, "queue": queue},
        "run_manifest": [{"run_id": "run-a"}],
        "funnel": {
            "stages": [
                {"stage": "clusters", "count": 4},
                {"stage": "open_clusters", "count": 2},
                {"stage": "agent2_queue", "count": 2},
            ]
        },
    }
    agent2 = {
        "summary": {"canonical_count": 1, "pending_count": 1},
        "canonical": [
            {
                "question_type": "empirical",
                "search_space_evidence_nonempty": True,
                "objective_function_evidence_nonempty": True,
                "data_or_simulator_evidence_nonempty": False,
                "existing_ai_attempts_nonempty": False,
                "current_bottlenecks_nonempty": True,
                "validation_path_nonempty": True,
            }
        ],
        "aggregates": {
            "by_type": [
                {
                    "question_type": "empirical",
                    "count": 1,
                    "search_space_evidence_nonempty_count": 1,
                    "search_space_evidence_nonempty_rate": 1.0,
                    "objective_function_evidence_nonempty_count": 1,
                    "objective_function_evidence_nonempty_rate": 1.0,
                    "data_or_simulator_evidence_nonempty_count": 0,
                    "data_or_simulator_evidence_nonempty_rate": 0.0,
                    "existing_ai_attempts_nonempty_count": 0,
                    "existing_ai_attempts_nonempty_rate": 0.0,
                    "current_bottlenecks_nonempty_count": 1,
                    "current_bottlenecks_nonempty_rate": 1.0,
                    "validation_path_nonempty_count": 1,
                    "validation_path_nonempty_rate": 1.0,
                }
            ]
        },
        "source_specs": [],
        "source_counts": {},
    }
    agent3 = {
        "summary": {
            "main_count": 0,
            "managed_complete_run_count": 0,
            "legacy_excluded_run_count": 0,
        },
        "aggregates": {"by_type": []},
        "progress": [],
        "legacy_exclusions": [],
        "invalid_exclusions": [],
    }

    tables = build_tables(agent1, agent2, agent3)
    overall = {row["question_type"]: row for row in tables["question_type_overall"]}
    retention = {row["question_type"]: row for row in tables["agent1_type_retention"]}
    completion = {row["question_type"]: row for row in tables["agent2_completion_by_type"]}

    assert overall["empirical"]["count"] == 2
    assert overall["empirical"]["pct_all"] == 50.0
    assert overall["missing"]["pct_valid_only"] is None
    assert retention["empirical"]["retention_pct"] == 50.0
    assert completion["empirical"]["completion_pct"] == 100.0
    assert completion["mechanistic"]["completion_pct"] == 0.0
    assert tables["stage_funnel"][-1]["status"] == "unavailable"


def test_openalex_hierarchy_children_sum_to_parent() -> None:
    full = [
        _agent1_row("empirical", field="F", subfield="S1", selected=True, queued=True),
        _agent1_row("applied", field="F", subfield="S1", selected=False, queued=False),
        _agent1_row("theoretical", field="F", subfield="S2", selected=True, queued=True),
    ]
    agent1 = {
        "rows": {"full": full, "open": [full[0], full[2]], "queue": [full[0], full[2]]},
        "run_manifest": [],
        "funnel": {"stages": []},
    }
    agent2 = {
        "summary": {"canonical_count": 0, "pending_count": 2},
        "canonical": [],
        "aggregates": {"by_type": []},
        "source_specs": [],
        "source_counts": {},
    }
    agent3 = {
        "summary": {"main_count": 0, "managed_complete_run_count": 0, "legacy_excluded_run_count": 0},
        "aggregates": {"by_type": []},
        "progress": [],
        "legacy_exclusions": [],
        "invalid_exclusions": [],
    }
    hierarchy = build_tables(agent1, agent2, agent3)["openalex_hierarchy"]
    assert sum(row["full_count"] for row in hierarchy) == len(full)
    assert sum(row["open_count"] for row in hierarchy) == 2
    assert sum(row["queue_count"] for row in hierarchy) == 2


def test_figure_metadata_is_publishable_and_recursively_complete(tmp_path) -> None:
    snapshot_root = tmp_path / ".semantic-v6.building-example"
    figures_root = snapshot_root / "figures"
    detail = figures_root / "field_details" / "field_01_detail.png"
    source = figures_root / "field_details" / "source_data" / "field_01_detail.csv"
    interactive = figures_root / "hierarchy.html"
    recursive_only = figures_root / "field_details" / "extra.svg"
    for path in (detail, source, interactive, recursive_only):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(path.name, encoding="utf-8")

    metadata = [
        {
            "name": "field_details/field_01_detail",
            "kind": "static_figure",
            "family": "field_detail",
            "field": "Field A",
            "field_index": 1,
            "field_count": 1,
            "files": {"png": str(detail)},
            "source_data": str(source),
            "source_row_count": 1,
        },
        {
            "name": "hierarchy_interactive",
            "kind": "interactive_html",
            "files": {"html": str(interactive)},
            "source_data": str(source),
            "source_row_count": 1,
        },
    ]
    normalised, discovered = _normalise_figure_metadata(
        metadata,
        snapshot_root=snapshot_root,
        figures_root=figures_root,
    )

    manifest_fragment = {
        "figures": normalised,
        "figure_files": [
            path.relative_to(snapshot_root).as_posix() for path in discovered
        ],
        "artifacts": snapshot_artifact_inventory(discovered, snapshot_root),
    }
    encoded = json.dumps(manifest_fragment)
    assert ".building-" not in encoded
    assert normalised[0]["files"]["png"] == (
        "figures/field_details/field_01_detail.png"
    )
    assert normalised[0]["source_data"] == (
        "figures/field_details/source_data/field_01_detail.csv"
    )
    assert normalised[1]["files"]["html"] == "figures/hierarchy.html"
    assert recursive_only.resolve() in discovered


def test_figure_metadata_rejects_duplicate_names(tmp_path) -> None:
    figures_root = tmp_path / "figures"
    figure = figures_root / "same.png"
    source = figures_root / "source_data" / "same.csv"
    for path in (figure, source):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(path.name, encoding="utf-8")
    artifact = {
        "name": "same",
        "files": {"png": str(figure)},
        "source_data": str(source),
    }
    with pytest.raises(AnalysisError, match="duplicate figure artifact name"):
        _normalise_figure_metadata(
            [artifact, artifact],
            snapshot_root=tmp_path,
            figures_root=figures_root,
        )


def test_figure_metadata_rejects_incomplete_field_detail_family(tmp_path) -> None:
    figures_root = tmp_path / "figures"
    figure = figures_root / "field_details" / "field_01.png"
    source = figures_root / "source_data" / "field_details" / "field_01.csv"
    for path in (figure, source):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(path.name, encoding="utf-8")
    with pytest.raises(AnalysisError, match="incomplete field_detail artifact family"):
        _normalise_figure_metadata(
            [
                {
                    "name": "field_details/field_01",
                    "kind": "static_figure",
                    "family": "field_detail",
                    "field": "Field A",
                    "field_index": 1,
                    "field_count": 2,
                    "files": {"png": str(figure)},
                    "source_data": str(source),
                }
            ],
            snapshot_root=tmp_path,
            figures_root=figures_root,
        )
