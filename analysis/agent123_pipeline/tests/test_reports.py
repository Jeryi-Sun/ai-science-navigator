from __future__ import annotations

from analysis.agent123_pipeline.reports import (
    NATURE_MAIN_FIGURE_STEM,
    generate_reports,
)


def test_hierarchy_report_uses_observed_field_subfield_pairs(tmp_path) -> None:
    tables = {
        "question_type_overall": [
            {"question_type": "empirical", "count": 74_056},
            {"question_type": "methodological", "count": 54_633},
            {"question_type": "mechanistic", "count": 43_718},
            {"question_type": "applied", "count": 29_169},
            {"question_type": "theoretical", "count": 19_294},
            {"question_type": "missing", "count": 943},
            {"question_type": "invalid", "count": 11},
        ],
        "stage_funnel": [],
        "agent1_type_retention": [
            {"question_type": "empirical", "full_count": 74_056, "open_count": 6_271},
            {"question_type": "methodological", "full_count": 54_633, "open_count": 6_466},
            {"question_type": "mechanistic", "full_count": 43_718, "open_count": 7_673},
            {"question_type": "applied", "full_count": 29_169, "open_count": 2_764},
            {"question_type": "theoretical", "full_count": 19_294, "open_count": 1_865},
            {"question_type": "missing", "full_count": 943, "open_count": 74},
            {"question_type": "invalid", "full_count": 11, "open_count": 2},
        ],
        "agent2_completion_by_type": [],
        "agent2_evidence_by_type": [],
        "agent3_class_by_type": [],
        "openalex_hierarchy": [
            {"field": "Field A", "subfield": "Shared", "question_type": "empirical"},
            {"field": "Field B", "subfield": "Shared", "question_type": "mechanistic"},
            {"field": "Field B", "subfield": "Unique", "question_type": "applied"},
        ],
    }
    report_dir = tmp_path / "reports"
    detail_dir = tmp_path / "figures" / "field_details"
    source_dir = tmp_path / "figures" / "source_data"
    detail_dir.mkdir(parents=True)
    source_dir.mkdir(parents=True)
    png = detail_dir / "field_01_field_a_subfield_type_detail.png"
    pdf = detail_dir / "field_01_field_a_subfield_type_detail.pdf"
    interactive = tmp_path / "figures" / "openalex_hierarchy_interactive.html"
    recursive_only = detail_dir / "field_notes.html"
    source = source_dir / "field_01_field_a_subfield_type_detail.csv"
    nature_source = source_dir / "agent1_nature_main_screening_effect.csv"
    nature_main = tmp_path / "figures" / "agent1_nature_main_screening_effect.png"
    agent1_retention = tmp_path / "figures" / "agent1_type_retention.png"
    field_stacked = tmp_path / "figures" / "question_type_by_field_stacked.png"
    pruned = tmp_path / "figures" / "openalex_hierarchy_pruned_icicle.png"
    dense_full = tmp_path / "figures" / "openalex_hierarchy_agent1_full.png"
    dense_open = tmp_path / "figures" / "openalex_hierarchy_agent1_open.png"
    candidate_stems = (
        "agent1_overall_composition_bar_candidate",
        "agent1_overall_composition_donut_candidate",
        "agent1_overall_composition_treemap_candidate",
    )
    candidate_paths = {
        stem: {
            "png": tmp_path / "figures" / f"{stem}.png",
            "pdf": tmp_path / "figures" / f"{stem}.pdf",
            "svg": tmp_path / "figures" / f"{stem}.svg",
            "source": source_dir / f"{stem}.csv",
        }
        for stem in candidate_stems
    }
    for path in (
        png,
        pdf,
        interactive,
        recursive_only,
        source,
        nature_source,
        nature_main,
        agent1_retention,
        field_stacked,
        pruned,
        dense_full,
        dense_open,
        *(
            path
            for stem_paths in candidate_paths.values()
            for path in stem_paths.values()
        ),
    ):
        path.write_text(path.name, encoding="utf-8")

    figure_artifacts = [
        {
            "name": "agent1_nature_main_screening_effect",
            "kind": "static_figure",
            "family": "main_figure",
            "files": {
                "png": "figures/agent1_nature_main_screening_effect.png",
            },
            "source_data": "figures/source_data/agent1_nature_main_screening_effect.csv",
            "source_row_count": 110,
        },
        {
            "name": "field_details/field_01_field_a_subfield_type_detail",
            "kind": "static_figure",
            "family": "field_detail",
            "field": "Field A",
            "field_index": 1,
            "field_count": 2,
            "files": {
                "pdf": "figures/field_details/field_01_field_a_subfield_type_detail.pdf",
                "png": "figures/field_details/field_01_field_a_subfield_type_detail.png",
            },
            "source_data": "figures/source_data/field_01_field_a_subfield_type_detail.csv",
            "source_row_count": 3,
        },
        {
            "name": "openalex_hierarchy_interactive",
            "kind": "interactive_html",
            "files": {"html": "figures/openalex_hierarchy_interactive.html"},
            "source_data": "figures/source_data/field_01_field_a_subfield_type_detail.csv",
            "source_row_count": 3,
        },
        *(
            {
                "name": stem,
                "kind": "static_figure",
                "family": "main_figure_candidate",
                "files": {
                    "png": f"figures/{stem}.png",
                    "pdf": f"figures/{stem}.pdf",
                    "svg": f"figures/{stem}.svg",
                },
                "source_data": f"figures/source_data/{stem}.csv",
                "source_row_count": 5,
            }
            for stem in candidate_stems
        ),
    ]
    figure_files = [
        path.relative_to(tmp_path).as_posix()
        for path in (
            nature_main,
            nature_source,
            png,
            pdf,
            interactive,
            recursive_only,
            source,
            *(
                path
                for stem_paths in candidate_paths.values()
                for path in stem_paths.values()
            ),
        )
    ]
    paths = generate_reports(
        snapshot_id="test-snapshot",
        as_of="2026-08-16T00:00:00+00:00",
        tables=tables,
        summaries={
            "agent1": {"full_count": 221_824, "open_count": 25_115},
            "agent2": {},
            "agent3": {},
        },
        output_dir=report_dir,
        figure_artifacts=figure_artifacts,
        figure_files=figure_files,
    )
    assert len(paths) == 9
    assert all(path.is_file() for path in paths)
    hierarchy = (report_dir / "04_openalex_hierarchy_and_selection.md").read_text(
        encoding="utf-8"
    )
    assert "2 fields and 3 field–subfield pairs" in hierarchy
    assert "OPEN sector angles use its own counts" in hierarchy
    assert "../figures/openalex_hierarchy_interactive.html" in hierarchy
    assert "1. [Field A](../figures/field_details/" in hierarchy
    assert "**Use the detailed index for field labels**" in hierarchy
    assert hierarchy.index("agent1_nature_main_screening_effect.png") < hierarchy.index(
        "openalex_hierarchy_pruned_icicle.png"
    )
    assert hierarchy.index("openalex_hierarchy_pruned_icicle.png") < hierarchy.index(
        "openalex_hierarchy_interactive.html"
    )
    assert hierarchy.index("openalex_hierarchy_interactive.html") < hierarchy.index(
        "Field detail index (1)"
    )
    assert hierarchy.index("Field detail index (1)") < hierarchy.index(
        "Supplementary radial plots"
    )
    assert "Supplementary pruned icicle" in hierarchy
    assert "**supplementary atlas**" in hierarchy
    assert "Extended Data/interactive atlas" in hierarchy
    assert next(line for line in hierarchy.splitlines() if line.startswith("![")) == (
        "![Effect of screening on question types]"
        "(../figures/agent1_nature_main_screening_effect.png)"
    )

    executive = (report_dir / "00_executive_summary.md").read_text(
        encoding="utf-8"
    )
    assert "agent1_nature_main_screening_effect.png" in executive
    assert "Full **N=221,824**" in executive
    assert "OPEN **N=25,115**" in executive
    assert "Full valid **N=220,870**" in executive
    assert "OPEN valid **N=25,039**" in executive
    assert "Full 221,824 to OPEN 25,115 gives overall retention 11.32%" in executive
    assert "Full missing=943, invalid=11, OPEN missing=74, invalid=2" in executive
    assert "OPEN count (including missing/invalid) of at least 20" in executive
    assert "20 fields" in executive
    assert "OPEN within-field share − Full within-field share" in executive
    assert "mechanistic share increased in all 20 fields" in executive
    assert "descriptive census" in executive
    assert "Error bars for sampling uncertainty are inapplicable" in executive
    assert "supplementary atlas" in executive
    assert next(line for line in executive.splitlines() if line.startswith("![")) == (
        "![Effect of screening on question types]"
        "(../figures/agent1_nature_main_screening_effect.png)"
    )
    assert "07_agent1_overall_composition_candidates.md" in executive

    agent1 = (report_dir / "01_agent1_question_types.md").read_text(
        encoding="utf-8"
    )
    assert agent1.index("agent1_nature_main_screening_effect.png") < agent1.index(
        "agent1_type_retention.png"
    )
    assert agent1.index("agent1_nature_main_screening_effect.png") < agent1.index(
        "question_type_by_field_stacked.png"
    )
    assert next(line for line in agent1.splitlines() if line.startswith("![")) == (
        "![Effect of screening on question types]"
        "(../figures/agent1_nature_main_screening_effect.png)"
    )
    assert NATURE_MAIN_FIGURE_STEM == "agent1_nature_main_screening_effect"
    for stem in candidate_stems:
        assert stem not in executive
        assert stem not in agent1
        assert stem not in hierarchy

    markdown_index = (report_dir / "06_figure_and_html_index.md").read_text(
        encoding="utf-8"
    )
    assert "agent1_nature_main_screening_effect" in markdown_index
    assert "agent1_nature_main_screening_effect.csv" in markdown_index
    assert "main_figure" in markdown_index
    assert markdown_index.index(
        "agent1_nature_main_screening_effect"
    ) < markdown_index.index("field_01_field_a_subfield_type_detail")
    assert "Field A" in markdown_index
    assert "interactive_html" in markdown_index
    assert "field_notes.html" in markdown_index
    assert "recursive_only" in markdown_index
    assert "../figures/openalex_hierarchy_interactive.html" in markdown_index
    assert "07_agent1_overall_composition_candidates.md" in markdown_index
    assert "main_figure_candidate" in markdown_index
    assert markdown_index.index(NATURE_MAIN_FIGURE_STEM) < markdown_index.index(
        candidate_stems[0]
    )

    candidates = (
        report_dir / "07_agent1_overall_composition_candidates.md"
    ).read_text(encoding="utf-8")
    assert "Alternative visualization" in candidates
    assert candidates.index(candidate_stems[0]) < candidates.index(candidate_stems[1])
    assert candidates.index(candidate_stems[1]) < candidates.index(candidate_stems[2])
    for stem in candidate_stems:
        assert f"](../figures/{stem}.png)" in candidates
        assert f"[PDF](../figures/{stem}.pdf)" in candidates
        assert f"[SVG](../figures/{stem}.svg)" in candidates
        assert f"[Source data](../figures/source_data/{stem}.csv)" in candidates
    assert f"The primary figure is `{NATURE_MAIN_FIGURE_STEM}`" in candidates

    html_index = (report_dir / "index.html").read_text(encoding="utf-8")
    assert 'loading="lazy"' in html_index
    assert "agent1_nature_main_screening_effect" in html_index
    assert html_index.index(
        "agent1_nature_main_screening_effect"
    ) < html_index.index("field_01_field_a_subfield_type_detail")
    assert "field_01_field_a_subfield_type_detail" in html_index
    assert "../figures/openalex_hierarchy_interactive.html" in html_index
    assert "07_agent1_overall_composition_candidates.md" in html_index
    assert "main_figure_candidate" in html_index
    assert "Alternative visualization" in html_index
    assert html_index.index(NATURE_MAIN_FIGURE_STEM) < html_index.index(
        candidate_stems[0]
    )
