from __future__ import annotations

import csv
import math
import re
import struct
from pathlib import Path

import pytest

from analysis.agent123_pipeline.common import AnalysisError
from analysis.agent123_pipeline.plots import (
    COMPOSITION_CANDIDATE_HEIGHT_MM,
    COMPOSITION_CANDIDATE_MIN_FONT_PT,
    COMPOSITION_CANDIDATE_WIDTH_MM,
    COMPOSITION_TREEMAP_HEIGHT,
    COMPOSITION_TREEMAP_WIDTH,
    MIN_FONT_SIZE,
    NATURE_MAIN_COLOR_LIMIT_PP,
    NATURE_MAIN_HEIGHT_MM,
    NATURE_MAIN_PANEL_C_ANNOTATION_THRESHOLD_PP,
    NATURE_MAIN_WIDTH_MM,
    PNG_DPI,
    _aggregate_cube,
    _derive_subfield_assignment,
    _normalise_agent1_rows,
    build_agent2_plot_tables,
    build_hierarchy_layout,
    build_icicle_geometry,
    build_interactive_hierarchy_tree,
    build_nature_main_screening_data,
    build_pruned_hierarchy,
    build_sunburst_geometry,
    build_valid_composition_candidate_data,
    generate_all_plots,
    plot_agent1_nature_main_screening_effect,
)
import matplotlib.pyplot as plt


@pytest.fixture()
def taxonomy() -> dict:
    return {
        "valid_question_types": [
            "empirical",
            "methodological",
            "mechanistic",
            "applied",
            "theoretical",
        ],
        "quality_question_types": ["missing", "invalid"],
        "colors": {
            "empirical": "#B4DDF4",
            "methodological": "#579FCA",
            "mechanistic": "#DE7D82",
            "applied": "#F0BBC1",
            "theoretical": "#F7DC7C",
            "missing": "#B8B8B8",
            "invalid": "#6F6F6F",
        },
        "field_order": ["Life sciences", "Physical sciences"],
        "top_subfields_per_field": 1,
        "nature_main_low_n_threshold": 1,
        "nature_main_expected_eligible_fields": 2,
    }


@pytest.fixture()
def agent1_rows() -> list[dict]:
    specifications = [
        ("Life sciences", "Genetics", "empirical", 5, 2),
        ("Life sciences", "Genetics", "mechanistic", 4, 3),
        ("Life sciences", "Ecology", "applied", 3, 1),
        ("Life sciences", "Ecology", "missing", 1, 0),
        ("Physical sciences", "Optics", "methodological", 4, 2),
        ("Physical sciences", "Optics", "theoretical", 3, 1),
        ("Physical sciences", "Optics", "invalid", 1, 0),
    ]
    rows: list[dict] = []
    index = 0
    for field, subfield, question_type, full_count, open_count in specifications:
        for within_group in range(full_count):
            rows.append(
                {
                    "cluster_observation_id": f"row-{index}",
                    "openalex_field": field,
                    "openalex_subfield": subfield,
                    "run_subfield": subfield,
                    "question_type": question_type,
                    "open_selected": within_group < open_count,
                }
            )
            index += 1
    return rows


@pytest.fixture()
def agent2_tables() -> dict[str, list[dict]]:
    canonical = [
        {
            "item_id": "a2-1",
            "question_type": "empirical",
            "search_space_evidence_nonempty": True,
            "objective_function_evidence_nonempty": True,
            "data_or_simulator_evidence_nonempty": False,
            "current_bottlenecks_nonempty": True,
        },
        {
            "item_id": "a2-2",
            "question_type": "mechanistic",
            "search_space_evidence_nonempty": True,
            "objective_function_evidence_nonempty": False,
            "data_or_simulator_evidence_nonempty": True,
            "current_bottlenecks_nonempty": True,
        },
        {
            "item_id": "a2-3",
            "question_type": "methodological",
            "search_space_evidence_nonempty": True,
            "objective_function_evidence_nonempty": True,
            "data_or_simulator_evidence_nonempty": True,
            "current_bottlenecks_nonempty": True,
        },
    ]
    pending = [
        {"entity_key": "pending-1", "question_type": "empirical"},
        {"entity_key": "pending-2", "question_type": "mechanistic"},
    ]
    return {
        "agent2_canonical": canonical,
        "agent2_pending": pending,
        "agent2_duplicates": [{"item_id": "duplicate-1"}],
        "agent2_exclusions": [{"reason": "invalid_json"}],
    }


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _png_pixels_per_metre(path: str | Path) -> tuple[int, int, int]:
    data = Path(path).read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    offset = 8
    while offset < len(data):
        length = struct.unpack(">I", data[offset : offset + 4])[0]
        chunk_type = data[offset + 4 : offset + 8]
        payload = data[offset + 8 : offset + 8 + length]
        if chunk_type == b"pHYs":
            x_ppm, y_ppm, unit = struct.unpack(">IIB", payload)
            return x_ppm, y_ppm, unit
        offset += 12 + length
    raise AssertionError("PNG lacks a pHYs resolution chunk")


def _png_dimensions(path: str | Path) -> tuple[int, int]:
    data = Path(path).read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert data[12:16] == b"IHDR"
    return struct.unpack(">II", data[16:24])


def _pdf_media_box_points(path: str | Path) -> tuple[float, float]:
    data = Path(path).read_bytes()
    match = re.search(
        rb"/MediaBox\s*\[\s*[+-]?[0-9.]+\s+[+-]?[0-9.]+\s+"
        rb"([+-]?[0-9.]+)\s+([+-]?[0-9.]+)\s*\]",
        data,
    )
    if match is None:
        raise AssertionError("PDF lacks a readable MediaBox")
    return float(match.group(1)), float(match.group(2))


def test_publication_rcparams_are_editable_and_readable() -> None:
    assert plt.rcParams["font.family"] == ["sans-serif"]
    assert plt.rcParams["font.sans-serif"] == ["Arial"]
    assert plt.rcParams["svg.fonttype"] == "none"
    assert plt.rcParams["pdf.fonttype"] == 42
    assert plt.rcParams["font.size"] >= MIN_FONT_SIZE
    assert plt.rcParams["xtick.labelsize"] >= MIN_FONT_SIZE
    assert plt.rcParams["ytick.labelsize"] >= MIN_FONT_SIZE


def test_valid_composition_candidate_builder_conserves_shared_geometry(
    taxonomy: dict,
    agent1_rows: list[dict],
) -> None:
    normalized = _normalise_agent1_rows(agent1_rows, taxonomy=taxonomy)
    data = build_valid_composition_candidate_data(
        normalized,
        valid_type_order=taxonomy["valid_question_types"],
        quality_type_order=taxonomy["quality_question_types"],
        colors=taxonomy["colors"],
    )
    rows = data["source_rows"]
    metadata = data["metadata"]
    expected_counts = {
        "empirical": 5,
        "methodological": 4,
        "mechanistic": 4,
        "applied": 3,
        "theoretical": 3,
    }

    assert [row["key"] for row in rows] == taxonomy["valid_question_types"]
    assert len(rows) == 5
    assert sum(int(row["full_n"]) for row in rows) == 19
    assert all(int(row["denominator_n"]) == 19 for row in rows)
    assert all(row["cohort"] == "full" for row in rows)
    assert all(row["eligibility"] == "displayed_valid_type" for row in rows)
    assert all(bool(row["label_shown"]) for row in rows)
    assert all(row["key"] not in {"missing", "invalid"} for row in rows)
    assert all(int(row["excluded_quality_n"]) == 2 for row in rows)
    assert all(int(row["excluded_missing_n"]) == 1 for row in rows)
    assert all(int(row["excluded_invalid_n"]) == 1 for row in rows)
    assert all(int(row["mapped_valid_n"]) == 19 for row in rows)

    cumulative_n = 0
    for row in rows:
        key = str(row["key"])
        count = expected_counts[key]
        next_cumulative_n = cumulative_n + count
        assert int(row["full_n"]) == count
        assert math.isclose(float(row["share_pct"]), 100.0 * count / 19)
        assert math.isclose(
            float(row["bar_start_pct"]), 100.0 * cumulative_n / 19
        )
        assert math.isclose(
            float(row["bar_end_pct"]), 100.0 * next_cumulative_n / 19
        )
        assert math.isclose(float(row["start_deg"]), 360.0 * cumulative_n / 19)
        assert math.isclose(float(row["end_deg"]), 360.0 * next_cumulative_n / 19)
        assert row["color"] == taxonomy["colors"][key].lower()
        cumulative_n = next_cumulative_n
    assert cumulative_n == 19
    assert math.isclose(sum(float(row["share_pct"]) for row in rows), 100.0)
    assert math.isclose(float(rows[0]["bar_start_pct"]), 0.0)
    assert math.isclose(float(rows[-1]["bar_end_pct"]), 100.0)
    assert math.isclose(float(rows[0]["start_deg"]), 0.0)
    assert math.isclose(float(rows[-1]["end_deg"]), 360.0)

    canvas_area = COMPOSITION_TREEMAP_WIDTH * COMPOSITION_TREEMAP_HEIGHT
    assert math.isclose(
        sum(float(row["treemap_area"]) for row in rows),
        canvas_area,
        rel_tol=0.0,
        abs_tol=1e-9,
    )
    for row in rows:
        x = float(row["treemap_x"])
        y = float(row["treemap_y"])
        width = float(row["treemap_width"])
        height = float(row["treemap_height"])
        assert x >= 0.0 and y >= 0.0
        assert width > 0.0 and height > 0.0
        assert x + width <= COMPOSITION_TREEMAP_WIDTH + 1e-9
        assert y + height <= COMPOSITION_TREEMAP_HEIGHT + 1e-9
        assert math.isclose(
            float(row["treemap_area_pct"]),
            float(row["share_pct"]),
            rel_tol=0.0,
            abs_tol=1e-9,
        )
    for first_index, first in enumerate(rows):
        for second in rows[first_index + 1 :]:
            overlap_width = max(
                0.0,
                min(
                    float(first["treemap_x"]) + float(first["treemap_width"]),
                    float(second["treemap_x"]) + float(second["treemap_width"]),
                )
                - max(float(first["treemap_x"]), float(second["treemap_x"])),
            )
            overlap_height = max(
                0.0,
                min(
                    float(first["treemap_y"]) + float(first["treemap_height"]),
                    float(second["treemap_y"]) + float(second["treemap_height"]),
                )
                - max(float(first["treemap_y"]), float(second["treemap_y"])),
            )
            assert math.isclose(
                overlap_width * overlap_height,
                0.0,
                rel_tol=0.0,
                abs_tol=1e-9,
            )

    assert metadata["family"] == "main_figure_candidate"
    assert metadata["cohort"] == "full"
    assert metadata["full_valid_n"] == 19
    assert metadata["full_all_type_n"] == 21
    assert metadata["excluded_quality_n"] == 2
    assert metadata["excluded_missing_n"] == 1
    assert metadata["excluded_invalid_n"] == 1
    assert metadata["mapped_field_count"] == 2
    assert metadata["mapped_field_subfield_pair_count"] == 3
    assert metadata["mapped_valid_n"] == 19
    assert metadata["unmapped_valid_n"] == 0
    assert metadata["font_family"] == "Arial"
    assert metadata["minimum_font_size_pt"] == COMPOSITION_CANDIDATE_MIN_FONT_PT
    assert metadata["fixed_media_box"] is True
    assert metadata["png_dpi"] == PNG_DPI
    assert metadata["source_data_conservation_checked"] is True

    repeated = build_valid_composition_candidate_data(
        normalized,
        valid_type_order=taxonomy["valid_question_types"],
        quality_type_order=taxonomy["quality_question_types"],
        colors=taxonomy["colors"],
    )
    assert repeated == data

    quality_only_scope = [dict(row) for row in normalized]
    for row in quality_only_scope:
        if row["question_type"] in {"missing", "invalid"}:
            row["field"] = "Quality-only field"
            row["subfield"] = f"Quality-only {row['question_type']}"
    quality_only_data = build_valid_composition_candidate_data(
        quality_only_scope,
        valid_type_order=taxonomy["valid_question_types"],
        quality_type_order=taxonomy["quality_question_types"],
        colors=taxonomy["colors"],
    )
    assert quality_only_data["metadata"]["mapped_field_count"] == 2
    assert (
        quality_only_data["metadata"]["mapped_field_subfield_pair_count"] == 3
    )


def test_nature_main_builder_conserves_rows_and_discloses_exclusions(
    taxonomy: dict,
    agent1_rows: list[dict],
) -> None:
    normalized = _normalise_agent1_rows(agent1_rows, taxonomy=taxonomy)
    data = build_nature_main_screening_data(
        normalized,
        valid_type_order=taxonomy["valid_question_types"],
        quality_type_order=taxonomy["quality_question_types"],
        low_n_threshold=4,
    )
    metadata = data["metadata"]
    assert metadata["full_total_all_types"] == len(agent1_rows)
    assert metadata["open_total_all_types"] == sum(
        bool(row["open_selected"]) for row in agent1_rows
    )
    assert metadata["full_valid_type_total"] == 19
    assert metadata["open_valid_type_total"] == 9
    assert metadata["quality_full_count"] == 2
    assert metadata["quality_open_count"] == 0
    assert math.isclose(metadata["valid_overall_retention_pct"], 100.0 * 9 / 19)
    assert data["eligible_fields"] == ["Life sciences"]
    assert metadata["excluded_low_n_fields"] == ["Physical sciences"]
    assert metadata["mechanistic_positive_delta_field_count"] == 1
    assert math.isclose(
        metadata["mechanistic_delta_min_pp"],
        metadata["mechanistic_delta_max_pp"],
    )
    assert metadata["panel_a_label_decimals"] == 1
    assert metadata["panel_a_legend_visual_order"] == taxonomy[
        "valid_question_types"
    ]
    assert metadata["panel_b_xlim_pct"] == [0.0, 20.5]
    assert metadata["panel_b_xticks_pct"] == [0, 5, 10, 15, 20]
    assert metadata["panel_b_title"] == "Retention by type"
    assert metadata["panel_b_reference_label"] == "All valid 47.4%"
    assert metadata["panel_b_reference_label_position"] == (
        "adjacent_to_reference_line"
    )
    assert metadata["panel_b_reference_label_x_offset_pct"] == 0.25
    assert metadata["panel_b_reference_label_axes_y"] == 0.975
    assert metadata["panel_b_reference_label_horizontal_alignment"] == "left"
    assert metadata["panel_b_reference_label_vertical_alignment"] == "top"
    assert metadata["panel_b_nonmechanistic_color"] == "#6F6F6F"
    assert metadata["panel_b_mechanistic_color"] == "#DE7D82"
    assert metadata["panel_c_annotation_threshold_pp"] == (
        NATURE_MAIN_PANEL_C_ANNOTATION_THRESHOLD_PP
    )
    assert metadata["panel_c_color_norm_pp"] == [
        -NATURE_MAIN_COLOR_LIMIT_PP,
        NATURE_MAIN_COLOR_LIMIT_PP,
    ]
    assert metadata["panel_n_xlim"] == [80, 10000]
    assert metadata["panel_n_xticks"] == [100, 1000, 10000]
    assert metadata["panel_c_title"] == (
        "Mechanistic share increased in all 1 field"
    )

    source_rows = data["source_rows"]
    for panel in ("a_composition", "b_retention"):
        panel_rows = [row for row in source_rows if row["panel"] == panel]
        assert sum(int(row["full_n"]) for row in panel_rows) == len(agent1_rows)
        assert sum(int(row["open_n"]) for row in panel_rows) == 9
    panel_c = [row for row in source_rows if row["panel"] == "c_field_delta"]
    assert sum(int(row["full_n"]) for row in panel_c) == len(agent1_rows)
    assert sum(int(row["open_n"]) for row in panel_c) == 9
    low_n_rows = [row for row in panel_c if row["field"] == "Physical sciences"]
    assert len(low_n_rows) == 7
    assert all("excluded_low_open_n" in row["eligibility"] for row in low_n_rows)
    quality_rows = [
        row
        for row in source_rows
        if row["question_type"] in {"missing", "invalid"}
    ]
    assert quality_rows
    assert all("excluded_quality_type" in row["eligibility"] for row in quality_rows)
    panel_a_valid = [
        row
        for row in source_rows
        if row["panel"] == "a_composition" and row["displayed"]
    ]
    assert len(panel_a_valid) == 5
    assert all(bool(row["full_label_shown"]) for row in panel_a_valid)
    assert all(bool(row["open_label_shown"]) for row in panel_a_valid)
    assert all(
        row["full_label_text"] == f"{float(row['full_share']):.1f}%"
        for row in panel_a_valid
    )
    assert all(
        row["open_label_text"] == f"{float(row['open_share']):.1f}%"
        for row in panel_a_valid
    )
    displayed_c = [
        row
        for row in source_rows
        if row["panel"] == "c_field_delta" and row["displayed"]
    ]
    assert len(displayed_c) == 5
    assert all(
        bool(row["annotation_shown"])
        == (
            row["question_type"] == "mechanistic"
            or abs(float(row["delta_pp"]))
            >= NATURE_MAIN_PANEL_C_ANNOTATION_THRESHOLD_PP
        )
        for row in displayed_c
    )


def test_nature_main_production_fails_if_any_field_lacks_mechanistic_enrichment(
    tmp_path: Path,
    taxonomy: dict,
) -> None:
    rows: list[dict] = []
    for field_index in range(20):
        field = f"Field {field_index:02d}"
        for within_type in range(2):
            rows.append(
                {
                    "field": field,
                    "question_type": "empirical",
                    "open_selected": field_index == 19 and within_type == 0,
                }
            )
            rows.append(
                {
                    "field": field,
                    "question_type": "mechanistic",
                    "open_selected": field_index != 19 and within_type == 0,
                }
            )
    with pytest.raises(AnalysisError, match="production invariant failed"):
        plot_agent1_nature_main_screening_effect(
            rows,
            output_dir=tmp_path,
            valid_type_order=taxonomy["valid_question_types"],
            quality_type_order=taxonomy["quality_question_types"],
            colors=taxonomy["colors"],
            low_n_threshold=1,
            expected_eligible_field_count=20,
        )
    assert not list(tmp_path.rglob("*"))


def test_generate_all_plots_exports_vectors_png_and_source_data(
    tmp_path: Path,
    taxonomy: dict,
    agent1_rows: list[dict],
    agent2_tables: dict[str, list[dict]],
) -> None:
    tables = {"agent1_rows": agent1_rows, **agent2_tables}
    artifacts = generate_all_plots(tables, tmp_path, taxonomy)
    expected_names = {
        "agent1_nature_main_screening_effect",
        "agent1_overall_composition_bar_candidate",
        "agent1_overall_composition_donut_candidate",
        "agent1_overall_composition_treemap_candidate",
        "question_type_overall_distribution",
        "question_type_by_field_stacked",
        "question_type_by_subfield_heatmap",
        "agent1_type_retention",
        "field_by_question_type_retention",
        "agent2_completion_by_type",
        "agent2_evidence_coverage_by_type",
        "openalex_hierarchy_agent1_full",
        "openalex_hierarchy_agent1_open",
        "openalex_hierarchy_pruned_icicle",
        "openalex_hierarchy_interactive",
        "field_details/field_01_life_sciences_subfield_type_detail",
        "field_details/field_02_physical_sciences_subfield_type_detail",
    }
    assert {artifact["name"] for artifact in artifacts} == expected_names
    assert [artifact["name"] for artifact in artifacts[:4]] == [
        "agent1_nature_main_screening_effect",
        "agent1_overall_composition_bar_candidate",
        "agent1_overall_composition_donut_candidate",
        "agent1_overall_composition_treemap_candidate",
    ]

    for artifact in artifacts:
        assert Path(artifact["source_data"]).is_file()
        assert Path(artifact["source_data"]).stat().st_size > 0
        if artifact["kind"] == "interactive_html":
            assert set(artifact["files"]) == {"html"}
            html_path = Path(artifact["files"]["html"])
            html = html_path.read_text(encoding="utf-8")
            assert html_path.is_file()
            assert 'data-self-contained="true"' in html
            assert '<script src=' not in html
            assert '<link rel="stylesheet"' not in html
            assert 'id="hierarchy-data"' in html
            assert artifact["external_dependency_count"] == 0
            continue
        assert artifact["kind"] == "static_figure"
        assert set(artifact["files"]) == {"pdf", "svg", "png"}
        for extension, filename in artifact["files"].items():
            path = Path(filename)
            assert path.is_file()
            assert path.stat().st_size > 0
            if extension == "pdf":
                assert path.read_bytes().startswith(b"%PDF")
            elif extension == "svg":
                svg = path.read_text(encoding="utf-8")
                assert "<text" in svg
            elif extension == "png":
                x_ppm, y_ppm, unit = _png_pixels_per_metre(path)
                expected_ppm = round(PNG_DPI / 0.0254)
                assert unit == 1
                assert abs(x_ppm - expected_ppm) <= 2
                assert abs(y_ppm - expected_ppm) <= 2

    heatmap_artifact = next(
        item for item in artifacts if item["name"] == "question_type_by_subfield_heatmap"
    )
    heatmap_rows = _read_csv(heatmap_artifact["source_data"])
    assert len(heatmap_rows) == 3 * 5
    assert {row["question_type"] for row in heatmap_rows} == {
        "empirical",
        "methodological",
        "mechanistic",
        "applied",
        "theoretical",
    }
    heatmap_width, heatmap_height = _png_dimensions(
        heatmap_artifact["files"]["png"]
    )
    assert heatmap_width <= 4_000
    assert heatmap_height <= 5_200

    field_details = [
        artifact for artifact in artifacts if artifact.get("family") == "field_detail"
    ]
    assert len(field_details) == 2
    assert {artifact["field_count"] for artifact in field_details} == {2}
    detail_rows = _read_csv(field_details[0]["source_data"])
    assert {
        "full_subfield_total_all_types",
        "open_subfield_total_all_types",
        "full_composition_pct",
        "open_retention_pct",
        "zero_full_cell_denominator",
    } <= set(detail_rows[0])

    stacked = next(
        artifact for artifact in artifacts if artifact["name"] == "question_type_by_field_stacked"
    )
    stacked_rows = _read_csv(stacked["source_data"])
    assert {int(row["full_field_total"]) for row in stacked_rows} == {8, 13}
    assert {int(row["open_field_total"]) for row in stacked_rows} == {3, 6}
    assert all(row["low_open_n"] == "True" for row in stacked_rows)
    assert stacked["low_n_threshold"] == 20

    nature_main = next(
        artifact
        for artifact in artifacts
        if artifact["name"] == "agent1_nature_main_screening_effect"
    )
    assert nature_main["family"] == "main_figure"
    assert nature_main["style_family"] == "nature_main_figure"
    assert nature_main["canvas_width_mm"] == NATURE_MAIN_WIDTH_MM
    assert nature_main["canvas_height_mm"] == NATURE_MAIN_HEIGHT_MM
    assert nature_main["fixed_media_box"] is True
    assert nature_main["eligible_field_count"] == 2
    assert nature_main["eligible_fields"] == ["Life sciences", "Physical sciences"]
    assert nature_main["expected_eligible_field_count"] == 2
    assert nature_main["eligible_field_count_matches_expected"] is True
    assert nature_main["excluded_low_n_field_count"] == 0
    assert nature_main["quality_full_count"] == 2
    assert nature_main["quality_open_count"] == 0
    main_rows = _read_csv(nature_main["source_data"])
    assert len(main_rows) == 2 * 7 + 2 * 7
    assert {
        "panel",
        "row",
        "key",
        "full_n",
        "open_n",
        "full_share",
        "open_share",
        "delta_pp",
        "retention",
        "eligibility",
        "overall_retention_pct",
        "valid_overall_retention_pct",
    } <= set(main_rows[0])
    assert {row["panel"] for row in main_rows} == {
        "a_composition",
        "b_retention",
        "c_field_delta",
    }
    quality_rows = [
        row
        for row in main_rows
        if row["question_type"] in {"missing", "invalid"}
    ]
    assert quality_rows
    assert all("excluded_quality_type" in row["eligibility"] for row in quality_rows)
    main_width, main_height = _png_dimensions(nature_main["files"]["png"])
    expected_width = round(NATURE_MAIN_WIDTH_MM / 25.4 * PNG_DPI)
    expected_height = round(NATURE_MAIN_HEIGHT_MM / 25.4 * PNG_DPI)
    assert abs(main_width - expected_width) <= 1
    assert abs(main_height - expected_height) <= 1
    pdf_width, pdf_height = _pdf_media_box_points(nature_main["files"]["pdf"])
    assert math.isclose(pdf_width, NATURE_MAIN_WIDTH_MM / 25.4 * 72.0, abs_tol=0.02)
    assert math.isclose(pdf_height, NATURE_MAIN_HEIGHT_MM / 25.4 * 72.0, abs_tol=0.02)
    main_svg = Path(nature_main["files"]["svg"]).read_text(encoding="utf-8")
    assert "Retention by type" in main_svg
    assert "All valid" in main_svg
    assert "Retention after screening" not in main_svg
    assert "Valid total" not in main_svg

    candidate_stems = [
        "agent1_overall_composition_bar_candidate",
        "agent1_overall_composition_donut_candidate",
        "agent1_overall_composition_treemap_candidate",
    ]
    candidates = [
        artifact
        for artifact in artifacts
        if artifact.get("family") == "main_figure_candidate"
    ]
    assert [artifact["name"] for artifact in candidates] == candidate_stems
    assert [artifact["candidate_kind"] for artifact in candidates] == [
        "bar",
        "donut",
        "treemap",
    ]
    candidate_source_rows = [
        _read_csv(artifact["source_data"]) for artifact in candidates
    ]
    assert candidate_source_rows[0] == candidate_source_rows[1]
    assert candidate_source_rows[1] == candidate_source_rows[2]
    assert len(candidate_source_rows[0]) == 5
    assert [row["key"] for row in candidate_source_rows[0]] == taxonomy[
        "valid_question_types"
    ]
    assert {int(row["denominator_n"]) for row in candidate_source_rows[0]} == {
        19
    }
    assert sum(int(row["full_n"]) for row in candidate_source_rows[0]) == 19
    assert all(
        row["key"] not in {"missing", "invalid"}
        for row in candidate_source_rows[0]
    )
    expected_candidate_summary = (
        "N=19 valid questions · 2 OpenAlex Fields · 3 Field–Subfield pairs"
    )
    candidate_svgs: dict[str, str] = {}
    for candidate in candidates:
        assert candidate["cohort"] == "full"
        assert candidate["denominator_scope"] == "five valid semantic types"
        assert candidate["full_valid_n"] == 19
        assert candidate["full_all_type_n"] == 21
        assert candidate["excluded_quality_n"] == 2
        assert candidate["excluded_missing_n"] == 1
        assert candidate["excluded_invalid_n"] == 1
        assert candidate["mapped_field_count"] == 2
        assert candidate["mapped_field_subfield_pair_count"] == 3
        assert candidate["mapped_valid_n"] == 19
        assert candidate["unmapped_valid_n"] == 0
        assert candidate["question_type_order"] == taxonomy["valid_question_types"]
        assert candidate["canvas_width_mm"] == COMPOSITION_CANDIDATE_WIDTH_MM
        assert candidate["canvas_height_mm"] == COMPOSITION_CANDIDATE_HEIGHT_MM
        assert candidate["fixed_media_box"] is True
        assert candidate["font_family"] == "Arial"
        assert (
            candidate["minimum_font_size_pt"]
            == COMPOSITION_CANDIDATE_MIN_FONT_PT
        )
        assert candidate["export_formats"] == ["pdf", "svg", "png"]
        assert candidate["png_dpi"] == PNG_DPI
        candidate_width, candidate_height = _png_dimensions(
            candidate["files"]["png"]
        )
        expected_candidate_width = round(
            COMPOSITION_CANDIDATE_WIDTH_MM / 25.4 * PNG_DPI
        )
        expected_candidate_height = round(
            COMPOSITION_CANDIDATE_HEIGHT_MM / 25.4 * PNG_DPI
        )
        assert abs(candidate_width - expected_candidate_width) <= 1
        assert abs(candidate_height - expected_candidate_height) <= 1
        candidate_pdf_width, candidate_pdf_height = _pdf_media_box_points(
            candidate["files"]["pdf"]
        )
        assert math.isclose(
            candidate_pdf_width,
            COMPOSITION_CANDIDATE_WIDTH_MM / 25.4 * 72.0,
            abs_tol=0.02,
        )
        assert math.isclose(
            candidate_pdf_height,
            COMPOSITION_CANDIDATE_HEIGHT_MM / 25.4 * 72.0,
            abs_tol=0.02,
        )
        candidate_svg = Path(candidate["files"]["svg"]).read_text(
            encoding="utf-8"
        )
        candidate_svgs[str(candidate["candidate_kind"])] = candidate_svg
        assert "Overall valid semantic composition" in candidate_svg
        assert expected_candidate_summary in candidate_svg
        assert "Arial" in candidate_svg

    bar_candidate, donut_candidate, treemap_candidate = candidates
    assert bar_candidate["xlim_pct"] == [0, 100]
    assert bar_candidate["xticks_pct"] == [0, 20, 40, 60, 80, 100]
    assert donut_candidate["ledger_count_precision"] == "integer"
    assert donut_candidate["ledger_share_decimal_places"] == 2
    assert donut_candidate["donut_start_angle_deg"] == 90
    assert donut_candidate["donut_clockwise"] is True
    assert treemap_candidate["treemap_layout"] == "deterministic_five_block"
    assert treemap_candidate["treemap_canvas_width"] == COMPOSITION_TREEMAP_WIDTH
    assert treemap_candidate["treemap_canvas_height"] == COMPOSITION_TREEMAP_HEIGHT
    assert treemap_candidate["treemap_area_conservation_checked"] is True

    bar_svg = candidate_svgs["bar"]
    donut_svg = candidate_svgs["donut"]
    treemap_svg = candidate_svgs["treemap"]
    assert bar_svg.count("N=19") == 1
    assert donut_svg.count("N=19") == 2
    assert treemap_svg.count("N=19") == 1
    for row in candidate_source_rows[0]:
        label = row["label"]
        count = int(row["full_n"])
        count_text = f"{count:,}"
        share_text = f"{float(row['share_pct']):.2f}%"
        assert bar_svg.count(label) == 1
        assert share_text in bar_svg
        assert donut_svg.count(label) == 1
        assert re.search(rf">\s*{re.escape(count_text)}\s*</text>", donut_svg)
        assert share_text in donut_svg
        assert treemap_svg.count(label) == 1
        assert f"n={count_text}" in treemap_svg
        assert share_text in treemap_svg


def test_sunburst_uses_one_node_order_and_equal_area_depth_rings(
    taxonomy: dict,
    agent1_rows: list[dict],
) -> None:
    normalized = _normalise_agent1_rows(agent1_rows, taxonomy=taxonomy)
    assignment = _derive_subfield_assignment(normalized, taxonomy)
    cube = _aggregate_cube(normalized, subfield_assignment=assignment)
    type_order = tuple(taxonomy["valid_question_types"] + taxonomy["quality_question_types"])
    layout = build_hierarchy_layout(
        cube,
        type_order=type_order,
        taxonomy=taxonomy,
        subfield_assignment=assignment,
    )
    full = build_sunburst_geometry(cube, cohort="full", layout=layout)
    opened = build_sunburst_geometry(cube, cohort="open", layout=layout)

    assert [row["node_id"] for row in full] == [row["node_id"] for row in opened]
    assert [row["node_order"] for row in full] == list(range(len(full)))
    assert [row["node_order"] for row in opened] == list(range(len(opened)))
    assert full[0]["count"] == len(agent1_rows)
    assert opened[0]["count"] == sum(bool(row["open_selected"]) for row in agent1_rows)

    for geometry in (full, opened):
        ratios = [float(row["area_per_count"]) for row in geometry if int(row["count"]) > 0]
        assert ratios
        assert all(math.isclose(value, ratios[0], rel_tol=1e-10, abs_tol=1e-12) for value in ratios)
        for depth in range(4):
            ring_area = sum(float(row["wedge_area"]) for row in geometry if row["depth"] == depth)
            assert math.isclose(ring_area, math.pi / 4.0, rel_tol=1e-10, abs_tol=1e-12)

    field_nodes = [row for row in full if row["level"] == "field"]
    selected_subfields = [
        row for row in full if row["level"] == "subfield" and row["label_selected"]
    ]
    assert all(row["label_selected"] for row in field_nodes)
    assert len(selected_subfields) == len(field_nodes)
    assert any(row["count"] == 0 for row in opened if row["level"] == "question_type")


def test_same_subfield_label_under_two_openalex_fields_keeps_two_nodes(
    taxonomy: dict,
) -> None:
    rows = [
        {
            "openalex_field": "Field A",
            "openalex_subfield": "Biochemistry",
            "question_type": "empirical",
            "open_selected": True,
        },
        {
            "openalex_field": "Field B",
            "openalex_subfield": "Biochemistry",
            "question_type": "mechanistic",
            "open_selected": False,
        },
    ]
    normalized = _normalise_agent1_rows(rows, taxonomy=taxonomy)
    assignment = _derive_subfield_assignment(normalized, taxonomy)
    cube = _aggregate_cube(normalized, subfield_assignment=assignment)
    assert set(assignment) == {
        ("Field A", "Biochemistry"),
        ("Field B", "Biochemistry"),
    }
    assert {(row["field"], row["subfield"]) for row in cube} == set(assignment)


def test_pruned_icicle_freezes_order_membership_and_conserves_counts(
    taxonomy: dict,
    agent1_rows: list[dict],
) -> None:
    normalized = _normalise_agent1_rows(agent1_rows, taxonomy=taxonomy)
    assignment = _derive_subfield_assignment(normalized, taxonomy)
    cube = _aggregate_cube(normalized, subfield_assignment=assignment)
    type_order = tuple(taxonomy["valid_question_types"] + taxonomy["quality_question_types"])
    pruned = build_pruned_hierarchy(
        cube,
        type_order=type_order,
        max_fields=1,
        max_subfields=1,
    )
    assert pruned["field_order"] == ["Life sciences", "Other fields"]
    assert pruned["subfields_by_field"]["Life sciences"] == [
        "Genetics",
        "Other subfields",
    ]
    assert pruned["subfields_by_field"]["Other fields"] == ["All subfields"]
    assert pruned["qa"]["full_conservation_delta"] == 0
    assert pruned["qa"]["open_conservation_delta"] == 0
    assert pruned["qa"]["pruned_node_count"] == 1 + 2 + 3 + 3 * 7
    assert sum(row["full_count"] for row in pruned["cube"]) == len(agent1_rows)
    assert sum(row["open_count"] for row in pruned["cube"]) == sum(
        bool(row["open_selected"]) for row in agent1_rows
    )
    assert len(pruned["mapping"]) == 3
    other_membership = next(
        row
        for row in pruned["membership"]
        if row["pruned_field"] == "Other fields"
    )
    assert other_membership["source_field_count"] == 1
    assert other_membership["source_subfield_count"] == 1

    full = build_icicle_geometry(pruned, cohort="full")
    opened = build_icicle_geometry(pruned, cohort="open")
    assert [row["node_id"] for row in full] == [row["node_id"] for row in opened]
    assert [row["node_order"] for row in full] == [row["node_order"] for row in opened]
    assert len(full) == 1 + 2 + 3 + 3 * 7
    other_field_membership = next(
        row
        for row in pruned["membership"]
        if row["pruned_field"] == "Other fields"
    )
    other_field_node = next(
        row
        for row in full
        if row["level"] == "field" and row["label"] == "Other fields"
    )
    assert other_field_node["source_field_count"] == other_field_membership[
        "source_field_count"
    ]
    assert other_field_node["source_field_count"] == 1
    for geometry in (full, opened):
        ratios = [
            float(row["area_per_count"])
            for row in geometry
            if int(row["count"]) > 0
        ]
        assert all(
            math.isclose(value, ratios[0], rel_tol=1e-10, abs_tol=1e-12)
            for value in ratios
        )
        for depth in range(4):
            assert math.isclose(
                sum(
                    float(row["rectangle_area"])
                    for row in geometry
                    if row["depth"] == depth
                ),
                0.25,
                rel_tol=1e-10,
                abs_tol=1e-12,
            )


def test_complete_interactive_tree_keeps_all_zero_type_cells(
    taxonomy: dict,
    agent1_rows: list[dict],
) -> None:
    normalized = _normalise_agent1_rows(agent1_rows, taxonomy=taxonomy)
    assignment = _derive_subfield_assignment(normalized, taxonomy)
    cube = _aggregate_cube(normalized, subfield_assignment=assignment)
    type_order = tuple(taxonomy["valid_question_types"] + taxonomy["quality_question_types"])
    layout = build_hierarchy_layout(
        cube,
        type_order=type_order,
        taxonomy=taxonomy,
        subfield_assignment=assignment,
    )
    tree, cells = build_interactive_hierarchy_tree(cube, layout=layout)
    assert tree["counts"]["full"] == len(agent1_rows)
    assert tree["counts"]["open"] == sum(
        bool(row["open_selected"]) for row in agent1_rows
    )
    assert len(cells) == 3 * 7
    assert len({row["type_node_id"] for row in cells}) == len(cells)
    assert any(row["full_count"] == 0 for row in cells)


@pytest.mark.parametrize(
    ("field", "subfield"),
    [
        ("Other fields", "A real subfield"),
        ("Other subfields", "A real subfield"),
        ("All subfields", "A real subfield"),
        ("A real field", "Other fields"),
        ("A real field", "Other subfields"),
        ("A real field", "All subfields"),
    ],
)
def test_pruned_hierarchy_fails_closed_on_reserved_label_collision(
    taxonomy: dict,
    field: str,
    subfield: str,
) -> None:
    cube = [
        {
            "field": field,
            "subfield": subfield,
            "question_type": "empirical",
            "full_count": 1,
            "open_count": 1,
        }
    ]
    order = tuple(taxonomy["valid_question_types"] + taxonomy["quality_question_types"])
    with pytest.raises(AnalysisError, match="reserved aggregation labels"):
        build_pruned_hierarchy(cube, type_order=order)


def test_agent2_completion_and_evidence_use_completed_denominator(
    taxonomy: dict,
    agent2_tables: dict[str, list[dict]],
) -> None:
    order = tuple(taxonomy["valid_question_types"] + taxonomy["quality_question_types"])
    completion, evidence = build_agent2_plot_tables(
        agent2_tables["agent2_canonical"],
        agent2_tables["agent2_pending"],
        agent2_tables["agent2_duplicates"],
        agent2_tables["agent2_exclusions"],
        type_order=order,
    )
    empirical = next(row for row in completion if row["question_type"] == "empirical")
    assert empirical == {
        "question_type": "empirical",
        "input_count": 2,
        "completed_count": 1,
        "pending_count": 1,
        "completion_pct": 50.0,
    }
    data_evidence = next(
        row
        for row in evidence
        if row["question_type"] == "empirical"
        and row["evidence_dimension"] == "data / simulator"
    )
    assert data_evidence["measured_count"] == 1
    assert data_evidence["nonempty_count"] == 0
    assert data_evidence["coverage_pct"] == 0.0
    audit = next(row for row in completion if row["question_type"] == "__workflow_audit__")
    assert audit["duplicate_count"] == 1
    assert audit["exclusion_count"] == 1


def test_unknown_semantic_type_fails_without_sensitivity_alias(
    tmp_path: Path,
    taxonomy: dict,
    agent1_rows: list[dict],
) -> None:
    bad_rows = [dict(row) for row in agent1_rows]
    bad_rows[0]["question_type"] = "thechanistic"
    with pytest.raises(AnalysisError, match="no implicit repair"):
        generate_all_plots({"agent1_rows": bad_rows}, tmp_path, taxonomy)
    assert not list(tmp_path.rglob("*"))


def test_openalex_hierarchy_never_falls_back_to_run_label(
    taxonomy: dict,
    agent1_rows: list[dict],
) -> None:
    rows = [dict(row) for row in agent1_rows]
    rows[0]["run_subfield"] = "A conflicting run label"
    normalized = _normalise_agent1_rows(rows, taxonomy=taxonomy)
    assert normalized[0]["subfield"] == rows[0]["openalex_subfield"]

    rows[0]["openalex_subfield"] = None
    normalized = _normalise_agent1_rows(rows, taxonomy=taxonomy)
    assert normalized[0]["field"] == "(missing)"
    assert normalized[0]["subfield"] == "(missing)"
