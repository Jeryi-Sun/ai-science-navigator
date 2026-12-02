from __future__ import annotations

import zipfile

import numpy as np

from salt_cavern_geomech_ai.scalar_419_benchmark import (
    FEATURE_NAMES,
    assign_neighbor_component_groups,
    audit_split_leakage,
    read_docx_tables,
    regression_metrics,
)
from salt_cavern_geomech_ai.scalar_419_candidate import PHYSICS_FEATURE_NAMES, physics_features
from salt_cavern_geomech_ai.scalar_419_exact_hoa import canonical_official_params, official_hoa
from salt_cavern_geomech_ai.scalar_419_source_ood_mixture import _meta_features, _shift_features
from salt_cavern_geomech_ai.scalar_419_source_studies import SOURCE_CASE_COUNTS, SOURCE_COMPONENTS


def _row(*, split: str, row_id: int, values: list[float]) -> dict[str, float | int | str]:
    row: dict[str, float | int | str] = {"split": split, "row_id": row_id}
    row.update(dict(zip(FEATURE_NAMES, values)))
    return row


def test_regression_metrics_exact_prediction() -> None:
    metrics = regression_metrics([1.0, 2.0, 4.0], [1.0, 2.0, 4.0])
    assert metrics["r2"] == 1.0
    assert metrics["rmse"] == 0.0
    assert metrics["mae"] == 0.0
    assert metrics["mape_percent"] == 0.0


def test_split_leakage_detects_exact_and_one_feature_neighbors() -> None:
    base = [float(index) for index in range(15)]
    exact = list(base)
    one_feature = list(base)
    one_feature[-1] = 99.0
    unrelated = [value + 100.0 for value in base]
    train = [_row(split="train", row_id=1, values=base)]
    test = [
        _row(split="test", row_id=1, values=exact),
        _row(split="test", row_id=2, values=one_feature),
        _row(split="test", row_id=3, values=unrelated),
    ]

    audit = audit_split_leakage(train, test)
    summary = audit["summary"]
    assert summary["exact_15_input_test_rows_affected"] == 1
    assert summary["test_rows_with_train_neighbor_matching_14_of_15_inputs"] == 2
    assert summary["same_14_static_inputs_excluding_time_test_rows_affected"] == 2
    assert summary["test_rows_in_cross_split_components"] == 2


def test_docx_reader_concatenates_runs_within_a_paragraph(tmp_path) -> None:
    document_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
    <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
      <w:body><w:tbl><w:tr><w:tc><w:p>
        <w:r><w:t>1.</w:t></w:r><w:r><w:t>22</w:t></w:r>
      </w:p><w:p><w:r><w:t>MPa</w:t></w:r></w:p></w:tc></w:tr></w:tbl></w:body>
    </w:document>"""
    path = tmp_path / "split_runs.docx"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", document_xml)

    assert read_docx_tables(path) == [[["1.22 MPa"]]]


def test_neighbor_component_groups_join_one_feature_sweeps() -> None:
    base = [float(index) for index in range(15)]
    one_feature = list(base)
    one_feature[3] = 99.0
    unrelated = [value + 100.0 for value in base]
    rows = [
        _row(split="train", row_id=1, values=base),
        _row(split="test", row_id=2, values=one_feature),
        _row(split="test", row_id=3, values=unrelated),
    ]
    groups = assign_neighbor_component_groups(rows)
    assert groups[0] == groups[1]
    assert groups[2] != groups[0]


def test_physics_features_are_finite_and_append_declared_columns() -> None:
    x = np.asarray([[0.8, 1000.0, 1000.0, 2.0, 2.2, 6.0, 18.0, 10.0, 0.3, 3.0, 30.0, 1.0, 1e-20, 4.0, 20.0]])
    transformed = physics_features(x)
    assert transformed.shape == (1, len(FEATURE_NAMES) + len(PHYSICS_FEATURE_NAMES))
    assert np.isfinite(transformed).all()


def test_official_hoa_is_deterministic_and_counts_released_budget() -> None:
    first = official_hoa(
        population=6,
        iterations=4,
        lower_bounds=[-2.0, -3.0],
        upper_bounds=[2.0, 3.0],
        objective=lambda value: float(np.square(value).sum()),
        seed=17,
    )
    second = official_hoa(
        population=6,
        iterations=4,
        lower_bounds=[-2.0, -3.0],
        upper_bounds=[2.0, 3.0],
        objective=lambda value: float(np.square(value).sum()),
        seed=17,
    )
    assert first == second
    assert first["objective_calls"] == 6 * (4 + 1)
    assert len(first["convergence"]) == 4
    assert first["convergence"] == sorted(first["convergence"], reverse=True)
    assert first["best_fitness"] == 0.05331511953841163
    assert first["best_position"] == [0.1509973236415368, -0.17468522488036764]
    assert first["convergence"] == [0.05331511953841163] * 4


def test_official_hoa_parameter_casts_match_release() -> None:
    assert canonical_official_params("hoa_lightgbm", [199.9, 0.031, 8.9, 9.9]) == {
        "n_estimators": 199,
        "learning_rate": 0.031,
        "max_depth": 8,
        "num_leaves": 9,
    }
    assert canonical_official_params("hoa_xgboost", [101.9, 0.2, 5.9, 0.75])["max_depth"] == 5
    assert canonical_official_params("hoa_random_forest", [151.9, 9.9, 4.9, 2.9]) == {
        "n_estimators": 151,
        "max_depth": 9,
        "min_samples_split": 4,
        "min_samples_leaf": 2,
    }


def test_source_study_component_map_is_a_complete_partition() -> None:
    components = [component for values in SOURCE_COMPONENTS.values() for component in values]
    assert sorted(SOURCE_COMPONENTS) == list(range(1, 26))
    assert sorted(components) == list(range(85))
    assert len(components) == len(set(components))
    assert sum(SOURCE_CASE_COUNTS.values()) == 419


def test_source_ood_shift_features_use_training_support_only() -> None:
    train = np.asarray([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    query = np.asarray([[1.0, 1.0], [3.0, 1.0]])
    nearest, outside = _shift_features(train, query)
    assert nearest[0] == 0.0
    assert nearest[1] > 0.0
    assert outside.tolist() == [0.0, 0.5]


def test_source_ood_meta_features_have_frozen_dimension_and_finite_values() -> None:
    raw_train = np.asarray(
        [
            [0.8, 1000.0, 1000.0, 2.0, 2.2, 6.0, 18.0, 10.0, 0.30, 3.0, 30.0, 1.0, 1e-20, 4.0, 20.0],
            [0.9, 1100.0, 1200.0, 2.2, 2.5, 7.0, 20.0, 11.0, 0.31, 3.5, 32.0, 1.2, 2e-20, 4.2, 25.0],
        ]
    )
    raw_query = raw_train[[1]]
    physics_train = physics_features(raw_train)
    physics_query = physics_features(raw_query)
    features = _meta_features(
        raw_train,
        physics_train,
        raw_query,
        physics_query,
        np.asarray([0.2]),
        np.asarray([0.1]),
    )
    assert features.shape == (1, 25)
    assert np.isfinite(features).all()
