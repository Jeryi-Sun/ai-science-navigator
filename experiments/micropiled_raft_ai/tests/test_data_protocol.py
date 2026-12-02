from __future__ import annotations

import json

import numpy as np
import pandas as pd

from micropiled_raft_ai.data import (
    _descriptor_overlap_count,
    assign_curve_ids,
    json_ready,
    make_fold_manifest,
)


def test_assign_curve_ids_groups_identical_descriptors() -> None:
    frame = pd.DataFrame(
        {
            "d_over_b": [0.1, 0.1, 0.2, 0.2],
            "l_over_b": [1.0, 1.0, 2.0, 2.0],
            "n_piles": [4, 4, 9, 9],
            "s_over_b": [0.3, 0.3, 0.4, 0.4],
            "ks": [0.8, 0.8, 0.6, 0.6],
            "t_over_b": [0.05, 0.05, 0.1, 0.1],
            "se_over_b": [0.01, 0.02, 0.01, 0.03],
            "q_over_cu": [1.0, 2.0, 1.5, 3.0],
        }
    )
    result = assign_curve_ids(
        frame,
        prefix="T",
        source_campaign="source",
        source_table="table",
        test_type="synthetic",
    )
    assert result["curve_id"].tolist() == ["T-C01", "T-C01", "T-C02", "T-C02"]


def test_fold_manifest_has_no_curve_leakage() -> None:
    curve_map = pd.DataFrame(
        {
            "curve_id": [f"A{i}" for i in range(5)] + [f"B{i}" for i in range(5)],
            "source_campaign": ["A"] * 5 + ["B"] * 5,
            "analysis_role": ["primary_micropiled_raft"] * 10,
        }
    )
    manifest = make_fold_manifest(curve_map)
    for fold in manifest["source_holdout_folds"]:
        assert not set(fold["train_curves"]) & set(fold["test_curves"])
    for fold in manifest["repeated_source_stratified_curve_folds"]:
        assert not set(fold["train_curves"]) & set(fold["test_curves"])
        assert set(fold["train_curves"]) | set(fold["test_curves"]) == set(
            curve_map["curve_id"]
        )


def test_descriptor_overlap_uses_numeric_tolerance() -> None:
    columns = [
        "d_over_b",
        "l_over_b",
        "n_piles",
        "s_over_b",
        "ks",
        "t_over_b",
    ]
    left = pd.DataFrame([[0.1695, 4.0678, 4, 0.5085, 0.561, 0.2458]], columns=columns)
    right = pd.DataFrame(
        [[0.1694915, 4.0677966, 4, 0.5084746, 0.561, 0.2457627]],
        columns=columns,
    )
    assert _descriptor_overlap_count(left, right, tolerance=8e-4) == 1
    assert _descriptor_overlap_count(left, right, tolerance=1e-6) == 0


def test_manifest_style_counts_are_json_serializable() -> None:
    frame = pd.DataFrame(
        {"source_campaign": ["A", "A", "B"], "curve_id": ["A1", "A2", "B1"]}
    )
    counts = {
        str(source): int(count)
        for source, count in frame.groupby("source_campaign")["curve_id"]
        .nunique()
        .items()
    }
    assert json.loads(json.dumps(counts)) == {"A": 2, "B": 1}


def test_json_ready_normalizes_numpy_scalars_recursively() -> None:
    value = {
        "count": np.int64(3),
        "score": np.float64(1.25),
        "ok": np.bool_(True),
        "nested": [np.int32(4)],
    }
    assert json_ready(value) == {
        "count": 3,
        "score": 1.25,
        "ok": True,
        "nested": [4],
    }
