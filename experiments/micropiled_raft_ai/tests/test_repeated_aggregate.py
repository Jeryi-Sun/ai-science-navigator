from __future__ import annotations

import numpy as np

from micropiled_raft_ai.repeated_aggregate import _paired_inference


def test_paired_inference_uses_curve_level_units() -> None:
    candidate = np.array([0.10, 0.20, 0.30, 0.40])
    baseline = np.array([0.20, 0.30, 0.45, 0.50])
    result = _paired_inference(
        candidate,
        baseline,
        seed=7,
        bootstrap_replicates=2_000,
        sign_flip_replicates=2_000,
    )
    assert result["unit"] == "curve_after_averaging_over_seeds"
    assert result["curve_count"] == 4
    assert result["candidate_wins"] == 4
    assert result["baseline_wins"] == 0
    assert result["bootstrap_95_ci"][1] < 0
    assert result["leave_one_curve_out_direction_never_reverses"]


def test_paired_inference_rejects_nonfinite_values() -> None:
    candidate = np.array([0.1, np.nan])
    baseline = np.array([0.2, 0.3])
    try:
        _paired_inference(
            candidate,
            baseline,
            seed=7,
            bootstrap_replicates=100,
            sign_flip_replicates=100,
        )
    except ValueError as error:
        assert "finite" in str(error)
    else:
        raise AssertionError("Expected non-finite paired values to raise")
