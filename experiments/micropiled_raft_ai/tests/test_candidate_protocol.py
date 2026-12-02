from __future__ import annotations

import numpy as np
import pandas as pd

from micropiled_raft_ai.candidate import (
    nrmse_curve_weights,
    project_nonnegative_monotone,
)


def test_nrmse_curve_weights_match_curve_squared_range_objective() -> None:
    frame = pd.DataFrame(
        {
            "curve_id": ["A", "A", "B", "B", "B", "B"],
            "q_over_cu": [0.0, 2.0, 0.0, 1.0, 2.0, 4.0],
        }
    )
    weights = nrmse_curve_weights(frame)
    totals = pd.Series(weights).groupby(frame["curve_id"]).sum()
    assert np.isclose(totals["A"] / totals["B"], 4.0)


def test_projection_is_nonnegative_monotone_and_keeps_row_alignment() -> None:
    frame = pd.DataFrame(
        {
            "curve_id": ["A", "B", "A", "B"],
            "se_over_b": [0.0, 0.2, 0.1, 0.1],
        }
    )
    prediction = np.array([1.0, -1.0, 0.5, 2.0])
    projected = project_nonnegative_monotone(frame, prediction)
    assert projected[0] == 0.0
    assert projected[2] >= projected[0]
    assert projected[1] >= projected[3] >= 0.0


def test_nrmse_curve_weights_reject_zero_range() -> None:
    frame = pd.DataFrame(
        {"curve_id": ["A", "A"], "q_over_cu": [1.0, 1.0]}
    )
    try:
        nrmse_curve_weights(frame)
    except ValueError as error:
        assert "positive target range" in str(error)
    else:
        raise AssertionError("Expected zero-range curve to raise")
