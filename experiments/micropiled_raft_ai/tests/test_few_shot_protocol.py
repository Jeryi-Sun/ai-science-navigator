from __future__ import annotations

import numpy as np
import pandas as pd

from micropiled_raft_ai.few_shot_runner import _calibrated_epr, _paired_summary


def _frame(q: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "d_over_b": [0.1, 0.1],
            "l_over_b": [4.0, 4.0],
            "n_piles": [4.0, 4.0],
            "s_over_b": [0.5, 0.5],
            "ks": [0.8, 0.8],
            "t_over_b": [0.2, 0.2],
            "se_over_b": [0.01, 0.02],
            "q_over_cu": q,
            "curve_id": ["C1", "C1"],
            "source_campaign": ["S", "S"],
        }
    )


def test_calibrated_epr_is_nonnegative_and_finite() -> None:
    calibration = _frame([1.0, 2.0])
    test = _frame([0.0, 0.0])
    scale, prediction = _calibrated_epr(calibration, test)
    assert scale >= 0
    assert np.isfinite(prediction).all()


def test_few_shot_paired_summary_counts_curves_once() -> None:
    result = _paired_summary(
        np.array([0.1, 0.2, 0.3, 0.4]),
        np.array([0.2, 0.3, 0.4, 0.5]),
    )
    assert result["curve_count"] == 4
    assert result["candidate_wins"] == 4
    assert result["bootstrap_95_ci"][1] < 0
