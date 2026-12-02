from __future__ import annotations

import numpy as np
import pandas as pd

from micropiled_raft_ai.models import epr_moga_predict
from micropiled_raft_ai.protocol import curve_equal_weights, curve_metrics


def test_epr_moga_equation_8_regression_value() -> None:
    frame = pd.DataFrame(
        {
            "d_over_b": [0.05],
            "l_over_b": [1.25],
            "n_piles": [9.0],
            "s_over_b": [0.3],
            "ks": [0.85],
            "t_over_b": [0.05],
            "se_over_b": [0.1],
        }
    )
    prediction = epr_moga_predict(frame)
    assert prediction.shape == (1,)
    assert np.isfinite(prediction[0])
    assert np.isclose(prediction[0], 3.850316089773385, rtol=1e-12)


def test_epr_moga_uses_physical_zero_boundary() -> None:
    frame = pd.DataFrame(
        {
            "d_over_b": [0.05],
            "l_over_b": [1.25],
            "n_piles": [9.0],
            "s_over_b": [0.3],
            "ks": [0.85],
            "t_over_b": [0.05],
            "se_over_b": [0.0],
        }
    )
    assert epr_moga_predict(frame).tolist() == [0.0]


def test_curve_equal_weights_gives_each_curve_equal_total() -> None:
    frame = pd.DataFrame({"curve_id": ["A", "A", "B", "B", "B", "B"]})
    weights = curve_equal_weights(frame)
    totals = pd.Series(weights).groupby(frame["curve_id"]).sum()
    assert np.isclose(totals["A"], totals["B"])


def test_curve_metrics_are_macro_averaged() -> None:
    frame = pd.DataFrame(
        {
            "curve_id": ["A", "A", "B", "B"],
            "source_campaign": ["S", "S", "T", "T"],
            "se_over_b": [0.1, 0.2, 0.1, 0.2],
            "q_over_cu": [1.0, 2.0, 2.0, 4.0],
        }
    )
    per_curve, summary = curve_metrics(frame, np.array([1.0, 2.0, 2.0, 3.0]))
    assert len(per_curve) == 2
    assert np.isclose(summary["curve_macro_rmse"], 0.5 / np.sqrt(2))
    assert np.isclose(summary["curve_macro_nrmse"], 0.25 / np.sqrt(2))
