from __future__ import annotations

import pandas as pd

from micropiled_raft_ai.local_trust_runner import _route_curves


def _curves(prefix: str, count: int, offset: float = 0.0) -> pd.DataFrame:
    rows = []
    for index in range(count):
        rows.append(
            {
                "curve_id": f"{prefix}{index}",
                "d_over_b": 0.1 + offset + index * 0.001,
                "l_over_b": 4.0,
                "n_piles": 4.0,
                "s_over_b": 0.5,
                "ks": 0.8,
                "t_over_b": 0.2,
            }
        )
    return pd.DataFrame(rows)


def test_local_trust_routes_supported_positive_neighborhood() -> None:
    train = _curves("T", 8)
    benefits = pd.DataFrame(
        {
            "curve_id": train["curve_id"],
            "oof_benefit_epr_minus_residual": [0.1] * 8,
        }
    )
    test = _curves("X", 1, offset=0.0035)
    decisions, audit = _route_curves(train, test, benefits)
    assert decisions.iloc[0]["selected_expert"] == "epr_residual_catboost_projected"
    assert audit["k_neighbors"] == 5


def test_local_trust_falls_back_for_negative_neighborhood() -> None:
    train = _curves("T", 8)
    benefits = pd.DataFrame(
        {
            "curve_id": train["curve_id"],
            "oof_benefit_epr_minus_residual": [-0.1] * 8,
        }
    )
    test = _curves("X", 1, offset=0.0035)
    decisions, _ = _route_curves(train, test, benefits)
    assert decisions.iloc[0]["selected_expert"] == "epr_moga_projected"
