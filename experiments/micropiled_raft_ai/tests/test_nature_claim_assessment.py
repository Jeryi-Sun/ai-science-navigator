from __future__ import annotations

import json
from pathlib import Path

from micropiled_raft_ai.nature_claim_assessment import assess_nature_claim


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload))


def test_bounded_claim_requires_grouped_and_external_gates(tmp_path: Path) -> None:
    aggregate = tmp_path / "aggregate"
    external = tmp_path / "external"
    figures = tmp_path / "figures"
    output = tmp_path / "output"
    for root in (aggregate, external, figures):
        root.mkdir()
        (root / "failure_ledger.jsonl").write_text("")

    _write_json(aggregate / "metrics.json", {"regular_gate": {"pass": True}})
    _write_json(
        aggregate / "sota_comparison.json",
        {
            "candidate": "candidate",
            "primary_metric": "curve_macro_nrmse_q_over_cu",
            "strongest_baseline": "xgboost",
            "relative_nrmse_improvement": 0.38,
            "paired_inference": {},
            "regular_gate": {"pass": True},
            "mainline_candidate_gate": True,
            "source_holdout_safety_gate": True,
            "source_holdout_exact_epr_fallback": True,
            "nature_claim_gate": False,
            "remaining_blocker": "untouched fourth-source field validation",
        },
    )
    _write_json(aggregate / "run_config.json", {"seeds": [1, 2, 3, 4, 5]})
    _write_json(external / "metrics.json", {"primary_ks": 0.77})
    _write_json(
        external / "sota_comparison.json",
        {
            "external_validation_pass": True,
            "external_nonregression_gate": True,
            "external_physical_validity_gate": True,
            "five_seed_route_consistent": True,
            "primary_route_counts": {"epr_moga_projected": 5},
            "relative_primary_nrmse_improvement": 0.0,
            "claim_boundary": "fallback is not learned improvement",
        },
    )
    _write_json(external / "run_config.json", {"field_curve_sha256": "abc"})
    _write_json(figures / "figure_qa_manifest.json", {"qa": "pass"})
    for name in (
        "figure_main_benchmark.pdf",
        "figure_paired_curve_delta.pdf",
        "figure_source_holdout_safety.pdf",
        "figure_external_field.pdf",
    ):
        (figures / name).write_bytes(b"pdf")

    result = assess_nature_claim(
        aggregate_root=aggregate,
        external_root=external,
        figure_root=figures,
        output_root=output,
    )

    assert result["bounded_nature_claim_evidence_gate"] is True
    assert result["learned_zero_shot_cross_source_improvement_gate"] is False
    assert result["upstream_aggregate_nature_claim_gate"] is False
    assert (output / "failure_ledger.jsonl").stat().st_size == 0
