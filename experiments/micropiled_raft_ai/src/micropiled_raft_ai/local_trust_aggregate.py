from __future__ import annotations

import hashlib
import json
import platform
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .data import json_ready, sha256_file
from .local_trust_runner import EPR_NAME, GATE_NAME, RESIDUAL_NAME
from .repeated_aggregate import _paired_inference


XGB_NAME = "xgboost"
METRIC_COLUMNS = [
    "nrmse",
    "rmse",
    "mae",
    "endpoint_abs_error",
    "negative_prediction_rate",
    "monotonic_violation_rate",
]


def _source_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def aggregate_local_trust(
    *,
    run_roots: list[Path],
    seeds: list[int],
    source_holdout_root: Path,
    output_root: Path,
) -> dict[str, Any]:
    if len(run_roots) != 5 or len(seeds) != 5 or len(set(seeds)) != 5:
        raise ValueError("Exactly five unique seeds are required")
    if output_root.exists():
        raise FileExistsError(f"Output root already exists: {output_root}")
    output_root.mkdir(parents=True)
    failure_ledger = output_root / "failure_ledger.jsonl"
    failure_ledger.write_text("")
    try:
        per_curve_parts = []
        seed_rows = []
        route_parts = []
        input_records = []
        shared_hashes: dict[str, set[str]] = {
            "dataset_sha256": set(),
            "fold_manifest_sha256": set(),
            "data_manifest_sha256": set(),
        }
        expected_models = {GATE_NAME, RESIDUAL_NAME, EPR_NAME, XGB_NAME}
        for root, seed in zip(run_roots, seeds):
            required = [
                "failure_ledger.jsonl",
                "metrics.json",
                "per_curve_metrics.csv",
                "predictions.csv",
                "gate_decisions.csv",
                "training_oof_benefits.csv",
                "gate_audits.json",
                "run_config.json",
                "sota_comparison.json",
            ]
            missing = [name for name in required if not (root / name).is_file()]
            if missing:
                raise FileNotFoundError(f"Missing local-trust artifacts in {root}: {missing}")
            if (root / "failure_ledger.jsonl").stat().st_size != 0:
                raise ValueError(f"Non-empty failure ledger in {root}")
            config = json.loads((root / "run_config.json").read_text())
            if int(config["seed"]) != seed or config["protocol"] != "repeated":
                raise ValueError(f"Run identity mismatch in {root}")
            for name in shared_hashes:
                shared_hashes[name].add(config[name])
            metrics = json.loads((root / "metrics.json").read_text())["models"]
            if set(metrics) != expected_models:
                raise ValueError(f"Unexpected model inventory in {root}")
            curves = pd.read_csv(root / "per_curve_metrics.csv")
            predictions = pd.read_csv(root / "predictions.csv")
            if len(curves) != 4 * 53 or len(predictions) != 4 * 487:
                raise ValueError(f"Incomplete local-trust run: {root}")
            curves["seed"] = seed
            per_curve_parts.append(curves)
            routes = pd.read_csv(root / "gate_decisions.csv")
            if routes["curve_id"].nunique() != 53:
                raise ValueError(f"Incomplete route decisions in {root}")
            routes["seed"] = seed
            route_parts.append(routes)
            for model, values in metrics.items():
                seed_rows.append({"seed": seed, "model": model, **values})
            input_records.append(
                {
                    "seed": seed,
                    "root": str(root),
                    "source_hash": config["source_hash"],
                    "artifact_sha256": {
                        name: sha256_file(root / name) for name in required
                    },
                }
            )
        for name, values in shared_hashes.items():
            if len(values) != 1:
                raise ValueError(f"Input runs disagree on {name}: {values}")

        per_curve_seed = pd.concat(per_curve_parts, ignore_index=True)
        seed_metrics = pd.DataFrame(seed_rows)
        routes = pd.concat(route_parts, ignore_index=True)
        curve_aggregate = (
            per_curve_seed.groupby(
                ["curve_id", "source_campaign", "model"], as_index=False, sort=True
            )[METRIC_COLUMNS]
            .mean()
        )
        mean_seed_metrics = (
            seed_metrics.groupby("model", as_index=False, sort=True)
            .mean(numeric_only=True)
            .drop(columns="seed", errors="ignore")
        )
        paired: dict[str, Any] = {}
        for index, baseline in enumerate((XGB_NAME, EPR_NAME, RESIDUAL_NAME)):
            candidate = curve_aggregate[curve_aggregate["model"] == GATE_NAME]
            reference = curve_aggregate[curve_aggregate["model"] == baseline]
            aligned = candidate.merge(
                reference,
                on=["curve_id", "source_campaign"],
                suffixes=("_candidate", "_baseline"),
                validate="one_to_one",
            )
            paired[baseline] = _paired_inference(
                aligned["nrmse_candidate"].to_numpy(),
                aligned["nrmse_baseline"].to_numpy(),
                seed=20260716 + index,
                bootstrap_replicates=200_000,
                sign_flip_replicates=200_000,
            )

        source_comparison = json.loads(
            (source_holdout_root / "sota_comparison.json").read_text()
        )
        if (source_holdout_root / "failure_ledger.jsonl").stat().st_size != 0:
            raise ValueError("Local-trust source holdout has failures")
        source_safety = bool(source_comparison["source_safety_gate_pass"])
        source_exact_epr_fallback = bool(
            source_comparison["routed_to_residual_curves"] == 0
            and source_comparison["routed_to_epr_curves"] == 53
            and abs(source_comparison["absolute_nrmse_improvement"]) <= 1e-12
        )
        candidate_mean = mean_seed_metrics[mean_seed_metrics["model"] == GATE_NAME].iloc[0]
        xgb_mean = mean_seed_metrics[mean_seed_metrics["model"] == XGB_NAME].iloc[0]
        epr_mean = mean_seed_metrics[mean_seed_metrics["model"] == EPR_NAME].iloc[0]
        seed_wide = seed_metrics.pivot(index="seed", columns="model", values="curve_macro_nrmse")
        seed_deltas = seed_wide[GATE_NAME] - seed_wide[XGB_NAME]
        xgb_paired = paired[XGB_NAME]
        regular_gate = {
            "five_of_five_seed_direction": bool((seed_deltas < 0).all()),
            "paired_bootstrap_ci_upper_below_zero": bool(
                xgb_paired["bootstrap_95_ci"][1] < 0
            ),
            "paired_two_sided_sign_flip_p_below_0_05": bool(
                xgb_paired["two_sided_sign_flip_p"] < 0.05
            ),
            "majority_curves_improve": bool(xgb_paired["candidate_wins"] > 53 / 2),
            "leave_one_curve_out_never_reverses": bool(
                xgb_paired["leave_one_curve_out_direction_never_reverses"]
            ),
            "beats_projected_epr_on_nrmse": bool(
                candidate_mean["curve_macro_nrmse"] < epr_mean["curve_macro_nrmse"]
            ),
            "beats_projected_epr_on_rmse": bool(
                candidate_mean["curve_macro_rmse"] < epr_mean["curve_macro_rmse"]
            ),
            "beats_projected_epr_on_mae": bool(
                candidate_mean["curve_macro_mae"] < epr_mean["curve_macro_mae"]
            ),
            "zero_physical_violations": bool(
                candidate_mean["curve_macro_negative_prediction_rate"] == 0
                and candidate_mean["curve_macro_monotonic_violation_rate"] == 0
            ),
        }
        regular_gate["pass"] = bool(all(regular_gate.values()))
        route_frequency = (
            routes.assign(
                residual_selected=routes["selected_expert"].eq(RESIDUAL_NAME).astype(int)
            )
            .groupby("curve_id", as_index=False)
            .agg(
                residual_route_frequency=("residual_selected", "mean"),
                supported_frequency=("in_geometric_support", "mean"),
            )
        )
        curve_sources = curve_aggregate[["curve_id", "source_campaign"]].drop_duplicates()
        route_frequency = curve_sources.merge(
            route_frequency, on="curve_id", how="inner", validate="one_to_one"
        )
        comparison = {
            "protocol": "five_seed_crossfitted_local_trust_aggregate",
            "primary_metric": "curve_macro_nrmse_q_over_cu",
            "candidate": GATE_NAME,
            "candidate_mean_metrics": {
                key: json_ready(value)
                for key, value in candidate_mean.to_dict().items()
                if key != "model"
            },
            "strongest_baseline": XGB_NAME,
            "strongest_baseline_mean_metrics": {
                key: json_ready(value)
                for key, value in xgb_mean.to_dict().items()
                if key != "model"
            },
            "relative_nrmse_improvement": float(
                1 - candidate_mean["curve_macro_nrmse"] / xgb_mean["curve_macro_nrmse"]
            ),
            "paired_inference": paired,
            "regular_gate": regular_gate,
            "source_holdout_safety_gate": source_safety,
            "source_holdout_exact_epr_fallback": source_exact_epr_fallback,
            "source_holdout_comparison": source_comparison,
            "mainline_candidate_gate": bool(
                regular_gate["pass"] and source_safety and source_exact_epr_fallback
            ),
            "nature_claim_gate": False,
            "claim_status": "mainline_candidate"
            if regular_gate["pass"] and source_safety and source_exact_epr_fallback
            else "promising_but_needs_modeling",
            "remaining_blocker": "untouched fourth-source field validation",
        }
        metrics = {
            "seed_level_mean": mean_seed_metrics.set_index("model").to_dict("index"),
            "paired_inference": paired,
            "regular_gate": regular_gate,
            "source_holdout_comparison": source_comparison,
        }
        run_config = {
            "run_roots": [str(root) for root in run_roots],
            "seeds": seeds,
            "source_holdout_root": str(source_holdout_root),
            "source_hash": _source_hash(),
            "python": sys.version,
            "platform": platform.platform(),
            "input_records": input_records,
        }
        recommendations = pd.DataFrame(
            [
                {
                    "candidate": GATE_NAME,
                    "claim_status": comparison["claim_status"],
                    "action": "run_untouched_han_ye_field_validation",
                },
                {
                    "candidate": GATE_NAME,
                    "claim_status": comparison["claim_status"],
                    "action": "claim_source_holdout_safety_as_analytical_fallback_not_learned_transfer",
                },
            ]
        )
        seed_metrics.to_csv(output_root / "seed_metrics.csv", index=False)
        per_curve_seed.to_csv(output_root / "curve_seed_metrics.csv", index=False)
        curve_aggregate.to_csv(output_root / "per_curve_seed_aggregate.csv", index=False)
        routes.to_csv(output_root / "gate_decisions_all_seeds.csv", index=False)
        route_frequency.to_csv(output_root / "route_frequency.csv", index=False)
        recommendations.to_csv(output_root / "recommendations.csv", index=False)
        (output_root / "metrics.json").write_text(
            json.dumps(json_ready(metrics), indent=2, sort_keys=True) + "\n"
        )
        (output_root / "sota_comparison.json").write_text(
            json.dumps(json_ready(comparison), indent=2, sort_keys=True) + "\n"
        )
        (output_root / "run_config.json").write_text(
            json.dumps(json_ready(run_config), indent=2, sort_keys=True) + "\n"
        )
        return comparison
    except Exception as error:
        with failure_ledger.open("a") as handle:
            handle.write(
                json.dumps(
                    {
                        "status": "failed",
                        "error_type": type(error).__name__,
                        "error": str(error),
                        "traceback": traceback.format_exc(),
                    },
                    sort_keys=True,
                )
                + "\n"
            )
        raise
