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


CANDIDATE = "epr_residual_catboost_projected"
BASELINES = ("xgboost", "epr_moga_projected")
CURVE_METRICS = (
    "nrmse",
    "rmse",
    "mae",
    "endpoint_abs_error",
    "negative_prediction_rate",
    "monotonic_violation_rate",
)


def _source_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _paired_inference(
    candidate: np.ndarray,
    baseline: np.ndarray,
    *,
    seed: int,
    bootstrap_replicates: int,
    sign_flip_replicates: int,
) -> dict[str, Any]:
    delta = np.asarray(candidate, dtype=float) - np.asarray(baseline, dtype=float)
    if delta.ndim != 1 or len(delta) < 2 or not np.isfinite(delta).all():
        raise ValueError("Paired inference requires finite one-dimensional samples")
    rng = np.random.default_rng(seed)
    bootstrap_means = np.empty(bootstrap_replicates, dtype=float)
    batch_size = 10_000
    for start in range(0, bootstrap_replicates, batch_size):
        stop = min(start + batch_size, bootstrap_replicates)
        index = rng.integers(0, len(delta), size=(stop - start, len(delta)))
        bootstrap_means[start:stop] = delta[index].mean(axis=1)
    observed = float(delta.mean())
    exceedances = 0
    for start in range(0, sign_flip_replicates, batch_size):
        stop = min(start + batch_size, sign_flip_replicates)
        signs = rng.integers(0, 2, size=(stop - start, len(delta)), dtype=np.int8)
        signs = signs * 2 - 1
        permuted = (signs * delta).mean(axis=1)
        exceedances += int(np.count_nonzero(np.abs(permuted) >= abs(observed)))
    leave_one_out = (delta.sum() - delta) / (len(delta) - 1)
    return {
        "unit": "curve_after_averaging_over_seeds",
        "curve_count": int(len(delta)),
        "candidate_minus_baseline_mean": observed,
        "candidate_minus_baseline_median": float(np.median(delta)),
        "bootstrap_95_ci": [
            float(np.quantile(bootstrap_means, 0.025)),
            float(np.quantile(bootstrap_means, 0.975)),
        ],
        "bootstrap_replicates": bootstrap_replicates,
        "two_sided_sign_flip_p": float(
            (exceedances + 1) / (sign_flip_replicates + 1)
        ),
        "sign_flip_replicates": sign_flip_replicates,
        "candidate_wins": int(np.count_nonzero(delta < 0)),
        "baseline_wins": int(np.count_nonzero(delta > 0)),
        "ties": int(np.count_nonzero(delta == 0)),
        "leave_one_curve_out_mean_delta_min": float(leave_one_out.min()),
        "leave_one_curve_out_mean_delta_max": float(leave_one_out.max()),
        "leave_one_curve_out_direction_never_reverses": bool(
            np.all(leave_one_out < 0)
        ),
    }


def _load_run(root: Path, expected_seed: int) -> tuple[dict[str, Any], pd.DataFrame]:
    required = {
        "failure_ledger.jsonl",
        "metrics.json",
        "per_curve_metrics.csv",
        "predictions.csv",
        "recommendations.csv",
        "run_config.json",
        "selection_ledger.json",
        "sota_comparison.json",
    }
    missing = sorted(name for name in required if not (root / name).is_file())
    if missing:
        raise FileNotFoundError(f"Missing repeated-seed artifacts in {root}: {missing}")
    if (root / "failure_ledger.jsonl").stat().st_size != 0:
        raise ValueError(f"Non-empty failure ledger in completed run: {root}")
    config = json.loads((root / "run_config.json").read_text())
    if int(config["seed"]) != expected_seed:
        raise ValueError(f"Seed mismatch in {root}: {config['seed']} != {expected_seed}")
    metrics = json.loads((root / "metrics.json").read_text())
    comparison = json.loads((root / "sota_comparison.json").read_text())
    if int(metrics["seed"]) != expected_seed or int(comparison["seed"]) != expected_seed:
        raise ValueError(f"Seed mismatch across JSON artifacts in {root}")
    prediction = pd.read_csv(root / "predictions.csv")
    per_curve = pd.read_csv(root / "per_curve_metrics.csv")
    if len(prediction) != 3 * 487 or len(per_curve) != 3 * 53:
        raise ValueError(
            f"Incomplete repeated run {root}: predictions={len(prediction)}, "
            f"per_curve={len(per_curve)}"
        )
    if set(per_curve["model"].unique()) != {CANDIDATE, *BASELINES}:
        raise ValueError(f"Unexpected model inventory in {root}")
    if per_curve.groupby("model")["curve_id"].nunique().to_dict() != {
        CANDIDATE: 53,
        "epr_moga_projected": 53,
        "xgboost": 53,
    }:
        raise ValueError(f"Incomplete curve coverage in {root}")
    per_curve["seed"] = expected_seed
    record = {
        "seed": expected_seed,
        "root": str(root),
        "dataset_sha256": config["dataset_sha256"],
        "fold_manifest_sha256": config["fold_manifest_sha256"],
        "data_manifest_sha256": config["data_manifest_sha256"],
        "source_hash": config["source_hash"],
        "artifact_sha256": {
            name: sha256_file(root / name) for name in sorted(required)
        },
        "metrics": metrics["models"],
        "comparison": comparison,
    }
    return record, per_curve


def aggregate_repeated_seeds(
    *,
    run_roots: list[Path],
    seeds: list[int],
    source_holdout_root: Path,
    output_root: Path,
    bootstrap_replicates: int = 200_000,
    sign_flip_replicates: int = 200_000,
) -> dict[str, Any]:
    if len(run_roots) != 5 or len(seeds) != 5 or len(set(seeds)) != 5:
        raise ValueError("Exactly five unique repeated seeds are required")
    if output_root.exists():
        raise FileExistsError(f"Output root already exists: {output_root}")
    output_root.mkdir(parents=True)
    failure_ledger = output_root / "failure_ledger.jsonl"
    failure_ledger.write_text("")
    try:
        loaded = [_load_run(root, seed) for root, seed in zip(run_roots, seeds)]
        records = [item[0] for item in loaded]
        per_curve_seed = pd.concat([item[1] for item in loaded], ignore_index=True)
        for hash_name in (
            "dataset_sha256",
            "fold_manifest_sha256",
            "data_manifest_sha256",
        ):
            values = {record[hash_name] for record in records}
            if len(values) != 1:
                raise ValueError(f"Repeated runs disagree on {hash_name}: {values}")

        seed_rows = []
        for record in records:
            for model, values in record["metrics"].items():
                seed_rows.append({"seed": record["seed"], "model": model, **values})
        seed_metrics = pd.DataFrame(seed_rows)
        mean_seed_metrics = (
            seed_metrics.groupby("model", sort=True)
            .mean(numeric_only=True)
            .drop(columns="seed", errors="ignore")
            .reset_index()
        )

        curve_aggregate = (
            per_curve_seed.groupby(
                ["curve_id", "source_campaign", "model"], sort=True, as_index=False
            )[list(CURVE_METRICS)]
            .mean()
        )
        paired = {}
        for index, baseline in enumerate(BASELINES):
            candidate_frame = curve_aggregate[curve_aggregate["model"] == CANDIDATE]
            baseline_frame = curve_aggregate[curve_aggregate["model"] == baseline]
            merged = candidate_frame.merge(
                baseline_frame,
                on=["curve_id", "source_campaign"],
                suffixes=("_candidate", "_baseline"),
                validate="one_to_one",
            )
            paired[baseline] = _paired_inference(
                merged["nrmse_candidate"].to_numpy(),
                merged["nrmse_baseline"].to_numpy(),
                seed=20260716 + index,
                bootstrap_replicates=bootstrap_replicates,
                sign_flip_replicates=sign_flip_replicates,
            )

        source_rows = []
        for (source, model), group in curve_aggregate.groupby(
            ["source_campaign", "model"], sort=True
        ):
            source_rows.append(
                {
                    "source_campaign": source,
                    "model": model,
                    "curves": int(len(group)),
                    **{f"curve_macro_{metric}": float(group[metric].mean()) for metric in CURVE_METRICS},
                }
            )
        source_metrics = pd.DataFrame(source_rows)

        source_comparison_path = source_holdout_root / "sota_comparison.json"
        source_failure_path = source_holdout_root / "failure_ledger.jsonl"
        if not source_comparison_path.is_file() or not source_failure_path.is_file():
            raise FileNotFoundError("Source-holdout gate artifacts are incomplete")
        if source_failure_path.stat().st_size != 0:
            raise ValueError("Source-holdout gate has a non-empty failure ledger")
        source_holdout = json.loads(source_comparison_path.read_text())

        xgb_stats = paired["xgboost"]
        candidate_seed = seed_metrics[seed_metrics["model"] == CANDIDATE].set_index("seed")
        xgb_seed = seed_metrics[seed_metrics["model"] == "xgboost"].set_index("seed")
        seed_deltas = candidate_seed["curve_macro_nrmse"] - xgb_seed["curve_macro_nrmse"]
        best_absolute_baseline = (
            mean_seed_metrics[mean_seed_metrics["model"].isin(BASELINES)]
            .sort_values("curve_macro_rmse")
            .iloc[0]
        )
        candidate_mean = mean_seed_metrics[mean_seed_metrics["model"] == CANDIDATE].iloc[0]
        absolute_guard = {
            metric: bool(candidate_mean[metric] <= 1.05 * best_absolute_baseline[metric])
            for metric in (
                "curve_macro_rmse",
                "curve_macro_mae",
                "curve_macro_endpoint_abs_error",
            )
        }
        regular_gate = {
            "five_of_five_seed_direction": bool((seed_deltas < 0).all()),
            "paired_bootstrap_ci_upper_below_zero": bool(
                xgb_stats["bootstrap_95_ci"][1] < 0
            ),
            "paired_two_sided_sign_flip_p_below_0_05": bool(
                xgb_stats["two_sided_sign_flip_p"] < 0.05
            ),
            "majority_of_curves_improved": bool(xgb_stats["candidate_wins"] > 53 / 2),
            "leave_one_curve_out_direction_never_reverses": bool(
                xgb_stats["leave_one_curve_out_direction_never_reverses"]
            ),
            "absolute_metric_guard_vs_best_absolute_baseline": bool(
                all(absolute_guard.values())
            ),
            "zero_negative_or_monotonic_predictions": bool(
                candidate_mean["curve_macro_negative_prediction_rate"] == 0
                and candidate_mean["curve_macro_monotonic_violation_rate"] == 0
            ),
        }
        regular_gate["pass"] = bool(all(regular_gate.values()))
        zero_shot_source_gate = bool(source_holdout.get("claim_gate_pass", False))
        nature_claim_gate = bool(regular_gate["pass"] and zero_shot_source_gate)

        comparison = {
            "protocol": "five_seed_source_stratified_curve_grouped_aggregate",
            "primary_metric": "curve_macro_nrmse_q_over_cu",
            "candidate": CANDIDATE,
            "primary_baseline": "xgboost",
            "seed_count": 5,
            "curve_count": 53,
            "candidate_mean_curve_macro_nrmse": float(
                candidate_mean["curve_macro_nrmse"]
            ),
            "xgboost_mean_curve_macro_nrmse": float(
                mean_seed_metrics.loc[
                    mean_seed_metrics["model"] == "xgboost", "curve_macro_nrmse"
                ].iloc[0]
            ),
            "relative_nrmse_improvement": float(
                1
                - candidate_mean["curve_macro_nrmse"]
                / mean_seed_metrics.loc[
                    mean_seed_metrics["model"] == "xgboost", "curve_macro_nrmse"
                ].iloc[0]
            ),
            "seed_nrmse_deltas_candidate_minus_xgboost": {
                str(seed): float(value) for seed, value in seed_deltas.items()
            },
            "paired_inference": paired,
            "absolute_guard_details": absolute_guard,
            "regular_curve_generalization_gate": regular_gate,
            "zero_shot_source_holdout_gate": zero_shot_source_gate,
            "zero_shot_source_reversals": source_holdout.get("source_reversals", []),
            "nature_claim_gate": nature_claim_gate,
            "claim_status": (
                "mainline_candidate" if nature_claim_gate else "promising_but_needs_modeling"
            ),
            "claim_boundary": (
                "No cross-source or Nature-level SOTA claim while the independent "
                "source-holdout gate remains negative."
            ),
        }
        metrics = {
            "seed_level_mean": mean_seed_metrics.set_index("model").to_dict("index"),
            "paired_inference": paired,
            "regular_gate": regular_gate,
            "source_holdout_summary": source_holdout,
        }
        run_config = {
            "run_roots": [str(root) for root in run_roots],
            "seeds": seeds,
            "source_holdout_root": str(source_holdout_root),
            "bootstrap_replicates": bootstrap_replicates,
            "sign_flip_replicates": sign_flip_replicates,
            "source_hash": _source_hash(),
            "python": sys.version,
            "platform": platform.platform(),
            "input_records": records,
        }
        recommendations = pd.DataFrame(
            [
                {
                    "candidate": CANDIDATE,
                    "claim_status": comparison["claim_status"],
                    "action": "retain_regular_curve_generalization_result",
                    "reason": "five-seed paired gate passed" if regular_gate["pass"] else "regular gate failed",
                },
                {
                    "candidate": CANDIDATE,
                    "claim_status": comparison["claim_status"],
                    "action": "prohibit_zero_shot_cross_source_sota_claim",
                    "reason": "leave-one-source-out candidate lost to projected EPR in all three sources",
                },
                {
                    "candidate": CANDIDATE,
                    "claim_status": comparison["claim_status"],
                    "action": "run_preregistered_equal_budget_few_shot_and_untouched_field_validation",
                    "reason": "required before Nature-level claim",
                },
            ]
        )

        seed_metrics.to_csv(output_root / "seed_metrics.csv", index=False)
        per_curve_seed.to_csv(output_root / "curve_seed_metrics.csv", index=False)
        curve_aggregate.to_csv(output_root / "per_curve_seed_aggregate.csv", index=False)
        source_metrics.to_csv(output_root / "source_metrics.csv", index=False)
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
