#!/usr/bin/env python3
"""Fail-fast completion audit for the formal scalar-419 exact-HOA run."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


REQUIRED_ARTIFACTS = (
    "metrics.json",
    "sota_comparison.json",
    "run_config.json",
    "predictions.csv",
    "per_seed_metrics.csv",
    "model_selection.csv",
    "leakage_audit.json",
    "repeated_seed_summary.json",
    "recommendations.csv",
)
REQUIRED_CLAIM_FIELDS = (
    "claim_status",
    "valid_sota_exceedance",
    "valid_field_sota_exceedance",
    "protocol_name",
    "strong_baseline",
    "same_protocol_compatible",
    "data_hashes",
    "source_license_status",
)
EXPECTED_TASKS = 3 * 5 * 2 * 3
EXPECTED_OBJECTIVE_CALLS = 120 * (200 + 1)
EXPECTED_PREDICTIONS = 3 * 4 * 419 * 2
EXPECTED_SEED_METRICS = 3 * 4
EXPECTED_SELECTIONS = 3 * 5 * 2 * 3


def audit(run_dir: Path) -> dict[str, Any]:
    missing = [name for name in REQUIRED_ARTIFACTS if not (run_dir / name).is_file()]
    if missing:
        raise RuntimeError(f"Missing exact-HOA artifacts: {missing}")

    config = _read_json(run_dir / "run_config.json")
    metrics = _read_json(run_dir / "metrics.json")
    comparison = _read_json(run_dir / "sota_comparison.json")
    leakage = _read_json(run_dir / "leakage_audit.json")
    summaries = _read_json(run_dir / "repeated_seed_summary.json")

    if config.get("status") != "completed" or not config.get("official_budget"):
        raise RuntimeError("Run config does not prove completed official budget")
    if config.get("population") != 120 or config.get("iterations") != 200:
        raise RuntimeError("Run config does not use released population/iteration budget")
    if config.get("seeds") != [20260741, 20260742, 20260743]:
        raise RuntimeError(f"Unexpected seeds: {config.get('seeds')}")
    if config.get("outer_splits") != 5 or config.get("inner_splits") != 5:
        raise RuntimeError("Exact-HOA nested fold count mismatch")

    task_files = sorted((run_dir / "optimizer_tasks").glob("*.json"))
    if len(task_files) != EXPECTED_TASKS:
        raise RuntimeError(f"Expected {EXPECTED_TASKS} optimizer tasks, observed {len(task_files)}")
    tasks = [_read_json(path) for path in task_files]
    if len({row.get("task_signature") for row in tasks}) != EXPECTED_TASKS:
        raise RuntimeError("Optimizer task signatures are not complete and unique")
    bad_budgets = [row.get("task_id") for row in tasks if row.get("objective_calls") != EXPECTED_OBJECTIVE_CALLS]
    if bad_budgets:
        raise RuntimeError(f"Optimizer tasks with wrong released budget: {bad_budgets}")
    if any(
        not isinstance(row.get("best_fitness"), (int, float))
        or not math.isfinite(float(row["best_fitness"]))
        for row in tasks
    ):
        raise RuntimeError("At least one optimizer task lacks finite numeric best fitness")

    if metrics.get("status") != "completed" or not metrics.get("official_budget_executed"):
        raise RuntimeError("Metrics do not prove completed official budget")
    missing_claim = [field for field in REQUIRED_CLAIM_FIELDS if field not in metrics]
    if missing_claim:
        raise RuntimeError(f"Metrics missing claim fields: {missing_claim}")
    if metrics.get("valid_field_sota_exceedance") is not False or metrics.get("sota_claim_allowed") is not False:
        raise RuntimeError("Exact-HOA artifact overclaims field SOTA")
    if comparison.get("valid_field_sota_exceedance") is not False:
        raise RuntimeError("SOTA comparison overclaims field SOTA")

    if leakage.get("group_count") != 85 or leakage.get("group_overlap_violations") != 0:
        raise RuntimeError("Leakage audit does not prove 85 groups with zero overlap")
    fold_rows = leakage.get("outer_fold_audit", [])
    if len(fold_rows) != 15 or any(row.get("group_overlap_count") != 0 for row in fold_rows):
        raise RuntimeError("Outer-fold audit is incomplete or contains leakage")

    prediction_count = _csv_rows(run_dir / "predictions.csv")
    metric_count = _csv_rows(run_dir / "per_seed_metrics.csv")
    selection_count = _csv_rows(run_dir / "model_selection.csv")
    if prediction_count != EXPECTED_PREDICTIONS:
        raise RuntimeError(f"Expected {EXPECTED_PREDICTIONS} predictions, observed {prediction_count}")
    if metric_count != EXPECTED_SEED_METRICS:
        raise RuntimeError(f"Expected {EXPECTED_SEED_METRICS} seed metrics, observed {metric_count}")
    if selection_count != EXPECTED_SELECTIONS:
        raise RuntimeError(f"Expected {EXPECTED_SELECTIONS} selections, observed {selection_count}")
    if len(summaries) != 4 or any(row.get("seeds") != 3 for row in summaries):
        raise RuntimeError("Repeated-seed summary does not cover four models and three seeds")

    figure = run_dir / "figures" / "salt_cavern_scalar_419_exact_hoa_comparison.pdf"
    if not figure.is_file() or figure.stat().st_size < 10_000:
        raise RuntimeError("Exact-HOA comparison PDF is missing or unexpectedly small")

    return {
        "status": "exact_hoa_artifact_audit_passed",
        "run_dir": str(run_dir),
        "optimizer_tasks": len(task_files),
        "objective_calls_per_task": EXPECTED_OBJECTIVE_CALLS,
        "predictions": prediction_count,
        "per_seed_metrics": metric_count,
        "model_selections": selection_count,
        "outer_fold_audits": len(fold_rows),
        "group_overlap_violations": 0,
        "claim_status": metrics["claim_status"],
        "valid_field_sota_exceedance": False,
        "sota_claim_allowed": False,
        "strong_baseline": metrics["strong_baseline"],
        "grouped_benchmark_exact_hoa_exceedance": metrics["grouped_benchmark_exact_hoa_exceedance"],
    }


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _csv_rows(path: Path) -> int:
    with path.open(encoding="utf-8", newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = audit(args.run_dir)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
