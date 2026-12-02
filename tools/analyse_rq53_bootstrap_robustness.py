#!/usr/bin/env python3
"""High-precision bootstrap sensitivity for the frozen RQ5.3 analysis."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from aiproblem_founder.benchmark_agent.r5_stats import (
    hierarchical_model_item_bootstrap_ci,
)


ANALYSIS_VERSION = "r5-rq53-diagnostic-replication-v6"
VERSION = "r5-rq53-bootstrap-robustness-v1"
MODELS = (
    "M03",
    "M05",
    "M02",
    "M06",
    "M01",
    "M04",
)
COMPARISONS = ("E2_minus_E0", "E2_minus_E3")
SEEDS = tuple(range(20260730, 20260735))
ITERATIONS = 20_000


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"non-object JSONL row in {path}")
                rows.append(value)
    return rows


def analyse(
    *,
    primary_summary_path: Path,
    paired_deltas_path: Path,
    output_dir: Path,
    seeds: tuple[int, ...] = SEEDS,
    iterations: int = ITERATIONS,
) -> dict[str, Any]:
    if not seeds or iterations <= 0:
        raise ValueError("robustness seeds and iterations must be non-empty and positive")
    primary = json.loads(primary_summary_path.read_text(encoding="utf-8"))
    if (
        not isinstance(primary, dict)
        or primary.get("version") != ANALYSIS_VERSION
        or primary.get("generation_cells") != 1278
        or primary.get("coverage_complete") is not True
    ):
        raise ValueError("invalid frozen RQ5.3 primary summary")
    rows = [
        row
        for row in _read_jsonl(paired_deltas_path)
        if row.get("metric") == "status_set_instance_f1"
        and row.get("comparison") in COMPARISONS
    ]
    if len(rows) != 852:
        raise ValueError("expected 852 primary paired-delta rows")
    observed = {
        (row.get("comparison"), row.get("model"), row.get("item_id"))
        for row in rows
    }
    expected_items = {row.get("item_id") for row in rows}
    if (
        len(expected_items) != 71
        or observed
        != {
            (comparison, model, item_id)
            for comparison in COMPARISONS
            for model in MODELS
            for item_id in expected_items
        }
    ):
        raise ValueError("paired-delta matrix is incomplete")

    comparison_results: list[dict[str, Any]] = []
    for comparison in COMPARISONS:
        selected = [row for row in rows if row["comparison"] == comparison]
        model_values: dict[str, list[float]] = defaultdict(list)
        for row in selected:
            model_values[row["model"]].append(float(row["delta"]))
        seed_results = [
            {
                "seed": seed,
                **hierarchical_model_item_bootstrap_ci(
                    dict(model_values),
                    seed=seed,
                    iterations=iterations,
                ),
            }
            for seed in seeds
        ]
        leave_one_model_means = {
            excluded: mean(
                mean(values)
                for model, values in model_values.items()
                if model != excluded
            )
            for excluded in MODELS
        }
        leave_one_item_means = {}
        for excluded_item in sorted(expected_items):
            per_model = []
            for model in MODELS:
                values = [
                    float(row["delta"])
                    for row in selected
                    if row["model"] == model
                    and row["item_id"] != excluded_item
                ]
                per_model.append(mean(values))
            leave_one_item_means[excluded_item] = mean(per_model)
        comparison_results.append(
            {
                "comparison": comparison,
                "iterations_per_seed": iterations,
                "seeds": list(seeds),
                "seed_results": seed_results,
                "ci95_low_min": min(row["ci95_low"] for row in seed_results),
                "ci95_low_max": max(row["ci95_low"] for row in seed_results),
                "all_high_precision_ci_lows_positive": all(
                    row["ci95_low"] > 0 for row in seed_results
                ),
                "leave_one_model_means": leave_one_model_means,
                "leave_one_model_min_mean": min(leave_one_model_means.values()),
                "all_leave_one_model_means_positive": all(
                    value > 0 for value in leave_one_model_means.values()
                ),
                "leave_one_item_min_mean": min(leave_one_item_means.values()),
                "leave_one_item_max_mean": max(leave_one_item_means.values()),
                "all_leave_one_item_means_positive": all(
                    value > 0 for value in leave_one_item_means.values()
                ),
            }
        )
    all_checks_passed = all(
        row["all_high_precision_ci_lows_positive"]
        and row["all_leave_one_model_means_positive"]
        and row["all_leave_one_item_means_positive"]
        for row in comparison_results
    )
    result = {
        "version": VERSION,
        "analysis_version": ANALYSIS_VERSION,
        "primary_result_unchanged": True,
        "comparison_results": comparison_results,
        "all_robustness_checks_passed": all_checks_passed,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "robustness_summary.json"
    summary_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    manifest = {
        "version": VERSION,
        "complete": True,
        "all_robustness_checks_passed": all_checks_passed,
        "artifacts": {
            "primary_summary": {
                "path": str(primary_summary_path),
                "sha256": _sha256(primary_summary_path),
            },
            "paired_deltas": {
                "path": str(paired_deltas_path),
                "sha256": _sha256(paired_deltas_path),
            },
            "robustness_summary": {
                "path": str(summary_path),
                "sha256": _sha256(summary_path),
            },
        },
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--primary-summary", required=True, type=Path)
    parser.add_argument("--paired-deltas", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            analyse(
                primary_summary_path=args.primary_summary,
                paired_deltas_path=args.paired_deltas,
                output_dir=args.output_dir,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
