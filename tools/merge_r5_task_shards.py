#!/usr/bin/env python3
"""Merge complete, disjoint R5 generation or score task shards."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aiproblem_founder.benchmark_agent.r5_io import (  # noqa: E402
    R5DataError,
    artifact_manifest,
    read_json,
    read_jsonl,
    write_json,
    write_jsonl,
)
from aiproblem_founder.benchmark_agent.r5_common_support import (  # noqa: E402
    load_common_support_item_ids,
)


VERSION = "r5-task-shard-merge-v1"


def _require_clean_manifests(shard_dirs: list[Path], expected_field: str) -> list[dict[str, Any]]:
    if len(shard_dirs) < 2 or len(set(shard_dirs)) != len(shard_dirs):
        raise R5DataError("at least two unique shard directories are required")
    manifests = []
    for shard_dir in shard_dirs:
        manifest = read_json(shard_dir / "manifest.json")
        if int(manifest.get("error_count") or 0) != 0:
            raise R5DataError(f"shard has explicit errors: {shard_dir}")
        if int(manifest.get(expected_field) or 0) <= 0:
            raise R5DataError(f"shard has no expected tasks: {shard_dir}")
        manifests.append(manifest)
    shard_counts = {int(row.get("task_shard_count") or 1) for row in manifests}
    shard_indices = {int(row.get("task_shard_index") or 0) for row in manifests}
    if len(shard_counts) != 1 or shard_indices != set(range(next(iter(shard_counts)))):
        raise R5DataError("task shard manifests do not provide complete index coverage")
    return manifests


def _unique(rows: list[dict[str, Any]], key_fn, label: str) -> list[dict[str, Any]]:
    indexed = {}
    for row in rows:
        key = key_fn(row)
        if not key or key in indexed:
            raise R5DataError(f"missing or duplicate {label}: {key!r}")
        indexed[key] = row
    return [indexed[key] for key in sorted(indexed)]


def _score_key(row: dict[str, Any]) -> str:
    parts = [
        str(row.get(field) or "").strip()
        for field in ("generation_id", "judge", "rubric_version")
    ]
    return "\x1f".join(parts) if all(parts) else ""


def merge_generation_shards(shard_dirs: list[Path], output_dir: Path) -> dict[str, Any]:
    manifests = _require_clean_manifests(shard_dirs, "task_count")
    rows = _unique(
        [row for path in shard_dirs for row in read_jsonl(path / "generations.jsonl")],
        lambda row: str(row.get("resume_key") or ""),
        "generation resume key",
    )
    expected = sum(int(row["task_count"]) for row in manifests)
    if len(rows) != expected:
        raise R5DataError(f"generation coverage mismatch: {len(rows)} != {expected}")
    output_dir.mkdir(parents=True, exist_ok=True)
    generations = write_jsonl(output_dir / "generations.jsonl", rows)
    errors = write_jsonl(output_dir / "generation_errors.jsonl", [])
    manifest = artifact_manifest(
        {"generations": generations, "errors": errors},
        version=VERSION,
        artifact_type="generations",
        shard_dirs=[str(path) for path in shard_dirs],
        completed_count=len(rows),
        error_count=0,
        complete=True,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def merge_score_shards(
    shard_dirs: list[Path],
    output_dir: Path,
    *,
    item_selection_path: Path | None = None,
    item_selection_manifest_path: Path | None = None,
) -> dict[str, Any]:
    manifests = _require_clean_manifests(shard_dirs, "expected_score_count")
    if (item_selection_path is None) != (item_selection_manifest_path is None):
        raise R5DataError("item selection and manifest must be supplied together")
    selected_item_ids = (
        load_common_support_item_ids(
            manifest_path=item_selection_manifest_path,
            selected_items_path=item_selection_path,
        )
        if item_selection_path is not None and item_selection_manifest_path is not None
        else None
    )
    scores_by_shard: list[list[dict[str, Any]]] = []
    for shard_dir in shard_dirs:
        current = read_jsonl(shard_dir / "judge_scores.jsonl")
        if selected_item_ids is not None:
            current = [
                row
                for row in current
                if str(row.get("item_id") or "").strip() in selected_item_ids
            ]
            observed_items = {
                str(row.get("item_id") or "").strip() for row in current
            }
            if observed_items != selected_item_ids:
                raise R5DataError(
                    f"score shard lacks common-support item coverage: {shard_dir}"
                )
        scores_by_shard.append(current)
    scores = _unique(
        [row for current in scores_by_shard for row in current],
        _score_key,
        "score key",
    )
    expected = (
        sum(len(current) for current in scores_by_shard)
        if selected_item_ids is not None
        else sum(int(row["expected_score_count"]) for row in manifests)
    )
    if len(scores) != expected:
        raise R5DataError(f"score coverage mismatch: {len(scores)} != {expected}")
    selected_proposal_ids = {
        str(row.get("proposal_id") or "").strip() for row in scores
    }
    human_rows = [
        row
        for path in shard_dirs
        for row in read_jsonl(path / "human_review_blind.jsonl")
    ]
    if selected_item_ids is not None:
        human_rows = [
            row
            for row in human_rows
            if str(row.get("proposal_id") or "").strip() in selected_proposal_ids
        ]
    human = _unique(
        human_rows,
        lambda row: str(row.get("proposal_id") or ""),
        "human-review proposal ID",
    )
    generation_ids = {str(row.get("generation_id") or "") for row in scores}
    if len(human) != len(generation_ids):
        raise R5DataError("human-review packet coverage does not match scored generations")
    output_dir.mkdir(parents=True, exist_ok=True)
    score_path = write_jsonl(output_dir / "judge_scores.jsonl", scores)
    error_path = write_jsonl(output_dir / "score_errors.jsonl", [])
    human_path = write_jsonl(output_dir / "human_review_blind.jsonl", human)
    artifacts = {
        "scores": score_path,
        "errors": error_path,
        "human_review": human_path,
    }
    if item_selection_path is not None and item_selection_manifest_path is not None:
        artifacts["item_selection"] = item_selection_path
        artifacts["item_selection_manifest"] = item_selection_manifest_path
    manifest = artifact_manifest(
        artifacts,
        version=VERSION,
        artifact_type="scores",
        shard_dirs=[str(path) for path in shard_dirs],
        completed_score_count=len(scores),
        human_review_count=len(human),
        common_support_applied=selected_item_ids is not None,
        item_count=len(selected_item_ids) if selected_item_ids is not None else None,
        error_count=0,
        complete=True,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def merge_score_subshards(
    shard_dirs: list[Path],
    output_dir: Path,
    *,
    parent_shard_count: int,
    parent_shard_index: int,
) -> dict[str, Any]:
    """Compose finer recovery shards into one canonical parent score shard."""
    if parent_shard_count < 2 or not 0 <= parent_shard_index < parent_shard_count:
        raise R5DataError("parent shard count must be >= 2 with a valid index")
    if len(shard_dirs) < 2 or len(set(shard_dirs)) != len(shard_dirs):
        raise R5DataError("at least two unique recovery shard directories are required")

    manifests: list[dict[str, Any]] = []
    for shard_dir in shard_dirs:
        manifest = read_json(shard_dir / "manifest.json")
        if manifest.get("complete") is not True:
            raise R5DataError(f"recovery shard is not complete: {shard_dir}")
        if int(manifest.get("error_count") or 0) != 0:
            raise R5DataError(f"recovery shard has explicit errors: {shard_dir}")
        if int(manifest.get("expected_score_count") or 0) <= 0:
            raise R5DataError(f"recovery shard has no expected scores: {shard_dir}")
        manifests.append(manifest)

    child_counts = {int(row.get("task_shard_count") or 1) for row in manifests}
    if len(child_counts) != 1:
        raise R5DataError("recovery shards do not share one child shard count")
    child_shard_count = next(iter(child_counts))
    if child_shard_count <= parent_shard_count or child_shard_count % parent_shard_count:
        raise R5DataError("child shard count must be a strict multiple of parent shard count")
    observed_indices = {int(row.get("task_shard_index") or 0) for row in manifests}
    expected_indices = set(
        range(parent_shard_index, child_shard_count, parent_shard_count)
    )
    if observed_indices != expected_indices or len(observed_indices) != len(manifests):
        raise R5DataError(
            "recovery shard indices do not exactly cover the requested parent shard"
        )

    scores = _unique(
        [row for path in shard_dirs for row in read_jsonl(path / "judge_scores.jsonl")],
        _score_key,
        "score key",
    )
    expected_scores = sum(int(row["expected_score_count"]) for row in manifests)
    if len(scores) != expected_scores:
        raise R5DataError(f"score coverage mismatch: {len(scores)} != {expected_scores}")
    human = _unique(
        [row for path in shard_dirs for row in read_jsonl(path / "human_review_blind.jsonl")],
        lambda row: str(row.get("proposal_id") or ""),
        "human-review proposal ID",
    )
    generation_ids = {str(row.get("generation_id") or "") for row in scores}
    if len(human) != len(generation_ids):
        raise R5DataError("human-review packet coverage does not match scored generations")

    output_dir.mkdir(parents=True, exist_ok=True)
    score_path = write_jsonl(output_dir / "judge_scores.jsonl", scores)
    error_path = write_jsonl(output_dir / "score_errors.jsonl", [])
    human_path = write_jsonl(output_dir / "human_review_blind.jsonl", human)
    manifest = artifact_manifest(
        {"scores": score_path, "errors": error_path, "human_review": human_path},
        version=VERSION,
        artifact_type="score_recovery_parent_shard",
        shard_dirs=[str(path) for path in shard_dirs],
        child_task_shard_count=child_shard_count,
        task_shard_count=parent_shard_count,
        task_shard_index=parent_shard_index,
        expected_score_count=expected_scores,
        completed_score_count=len(scores),
        human_review_count=len(human),
        error_count=0,
        complete=True,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def merge_generation_runs(
    run_dirs: list[Path],
    output_dir: Path,
    *,
    expected_models: list[str],
    expected_conditions: tuple[str, ...] = ("E0", "E1", "E2", "E3"),
    item_selection_path: Path | None = None,
    item_selection_manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Merge complete single-model runs with exact model/item/condition coverage."""
    if len(run_dirs) < 2 or len(run_dirs) != len(set(run_dirs)):
        raise R5DataError("at least two unique generation run directories are required")
    if not expected_models or len(expected_models) != len(set(expected_models)):
        raise R5DataError("expected models must be a non-empty unique list")
    if not expected_conditions or len(expected_conditions) != len(set(expected_conditions)):
        raise R5DataError("expected conditions must be non-empty and unique")
    if (item_selection_path is None) != (item_selection_manifest_path is None):
        raise R5DataError("item selection and manifest must be supplied together")
    selected_item_ids = (
        load_common_support_item_ids(
            manifest_path=item_selection_manifest_path,
            selected_items_path=item_selection_path,
        )
        if item_selection_path is not None and item_selection_manifest_path is not None
        else None
    )

    rows: list[dict[str, Any]] = []
    artifact_paths: dict[str, Path] = {}
    if item_selection_path is not None and item_selection_manifest_path is not None:
        artifact_paths["item_selection"] = item_selection_path
        artifact_paths["item_selection_manifest"] = item_selection_manifest_path
    observed_run_models: list[str] = []
    for index, run_dir in enumerate(run_dirs):
        manifest_path = run_dir / "manifest.json"
        generations_path = run_dir / "generations.jsonl"
        errors_path = run_dir / "generation_errors.jsonl"
        manifest = read_json(manifest_path)
        if manifest.get("complete") is not True or int(manifest.get("error_count") or 0) != 0:
            raise R5DataError(f"generation run is not complete and clean: {run_dir}")
        if errors_path.exists() and read_jsonl(errors_path):
            raise R5DataError(f"generation run has non-empty error rows: {run_dir}")
        current = read_jsonl(generations_path)
        models = {str(row.get("model") or "").strip() for row in current}
        if len(models) != 1 or "" in models:
            raise R5DataError(f"generation run must contain exactly one model: {run_dir}")
        observed_run_models.append(next(iter(models)))
        if selected_item_ids is not None:
            current = [
                row
                for row in current
                if str(row.get("item_id") or "").strip() in selected_item_ids
            ]
        rows.extend(current)
        artifact_paths[f"run_{index:02d}_manifest"] = manifest_path
        artifact_paths[f"run_{index:02d}_generations"] = generations_path

    if set(observed_run_models) != set(expected_models) or len(observed_run_models) != len(
        expected_models
    ):
        raise R5DataError(
            "generation run models do not match expected models: "
            f"observed={sorted(observed_run_models)}, expected={sorted(expected_models)}"
        )
    merged = _unique(rows, lambda row: str(row.get("resume_key") or ""), "generation resume key")
    if len({str(row.get("generation_id") or "") for row in merged}) != len(merged):
        raise R5DataError("generation IDs are missing or duplicated across runs")
    versions = {str(row.get("dataset_version") or "").strip() for row in merged}
    if len(versions) != 1 or "" in versions:
        raise R5DataError(f"generation runs do not share one dataset version: {versions}")

    by_model: dict[str, list[dict[str, Any]]] = {}
    for model in expected_models:
        by_model[model] = [row for row in merged if row.get("model") == model]
    reference_items = selected_item_ids or {
        str(row.get("item_id") or "").strip() for row in by_model[expected_models[0]]
    }
    if not reference_items or "" in reference_items:
        raise R5DataError("reference model has missing or empty item coverage")
    expected_cells = {
        (item_id, condition) for item_id in reference_items for condition in expected_conditions
    }
    for model, model_rows in by_model.items():
        cells = [
            (
                str(row.get("item_id") or "").strip(),
                str(row.get("condition") or "").strip().upper(),
            )
            for row in model_rows
        ]
        if len(cells) != len(set(cells)) or set(cells) != expected_cells:
            raise R5DataError(f"model {model!r} lacks exact item-condition coverage")

    output_dir.mkdir(parents=True, exist_ok=True)
    generations = write_jsonl(output_dir / "generations.jsonl", merged)
    errors = write_jsonl(output_dir / "generation_errors.jsonl", [])
    manifest = artifact_manifest(
        {**artifact_paths, "generations": generations, "errors": errors},
        version=VERSION,
        artifact_type="multi_model_generations",
        dataset_version=next(iter(versions)),
        models=expected_models,
        conditions=list(expected_conditions),
        item_count=len(reference_items),
        common_support_applied=selected_item_ids is not None,
        completed_count=len(merged),
        error_count=0,
        complete=True,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("generations", "generation-runs", "scores", "score-subshards")
    )
    parser.add_argument("--shard-dir", action="append", type=Path, required=True)
    parser.add_argument("--expected-model", action="append", default=[])
    parser.add_argument(
        "--expected-condition",
        action="append",
        default=[],
        help="Expected condition for generation-runs; repeat for E0/E2/E4",
    )
    parser.add_argument("--parent-shard-count", type=int)
    parser.add_argument("--parent-shard-index", type=int)
    parser.add_argument("--item-selection", type=Path)
    parser.add_argument("--item-selection-manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "generations":
        result = merge_generation_shards(args.shard_dir, args.output_dir)
    elif args.mode == "generation-runs":
        result = merge_generation_runs(
            args.shard_dir,
            args.output_dir,
            expected_models=args.expected_model,
            expected_conditions=(
                tuple(args.expected_condition)
                if args.expected_condition
                else ("E0", "E1", "E2", "E3")
            ),
            item_selection_path=args.item_selection,
            item_selection_manifest_path=args.item_selection_manifest,
        )
    elif args.mode == "score-subshards":
        if args.parent_shard_count is None or args.parent_shard_index is None:
            parser.error("score-subshards requires --parent-shard-count and --parent-shard-index")
        result = merge_score_subshards(
            args.shard_dir,
            args.output_dir,
            parent_shard_count=args.parent_shard_count,
            parent_shard_index=args.parent_shard_index,
        )
    else:
        result = merge_score_shards(
            args.shard_dir,
            args.output_dir,
            item_selection_path=args.item_selection,
            item_selection_manifest_path=args.item_selection_manifest,
        )
    print(result)


if __name__ == "__main__":
    main()
