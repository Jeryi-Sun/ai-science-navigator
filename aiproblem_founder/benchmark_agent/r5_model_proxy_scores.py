"""Prepare blind R5 score packets and import complete model-proxy panels."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from .r5_io import (
    R5DataError,
    artifact_manifest,
    now_iso,
    read_jsonl,
    write_json,
    write_jsonl,
)
from .r5_schema import normalize_space
from .r5_score import (
    RUBRIC_FIELDS,
    RUBRIC_VERSION,
    SYSTEM_PROMPT,
    _judge_prompt,
    _proposal_id,
    validate_judge_output,
)


VERSION = "r5-model-proxy-score-import-v1"


def _index(rows: list[dict[str, Any]], field: str, source: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = normalize_space(row.get(field))
        if not key or key in result:
            raise R5DataError(f"{source}: missing or duplicate {field}: {key!r}")
        result[key] = row
    return result


def _packet(item: dict[str, Any], generation: dict[str, Any]) -> dict[str, Any]:
    generation_id = normalize_space(generation.get("generation_id"))
    prompt = _judge_prompt(item, generation)
    return {
        "generation_id": generation_id,
        "rubric_version": RUBRIC_VERSION,
        "system_prompt": SYSTEM_PROMPT,
        "judge_prompt": prompt,
        "packet_sha256": hashlib.sha256(
            (SYSTEM_PROMPT + "\x1f" + prompt).encode("utf-8")
        ).hexdigest(),
    }


def prepare_model_proxy_score_packets(
    *,
    generations_path: Path,
    dataset_path: Path,
    output_dir: Path,
    shard_count: int = 12,
) -> dict[str, Any]:
    if shard_count <= 0:
        raise R5DataError("score packet shard_count must be positive")
    generations = _index(read_jsonl(generations_path), "generation_id", "generations")
    items = _index(read_jsonl(dataset_path), "item_id", "dataset")
    packets = []
    for generation_id in sorted(generations):
        generation = generations[generation_id]
        item_id = normalize_space(generation.get("item_id"))
        if item_id not in items:
            raise R5DataError(f"generation references unknown item: {item_id!r}")
        packets.append(_packet(items[item_id], generation))
    if shard_count > len(packets):
        raise R5DataError("score packet shard_count exceeds generation count")

    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {
        "packets": write_jsonl(output_dir / "packets.jsonl", packets),
    }
    shard_counts = []
    for index in range(shard_count):
        shard_rows = [row for position, row in enumerate(packets) if position % shard_count == index]
        shard_dir = output_dir / "shards" / f"shard_{index:02d}"
        shard_path = write_jsonl(shard_dir / "packets.jsonl", shard_rows)
        write_json(
            shard_dir / "manifest.json",
            artifact_manifest(
                {"packets": shard_path, "generations": generations_path, "dataset": dataset_path},
                version=VERSION,
                task_shard_count=shard_count,
                task_shard_index=index,
                packet_count=len(shard_rows),
                blind_fields_excluded=["model", "condition", "item_id", "hidden_labels"],
            ),
        )
        paths[f"shard_{index:02d}"] = shard_path
        shard_counts.append(len(shard_rows))
    manifest = artifact_manifest(
        {**paths, "generations": generations_path, "dataset": dataset_path},
        version=VERSION,
        rubric_version=RUBRIC_VERSION,
        generation_count=len(generations),
        packet_count=len(packets),
        shard_count=shard_count,
        shard_packet_counts=shard_counts,
        model_proxy_not_human=True,
        blind_fields_excluded=["model", "condition", "item_id", "hidden_labels"],
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def import_model_proxy_scores(
    *,
    generations_path: Path,
    dataset_path: Path,
    packets_path: Path,
    judge_outputs: dict[str, list[Path]],
    output_dir: Path,
    source_protocol_path: Path | None = None,
) -> dict[str, Any]:
    if len(judge_outputs) < 2 or any(not normalize_space(judge) for judge in judge_outputs):
        raise R5DataError("at least two distinct model-proxy judges are required")
    generations = _index(read_jsonl(generations_path), "generation_id", "generations")
    items = _index(read_jsonl(dataset_path), "item_id", "dataset")
    evaluated_models = {
        normalize_space(row.get("model")) for row in generations.values()
    } - {""}
    self_judges = sorted(evaluated_models & set(judge_outputs))
    if self_judges:
        raise R5DataError(f"evaluated models cannot judge themselves: {self_judges}")

    packets = _index(read_jsonl(packets_path), "generation_id", "blind score packets")
    if set(packets) != set(generations):
        raise R5DataError("blind packet coverage does not match generations")
    for generation_id, generation in generations.items():
        item_id = normalize_space(generation.get("item_id"))
        if item_id not in items:
            raise R5DataError(f"generation references unknown item: {item_id!r}")
        if packets[generation_id] != _packet(items[item_id], generation):
            raise R5DataError(f"blind packet was modified: {generation_id}")

    canonical: list[dict[str, Any]] = []
    input_paths: dict[str, Path] = {
        "generations": generations_path,
        "dataset": dataset_path,
        "packets": packets_path,
    }
    for judge in sorted(judge_outputs):
        compact_rows: list[dict[str, Any]] = []
        for index, path in enumerate(judge_outputs[judge]):
            input_paths[f"judge_{judge}_{index:02d}"] = path
            compact_rows.extend(read_jsonl(path))
        compact = _index(compact_rows, "generation_id", f"judge {judge}")
        missing = sorted(set(generations) - set(compact))
        unknown = sorted(set(compact) - set(generations))
        if missing or unknown:
            raise R5DataError(
                f"judge {judge} coverage mismatch: missing={missing[:5]}, unknown={unknown[:5]}"
            )
        for generation_id in sorted(generations):
            generation = generations[generation_id]
            validated = validate_judge_output(compact[generation_id])
            key = f"{generation_id}\x1f{judge}\x1f{RUBRIC_VERSION}"
            canonical.append({
                "score_id": "r5s_" + hashlib.sha256(key.encode()).hexdigest()[:24],
                "proposal_id": _proposal_id(generation_id),
                "generation_id": generation_id,
                "dataset_version": generation.get("dataset_version"),
                "dataset_name": generation.get("dataset_name"),
                "item_id": generation.get("item_id"),
                "evaluated_model": generation.get("model"),
                "condition": generation.get("condition"),
                "replicate": generation.get("replicate"),
                "judge": judge,
                "rubric_version": RUBRIC_VERSION,
                "scored_at": now_iso(),
                "call": {
                    "provider": "reviewer_model_proxy",
                    "actual_model": judge,
                    "model_proxy_not_human": True,
                    "source_files": [str(path) for path in judge_outputs[judge]],
                    "packet_sha256": packets[generation_id]["packet_sha256"],
                },
                "contribution_call": None,
                "contribution_recovery": None,
                **validated,
            })

    output_dir.mkdir(parents=True, exist_ok=True)
    scores_path = write_jsonl(
        output_dir / "judge_scores.jsonl",
        sorted(canonical, key=lambda row: (row["generation_id"], row["judge"])),
    )
    errors_path = write_jsonl(output_dir / "score_errors.jsonl", [])
    human_rows = []
    for generation_id in sorted(generations):
        generation = generations[generation_id]
        item = items[normalize_space(generation.get("item_id"))]
        human_rows.append({
            "proposal_id": _proposal_id(generation_id),
            "problem_context": item,
            "submitted_decision": generation.get("readiness_decision"),
            "submitted_proposal": generation.get("proposal"),
            "rubric_version": RUBRIC_VERSION,
            "review": {
                field: None
                for field in (*RUBRIC_FIELDS, "overall_actionability", "unsupported_dependency")
            },
            "reviewer_notes": "",
        })
    human_path = write_jsonl(output_dir / "human_review_blind.jsonl", human_rows)
    input_paths.update({"scores": scores_path, "errors": errors_path, "human_review": human_path})
    if source_protocol_path is not None:
        input_paths["source_protocol"] = source_protocol_path
    manifest = artifact_manifest(
        input_paths,
        version=VERSION,
        rubric_version=RUBRIC_VERSION,
        judges=sorted(judge_outputs),
        generation_count=len(generations),
        expected_score_count=len(generations) * len(judge_outputs),
        completed_score_count=len(canonical),
        error_count=0,
        complete=True,
        model_proxy_not_human=True,
        human_review_pending=True,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest
