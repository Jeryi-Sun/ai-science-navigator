"""Deterministic packet-position sharding and strict output recombination."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from .r5_io import R5DataError, artifact_manifest, read_jsonl, write_json, write_jsonl


VERSION = "r5-packet-shards-v1"


def _id_field(rows: list[dict[str, Any]]) -> str:
    populated = [
        field
        for field in ("score_packet_id", "generation_id")
        if rows and all(isinstance(row.get(field), str) and row[field].strip() for row in rows)
    ]
    if len(populated) != 1:
        raise R5DataError("rows require exactly one common packet identifier field")
    return populated[0]


def _index(rows: Iterable[dict[str, Any]], field: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        value = row.get(field)
        if not isinstance(value, str) or not value.strip() or value in result:
            raise R5DataError(f"missing or duplicate {field}: {value!r}")
        result[value] = row
    return result


def prepare_packet_output_shards(
    *,
    packets_path: Path,
    existing_outputs_path: Path,
    output_dir: Path,
    shard_count: int,
) -> dict[str, Any]:
    if shard_count < 2:
        raise R5DataError("shard_count must be at least two")
    packets = read_jsonl(packets_path)
    if not packets:
        raise R5DataError("packets cannot be empty")
    field = _id_field(packets)
    packet_ids = [row[field] for row in packets]
    if len(packet_ids) != len(set(packet_ids)):
        raise R5DataError("packet identifiers are not unique")
    positions = {packet_id: index for index, packet_id in enumerate(packet_ids)}
    existing = read_jsonl(existing_outputs_path)
    outputs = _index(existing, field) if existing else {}
    unknown = set(outputs) - set(positions)
    if unknown:
        raise R5DataError(f"existing outputs contain unknown IDs: {sorted(unknown)[:3]}")
    paths: dict[int, Path] = {}
    counts: dict[int, int] = {}
    for shard_index in range(shard_count):
        rows = [
            outputs[packet_id]
            for packet_id in packet_ids
            if packet_id in outputs and positions[packet_id] % shard_count == shard_index
        ]
        paths[shard_index] = write_jsonl(
            output_dir / f"shard_{shard_index}" / "outputs.jsonl", rows
        )
        counts[shard_index] = len(rows)
    manifest = output_dir / "manifest.json"
    write_json(
        manifest,
        artifact_manifest(
            {
                "packets": packets_path,
                "existing_outputs": existing_outputs_path,
                **{f"shard_{index}": path for index, path in paths.items()},
            },
            version=VERSION,
            status="packet_output_shards_prepared",
            packet_id_field=field,
            packet_count=len(packets),
            existing_output_count=len(outputs),
            shard_count=shard_count,
            seeded_output_counts=counts,
        ),
    )
    return {"output_paths": paths, "manifest": manifest}


def merge_packet_output_shards(
    *,
    packets_path: Path,
    output_paths: Iterable[Path],
    output_dir: Path,
) -> dict[str, Path]:
    packets = read_jsonl(packets_path)
    if not packets:
        raise R5DataError("packets cannot be empty")
    field = _id_field(packets)
    packet_ids = [row[field] for row in packets]
    if len(packet_ids) != len(set(packet_ids)):
        raise R5DataError("packet identifiers are not unique")
    paths = list(output_paths)
    if len(paths) < 2:
        raise R5DataError("at least two shard output paths are required")
    merged: dict[str, dict[str, Any]] = {}
    for path in paths:
        for packet_id, row in _index(read_jsonl(path), field).items():
            if packet_id in merged:
                raise R5DataError(f"shard outputs overlap on {packet_id}")
            merged[packet_id] = row
    expected = set(packet_ids)
    if set(merged) != expected:
        missing = sorted(expected - set(merged))
        extra = sorted(set(merged) - expected)
        raise R5DataError(
            f"shard output coverage mismatch; missing={missing[:3]} extra={extra[:3]}"
        )
    output = write_jsonl(
        output_dir / "outputs.jsonl", [merged[packet_id] for packet_id in packet_ids]
    )
    manifest = output_dir / "manifest.json"
    write_json(
        manifest,
        artifact_manifest(
            {
                "packets": packets_path,
                **{f"shard_{index}": path for index, path in enumerate(paths)},
                "combined_outputs": output,
            },
            version=VERSION,
            status="packet_output_shards_merged",
            packet_id_field=field,
            packet_count=len(packet_ids),
            shard_count=len(paths),
            duplicate_output_count=0,
            missing_output_count=0,
        ),
    )
    return {"outputs": output, "manifest": manifest}
