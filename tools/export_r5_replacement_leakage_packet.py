#!/usr/bin/env python3
"""Export question-only review packets for repaired and appended R5 rows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


class PacketError(RuntimeError):
    """Raised when change manifests do not match the active queue."""


def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise PacketError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise PacketError(f"{path}:{line_number}: expected an object")
            rows.append(row)
    return rows


def _stable_id(row: dict[str, Any]) -> str:
    return str((row.get("_r5") or {}).get("stable_problem_id") or row.get("item_id") or "").strip()


def _question(row: dict[str, Any]) -> str:
    return str(row.get("canonical_problem") or row.get("research_question") or "").strip()


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def export_packet(
    *,
    queue_path: Path,
    repair_manifest_paths: list[Path],
    append_manifest_path: Path | None,
    output_path: Path,
) -> list[dict[str, Any]]:
    queue = _read_jsonl(queue_path)
    queue_ids = [_stable_id(row) for row in queue]
    if not all(queue_ids) or len(queue_ids) != len(set(queue_ids)):
        raise PacketError("active queue has missing or duplicate stable IDs")
    changed: dict[int, str] = {}
    for manifest_path in repair_manifest_paths:
        manifest = _read_json(manifest_path)
        if not isinstance(manifest, dict):
            raise PacketError(f"invalid repair manifest: {manifest_path}")
        repairs = manifest.get("repairs") or []
        if int(manifest.get("repair_count") or 0) != len(repairs):
            raise PacketError(f"repair count mismatch: {manifest_path}")
        for repair in repairs:
            selection_index = int(repair.get("selection_index") or 0)
            item_id = str(repair.get("new_item_id") or "").strip()
            if selection_index in changed:
                raise PacketError(f"duplicate changed position: {selection_index}")
            if selection_index < 1 or selection_index > len(queue):
                raise PacketError(f"repair position out of range: {selection_index}")
            if queue_ids[selection_index - 1] != item_id:
                raise PacketError(
                    f"repair does not match active queue at position {selection_index}"
                )
            changed[selection_index] = "repair"
    if append_manifest_path is not None:
        manifest = _read_json(append_manifest_path)
        selected_n = int(manifest.get("selected_n") or 0)
        append_count = int(manifest.get("append_count") or 0)
        if selected_n != len(queue) or append_count <= 0 or append_count > selected_n:
            raise PacketError("append manifest does not match active queue")
        for selection_index in range(selected_n - append_count + 1, selected_n + 1):
            if selection_index in changed:
                raise PacketError(f"appended position overlaps a repair: {selection_index}")
            changed[selection_index] = "append"
    if not changed:
        raise PacketError("no repaired or appended rows were provided")

    packet: list[dict[str, Any]] = []
    for audit_index, selection_index in enumerate(sorted(changed), start=1):
        row = queue[selection_index - 1]
        question = _question(row)
        if not question:
            raise PacketError(f"missing question at position {selection_index}")
        packet.append(
            {
                "audit_version": "r5-question-leakage-replacement-packet-v1",
                "audit_index": audit_index,
                "selection_index": selection_index,
                "item_id": queue_ids[selection_index - 1],
                "change_type": changed[selection_index],
                "research_question": question,
            }
        )
    _write_jsonl(output_path, packet)
    return packet


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--repair-manifest", type=Path, action="append", default=[])
    parser.add_argument("--append-manifest", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    packet = export_packet(
        queue_path=args.queue,
        repair_manifest_paths=args.repair_manifest,
        append_manifest_path=args.append_manifest,
        output_path=args.output,
    )
    counts: dict[str, int] = {}
    for row in packet:
        counts[row["change_type"]] = counts.get(row["change_type"], 0) + 1
    print(json.dumps({"packet_n": len(packet), "change_type_counts": counts}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
