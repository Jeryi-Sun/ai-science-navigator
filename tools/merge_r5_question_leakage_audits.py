#!/usr/bin/env python3
"""Validate and merge disjoint question-only leakage-audit parts."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class AuditMergeError(RuntimeError):
    """Raised when audit coverage or a flagged row fails closed."""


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
                raise AuditMergeError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise AuditMergeError(f"{path}:{line_number}: expected an object")
            rows.append(row)
    return rows


def _stable_id(row: dict[str, Any]) -> str:
    metadata = row.get("_r5") or {}
    return str(metadata.get("stable_problem_id") or row.get("item_id") or "").strip()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def merge_audits(
    *,
    queue_path: Path,
    audit_dir: Path,
    output_path: Path,
    summary_output_path: Path,
) -> dict[str, Any]:
    queue = _read_jsonl(queue_path)
    queue_ids = [_stable_id(row) for row in queue]
    if not all(queue_ids) or len(queue_ids) != len(set(queue_ids)):
        raise AuditMergeError("queue has missing or duplicate stable item IDs")

    summary_paths = sorted(audit_dir.glob("part_*.summary.json"))
    if not summary_paths:
        raise AuditMergeError("no part summaries found")
    covered: list[int] = []
    merged: list[dict[str, Any]] = []
    part_records: list[dict[str, Any]] = []
    seen_flagged_ids: set[str] = set()
    for summary_path in summary_paths:
        summary = _read_json(summary_path)
        if not isinstance(summary, dict) or summary.get("question_only") is not True:
            raise AuditMergeError(f"invalid question-only summary: {summary_path}")
        try:
            start = int(summary["audited_start"])
            end = int(summary["audited_end"])
            audited_n = int(summary["audited_n"])
            flagged_n = int(summary["flagged_n"])
        except (KeyError, TypeError, ValueError) as exc:
            raise AuditMergeError(f"invalid summary counts: {summary_path}") from exc
        if start < 1 or end < start or audited_n != end - start + 1:
            raise AuditMergeError(f"invalid audited range: {summary_path}")
        jsonl_path = summary_path.with_name(summary_path.name.replace(".summary.json", ".jsonl"))
        if not jsonl_path.exists():
            raise AuditMergeError(f"missing JSONL for {summary_path}")
        rows = _read_jsonl(jsonl_path)
        if len(rows) != flagged_n:
            raise AuditMergeError(
                f"flagged count mismatch for {jsonl_path}: summary={flagged_n}, rows={len(rows)}"
            )
        for row in rows:
            if row.get("audit_version") != "r5-question-leakage-v2":
                raise AuditMergeError(f"invalid audit_version in {jsonl_path}")
            try:
                selection_index = int(row.get("selection_index"))
            except (TypeError, ValueError) as exc:
                raise AuditMergeError(f"invalid selection_index in {jsonl_path}") from exc
            if selection_index < start or selection_index > end:
                raise AuditMergeError(f"flagged row outside part range in {jsonl_path}")
            item_id = str(row.get("item_id") or "").strip()
            if not item_id or item_id in seen_flagged_ids:
                raise AuditMergeError(f"missing/duplicate flagged item ID: {item_id!r}")
            if queue_ids[selection_index - 1] != item_id:
                raise AuditMergeError(
                    f"queue mismatch at {selection_index}: audit={item_id}, queue={queue_ids[selection_index - 1]}"
                )
            if row.get("severity") not in {"high", "medium"}:
                raise AuditMergeError(f"invalid severity for {item_id}")
            if row.get("action") != "exclude_primary_method_proposal":
                raise AuditMergeError(f"invalid action for {item_id}")
            if not str(row.get("leaked_phrase") or "").strip():
                raise AuditMergeError(f"missing leaked_phrase for {item_id}")
            if not str(row.get("rationale") or "").strip():
                raise AuditMergeError(f"missing rationale for {item_id}")
            seen_flagged_ids.add(item_id)
            merged.append(row)
        covered.extend(range(start, end + 1))
        part_records.append(
            {
                "summary_path": str(summary_path.resolve()),
                "audit_path": str(jsonl_path.resolve()),
                "audited_start": start,
                "audited_end": end,
                "audited_n": audited_n,
                "flagged_n": flagged_n,
                "reviewer_agent": summary.get("reviewer_agent"),
            }
        )
    expected = list(range(1, len(queue) + 1))
    if sorted(covered) != expected or len(covered) != len(set(covered)):
        raise AuditMergeError(
            f"part coverage is not an exact partition of 1..{len(queue)}"
        )
    merged.sort(key=lambda row: int(row["selection_index"]))
    _write_jsonl(output_path, merged)
    result = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "audit_version": "r5-question-leakage-v2",
        "question_only": True,
        "queue_path": str(queue_path.resolve()),
        "queue_n": len(queue),
        "audited_n": len(covered),
        "flagged_n": len(merged),
        "parts": part_records,
        "output_path": str(output_path.resolve()),
    }
    _write_json(summary_output_path, result)
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    result = merge_audits(
        queue_path=args.queue,
        audit_dir=args.audit_dir,
        output_path=args.output,
        summary_output_path=args.summary_output,
    )
    print(json.dumps({"audited_n": result["audited_n"], "flagged_n": result["flagged_n"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
