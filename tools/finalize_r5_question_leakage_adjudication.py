#!/usr/bin/env python3
"""Finalize question-leakage screening through complete adjudication."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class AdjudicationError(RuntimeError):
    """Raised when adjudication does not exactly cover the screening flags."""


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise AdjudicationError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise AdjudicationError(f"{path}:{line_number}: expected an object")
            rows.append(row)
    return rows


def _stable_id(row: dict[str, Any]) -> str:
    return str((row.get("_r5") or {}).get("stable_problem_id") or row.get("item_id") or "").strip()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def finalize_adjudication(
    *,
    queue_path: Path,
    screening_path: Path,
    adjudication_paths: list[Path],
    exclusions_output_path: Path,
    retained_output_path: Path,
    summary_output_path: Path,
) -> dict[str, Any]:
    queue = _read_jsonl(queue_path)
    queue_ids = [_stable_id(row) for row in queue]
    if not all(queue_ids) or len(queue_ids) != len(set(queue_ids)):
        raise AdjudicationError("queue has missing or duplicate stable item IDs")
    screening_rows = _read_jsonl(screening_path)
    screening_by_id: dict[str, dict[str, Any]] = {}
    for row in screening_rows:
        item_id = str(row.get("item_id") or "").strip()
        try:
            selection_index = int(row.get("selection_index"))
        except (TypeError, ValueError) as exc:
            raise AdjudicationError("screening row has invalid selection_index") from exc
        if not item_id or item_id in screening_by_id:
            raise AdjudicationError(f"screening has missing/duplicate item ID: {item_id!r}")
        if selection_index < 1 or selection_index > len(queue):
            raise AdjudicationError(f"screening index out of range for {item_id}")
        if queue_ids[selection_index - 1] != item_id:
            raise AdjudicationError(f"screening queue mismatch for {item_id}")
        screening_by_id[item_id] = row

    adjudicated_by_id: dict[str, dict[str, Any]] = {}
    for path in adjudication_paths:
        for row in _read_jsonl(path):
            if row.get("audit_version") != "r5-question-leakage-adjudication-v1":
                raise AdjudicationError(f"invalid audit_version in {path}")
            item_id = str(row.get("item_id") or "").strip()
            if not item_id or item_id in adjudicated_by_id:
                raise AdjudicationError(f"adjudication has missing/duplicate item ID: {item_id!r}")
            if item_id not in screening_by_id:
                raise AdjudicationError(f"adjudication contains an unflagged item: {item_id}")
            screening = screening_by_id[item_id]
            if int(row.get("selection_index") or 0) != int(screening["selection_index"]):
                raise AdjudicationError(f"adjudication index mismatch for {item_id}")
            if row.get("screening_severity") != screening.get("severity"):
                raise AdjudicationError(f"screening severity mismatch for {item_id}")
            if str(row.get("screening_phrase") or "").strip() != str(
                screening.get("leaked_phrase") or ""
            ).strip():
                raise AdjudicationError(f"screening phrase mismatch for {item_id}")
            decision = row.get("decision")
            severity = row.get("final_severity")
            valid = (
                decision == "exclude" and severity in {"high", "medium"}
            ) or (
                decision == "retain" and severity in {"low", "none"}
            )
            if not valid:
                raise AdjudicationError(f"invalid decision/severity for {item_id}")
            if not str(row.get("rationale") or "").strip():
                raise AdjudicationError(f"missing adjudication rationale for {item_id}")
            adjudicated_by_id[item_id] = row
    missing = sorted(set(screening_by_id).difference(adjudicated_by_id))
    if missing:
        raise AdjudicationError(f"adjudication is missing {len(missing)} screening flags")

    exclusions: list[dict[str, Any]] = []
    retained: list[dict[str, Any]] = []
    for screening in sorted(screening_rows, key=lambda row: int(row["selection_index"])):
        item_id = str(screening["item_id"])
        decision = adjudicated_by_id[item_id]
        if decision["decision"] == "exclude":
            exclusions.append(
                {
                    "audit_version": "r5-question-leakage-v2",
                    "selection_index": int(screening["selection_index"]),
                    "item_id": item_id,
                    "leaked_phrase": screening["leaked_phrase"],
                    "severity": decision["final_severity"],
                    "rationale": decision["rationale"],
                    "action": "exclude_primary_method_proposal",
                }
            )
        else:
            retained.append(
                {
                    "audit_version": "r5-question-leakage-adjudication-v1",
                    "selection_index": int(screening["selection_index"]),
                    "item_id": item_id,
                    "borderline_phrase": screening["leaked_phrase"],
                    "risk": decision["final_severity"],
                    "action": "retain",
                    "rationale": decision["rationale"],
                }
            )
    _write_jsonl(exclusions_output_path, exclusions)
    _write_jsonl(retained_output_path, retained)
    result = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "audit_version": "r5-question-leakage-adjudication-v1",
        "question_only": True,
        "queue_n": len(queue),
        "screening_flagged_n": len(screening_rows),
        "adjudicated_n": len(adjudicated_by_id),
        "excluded_n": len(exclusions),
        "retained_n": len(retained),
        "adjudication_paths": [str(path.resolve()) for path in adjudication_paths],
        "exclusions_output": str(exclusions_output_path.resolve()),
        "retained_output": str(retained_output_path.resolve()),
    }
    _write_json(summary_output_path, result)
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--screening", type=Path, required=True)
    parser.add_argument("--adjudication", type=Path, action="append", required=True)
    parser.add_argument("--exclusions-output", type=Path, required=True)
    parser.add_argument("--retained-output", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    result = finalize_adjudication(
        queue_path=args.queue,
        screening_path=args.screening,
        adjudication_paths=args.adjudication,
        exclusions_output_path=args.exclusions_output,
        retained_output_path=args.retained_output,
        summary_output_path=args.summary_output,
    )
    print(
        json.dumps(
            {
                "screening_flagged_n": result["screening_flagged_n"],
                "excluded_n": result["excluded_n"],
                "retained_n": result["retained_n"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
