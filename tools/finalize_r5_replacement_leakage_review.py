#!/usr/bin/env python3
"""Validate replacement reviews and split exclusions from retained rows."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class ReviewError(RuntimeError):
    """Raised when replacement-review coverage or decisions are invalid."""


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ReviewError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ReviewError(f"{path}:{line_number}: expected an object")
            rows.append(row)
    return rows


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


def finalize_review(
    *,
    packet_path: Path,
    review_paths: list[Path],
    exclusions_output_path: Path,
    retained_output_path: Path,
    summary_output_path: Path,
) -> dict[str, Any]:
    packet = _read_jsonl(packet_path)
    packet_by_id: dict[str, dict[str, Any]] = {}
    for expected_audit_index, row in enumerate(packet, start=1):
        item_id = str(row.get("item_id") or "").strip()
        if row.get("audit_version") != "r5-question-leakage-replacement-packet-v1":
            raise ReviewError("invalid packet audit_version")
        if int(row.get("audit_index") or 0) != expected_audit_index:
            raise ReviewError("packet audit_index is not contiguous")
        if not item_id or item_id in packet_by_id:
            raise ReviewError(f"packet has missing/duplicate item ID: {item_id!r}")
        packet_by_id[item_id] = row

    reviewed: dict[str, dict[str, Any]] = {}
    for path in review_paths:
        for row in _read_jsonl(path):
            if row.get("audit_version") != "r5-question-leakage-replacement-review-v1":
                raise ReviewError(f"invalid review version in {path}")
            item_id = str(row.get("item_id") or "").strip()
            if not item_id or item_id in reviewed:
                raise ReviewError(f"review has missing/duplicate item ID: {item_id!r}")
            if item_id not in packet_by_id:
                raise ReviewError(f"review contains an unknown item: {item_id}")
            source = packet_by_id[item_id]
            if int(row.get("audit_index") or 0) != int(source["audit_index"]):
                raise ReviewError(f"audit_index mismatch for {item_id}")
            if int(row.get("selection_index") or 0) != int(source["selection_index"]):
                raise ReviewError(f"selection_index mismatch for {item_id}")
            decision = row.get("decision")
            severity = row.get("final_severity")
            valid = (
                decision == "exclude" and severity in {"high", "medium"}
            ) or (
                decision == "retain" and severity in {"low", "none"}
            )
            if not valid:
                raise ReviewError(f"invalid decision/severity for {item_id}")
            if not str(row.get("rationale") or "").strip():
                raise ReviewError(f"missing rationale for {item_id}")
            reviewed[item_id] = row
    missing = sorted(set(packet_by_id).difference(reviewed))
    if missing:
        raise ReviewError(f"reviews are missing {len(missing)} packet rows")

    exclusions: list[dict[str, Any]] = []
    retained: list[dict[str, Any]] = []
    audited_at = datetime.now(timezone.utc).isoformat()
    for source in packet:
        item_id = str(source["item_id"])
        decision = reviewed[item_id]
        if decision["decision"] == "exclude":
            exclusions.append(
                {
                    "audit_version": "r5-question-leakage-v2",
                    "selection_index": int(source["selection_index"]),
                    "item_id": item_id,
                    "leaked_phrase": str(decision.get("trigger_phrase") or "").strip(),
                    "severity": decision["final_severity"],
                    "rationale": decision["rationale"],
                    "action": "exclude_primary_method_proposal",
                }
            )
        else:
            retained.append(
                {
                    "audit_version": "r5-question-leakage-convergence-v1",
                    "audited_at": audited_at,
                    "selection_index": int(source["selection_index"]),
                    "item_id": item_id,
                    "borderline_phrase": str(decision.get("trigger_phrase") or "").strip(),
                    "risk": decision["final_severity"],
                    "action": "retain",
                    "rationale": decision["rationale"],
                }
            )
    if any(not row["leaked_phrase"] for row in exclusions):
        raise ReviewError("excluded reviews must provide trigger_phrase")
    _write_jsonl(exclusions_output_path, exclusions)
    _write_jsonl(retained_output_path, retained)
    result = {
        "created_at": audited_at,
        "audit_version": "r5-question-leakage-replacement-review-v1",
        "question_only": True,
        "packet_n": len(packet),
        "reviewed_n": len(reviewed),
        "excluded_n": len(exclusions),
        "retained_n": len(retained),
        "review_paths": [str(path.resolve()) for path in review_paths],
    }
    _write_json(summary_output_path, result)
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--review", type=Path, action="append", required=True)
    parser.add_argument("--exclusions-output", type=Path, required=True)
    parser.add_argument("--retained-output", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    result = finalize_review(
        packet_path=args.packet,
        review_paths=args.review,
        exclusions_output_path=args.exclusions_output,
        retained_output_path=args.retained_output,
        summary_output_path=args.summary_output,
    )
    print(json.dumps({key: result[key] for key in ("packet_n", "excluded_n", "retained_n")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
