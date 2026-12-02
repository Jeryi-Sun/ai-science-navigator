"""Deterministic 64-item pilot and 20-item repeat-set construction."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from ..shared.storage import write_jsonl
from .quality import read_jsonl


def _stable_item_id(prefix: str, row: dict[str, Any]) -> str:
    existing = str(row.get("item_id") or "")
    if existing:
        return existing
    identity = "\0".join((str(row.get("domain") or ""), str(row.get("problem_name") or "")))
    return prefix + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]


def _stratified_sample(rows: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        source = str((row.get("_agent2_provenance") or {}).get("source_type") or "unknown")
        domain = str(row.get("domain") or "unknown")
        filled = sum(bool(str(row.get(name) or "").strip()) for name in (
            "search_space_evidence",
            "objective_function_evidence",
            "data_or_simulator_evidence",
            "current_bottlenecks",
        ))
        completeness = "high" if filled == 4 and len(row.get("missing_evidence") or []) <= 1 else (
            "medium" if filled >= 3 else "low"
        )
        groups[(source, domain, completeness)].append(row)
    for group in groups.values():
        group.sort(key=lambda row: str(row.get("item_id") or ""))
    keys = sorted(groups)
    selected: list[dict[str, Any]] = []
    while keys and len(selected) < count:
        remaining = []
        for key in keys:
            if len(selected) >= count:
                break
            if groups[key]:
                selected.append(groups[key].pop(0))
            if groups[key]:
                remaining.append(key)
        keys = remaining
    if len(selected) != count:
        raise ValueError(f"not enough canonical rows for pilot sample: need {count}")
    return selected


def prepare_pilot(
    canonical_jsonl: str | Path,
    gold_jsonl: str | Path,
    negative_spec_json: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    canonical = read_jsonl(canonical_jsonl)
    gold = read_jsonl(gold_jsonl)
    if len(gold) != 4:
        raise ValueError("pilot gold JSONL must contain exactly 4 dossiers")
    negative_spec = json.loads(Path(negative_spec_json).read_text(encoding="utf-8"))
    negatives = negative_spec.get("items") or []
    if len(negatives) != 12:
        raise ValueError("negative-control spec must contain exactly 12 items")

    canonical_by_id = {str(row.get("item_id") or ""): row for row in canonical}
    pilot_rows: list[dict[str, Any]] = []
    spec_items: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    for row in gold:
        row = dict(row)
        row["item_id"] = _stable_item_id("a3_gold_", row)
        if row["item_id"] in selected_ids:
            raise ValueError(f"duplicate pilot item_id: {row['item_id']}")
        row.setdefault("_agent2_provenance", {
            "source_id": "alphaevolve_gold",
            "source_type": "pilot_gold",
            "agent2_model": "fixture_evidence",
            "run_id": "alphaevolve_gold_v1",
            "path": str(Path(gold_jsonl).resolve()),
            "line_number": len(pilot_rows) + 1,
            "file_sha256": "",
            "audit_status": "gold",
            "artifact_status": "completed",
        })
        pilot_rows.append(row)
        selected_ids.add(row["item_id"])
        spec_items.append({"item_id": row["item_id"], "role": "gold"})

    for item in negatives:
        item_id = str(item.get("item_id") or "")
        target = str(item.get("target_dimension") or "")
        if target not in {
            "search_space_score",
            "objective_clarity_score",
            "data_or_simulator_score",
            "incumbent_bottleneck_score",
            "evidence_quality_score",
        }:
            raise ValueError(f"invalid negative-control target dimension: {target}")
        row = canonical_by_id.get(item_id)
        if row is None:
            raise ValueError(f"negative-control item not found in canonical input: {item_id}")
        if item_id in selected_ids:
            raise ValueError(f"duplicate pilot item_id: {item_id}")
        pilot_rows.append(row)
        selected_ids.add(item_id)
        spec_items.append({
            "item_id": item_id,
            "role": "negative_control",
            "target_dimension": target,
            "control_reason": str(item.get("control_reason") or ""),
        })

    eligible = [row for row in canonical if str(row.get("item_id") or "") not in selected_ids]
    for row in _stratified_sample(eligible, 48):
        pilot_rows.append(row)
        selected_ids.add(str(row["item_id"]))
        spec_items.append({"item_id": row["item_id"], "role": "sample"})
    if len(pilot_rows) != 64 or len(selected_ids) != 64:
        raise AssertionError("pilot construction did not produce 64 unique items")

    repeat_candidates = sorted(
        pilot_rows,
        key=lambda row: hashlib.sha256(
            ("agent3-repeat-v1\0" + str(row["item_id"])).encode("utf-8")
        ).hexdigest(),
    )[:20]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pilot_path = write_jsonl(output_dir / "pilot_64_dossiers.jsonl", pilot_rows)
    repeat_path = write_jsonl(output_dir / "pilot_repeat_20_dossiers.jsonl", repeat_candidates)
    spec = {
        "version": 1,
        "pilot_count": 64,
        "repeat_count": 20,
        "items": spec_items,
        "repeat_item_ids": [row["item_id"] for row in repeat_candidates],
    }
    spec_path = output_dir / "pilot_spec.json"
    spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        "pilot_jsonl": str(pilot_path),
        "repeat_jsonl": str(repeat_path),
        "pilot_spec": str(spec_path),
        "pilot_count": 64,
        "repeat_count": 20,
    }
