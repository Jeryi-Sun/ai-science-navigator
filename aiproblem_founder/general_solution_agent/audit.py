"""Read-only post-hoc joins for General Solution review flags."""
from __future__ import annotations

import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any


FLAG_NAMES = (
    "general_below_ai_solved",
    "agent3_ab_general_high",
    "agent3_cd_general_high",
    "general_high_scope_too_narrow",
    "level1_with_retained_exact_core_primary",
)


@dataclass(frozen=True)
class AuditOptions:
    general_run: str | Path
    agent3: str | Path
    ai_solved: str | Path
    output_dir: str | Path


def _resolve(value: str | Path, names: tuple[str, ...]) -> Path:
    path = Path(value)
    if path.is_file():
        return path
    if path.is_dir():
        for name in names:
            candidate = path / name
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"row must be an object at {path}:{line_number}")
            rows.append(row)
    return rows


def _index(rows: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for position, row in enumerate(rows, start=1):
        item_id = str(row.get("item_id") or "").strip()
        if not item_id:
            raise ValueError(f"{label} row {position} lacks item_id")
        if item_id in result:
            raise ValueError(f"duplicate {label} item_id: {item_id}")
        result[item_id] = row
    return result


def _atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(temporary, path)


def _latest_screened(raw_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in raw_rows:
        item_id = str(row.get("item_id") or "").strip()
        if item_id and row.get("stage") == "screened":
            result[item_id] = row
    return result


def run_audit(opts: AuditOptions) -> dict[str, Any]:
    general_path = _resolve(
        opts.general_run,
        ("general_solution_assessments.jsonl",),
    )
    raw_path = general_path.parent / "raw_candidates.jsonl"
    if not raw_path.is_file():
        raise FileNotFoundError(raw_path)
    agent3_path = _resolve(opts.agent3, ("ranked.jsonl", "assessments.jsonl"))
    solved_path = _resolve(opts.ai_solved, ("solved_assessments.jsonl",))
    output_dir = Path(opts.output_dir)
    protected = {path.resolve() for path in (general_path, raw_path, agent3_path, solved_path)}
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("joined_audit.jsonl", "review_flags.jsonl", "summary.json", "summary.txt"):
        if (output_dir / name).resolve() in protected:
            raise ValueError("audit output collides with a source artifact")

    general_rows = _read_jsonl(general_path)
    general = _index(general_rows, "general")
    agent3 = _index(_read_jsonl(agent3_path), "agent3")
    solved = _index(_read_jsonl(solved_path), "ai_solved")
    screened = _latest_screened(_read_jsonl(raw_path))
    joined_rows: list[dict[str, Any]] = []
    flagged_rows: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    for item_id, row in general.items():
        level = int(row["general_solution_level"])
        scope = str(row.get("scope_coverage") or "")
        a3 = agent3.get(item_id)
        ai = solved.get(item_id)
        flags: list[str] = []
        ai_level = int(ai["solved_level"]) if ai and ai.get("solved_level") is not None else None
        overall_class = str(a3.get("overall_class") or "").strip().upper() if a3 else None
        if ai_level is not None and level < ai_level:
            flags.append("general_below_ai_solved")
        if overall_class in {"A", "B"} and level >= 4:
            flags.append("agent3_ab_general_high")
        if overall_class in {"C", "D"} and level >= 4:
            flags.append("agent3_cd_general_high")
        if level >= 4 and scope in {"none", "narrow_ingredient"}:
            flags.append("general_high_scope_too_narrow")
        if level == 1:
            candidates = (screened.get(item_id) or {}).get("candidates") or []
            if any(
                isinstance(candidate, dict)
                and candidate.get("relevance") in {"exact", "core_subproblem"}
                and candidate.get("evidence_type") == "primary_study"
                for candidate in candidates
            ):
                flags.append("level1_with_retained_exact_core_primary")
        counts.update(flags)
        joined = {
            "item_id": item_id,
            "general_solution_level": level,
            "scope_coverage": scope,
            "ai_solved_level": ai_level,
            "agent3_overall_class": overall_class,
            "comparison_status": (
                "matched" if a3 is not None and ai is not None else "comparison_not_available"
            ),
            "review_flags": flags,
        }
        joined_rows.append(joined)
        if flags:
            flagged_rows.append(joined)
    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_jsonl(output_dir / "joined_audit.jsonl", joined_rows)
    _atomic_jsonl(output_dir / "review_flags.jsonl", flagged_rows)
    summary = {
        "general_records": len(general),
        "agent3_records": len(agent3),
        "ai_solved_records": len(solved),
        "matched_agent3": len(set(general) & set(agent3)),
        "matched_ai_solved": len(set(general) & set(solved)),
        "general_only_vs_agent3": len(set(general) - set(agent3)),
        "general_only_vs_ai_solved": len(set(general) - set(solved)),
        "flag_counts": {name: counts[name] for name in FLAG_NAMES},
        "automatic_overwrites": 0,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "summary.txt").write_text(
        "General Solution read-only audit\n"
        + "\n".join(f"{name}: {counts[name]}" for name in FLAG_NAMES)
        + "\nautomatic_overwrites: 0\n",
        encoding="utf-8",
    )
    return summary
