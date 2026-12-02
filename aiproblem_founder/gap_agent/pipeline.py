"""Gap-report pipeline: self-join Agent 3 + Solved outputs → gap rows.

Pure-Python synthesis over existing pipeline artifacts — no network/LLM, no
dependency on the observatory app. Inputs are self-sufficient:
  - Agent 3 ``runs/agent3/*/ranked.jsonl``: problem_name, domain, the three
    criterion scores, overall_class, evidence fields, missing_evidence,
    recommended_next_step.
  - Solved ``runs/solved/*/solved_assessments.jsonl``: canonical_problem,
    domain, solved_level, solved_label, reasoning.

Join key = (problem text, domain) exact match — the same key the observatory
ingest uses. When a problem appears in multiple runs, the latest run wins
(run dirs are timestamp-prefixed, so sorted order is chronological).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from . import selector


_TOPICS_INDEX_PATH = Path("configs/science_topics_index.json")


def _load_topics_index() -> dict[str, dict[str, Any]]:
    """topic_id -> {display_name, subfield, field} for traceability resolution."""
    try:
        raw = json.loads(_TOPICS_INDEX_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for t in (raw if isinstance(raw, list) else []):
        tid = t.get("topic_id") if isinstance(t, dict) else None
        if tid:
            out[tid] = t
    return out


def _key(text: str, domain: str) -> tuple[str, str]:
    return ((text or "").strip(), (domain or "").strip())


def _problem_id(text: str, domain: str) -> str:
    return hashlib.sha1(f"{(text or '').strip()}||{(domain or '').strip()}".encode()).hexdigest()[:16]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def _iter_files(path: Path, agent_subdir: str, filename: str) -> list[Path]:
    """Resolve an input that may be a single jsonl file or a runs/<agent>/ dir."""
    if path.is_file():
        return [path]
    files: list[Path] = []
    # path could be runs/agent3 (with <run>/ranked.jsonl) or a single run dir
    direct = path / filename
    if direct.is_file():
        files.append(direct)
    for run_dir in sorted(path.glob("*")):
        f = run_dir / filename
        if f.is_file():
            files.append(f)
    return files


def load_agent3(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """key -> latest Agent3 record (problem_name/domain)."""
    recs: dict[tuple[str, str], dict[str, Any]] = {}
    for f in _iter_files(path, "agent3", "ranked.jsonl"):
        for r in _read_jsonl(f):
            k = _key(r.get("problem_name", ""), r.get("domain", ""))
            if k != ("", ""):
                recs[k] = r  # later files (sorted) overwrite -> latest wins
    return recs


def load_solved(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """key -> latest Solved record (canonical_problem/domain)."""
    recs: dict[tuple[str, str], dict[str, Any]] = {}
    for f in _iter_files(path, "solved", "solved_assessments.jsonl"):
        for r in _read_jsonl(f):
            k = _key(r.get("canonical_problem", ""), r.get("domain", ""))
            if k != ("", ""):
                recs[k] = r
    return recs


def build_rows(
    agent3: dict[tuple[str, str], dict[str, Any]],
    solved: dict[tuple[str, str], dict[str, Any]],
    topics: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Apply the gap slice to joined records; emit ALL buckets (primary + pending)."""
    topics = topics or {}
    rows: list[dict[str, Any]] = []
    for k, r in agent3.items():
        info = selector.classify(r)
        if info is None:
            continue
        sv = solved.get(k)
        solved_level = sv.get("solved_level") if sv else None
        bkt = selector.bucket(solved_level)
        if bkt is None:
            continue  # already attacked by AI (Lv3-5)
        text, domain = k
        primary_gap = info["primary_gap"]
        topic_id = r.get("topic_id") or ""
        tmeta = topics.get(topic_id, {})
        rows.append({
            "problem_id": _problem_id(text, domain),
            "canonical_problem": text,
            "domain": domain or None,
            "topic_id": topic_id or None,
            "topic_display_name": tmeta.get("display_name"),
            "field": tmeta.get("field"),
            "subfield": tmeta.get("subfield") or (domain or None),
            "overall_class": r.get("overall_class"),
            "satisfied_count": info["satisfied_count"],
            "satisfied": info["satisfied"],
            "gaps": info["gaps"],
            "primary_gap": primary_gap,
            "search_space_score": info["scores"]["search_space"],
            "objective_clarity_score": info["scores"]["objective"],
            "data_or_simulator_score": info["scores"]["data"],
            "search_space_evidence": r.get("search_space_evidence"),
            "objective_function_evidence": r.get("objective_function_evidence"),
            "data_or_simulator_evidence": r.get("data_or_simulator_evidence"),
            "solved_level": selector._to_int(solved_level),
            "solved_label": (sv.get("solved_label") if sv else None),
            "bucket": bkt,
            "recommendation": selector.RECOMMENDATION.get(primary_gap, ""),
            "low_priority": (info["gaps"] == ["search_space"]),
            "agent3_run_id": r.get("run_id"),
            "solved_key_paper": (sv.get("key_paper_url") if sv else None),
        })

    def _sort_key(g: dict[str, Any]) -> tuple:
        return (
            0 if g["bucket"] == "primary" else 1,
            -g["satisfied_count"],
            1 if g["low_priority"] else 0,
            selector.class_order(g["overall_class"]),
        )

    rows.sort(key=_sort_key)
    return rows


def generate(agent3_input: Path, solved_input: Path) -> dict[str, Any]:
    """Load + join + slice. Returns {rows, counts, n_agent3, n_solved}."""
    a3 = load_agent3(agent3_input)
    sv = load_solved(solved_input)
    rows = build_rows(a3, sv, _load_topics_index())
    counts = {
        "total": len(rows),
        "primary": sum(1 for r in rows if r["bucket"] == "primary"),
        "pending": sum(1 for r in rows if r["bucket"] == "pending"),
        "by_gap": {k: len(v) for k, v in selector.group_by_gap(rows).items()},
    }
    return {"rows": rows, "counts": counts, "n_agent3": len(a3), "n_solved": len(sv)}
