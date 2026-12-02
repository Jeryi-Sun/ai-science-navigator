"""Publish compact research routes and their v42 enabling-gap projection."""
from __future__ import annotations

import csv
import json
import os
from collections import Counter
from pathlib import Path
from collections.abc import Collection
from typing import Any, Mapping

from . import compatibility

CSV_COLUMNS = [
    "problem_id", "field", "subfield", "topic_id", "domain",
    "canonical_problem", "overall_class", "search_space_score",
    "objective_clarity_score", "data_or_simulator_score",
    "incumbent_bottleneck_score", "evidence_quality_score", "ai_advance_mode",
    "solved_level", "solved_label", "model_solution_category",
    "model_solution_rationale", "direct_model_role", "research_process_ai_role",
    "reassessment_trigger", "intervention_stage", "intervention_type",
    "execution_mode", "target_executor", "milestone_title", "milestone_action",
    "planning_confidence", "advisory_status",
]


def _md_problem(g: dict[str, Any]) -> str:
    disposition = g.get("model_solution_disposition") or {}
    milestone = g.get("first_milestone") or {}
    lvl = g["solved_level"]
    solved = f"Lv{lvl} {g.get('solved_label') or ''}".strip() if lvl is not None else "not yet assessed"
    lines = [
        f"#### [{g.get('overall_class') or '—'}] {g.get('domain') or '—'} — {g['canonical_problem']}",
        f"- **Model path:** `{disposition.get('category') or '—'}` — {disposition.get('rationale') or '—'}",
        f"- **Direct model role:** {disposition.get('direct_model_role') or '—'}",
        f"- **Research-process AI role:** {disposition.get('research_process_ai_role') or '—'}",
        f"- **Solved context:** {solved}",
        f"- **Intervention:** `{g.get('intervention_type') or '—'}` · `{g.get('execution_mode') or '—'}`",
        f"- **First milestone:** {milestone.get('action') or '—'}",
    ]
    return "\n".join(lines)


def _write_md(path: Path, rows: list[dict[str, Any]], *, generated_at: str, counts: dict) -> None:
    out = [
        "# AI-Readiness Gap Mapping — model paths requiring enabling conditions",
        "",
        f"_Generated {generated_at} · {counts['total']} advisory gaps_",
        "",
        "This report is the subset of research routes classified as "
        "`model_path_requires_enabling_conditions`. AI solution-status level is retained as "
        "planning context and does not determine membership.",
        "",
    ]
    for g in rows:
        out.append(_md_problem(g))
        out.append("")
    _atomic_text(path, "\n".join(out))


ROUTE_CSV_COLUMNS = [
    "problem_id", "item_id", "field", "subfield", "topic_id", "domain",
    "canonical_problem", "overall_class", "search_space_score",
    "objective_clarity_score", "data_or_simulator_score",
    "incumbent_bottleneck_score", "evidence_quality_score", "ai_advance_mode",
    "solved_level", "solved_label", "match_method", "model_solution_category",
    "model_solution_rationale", "direct_model_role", "research_process_ai_role",
    "reassessment_trigger", "intervention_stage",
    "intervention_type", "execution_mode", "risk_flags", "duration_days",
    "milestone_kind", "milestone_title", "milestone_action",
    "checkable_output", "acceptance_criteria", "target_executor", "handoff_task",
    "entry_gate", "stop_conditions", "planning_confidence",
    "advisory_status",
]


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_json(path: Path, value: Any) -> None:
    _atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def _atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    _atomic_text(
        path,
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows),
    )


def fsync_published_artifacts(paths: Mapping[str, Path]) -> None:
    """Make moved report files and their directory entries durable before commit."""
    parents: set[Path] = set()
    for name, raw_path in sorted(paths.items()):
        path = Path(raw_path).resolve()
        if not path.is_file():
            raise ValueError(f"published artifact is not a regular file: {name}")
        with path.open("rb") as handle:
            os.fsync(handle.fileno())
        parents.add(path.parent)
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    for parent in sorted(parents, key=str):
        fd = os.open(str(parent), flags)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _atomic_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def _route_csv_row(route: dict[str, Any]) -> dict[str, Any]:
    view = compatibility.core_route_view(route)
    milestone = view["milestone"]
    disposition = view.get("model_solution_disposition") or {}
    row = dict(view)
    row.update({
        "model_solution_category": disposition.get("category"),
        "model_solution_rationale": disposition.get("rationale"),
        "direct_model_role": disposition.get("direct_model_role"),
        "research_process_ai_role": disposition.get("research_process_ai_role"),
        "reassessment_trigger": disposition.get("reassessment_trigger"),
        "risk_flags": ", ".join(view.get("risk_flags") or []),
        "duration_days": milestone["duration_days"],
        "milestone_kind": milestone.get("kind") or milestone.get("activity_type"),
        "milestone_title": milestone["title"],
        "milestone_action": milestone["action"],
        "checkable_output": milestone["checkable_output"],
        "acceptance_criteria": " | ".join(milestone.get("acceptance_criteria") or []),
        "target_executor": view.get("target_executor"),
        "handoff_task": milestone.get("action"),
        "stop_conditions": " | ".join(view.get("stop_conditions") or []),
    })
    return row


def route_counts(routes: list[dict[str, Any]]) -> dict[str, Any]:
    views = [compatibility.core_route_view(row) for row in routes]
    return {
        "total": len(routes),
        "by_model_solution_disposition": dict(sorted(Counter(
            str((row.get("model_solution_disposition") or {}).get("category") or "missing")
            for row in views
        ).items())),
        "by_stage": dict(sorted(Counter(row["intervention_stage"] for row in views).items())),
        "by_execution_mode": dict(sorted(Counter(row["execution_mode"] for row in views).items())),
        "by_solution_level": dict(sorted(Counter(
            "pending" if row.get("solved_level") is None else f"level_{row['solved_level']}"
            for row in views
        ).items())),
        "controlled_risk": sum(bool(row.get("risk_flags")) for row in views),
    }


def gap_rows_from_routes(routes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Derive AI-Readiness Gap Mapping from model-solution dispositions."""
    return compatibility.derive_gap_rows(routes)


def _route_sort_key(route: dict[str, Any]) -> tuple[str, str, str]:
    view = compatibility.core_route_view(route)
    return (
        str((view.get("model_solution_disposition") or {}).get("category") or ""),
        str(view.get("intervention_stage") or ""),
        str(view.get("canonical_problem") or ""),
    )


def _routes_markdown(routes: list[dict[str, Any]], generated_at: str, counts: dict[str, Any]) -> str:
    lines = [
        "# Research-Mode Routing — advisory recommendations",
        "",
        f"_Generated {generated_at} · {counts['total']} routed questions · not automatically executed_",
        "",
    ]
    for route in routes:
        view = compatibility.core_route_view(route)
        milestone = view["milestone"]
        disposition = view.get("model_solution_disposition") or {}
        level = "pending" if view.get("solved_level") is None else f"Lv{view['solved_level']}"
        lines.extend([
            f"## [{view['intervention_stage']}] {view['canonical_problem']}",
            "",
            f"- **Domain:** {view.get('field') or '—'} / {view.get('subfield') or view.get('domain') or '—'}",
            f"- **Model path:** `{disposition.get('category') or '—'}` — {disposition.get('rationale') or '—'}",
            f"- **Direct model role:** {disposition.get('direct_model_role') or '—'}",
            f"- **Research-process AI role:** {disposition.get('research_process_ai_role') or '—'}",
            f"- **Solution status:** {level} · **Execution mode:** `{view['execution_mode']}`",
            f"- **Intervention:** `{view['intervention_type']}` — {view['intervention_rationale']}",
            f"- **First milestone ({milestone['duration_days']} days):** {milestone['title']}",
            f"- **Action:** {milestone['action']}",
            f"- **Checkable output:** {milestone['checkable_output']}",
            f"- **Acceptance:** {'; '.join(milestone['acceptance_criteria'])}",
            f"- **Target executor:** {view.get('target_executor') or '—'}",
            f"- **Stop conditions:** {'; '.join(view['stop_conditions'])}",
            "",
        ])
    return "\n".join(lines)


def write_research_route_artifacts(
    output_dir: Path,
    routes: list[dict[str, Any]],
    *,
    generated_at: str,
    join_audit: dict[str, Any],
    extra_formats: Collection[str] | None = None,
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Atomically publish compact routes and the v42 gap projection.

    JSONL and JSON are the canonical default artifacts.  CSV and Markdown are
    presentation exports and are generated only when explicitly requested via
    ``extra_formats``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    requested_formats = set(extra_formats or ())
    unsupported = requested_formats - {"csv", "md"}
    if unsupported:
        raise ValueError(
            "unsupported extra route artifact format(s): "
            + ", ".join(sorted(str(value) for value in unsupported))
        )
    routes = sorted(routes, key=_route_sort_key)
    counts = route_counts(routes)
    gap_rows = gap_rows_from_routes(routes)
    gap_counts = {
        "total": len(gap_rows),
        "by_intervention_type": dict(sorted(Counter(
            str(row.get("intervention_type") or "missing") for row in gap_rows
        ).items())),
        "by_solution_level": dict(sorted(Counter(
            "pending" if row.get("solved_level") is None else f"level_{row['solved_level']}"
            for row in gap_rows
        ).items())),
    }
    route_payload = {
        "schema_version": "research-routes-v3",
        "generated_at": generated_at,
        "advisory_status": "advisory_recommendation_pending_stratified_human_review",
        "counts": counts,
        "routes": routes,
    }
    gap_payload = {
        "schema_version": "ai-readiness-gap-report-v2",
        "generated_at": generated_at,
        "counts": gap_counts,
        "gaps": gap_rows,
    }
    paths = {
        "routes_jsonl": output_dir / "research_routes.jsonl",
        "routes_json": output_dir / "research_routes.json",
        "gap_jsonl": output_dir / "gap_report.jsonl",
        "gap_json": output_dir / "gap_report.json",
        "join_audit": output_dir / "join_audit.json",
    }
    _atomic_jsonl(paths["routes_jsonl"], routes)
    _atomic_json(paths["routes_json"], route_payload)
    _atomic_jsonl(paths["gap_jsonl"], gap_rows)
    _atomic_json(paths["gap_json"], gap_payload)
    _atomic_json(paths["join_audit"], join_audit)
    if "csv" in requested_formats:
        paths["routes_csv"] = output_dir / "research_routes.csv"
        paths["gap_csv"] = output_dir / "gap_report.csv"
        _atomic_csv(
            paths["routes_csv"],
            [_route_csv_row(row) for row in routes],
            ROUTE_CSV_COLUMNS,
        )
        gap_csv_rows: list[dict[str, Any]] = []
        for row in gap_rows:
            flattened = dict(row)
            disposition = row.get("model_solution_disposition") or {}
            milestone = row.get("first_milestone") or {}
            flattened.update({
                "model_solution_category": disposition.get("category"),
                "model_solution_rationale": disposition.get("rationale"),
                "direct_model_role": disposition.get("direct_model_role"),
                "research_process_ai_role": disposition.get("research_process_ai_role"),
                "reassessment_trigger": disposition.get("reassessment_trigger"),
                "milestone_title": milestone.get("title"),
                "milestone_action": milestone.get("action"),
            })
            gap_csv_rows.append(flattened)
        _atomic_csv(paths["gap_csv"], gap_csv_rows, CSV_COLUMNS)
    if "md" in requested_formats:
        paths["routes_md"] = output_dir / "research_routes.md"
        paths["gap_md"] = output_dir / "gap_report.md"
        _atomic_text(
            paths["routes_md"],
            _routes_markdown(routes, generated_at, counts) + "\n",
        )
        _write_md(paths["gap_md"], gap_rows, generated_at=generated_at, counts=gap_counts)
    return paths, {"route_counts": counts, "gap_counts": gap_counts}
