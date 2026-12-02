"""End-to-end orchestration for immutable Agent1-Agent3 analysis snapshots."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .agent1 import build_agent1_from_config
from .agent2 import EVIDENCE_FIELDS, analyze_agent2
from .agent3 import CLASSES, analyze_agent3
from .common import (
    ALL_QUESTION_TYPES,
    VALID_QUESTION_TYPES,
    AnalysisError,
    atomic_write_json,
    load_json,
    pct,
    resolve_path,
    safe_div,
    write_csv,
)
from .reports import generate_reports
from .snapshot import (
    fingerprint_inventory,
    load_agent1_run_specs,
    snapshot_artifact_groups,
    snapshot_artifact_inventory,
    source_inventory,
    verify_inventory_unchanged,
)


SCHEMA_VERSION = "agent123-semantic-v2"


def load_config(path: str | Path) -> dict[str, Any]:
    value = load_json(path)
    if not isinstance(value, dict):
        raise AnalysisError(f"analysis config must be an object: {path}")
    return value


def project_root_from_config(
    config: Mapping[str, Any], explicit_root: str | Path | None = None
) -> Path:
    root = Path(explicit_root) if explicit_root is not None else Path(
        str(config.get("project_root") or ".")
    )
    return root.resolve()


def _complete_source_inventory(
    *,
    config_path: str | Path,
    project_root: Path,
    config: Mapping[str, Any],
    agent1_specs: Iterable[Any],
) -> list[tuple[str, str, Path]]:
    sources = source_inventory(project_root, config, agent1_specs)
    supplied_config = Path(config_path)
    if not supplied_config.is_absolute():
        supplied_config = (Path.cwd() / supplied_config).resolve()
    sources.extend(
        [
            ("analysis_config", "analysis_contract", supplied_config),
            (
                "analysis_taxonomy",
                "analysis_contract",
                resolve_path(project_root, config["taxonomy"]),
            ),
        ]
    )
    return sources


def _type_order(value: Any) -> tuple[int, str]:
    name = str(value)
    try:
        return ALL_QUESTION_TYPES.index(name), name
    except ValueError:
        return 999, name


def _label(value: Any) -> str:
    text = str(value or "").strip()
    return text or "(missing)"


def _counts(rows: Iterable[Mapping[str, Any]], key: str) -> Counter[str]:
    return Counter(_label(row.get(key)) for row in rows)


def _question_type_overall(
    full_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    counts = _counts(full_rows, "question_type")
    total = len(full_rows)
    valid_total = sum(counts.get(value, 0) for value in VALID_QUESTION_TYPES)
    return [
        {
            "question_type": question_type,
            "count": counts.get(question_type, 0),
            "denominator_all": total,
            "pct_all": pct(counts.get(question_type, 0), total),
            "denominator_valid_only": valid_total,
            "pct_valid_only": (
                pct(counts.get(question_type, 0), valid_total)
                if question_type in VALID_QUESTION_TYPES
                else None
            ),
            "label_status": (
                "valid" if question_type in VALID_QUESTION_TYPES else "quality"
            ),
        }
        for question_type in ALL_QUESTION_TYPES
    ]


def _agent1_type_retention(
    full_rows: Sequence[Mapping[str, Any]],
    open_rows: Sequence[Mapping[str, Any]],
    queue_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    full = _counts(full_rows, "question_type")
    selected = _counts(open_rows, "question_type")
    queue = _counts(queue_rows, "question_type")
    return [
        {
            "question_type": question_type,
            "full_count": full.get(question_type, 0),
            "open_count": selected.get(question_type, 0),
            "queue_count": queue.get(question_type, 0),
            "retention_numerator": selected.get(question_type, 0),
            "retention_denominator": full.get(question_type, 0),
            "retention_pct": pct(
                selected.get(question_type, 0), full.get(question_type, 0)
            ),
            "queue_from_open_pct": pct(
                queue.get(question_type, 0), selected.get(question_type, 0)
            ),
            "full_share_pct": pct(full.get(question_type, 0), len(full_rows)),
            "open_share_pct": pct(selected.get(question_type, 0), len(open_rows)),
            "queue_share_pct": pct(queue.get(question_type, 0), len(queue_rows)),
        }
        for question_type in ALL_QUESTION_TYPES
    ]


def _hierarchy_tables(
    full_rows: Sequence[Mapping[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    full_counts: Counter[tuple[str, str, str]] = Counter()
    open_counts: Counter[tuple[str, str, str]] = Counter()
    queue_counts: Counter[tuple[str, str, str]] = Counter()
    field_totals: Counter[str] = Counter()
    field_open_totals: Counter[str] = Counter()
    subfield_totals: Counter[tuple[str, str]] = Counter()
    subfield_open_totals: Counter[tuple[str, str]] = Counter()

    for row in full_rows:
        field = _label(row.get("openalex_field"))
        subfield = _label(row.get("openalex_subfield"))
        question_type = _label(row.get("question_type"))
        key = (field, subfield, question_type)
        full_counts[key] += 1
        field_totals[field] += 1
        subfield_totals[(field, subfield)] += 1
        if bool(row.get("open_selected")):
            open_counts[key] += 1
            field_open_totals[field] += 1
            subfield_open_totals[(field, subfield)] += 1
        if bool(row.get("queue_selected")):
            queue_counts[key] += 1

    hierarchy: list[dict[str, Any]] = []
    for key in sorted(
        full_counts,
        key=lambda item: (item[0], item[1], _type_order(item[2])),
    ):
        field, subfield, question_type = key
        count = full_counts[key]
        open_count = open_counts[key]
        hierarchy.append(
            {
                "field": field,
                "subfield": subfield,
                "question_type": question_type,
                "full_count": count,
                "open_count": open_count,
                "queue_count": queue_counts[key],
                "within_field_pct": pct(count, field_totals[field]),
                "within_subfield_pct": pct(
                    count, subfield_totals[(field, subfield)]
                ),
                "open_within_subfield_pct": pct(
                    open_count, subfield_open_totals[(field, subfield)]
                ),
                "open_retention_pct": pct(open_count, count),
            }
        )

    field_rows: list[dict[str, Any]] = []
    for field in sorted(field_totals):
        for question_type in ALL_QUESTION_TYPES:
            count = sum(
                value
                for (candidate_field, _, candidate_type), value in full_counts.items()
                if candidate_field == field and candidate_type == question_type
            )
            open_count = sum(
                value
                for (candidate_field, _, candidate_type), value in open_counts.items()
                if candidate_field == field and candidate_type == question_type
            )
            field_rows.append(
                {
                    "field": field,
                    "question_type": question_type,
                    "count": count,
                    "field_total": field_totals[field],
                    "within_field_pct": pct(count, field_totals[field]),
                    "open_count": open_count,
                    "field_open_total": field_open_totals[field],
                    "open_within_field_pct": pct(
                        open_count, field_open_totals[field]
                    ),
                    "open_retention_pct": pct(open_count, count),
                }
            )

    subfield_rows: list[dict[str, Any]] = []
    for field, subfield in sorted(subfield_totals):
        for question_type in ALL_QUESTION_TYPES:
            key = (field, subfield, question_type)
            count = full_counts[key]
            open_count = open_counts[key]
            subfield_rows.append(
                {
                    "field": field,
                    "subfield": subfield,
                    "question_type": question_type,
                    "count": count,
                    "subfield_total": subfield_totals[(field, subfield)],
                    "within_subfield_pct": pct(
                        count, subfield_totals[(field, subfield)]
                    ),
                    "open_count": open_count,
                    "subfield_open_total": subfield_open_totals[(field, subfield)],
                    "open_within_subfield_pct": pct(
                        open_count, subfield_open_totals[(field, subfield)]
                    ),
                    "open_retention_pct": pct(open_count, count),
                }
            )
    return {
        "openalex_hierarchy": hierarchy,
        "question_type_by_field": field_rows,
        "question_type_by_subfield": subfield_rows,
    }


def _agent2_tables(
    queue_rows: Sequence[Mapping[str, Any]], agent2: Mapping[str, Any]
) -> dict[str, list[dict[str, Any]]]:
    queue_counts = _counts(queue_rows, "question_type")
    completed_rows = list(agent2.get("canonical") or [])
    completed_counts = _counts(completed_rows, "question_type")
    completion = []
    for question_type in ALL_QUESTION_TYPES:
        input_count = queue_counts.get(question_type, 0)
        completed_count = completed_counts.get(question_type, 0)
        completion.append(
            {
                "question_type": question_type,
                "input_count": input_count,
                "completed_count": completed_count,
                "pending_count": input_count - completed_count,
                "completion_numerator": completed_count,
                "completion_denominator": input_count,
                "completion_pct": pct(completed_count, input_count),
            }
        )

    aggregate_index = {
        str(row.get("question_type")): row
        for row in (agent2.get("aggregates") or {}).get("by_type", [])
    }
    evidence = []
    for question_type in ALL_QUESTION_TYPES:
        aggregate = aggregate_index.get(question_type, {})
        value: dict[str, Any] = {
            "question_type": question_type,
            "completed_count": int(aggregate.get("count") or 0),
        }
        for field in EVIDENCE_FIELDS:
            value[f"{field}_count"] = int(
                aggregate.get(f"{field}_nonempty_count") or 0
            )
            rate = aggregate.get(f"{field}_nonempty_rate")
            value[f"{field}_pct"] = None if rate is None else float(rate) * 100
        value.update(
            {
                "search_space_pct": value["search_space_evidence_pct"],
                "objective_pct": value["objective_function_evidence_pct"],
                "data_or_simulator_pct": value["data_or_simulator_evidence_pct"],
                "bottleneck_pct": value["current_bottlenecks_pct"],
                "reference_count_mean": aggregate.get("reference_count_mean"),
                "citation_closure_mean": aggregate.get("citation_closure_mean"),
            }
        )
        evidence.append(value)

    source_rows = []
    for spec in agent2.get("source_specs") or []:
        source_id = str(spec.get("source_id"))
        counts = (agent2.get("source_counts") or {}).get(source_id, {})
        source_rows.append({**dict(spec), **dict(counts)})
    return {
        "agent2_completion_by_type": completion,
        "agent2_evidence_by_type": evidence,
        "agent2_sources": source_rows,
    }


def _agent3_tables(agent3: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    rows = []
    aggregates = (agent3.get("aggregates") or {}).get("by_type", [])
    for aggregate in aggregates:
        value: dict[str, Any] = {
            "question_type": aggregate.get("question_type") or aggregate.get("type"),
            "count": aggregate.get("count", 0),
        }
        for klass in CLASSES:
            value[klass] = aggregate.get(f"class_{klass}_count", 0)
            value[f"{klass}_pct"] = (
                None
                if aggregate.get(f"class_{klass}_rate") is None
                else float(aggregate[f"class_{klass}_rate"]) * 100
            )
        rows.append(value)
    rows.sort(key=lambda row: _type_order(row.get("question_type")))
    return {
        "agent3_class_by_type": rows,
        "agent3_progress": [dict(row) for row in agent3.get("progress") or []],
        "agent3_legacy_exclusions": [
            dict(row) for row in agent3.get("legacy_exclusions") or []
        ],
        "agent3_invalid_exclusions": [
            dict(row) for row in agent3.get("invalid_exclusions") or []
        ],
    }


def _stage_funnel(
    agent1: Mapping[str, Any],
    agent2: Mapping[str, Any],
    agent3: Mapping[str, Any],
) -> list[dict[str, Any]]:
    stages: list[dict[str, Any]] = []
    previous: int | None = None
    for row in (agent1.get("funnel") or {}).get("stages", []):
        count = int(row["count"])
        stages.append(
            {
                "stage": row["stage"],
                "count": count,
                "pct_previous": None if previous is None else pct(count, previous),
                "status": "complete",
            }
        )
        previous = count
    completed = int((agent2.get("summary") or {}).get("canonical_count") or 0)
    stages.append(
        {
            "stage": "agent2_completed",
            "count": completed,
            "pct_previous": pct(completed, previous or 0),
            "status": (
                "complete"
                if int((agent2.get("summary") or {}).get("pending_count") or 0) == 0
                else "partial"
            ),
        }
    )
    agent3_count = int((agent3.get("summary") or {}).get("main_count") or 0)
    stages.append(
        {
            "stage": "agent3_eligible",
            "count": agent3_count,
            "pct_previous": pct(agent3_count, completed),
            "status": "complete" if agent3_count else "unavailable",
        }
    )
    return stages


def build_tables(
    agent1: Mapping[str, Any],
    agent2: Mapping[str, Any],
    agent3: Mapping[str, Any],
) -> dict[str, Any]:
    full = list((agent1.get("rows") or {}).get("full") or [])
    selected = list((agent1.get("rows") or {}).get("open") or [])
    queue = list((agent1.get("rows") or {}).get("queue") or [])
    tables: dict[str, Any] = {
        "agent1_rows": full,
        "question_type_overall": _question_type_overall(full),
        "agent1_type_retention": _agent1_type_retention(full, selected, queue),
        "stage_funnel": _stage_funnel(agent1, agent2, agent3),
        "agent1_run_manifest": [dict(row) for row in agent1.get("run_manifest") or []],
    }
    tables.update(_hierarchy_tables(full))
    tables.update(_agent2_tables(queue, agent2))
    tables.update(_agent3_tables(agent3))
    return tables


def _expected_type_counts(
    rows: Sequence[Mapping[str, Any]], expected: Mapping[str, Any], label: str
) -> None:
    actual = _counts(rows, "question_type")
    expected_normalized = {str(key): int(value) for key, value in expected.items()}
    actual_normalized = {key: actual.get(key, 0) for key in expected_normalized}
    if actual_normalized != expected_normalized:
        raise AnalysisError(
            f"{label} semantic type baseline mismatch: "
            f"actual={actual_normalized}, expected={expected_normalized}"
        )


def reconcile_baseline(
    config: Mapping[str, Any], agent1: Mapping[str, Any]
) -> dict[str, Any]:
    expected = config.get("expected_baseline") or {}
    rows = agent1["rows"]
    actual = {
        "agent1_runs": len(agent1["run_manifest"]),
        "agent1_full": len(rows["full"]),
        "agent1_open": len(rows["open"]),
        "agent2_input": len(rows["queue"]),
    }
    for key, value in actual.items():
        if key in expected and value != int(expected[key]):
            raise AnalysisError(
                f"frozen baseline mismatch for {key}: actual={value}, expected={expected[key]}"
            )
    for scope, expected_key in (
        ("full", "agent1_full_types"),
        ("open", "agent1_open_types"),
        ("queue", "agent1_queue_types"),
    ):
        if expected_key in expected:
            _expected_type_counts(rows[scope], expected[expected_key], expected_key)
    return {"status": "pass", "actual": actual, "expected": dict(expected)}


def analyze(
    config: Mapping[str, Any],
    *,
    project_root: str | Path,
    allow_partial: Sequence[str] = (),
) -> dict[str, Any]:
    root = Path(project_root)
    agent1 = build_agent1_from_config(
        config,
        project_root=root,
        expected_run_count=int(
            (config.get("expected_baseline") or {}).get("agent1_runs", 181)
        ),
    )
    agent2_config = config.get("agent2") or {}
    agent2 = analyze_agent2(
        root,
        agent2_config.get("sources") or [],
        agent1["rows"]["queue"],
    )
    agent3_config = config.get("agent3") or {}
    agent3 = analyze_agent3(
        agent3_config.get("managed_runs") or [],
        input_path=root,
        agent2_rows=agent2["canonical"],
        legacy_inventory_root=agent3_config.get("legacy_inventory_root"),
    )
    allowed = set(allow_partial)
    if agent2["summary"]["pending_count"] and "agent2" not in allowed:
        raise AnalysisError(
            "Agent2 is partial; rerun with --allow-partial agent2 to report completed rows"
        )
    if not agent3["summary"]["main_count"] and "agent3" not in allowed:
        raise AnalysisError(
            "Agent3 has no eligible managed production run; rerun with --allow-partial agent3"
        )
    baseline = reconcile_baseline(config, agent1)
    tables = build_tables(agent1, agent2, agent3)
    return {
        "agent1": agent1,
        "agent2": agent2,
        "agent3": agent3,
        "tables": tables,
        "baseline": baseline,
    }


def _json_scalar(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple, set)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    if isinstance(value, bool):
        return int(value)
    return value


def _write_sqlite_table(
    connection: sqlite3.Connection,
    name: str,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    if not rows:
        connection.execute(f'CREATE TABLE "{name}" (empty INTEGER)')
        return
    columns: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                columns.append(key)
    declarations = ", ".join(f'"{column}"' for column in columns)
    connection.execute(f'CREATE TABLE "{name}" ({declarations})')
    placeholders = ", ".join("?" for _ in columns)
    quoted = ", ".join(f'"{column}"' for column in columns)
    connection.executemany(
        f'INSERT INTO "{name}" ({quoted}) VALUES ({placeholders})',
        [tuple(_json_scalar(row.get(column)) for column in columns) for row in rows],
    )


def write_work_database(path: str | Path, result: Mapping[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise AnalysisError(f"working database already exists: {target}")
    connection = sqlite3.connect(target)
    try:
        connection.execute("PRAGMA journal_mode=DELETE")
        _write_sqlite_table(connection, "agent1_clusters", result["agent1"]["rows"]["full"])
        _write_sqlite_table(connection, "agent2_completed", result["agent2"]["canonical"])
        _write_sqlite_table(connection, "agent2_pending", result["agent2"]["pending"])
        _write_sqlite_table(connection, "agent3_eligible", result["agent3"]["main"])
        connection.execute(
            "CREATE INDEX idx_agent1_type ON agent1_clusters(question_type)"
        )
        connection.execute(
            "CREATE INDEX idx_agent1_hierarchy ON agent1_clusters(openalex_field, openalex_subfield)"
        )
        connection.commit()
    except Exception:
        connection.close()
        try:
            target.unlink()
        except OSError:
            pass
        raise
    connection.close()
    return target


def _write_tables(table_dir: Path, tables: Mapping[str, Any]) -> list[Path]:
    written: list[Path] = []
    for name, rows in sorted(tables.items()):
        if name == "agent1_rows" or not isinstance(rows, list):
            continue
        target = table_dir / f"{name}.csv"
        write_csv(target, rows)
        written.append(target)
    return written


def _summaries(result: Mapping[str, Any]) -> dict[str, Any]:
    a1 = result["agent1"]
    a2 = result["agent2"]
    a3 = result["agent3"]
    return {
        "agent1": {
            "run_count": len(a1["run_manifest"]),
            "full_count": len(a1["rows"]["full"]),
            "open_count": len(a1["rows"]["open"]),
            "queue_count": len(a1["rows"]["queue"]),
            "type_join_coverage_pct": pct(
                a1["qa"]["exact_candidate_join"]["joined_rows"],
                len(a1["rows"]["full"]),
            ),
        },
        "agent2": {
            "input_count": a2["summary"]["queue_count"],
            "completed_count": a2["summary"]["canonical_count"],
            "pending_count": a2["summary"]["pending_count"],
            "duplicate_count": a2["summary"]["duplicate_count"],
            "completion_pct": pct(
                a2["summary"]["canonical_count"], a2["summary"]["queue_count"]
            ),
        },
        "agent3": {
            "status": a3["summary"].get(
                "status",
                "available" if a3["summary"]["main_count"] else "unavailable",
            ),
            "eligible_count": a3["summary"]["main_count"],
            "managed_complete_run_count": a3["summary"]["managed_complete_run_count"],
            "legacy_excluded_run_count": a3["summary"]["legacy_excluded_run_count"],
        },
    }


def _resolve_figure_output(
    value: Any, *, snapshot_root: Path, figures_root: Path
) -> tuple[Path, str]:
    text = str(value or "").strip()
    if not text:
        raise AnalysisError("figure artifact path must be non-empty")
    candidate = Path(text)
    if not candidate.is_absolute():
        candidate = figures_root / candidate
    resolved = candidate.resolve()
    try:
        resolved.relative_to(figures_root.resolve())
        relative = resolved.relative_to(snapshot_root.resolve()).as_posix()
    except ValueError as exc:
        raise AnalysisError(
            f"figure artifact is outside figures directory: {resolved}"
        ) from exc
    if not resolved.is_file():
        raise AnalysisError(f"declared figure artifact is missing: {resolved}")
    return resolved, relative


def _normalise_figure_metadata(
    figure_metadata: Sequence[Mapping[str, Any]],
    *,
    snapshot_root: Path,
    figures_root: Path,
) -> tuple[list[dict[str, Any]], list[Path]]:
    """Validate plot artifacts and replace temporary paths with stable paths.

    ``generate_all_plots`` returns one flat record per static or interactive
    artifact.  The records are authoritative for semantics, while a recursive
    directory inventory is authoritative for files.  This means newly added
    field-detail plots and HTML are included even if they introduce no new
    top-level metadata key.
    """

    if isinstance(figure_metadata, (str, bytes)) or not isinstance(
        figure_metadata, Sequence
    ):
        raise AnalysisError("generate_all_plots must return a sequence")
    normalised: list[dict[str, Any]] = []
    names: set[str] = set()
    declared: set[Path] = set()
    for index, supplied in enumerate(figure_metadata):
        if not isinstance(supplied, Mapping):
            raise AnalysisError(f"figure metadata item {index} must be an object")
        row = dict(supplied)
        name = str(row.get("name") or "").strip()
        if not name:
            raise AnalysisError(f"figure metadata item {index} has no name")
        if name in names:
            raise AnalysisError(f"duplicate figure artifact name: {name}")
        names.add(name)

        files = row.get("files")
        if not isinstance(files, Mapping) or not files:
            raise AnalysisError(f"figure artifact {name} has no files mapping")
        normalised_files: dict[str, str] = {}
        for file_format, path_value in sorted(
            files.items(), key=lambda item: str(item[0])
        ):
            resolved, relative = _resolve_figure_output(
                path_value,
                snapshot_root=snapshot_root,
                figures_root=figures_root,
            )
            declared.add(resolved)
            normalised_files[str(file_format)] = relative

        source_data = row.get("source_data")
        if not source_data:
            raise AnalysisError(f"figure artifact {name} has no source_data")
        source_resolved, source_relative = _resolve_figure_output(
            source_data,
            snapshot_root=snapshot_root,
            figures_root=figures_root,
        )
        declared.add(source_resolved)

        row["name"] = name
        row["files"] = normalised_files
        row["source_data"] = source_relative
        normalised.append(row)

    field_details = [
        row for row in normalised if row.get("family") == "field_detail"
    ]
    if field_details:
        try:
            expected_counts = {int(row["field_count"]) for row in field_details}
            field_indices = [int(row["field_index"]) for row in field_details]
        except (KeyError, TypeError, ValueError) as exc:
            raise AnalysisError(
                "field_detail metadata requires integer field_index and field_count"
            ) from exc
        if len(expected_counts) != 1:
            raise AnalysisError(
                f"field_detail metadata has inconsistent field_count: {sorted(expected_counts)}"
            )
        expected_count = next(iter(expected_counts))
        expected_indices = set(range(1, expected_count + 1))
        observed_indices = set(field_indices)
        observed_fields = {
            str(row.get("field") or "").strip() for row in field_details
        }
        if (
            expected_count < 1
            or len(field_details) != expected_count
            or len(field_indices) != len(observed_indices)
            or observed_indices != expected_indices
            or "" in observed_fields
            or len(observed_fields) != expected_count
        ):
            raise AnalysisError(
                "incomplete field_detail artifact family: "
                f"expected_count={expected_count}, rows={len(field_details)}, "
                f"indices={sorted(observed_indices)}, fields={len(observed_fields)}"
            )

    discovered = sorted(
        {
            path.resolve()
            for path in figures_root.rglob("*")
            if path.is_file()
        },
        key=lambda path: path.relative_to(figures_root.resolve()).as_posix(),
    )
    missing_from_tree = declared.difference(discovered)
    if missing_from_tree:
        raise AnalysisError(
            "declared figure artifacts missing from recursive figure inventory: "
            + ", ".join(str(path) for path in sorted(missing_from_tree))
        )
    return normalised, discovered


def validate(
    config_path: str | Path,
    *,
    project_root: str | Path | None = None,
    allow_partial: Sequence[str] = (),
) -> dict[str, Any]:
    config = load_config(config_path)
    root = project_root_from_config(config, project_root)
    specs = load_agent1_run_specs(root, config["agent1"])
    sources = _complete_source_inventory(
        config_path=config_path,
        project_root=root,
        config=config,
        agent1_specs=specs,
    )
    fingerprints = fingerprint_inventory(sources)
    result = analyze(
        config, project_root=root, allow_partial=allow_partial
    )
    verify_inventory_unchanged(fingerprints)
    return {
        "status": "pass",
        "project_root": str(root),
        "source_count": len(fingerprints),
        "source_bytes": sum(item.size_bytes for item in fingerprints),
        "summaries": _summaries(result),
        "baseline": result["baseline"],
        "agent1_qa": result["agent1"]["qa"],
    }


def build_snapshot(
    config_path: str | Path,
    *,
    snapshot_id: str,
    project_root: str | Path | None = None,
    allow_partial: Sequence[str] = (),
) -> Path:
    if not snapshot_id or any(character in snapshot_id for character in "/\\\0"):
        raise AnalysisError("snapshot_id must be a non-empty path-safe name")
    config = load_config(config_path)
    root = project_root_from_config(config, project_root)
    output_root = resolve_path(root, config["output_root"])
    work_root = resolve_path(root, config["work_root"])
    final_output = output_root / snapshot_id
    final_work = work_root / snapshot_id
    if final_output.exists() or final_work.exists():
        raise AnalysisError(
            f"immutable snapshot already exists: output={final_output.exists()}, work={final_work.exists()}"
        )
    output_root.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)
    temporary_output = Path(
        tempfile.mkdtemp(prefix=f".{snapshot_id}.building-", dir=output_root)
    )
    temporary_work = Path(
        tempfile.mkdtemp(prefix=f".{snapshot_id}.building-", dir=work_root)
    )
    try:
        specs = load_agent1_run_specs(root, config["agent1"])
        sources = _complete_source_inventory(
            config_path=config_path,
            project_root=root,
            config=config,
            agent1_specs=specs,
        )
        fingerprints = fingerprint_inventory(sources)
        result = analyze(
            config, project_root=root, allow_partial=allow_partial
        )
        tables = result["tables"]

        table_paths = _write_tables(temporary_output / "tables", tables)
        audit_tables = {
            "agent2_duplicates": result["agent2"]["duplicates"],
            "agent2_exclusions": result["agent2"]["exclusions"],
            "agent2_pending": result["agent2"]["pending"],
            "agent3_duplicates": result["agent3"]["duplicates"],
            "agent3_progress": result["agent3"]["progress"],
            "agent3_legacy_exclusions": result["agent3"]["legacy_exclusions"],
            "agent3_invalid_exclusions": result["agent3"]["invalid_exclusions"],
        }
        for name, rows in audit_tables.items():
            target = temporary_output / "audits" / f"{name}.csv"
            write_csv(target, list(rows))
            table_paths.append(target)

        database_path = write_work_database(
            temporary_work / "analysis.sqlite3", result
        )

        from .plots import generate_all_plots

        taxonomy = load_json(resolve_path(root, config["taxonomy"]))
        plot_tables = dict(tables)
        plot_tables.update(
            {
                "agent2_canonical": result["agent2"]["canonical"],
                "agent2_pending": result["agent2"]["pending"],
                "agent2_duplicates": result["agent2"]["duplicates"],
                "agent2_exclusions": result["agent2"]["exclusions"],
            }
        )
        generated_figure_metadata = generate_all_plots(
            plot_tables, temporary_output / "figures", taxonomy
        )
        figure_metadata, figure_paths = _normalise_figure_metadata(
            generated_figure_metadata,
            snapshot_root=temporary_output,
            figures_root=temporary_output / "figures",
        )
        figure_files = [
            path.relative_to(temporary_output).as_posix() for path in figure_paths
        ]
        declared_figure_files = {
            str(path)
            for figure in figure_metadata
            for path in (
                *figure.get("files", {}).values(),
                figure.get("source_data"),
            )
            if path
        }
        recursive_only_figure_files = sorted(
            set(figure_files).difference(declared_figure_files)
        )
        field_detail_figure_count = sum(
            1 for figure in figure_metadata if figure.get("family") == "field_detail"
        )
        interactive_figure_count = sum(
            1 for figure in figure_metadata if figure.get("kind") == "interactive_html"
        )
        figure_inventory_status = (
            "pass" if not recursive_only_figure_files else "metadata_gap_visible"
        )
        summaries = _summaries(result)
        as_of = datetime.now(timezone.utc).isoformat()
        report_paths = generate_reports(
            snapshot_id=snapshot_id,
            as_of=as_of,
            tables=tables,
            summaries=summaries,
            output_dir=temporary_output / "reports",
            figure_artifacts=figure_metadata,
            figure_files=figure_files,
        )
        qa_path = temporary_output / "audits" / "quality_summary.json"
        atomic_write_json(
            qa_path,
            {
                "baseline": result["baseline"],
                "agent1": result["agent1"]["qa"],
                "agent2": result["agent2"]["summary"],
                "agent3": result["agent3"]["summary"],
                "figures": {
                    "artifact_count": len(figure_metadata),
                    "file_count": len(figure_paths),
                    "field_detail_count": field_detail_figure_count,
                    "interactive_count": interactive_figure_count,
                    "recursive_only_file_count": len(recursive_only_figure_files),
                    "recursive_only_files": recursive_only_figure_files,
                    "status": figure_inventory_status,
                },
            },
        )
        verify_inventory_unchanged(fingerprints)

        artifacts = [*table_paths, *figure_paths, *report_paths, qa_path]
        artifact_index_rows = snapshot_artifact_inventory(
            artifacts, temporary_output
        )
        artifact_index_path = temporary_output / "audits" / "artifact_index.csv"
        write_csv(artifact_index_path, artifact_index_rows)
        artifacts.append(artifact_index_path)
        artifact_inventory = snapshot_artifact_inventory(
            artifacts, temporary_output
        )
        artifact_groups = snapshot_artifact_groups(artifact_inventory)
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "snapshot_id": snapshot_id,
            "created_at_utc": as_of,
            "project_root": str(root),
            "config_path": str(Path(config_path).resolve()),
            "config": config,
            "source_fingerprints": [item.to_dict() for item in fingerprints],
            "source_count": len(fingerprints),
            "source_bytes": sum(item.size_bytes for item in fingerprints),
            "summaries": summaries,
            "baseline": result["baseline"],
            "agent1_qa_status": result["agent1"]["qa"]["status"],
            "figure_qa_status": figure_inventory_status,
            "allow_partial": sorted(set(allow_partial)),
            "working_database": str(database_path.relative_to(temporary_work)),
            "figures": figure_metadata,
            "figure_count": len(figure_metadata),
            "figure_file_count": len(figure_paths),
            "figure_files": figure_files,
            "figure_metadata_declared_file_count": len(declared_figure_files),
            "recursive_only_figure_files": recursive_only_figure_files,
            "recursive_only_figure_file_count": len(recursive_only_figure_files),
            "field_detail_figure_count": field_detail_figure_count,
            "interactive_figure_count": interactive_figure_count,
            "figure_counts_by_kind": dict(
                sorted(
                    Counter(
                        str(figure.get("kind") or "unspecified")
                        for figure in figure_metadata
                    ).items()
                )
            ),
            "figure_counts_by_family": dict(
                sorted(
                    Counter(
                        str(figure.get("family") or "unspecified")
                        for figure in figure_metadata
                    ).items()
                )
            ),
            "reports": [
                path.relative_to(temporary_output).as_posix()
                for path in report_paths
            ],
            "artifact_index": {
                "path": "audits/artifact_index.csv",
                "scope": (
                    "all generated snapshot files before index publication; "
                    "excludes manifest.json and artifact_index.csv itself"
                ),
                "row_count": len(artifact_index_rows),
            },
            "artifacts": artifact_inventory,
            "artifact_groups": artifact_groups,
            "artifact_counts_by_role": {
                role: len(paths) for role, paths in artifact_groups.items()
            },
            "html_artifacts": sorted(
                row["path"]
                for row in artifact_inventory
                if row["role"] in {"figure_html", "report_html"}
            ),
        }
        atomic_write_json(temporary_output / "manifest.json", manifest)
        os.replace(temporary_output, final_output)
        os.replace(temporary_work, final_work)
        atomic_write_json(
            output_root / "LATEST.json",
            {
                "snapshot_id": snapshot_id,
                "path": str(final_output),
                "created_at_utc": as_of,
            },
        )
        return final_output
    except Exception:
        if temporary_output.exists():
            shutil.rmtree(temporary_output)
        if temporary_work.exists():
            shutil.rmtree(temporary_work)
        raise


__all__ = [
    "SCHEMA_VERSION",
    "analyze",
    "build_snapshot",
    "build_tables",
    "load_config",
    "project_root_from_config",
    "reconcile_baseline",
    "validate",
]
