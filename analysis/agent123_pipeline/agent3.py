"""Fail-closed analysis of managed Agent3 scoring runs.

Only an atomically published managed run can enter ``main``.  Checkpoints from
an unfinished run are useful progress evidence, while old ``ranked.jsonl``
files without a managed manifest are legacy evidence; neither is silently
promoted to a completed analytical result.
"""

from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .common import (
    AnalysisError,
    assert_source_unchanged,
    fingerprint_source,
    iter_jsonl,
    load_json,
    resolve_path,
    safe_div,
)


SCORE_FIELDS: tuple[str, ...] = (
    "search_space_score",
    "objective_clarity_score",
    "data_or_simulator_score",
    "incumbent_bottleneck_score",
    "evidence_quality_score",
)
CLASSES: tuple[str, ...] = ("A", "B", "C", "D")


@dataclass(frozen=True)
class RunSpec:
    """One explicit Agent3 run directory or ``run_manifest.json`` path."""

    path: str
    source_id: str = ""
    run_id: str = ""
    priority: int = 100
    expected_manifest_sha256: str | None = None
    expected_ranked_sha256: str | None = None

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "RunSpec":
        payload = dict(value)
        if "run_dir" in payload and "path" not in payload:
            payload["path"] = payload.pop("run_dir")
        allowed = set(cls.__dataclass_fields__)
        unknown = sorted(set(payload) - allowed)
        if unknown:
            raise AnalysisError(f"unknown Agent3 run fields: {', '.join(unknown)}")
        try:
            return cls(**payload)
        except TypeError as exc:
            raise AnalysisError(f"invalid Agent3 run specification: {exc}") from exc

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["path"] = str(value["path"])
        return value


# The generic name makes configuration loaders symmetrical across stages.
SourceSpec = RunSpec


def derive_overall_class(
    search_space_score: int,
    objective_clarity_score: int,
    data_or_simulator_score: int,
    incumbent_bottleneck_score: int,
    evidence_quality_score: int,
) -> str:
    """Apply the frozen five-score Agent3 class rule."""

    criteria = [search_space_score, objective_clarity_score, data_or_simulator_score]
    if min(criteria) >= 4 and evidence_quality_score >= 4 and incumbent_bottleneck_score >= 4:
        return "A"
    if (
        sum(score >= 4 for score in criteria) >= 2
        and min(criteria) >= 3
        and evidence_quality_score >= 3
        and incumbent_bottleneck_score >= 3
    ):
        return "B"
    if max(criteria) >= 3 and evidence_quality_score >= 2:
        return "C"
    return "D"


def _coerce_specs(run_specs: Sequence[RunSpec | Mapping[str, Any]]) -> list[RunSpec]:
    specs = [item if isinstance(item, RunSpec) else RunSpec.from_dict(item) for item in run_specs]
    identities: list[str] = []
    for spec in specs:
        identity = spec.source_id or spec.run_id or str(spec.path)
        if identity in identities:
            raise AnalysisError(f"duplicate Agent3 run specification: {identity}")
        identities.append(identity)
    return specs


def _run_paths(base: Path, spec: RunSpec) -> tuple[Path, Path]:
    path = resolve_path(base, spec.path)
    if path.name == "run_manifest.json" or path.is_file():
        return path.parent, path
    return path, path / "run_manifest.json"


def _source_id(spec: RunSpec, run_dir: Path, manifest: Mapping[str, Any] | None = None) -> str:
    return str(
        spec.source_id
        or spec.run_id
        or (manifest or {}).get("run_id")
        or run_dir.name
    )


def _nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} is not an integer")
    try:
        integer = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} is not an integer") from exc
    if integer < 0 or (isinstance(value, float) and value != integer):
        raise ValueError(f"{name} is not a non-negative integer")
    return integer


def _line_count(path: Path) -> int:
    if not path.is_file():
        return 0
    try:
        with path.open(encoding="utf-8") as handle:
            return sum(bool(line.strip()) for line in handle)
    except OSError as exc:
        raise AnalysisError(f"cannot count records in {path}: {exc}") from exc


def _progress_record(
    source_id: str,
    run_dir: Path,
    manifest: Mapping[str, Any],
) -> dict[str, Any]:
    total = _nonnegative_int(manifest.get("total"), "total")
    completed = _nonnegative_int(manifest.get("completed"), "completed")
    unresolved = _nonnegative_int(
        manifest.get("unresolved_failures", 0), "unresolved_failures"
    )
    assessments = _line_count(run_dir / "assessments.jsonl")
    failures = _line_count(run_dir / "failures.jsonl")
    ranked_path = run_dir / "ranked.jsonl"
    return {
        "source_id": source_id,
        "run_id": str(manifest.get("run_id") or run_dir.name),
        "run_dir": str(run_dir.resolve()),
        "status": str(manifest.get("status") or "missing"),
        "total": total,
        "completed": completed,
        "unresolved_failures": unresolved,
        "completion_rate": safe_div(completed, total),
        "assessment_checkpoint_count": assessments,
        "failure_checkpoint_count": failures,
        "ranked_present": ranked_path.is_file(),
        "quarantined_ranked_count": _line_count(ranked_path),
    }


def _validate_ranked_row(row: Mapping[str, Any], expected_run_id: str) -> list[str]:
    errors: list[str] = []
    item_id = str(row.get("item_id") or "").strip()
    if not item_id:
        errors.append("empty_item_id")
    row_run_id = str(row.get("run_id") or "").strip()
    if expected_run_id and row_run_id != expected_run_id:
        errors.append("run_id_mismatch")
    scores: dict[str, int] = {}
    for field in SCORE_FIELDS:
        value = row.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 5:
            errors.append(f"invalid_{field}")
        else:
            scores[field] = value
    klass = str(row.get("overall_class") or "")
    if klass not in CLASSES:
        errors.append("invalid_overall_class")
    if len(scores) == len(SCORE_FIELDS):
        derived = derive_overall_class(
            scores["search_space_score"],
            scores["objective_clarity_score"],
            scores["data_or_simulator_score"],
            scores["incumbent_bottleneck_score"],
            scores["evidence_quality_score"],
        )
        if klass != derived:
            errors.append("overall_class_score_mismatch")
    return errors


def _read_complete_run(
    spec: RunSpec,
    source_id: str,
    run_dir: Path,
    manifest: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[str], list[dict[str, Any]]]:
    reasons: list[str] = []
    row_errors: list[dict[str, Any]] = []
    try:
        total = _nonnegative_int(manifest.get("total"), "total")
        completed = _nonnegative_int(manifest.get("completed"), "completed")
        unresolved = _nonnegative_int(
            manifest.get("unresolved_failures", 0), "unresolved_failures"
        )
    except ValueError as exc:
        return [], [str(exc)], row_errors
    if completed != total:
        reasons.append("complete_manifest_count_mismatch")
    if unresolved != 0:
        reasons.append("complete_manifest_has_unresolved_failures")

    ranked_path = run_dir / "ranked.jsonl"
    if not ranked_path.is_file():
        reasons.append("complete_manifest_missing_ranked_jsonl")
        return [], reasons, row_errors
    ranked_before = fingerprint_source(source_id, "agent3_ranked", ranked_path)
    if spec.expected_ranked_sha256 and ranked_before.sha256 != spec.expected_ranked_sha256.casefold():
        raise AnalysisError(f"Agent3 ranked SHA-256 mismatch: {ranked_path}")
    try:
        rows = list(iter_jsonl(ranked_path))
    except AnalysisError as exc:
        return [], [f"invalid_ranked_jsonl:{exc}"], row_errors
    assert_source_unchanged(ranked_before)
    if len(rows) != total:
        reasons.append("ranked_count_manifest_total_mismatch")

    expected_run_id = str(manifest.get("run_id") or spec.run_id or run_dir.name)
    seen: set[str] = set()
    enriched: list[dict[str, Any]] = []
    for line_number, row in enumerate(rows, start=1):
        errors = _validate_ranked_row(row, expected_run_id)
        item_id = str(row.get("item_id") or "")
        if item_id in seen:
            errors.append("duplicate_item_id_within_run")
        seen.add(item_id)
        if errors:
            row_errors.append({
                "line_number": line_number,
                "item_id": item_id,
                "errors": sorted(set(errors)),
            })
            continue
        value = dict(row)
        value["managed_source_id"] = source_id
        value["managed_run_id"] = expected_run_id
        value["managed_run_dir"] = str(run_dir.resolve())
        value["managed_run_priority"] = spec.priority
        enriched.append(value)
    if row_errors:
        reasons.append("invalid_ranked_rows")
    if reasons:
        return [], reasons, row_errors
    return enriched, reasons, row_errors


def _deduplicate(rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("item_id") or "")].append(row)
    main: list[dict[str, Any]] = []
    duplicates: list[dict[str, Any]] = []
    for item_id, group in grouped.items():
        ordered = sorted(
            group,
            key=lambda row: (
                int(row.get("managed_run_priority", 100)),
                str(row.get("managed_source_id") or ""),
                str(row.get("managed_run_id") or ""),
            ),
        )
        selected = dict(ordered[0])
        main.append(selected)
        for excluded in ordered[1:]:
            duplicates.append({
                "item_id": item_id,
                "selected_managed_source_id": selected.get("managed_source_id"),
                "selected_managed_run_id": selected.get("managed_run_id"),
                "excluded_managed_source_id": excluded.get("managed_source_id"),
                "excluded_managed_run_id": excluded.get("managed_run_id"),
                "reason": "duplicate_item_id_across_complete_runs",
            })
    main.sort(key=lambda row: (int(row.get("rank") or 10**12), str(row.get("item_id") or "")))
    duplicates.sort(key=lambda row: (str(row["item_id"]), str(row["excluded_managed_source_id"])))
    return main, duplicates


def _join_agent2(
    rows: list[dict[str, Any]],
    agent2_rows: Iterable[Mapping[str, Any]] | None,
) -> dict[str, Any]:
    if agent2_rows is None:
        return {"requested": False, "joined": 0, "orphans": 0, "coverage": None}
    index: dict[str, Mapping[str, Any]] = {}
    for row in agent2_rows:
        item_id = str(row.get("item_id") or "")
        if not item_id:
            raise AnalysisError("Agent2 context row has empty item_id")
        if item_id in index:
            raise AnalysisError(f"duplicate Agent2 context item_id: {item_id}")
        index[item_id] = row
    orphans: list[str] = []
    for row in rows:
        context = index.get(str(row.get("item_id") or ""))
        if context is None:
            orphans.append(str(row.get("item_id") or ""))
            continue
        for field in (
            "entity_key",
            "type",
            "type_raw",
            "question_type",
            "question_type_raw",
            "field",
            "subfield",
        ):
            if field in context:
                row[field] = context.get(field)
    if orphans:
        raise AnalysisError(
            f"Agent3-to-Agent2 join is not 100%: {len(orphans)} orphan rows; sample={orphans[:3]}"
        )
    return {
        "requested": True,
        "joined": len(rows),
        "orphans": 0,
        "coverage": 1.0 if rows else None,
    }


def _distribution(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    result: dict[str, Any] = {"count": count}
    class_counts = Counter(str(row.get("overall_class") or "") for row in rows)
    for klass in CLASSES:
        result[f"class_{klass}_count"] = class_counts.get(klass, 0)
        result[f"class_{klass}_rate"] = safe_div(class_counts.get(klass, 0), count)
    for field in SCORE_FIELDS:
        values = [int(row[field]) for row in rows]
        result[f"{field}_mean"] = statistics.fmean(values) if values else None
        result[f"{field}_median"] = statistics.median(values) if values else None
        result[f"{field}_min"] = min(values) if values else None
        result[f"{field}_max"] = max(values) if values else None
        score_counts = Counter(values)
        for score in range(1, 6):
            result[f"{field}_{score}_count"] = score_counts.get(score, 0)
            result[f"{field}_{score}_rate"] = safe_div(score_counts.get(score, 0), count)
    return result


def _group_distribution(rows: Sequence[Mapping[str, Any]], key: str) -> list[dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(key) or "unknown")].append(row)
    return [{key: name, **_distribution(group)} for name, group in sorted(grouped.items())]


def analyze_agent3(
    run_specs: Sequence[RunSpec | Mapping[str, Any]],
    input_path: str | Path = ".",
    agent2_rows: Iterable[Mapping[str, Any]] | None = None,
    legacy_inventory_root: str | Path | None = None,
) -> dict[str, Any]:
    """Analyze explicit Agent3 runs with managed-completion gating.

    ``input_path`` resolves relative run paths.  Managed ``running`` or
    ``incomplete`` manifests contribute only to ``progress``.  A directory
    containing a historical ranked file but no managed manifest contributes
    only to ``legacy_exclusions``.
    """

    specs = _coerce_specs(run_specs)
    base = Path(input_path)
    if base.is_file():
        base = base.parent
    complete_candidates: list[dict[str, Any]] = []
    progress: list[dict[str, Any]] = []
    legacy_exclusions: list[dict[str, Any]] = []
    invalid_exclusions: list[dict[str, Any]] = []
    source_status: list[dict[str, Any]] = []
    complete_runs = 0
    inspected_run_dirs: set[Path] = set()

    for spec in specs:
        run_dir, manifest_path = _run_paths(base, spec)
        inspected_run_dirs.add(run_dir.resolve())
        if not manifest_path.is_file():
            source_id = _source_id(spec, run_dir)
            ranked_path = run_dir / "ranked.jsonl"
            legacy_exclusions.append({
                "source_id": source_id,
                "run_id": spec.run_id or run_dir.name,
                "run_dir": str(run_dir.resolve()),
                "reason": "legacy_missing_managed_manifest",
                "ranked_present": ranked_path.is_file(),
                "ranked_count": _line_count(ranked_path),
            })
            source_status.append({"source_id": source_id, "classification": "legacy_excluded"})
            continue

        manifest_before = fingerprint_source(
            spec.source_id or spec.run_id or run_dir.name,
            "agent3_run_manifest",
            manifest_path,
        )
        if spec.expected_manifest_sha256 and manifest_before.sha256 != spec.expected_manifest_sha256.casefold():
            raise AnalysisError(f"Agent3 manifest SHA-256 mismatch: {manifest_path}")
        manifest = load_json(manifest_path)
        assert_source_unchanged(manifest_before)
        if not isinstance(manifest, dict):
            source_id = _source_id(spec, run_dir)
            invalid_exclusions.append({
                "source_id": source_id,
                "run_dir": str(run_dir.resolve()),
                "reasons": ["invalid_managed_manifest_object"],
                "row_errors": [],
            })
            source_status.append({"source_id": source_id, "classification": "invalid_managed"})
            continue
        source_id = _source_id(spec, run_dir, manifest)
        status = str(manifest.get("status") or "").casefold()
        if status in {"running", "incomplete"}:
            try:
                progress.append(_progress_record(source_id, run_dir, manifest))
            except ValueError as exc:
                invalid_exclusions.append({
                    "source_id": source_id,
                    "run_id": str(manifest.get("run_id") or run_dir.name),
                    "run_dir": str(run_dir.resolve()),
                    "reasons": [f"invalid_progress_manifest:{exc}"],
                    "row_errors": [],
                })
                source_status.append({
                    "source_id": source_id,
                    "classification": "invalid_managed_incomplete",
                    "status": status,
                })
                continue
            source_status.append({"source_id": source_id, "classification": "managed_incomplete", "status": status})
            continue
        if status != "complete":
            invalid_exclusions.append({
                "source_id": source_id,
                "run_id": str(manifest.get("run_id") or run_dir.name),
                "run_dir": str(run_dir.resolve()),
                "reasons": ["invalid_managed_status"],
                "row_errors": [],
            })
            source_status.append({"source_id": source_id, "classification": "invalid_managed", "status": status})
            continue

        rows, reasons, row_errors = _read_complete_run(
            spec, source_id, run_dir, manifest
        )
        if reasons:
            invalid_exclusions.append({
                "source_id": source_id,
                "run_id": str(manifest.get("run_id") or run_dir.name),
                "run_dir": str(run_dir.resolve()),
                "reasons": reasons,
                "row_errors": row_errors,
            })
            source_status.append({"source_id": source_id, "classification": "invalid_managed_complete"})
            continue
        complete_runs += 1
        complete_candidates.extend(rows)
        source_status.append({
            "source_id": source_id,
            "classification": "managed_complete",
            "row_count": len(rows),
        })

    # Legacy discovery is inventory-only.  It can document historical output
    # without ever widening the allowlist for the managed scientific result.
    if legacy_inventory_root is not None:
        inventory_root = resolve_path(base, legacy_inventory_root)
        if not inventory_root.is_dir():
            raise AnalysisError(f"Agent3 legacy inventory root is missing: {inventory_root}")
        for run_dir in sorted(path for path in inventory_root.iterdir() if path.is_dir()):
            if run_dir.resolve() in inspected_run_dirs:
                continue
            ranked_path = run_dir / "ranked.jsonl"
            manifest_path = run_dir / "run_manifest.json"
            if not ranked_path.is_file() and not manifest_path.is_file():
                continue
            if manifest_path.is_file():
                manifest = load_json(manifest_path)
                status = str(manifest.get("status") or "") if isinstance(manifest, dict) else "invalid"
                reason = "managed_run_not_allowlisted"
            else:
                status = "legacy"
                reason = "legacy_missing_managed_manifest"
            source_id = f"legacy_inventory:{run_dir.name}"
            legacy_exclusions.append({
                "source_id": source_id,
                "run_id": run_dir.name,
                "run_dir": str(run_dir.resolve()),
                "reason": reason,
                "inventory_status": status,
                "ranked_present": ranked_path.is_file(),
                "ranked_count": _line_count(ranked_path),
            })
            source_status.append({"source_id": source_id, "classification": "legacy_excluded"})

    main, duplicates = _deduplicate(complete_candidates)
    join = _join_agent2(main, agent2_rows)
    aggregate_keys = (
        "managed_source_id",
        "managed_run_id",
        "source_id",
        "source_type",
        "agent2_model",
        "agent2_run_id",
        "judge_provider",
        "judge_model",
        "requested_model",
        "prompt_version",
        "rubric_version",
    )
    aggregates: dict[str, Any] = {"overall": _distribution(main)}
    for key in aggregate_keys:
        aggregates[f"by_{key}"] = _group_distribution(main, key)
    aggregates["by_source"] = list(aggregates["by_source_id"])
    if agent2_rows is not None:
        aggregates["by_type"] = _group_distribution(main, "question_type")
        aggregates["by_question_type"] = list(aggregates["by_type"])
        for key in ("field", "subfield"):
            aggregates[f"by_{key}"] = _group_distribution(main, key)

    progress.sort(key=lambda row: str(row.get("source_id") or ""))
    legacy_exclusions.sort(key=lambda row: str(row.get("source_id") or ""))
    invalid_exclusions.sort(key=lambda row: str(row.get("source_id") or ""))
    source_status.sort(key=lambda row: str(row.get("source_id") or ""))
    return {
        "summary": {
            "status": (
                "complete"
                if complete_runs
                else "incomplete"
                if progress
                else "quality_hold"
                if invalid_exclusions
                else "unavailable"
            ),
            "run_spec_count": len(specs),
            "managed_complete_run_count": complete_runs,
            "managed_incomplete_run_count": len(progress),
            "legacy_excluded_run_count": len(legacy_exclusions),
            "invalid_managed_run_count": len(invalid_exclusions),
            "complete_candidate_count": len(complete_candidates),
            "main_count": len(main),
            "duplicate_count": len(duplicates),
        },
        "run_specs": [spec.to_dict() for spec in specs],
        "sources": source_status,
        "main": main,
        "duplicates": duplicates,
        "progress": progress,
        "legacy_exclusions": legacy_exclusions,
        "invalid_exclusions": invalid_exclusions,
        "join": join,
        "aggregates": aggregates,
    }


__all__ = [
    "CLASSES",
    "SCORE_FIELDS",
    "RunSpec",
    "SourceSpec",
    "analyze_agent3",
    "derive_overall_class",
]
