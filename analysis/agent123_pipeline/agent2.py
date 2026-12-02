"""Deterministic Agent2 dossier analysis at the Agent1 queue grain.

The module intentionally accepts an explicit source list.  It never discovers
``runs/`` files by glob, because an unfinished shard, a hand-off copy, and a
reviewed production artifact are not interchangeable analytical sources.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from aiproblem_founder.agent3.multisource import (
    SourceProvenance,
    canonicalize_rows,
)

from .common import (
    ALL_QUESTION_TYPES,
    AnalysisError,
    assert_source_unchanged,
    classify_question_type,
    entity_key,
    fingerprint_source,
    load_json,
    normalize_identity,
    resolve_path,
    safe_div,
)


EVIDENCE_FIELDS: tuple[str, ...] = (
    "problem_description",
    "search_space_evidence",
    "objective_function_evidence",
    "data_or_simulator_evidence",
    "existing_ai_attempts",
    "current_bottlenecks",
    "validation_path",
)

MISSING_FLAG_ALIASES: dict[str, str] = {
    "search_space": "search_space",
    "search_space_evidence": "search_space",
    "objective": "objective",
    "objective_function": "objective",
    "objective_function_evidence": "objective",
    "data": "data_or_simulator",
    "simulator": "data_or_simulator",
    "data_or_simulator": "data_or_simulator",
    "data_or_simulator_evidence": "data_or_simulator",
    "incumbent_bottleneck": "incumbent_bottleneck",
    "current_bottlenecks": "incumbent_bottleneck",
    "bottleneck": "incumbent_bottleneck",
}
MISSING_FLAGS: tuple[str, ...] = tuple(sorted(set(MISSING_FLAG_ALIASES.values())))

_BRACKET_RE = re.compile(r"\[([^\]]+)\]")
_CITATION_ID_RE = re.compile(r"(?<![A-Za-z0-9_.-])([A-Za-z]+\d+)(?![A-Za-z0-9_.-])")


@dataclass(frozen=True)
class SourceSpec:
    """One explicitly approved Agent2 dossier artifact."""

    source_id: str
    path: str
    source_type: str = "agent2_production"
    agent2_model: str = "unknown"
    run_id: str = ""
    artifact_status: str = "completed"
    audit_status: str = "not_required"
    review_path: str | None = None
    expected_sha256: str | None = None

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "SourceSpec":
        allowed = set(cls.__dataclass_fields__)
        unknown = sorted(set(value) - allowed)
        if unknown:
            raise AnalysisError(f"unknown Agent2 source fields: {', '.join(unknown)}")
        try:
            return cls(**dict(value))
        except TypeError as exc:
            raise AnalysisError(f"invalid Agent2 source specification: {exc}") from exc

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["path"] = str(value["path"])
        if value["review_path"] is not None:
            value["review_path"] = str(value["review_path"])
        return value


def _coerce_specs(sources: Sequence[SourceSpec | Mapping[str, Any]]) -> list[SourceSpec]:
    specs = [item if isinstance(item, SourceSpec) else SourceSpec.from_dict(item) for item in sources]
    if not specs:
        raise AnalysisError("Agent2 analysis requires at least one explicit source")
    source_ids = [spec.source_id for spec in specs]
    if any(not value.strip() for value in source_ids):
        raise AnalysisError("Agent2 source_id must be non-empty")
    duplicates = sorted(name for name, count in Counter(source_ids).items() if count > 1)
    if duplicates:
        raise AnalysisError(f"duplicate Agent2 source_id: {', '.join(duplicates)}")
    return specs


def _base_dir(input_path: str | Path) -> Path:
    path = Path(input_path)
    if not path.is_file():
        return path
    for candidate in (path.parent, *path.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return path.parent


def _first(row: Mapping[str, Any], names: Sequence[str]) -> Any:
    for name in names:
        value = row.get(name)
        if value is not None and str(value).strip():
            return value
    return ""


def _queue_index(agent1_queue_rows: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for position, source_row in enumerate(agent1_queue_rows, start=1):
        row = dict(source_row)
        domain = _first(row, ("domain", "cluster_domain", "run_subfield", "subfield"))
        question = _first(
            row,
            ("canonical_problem", "problem_name", "canonical_question", "question", "problem"),
        )
        declared_key = str(row.get("entity_key") or "")
        key = declared_key or entity_key(domain, question)
        if declared_key and domain and question and declared_key != entity_key(domain, question):
            raise AnalysisError(f"Agent1 queue entity_key mismatch at row {position}")
        if key in index:
            raise AnalysisError(f"duplicate Agent1 queue entity at row {position}: {key!r}")

        raw_type = _first(row, ("question_type", "semantic_type", "type"))
        if str(raw_type) in ALL_QUESTION_TYPES:
            question_type = str(raw_type)
            preserved_raw = row.get("question_type_raw")
            if preserved_raw is None:
                preserved_raw = row.get("type_raw")
            if preserved_raw is None:
                preserved_raw = raw_type
            question_type_raw = str(preserved_raw)
        else:
            question_type, question_type_raw = classify_question_type(raw_type)
        field = str(_first(row, ("field", "openalex_field", "primary_field"))).strip()
        subfield = str(
            _first(row, ("subfield", "openalex_subfield", "run_subfield", "domain", "cluster_domain"))
        ).strip()
        index[key] = {
            "entity_key": key,
            "domain": str(domain).strip(),
            "problem_name": str(question).strip(),
            "type": question_type,
            "type_raw": question_type_raw,
            "question_type": question_type,
            "question_type_raw": question_type_raw,
            "field": field,
            "subfield": subfield,
            "queue_source_question_types": list(row.get("queue_source_question_types") or []),
            "queue_source_type_conflict": bool(row.get("queue_source_type_conflict")),
            "agent1_queue_position": position,
            "agent1_row": row,
        }
    if not index:
        raise AnalysisError("Agent1 queue is empty")
    return index


def _actual_audit_status(spec: SourceSpec, source_path: Path, base: Path) -> str:
    if spec.audit_status != "sha_pass":
        return spec.audit_status
    if not spec.review_path:
        return "sha_review_missing"
    review_path = resolve_path(base, spec.review_path)
    if not review_path.is_file():
        return "sha_review_missing"
    review = load_json(review_path)
    if not isinstance(review, dict):
        return "invalid_review"
    if normalize_identity(review.get("verdict")) != "pass":
        return "review_not_pass"
    reviewed_sha = normalize_identity(
        review.get("raw_sha256") or review.get("current_raw_sha256")
    )
    actual_sha = fingerprint_source(spec.source_id, "agent2_dossiers", source_path).sha256
    return "sha_pass" if reviewed_sha == actual_sha else "sha_mismatch"


def _json_records(path: Path) -> tuple[list[tuple[int, dict[str, Any]]], list[tuple[int, str]]]:
    """Read JSONL or JSON without allowing a malformed record into canonical data."""

    records: list[tuple[int, dict[str, Any]]] = []
    errors: list[tuple[int, str]] = []
    if path.suffix.casefold() == ".jsonl":
        try:
            with path.open(encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    try:
                        value = json.loads(line)
                    except json.JSONDecodeError:
                        errors.append((line_number, "invalid_json"))
                        continue
                    if not isinstance(value, dict):
                        errors.append((line_number, "invalid_json_object"))
                        continue
                    records.append((line_number, value))
        except OSError as exc:
            raise AnalysisError(f"cannot read Agent2 source {path}: {exc}") from exc
        return records, errors

    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return records, [(1, "invalid_json")]
    if isinstance(value, dict) and isinstance(value.get("dossiers"), list):
        value = value["dossiers"]
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, list):
        return records, [(1, "invalid_json_collection")]
    for position, row in enumerate(value, start=1):
        if isinstance(row, dict):
            records.append((position, row))
        else:
            errors.append((position, "invalid_json_object"))
    return records, errors


def _raw_record(row: Mapping[str, Any], provenance: SourceProvenance) -> dict[str, Any]:
    value = dict(row)
    value["source_id"] = provenance.source_id
    value["source_type"] = provenance.source_type
    value["agent2_model"] = provenance.agent2_model
    value["agent2_run_id"] = provenance.run_id
    value["source_line_number"] = provenance.line_number
    try:
        value["entity_key"] = entity_key(row.get("domain"), row.get("problem_name"))
    except AnalysisError:
        value["entity_key"] = None
    return value


def _split_missing(values: Any) -> tuple[list[str], list[str]]:
    if not isinstance(values, list):
        return [], []
    flags: set[str] = set()
    notes: list[str] = []
    for value in values:
        text = str(value or "").strip()
        if not text:
            continue
        normalized = normalize_identity(text).replace("-", "_").replace(" ", "_")
        normalized = normalized.strip("._:;")
        flag = MISSING_FLAG_ALIASES.get(normalized)
        if flag:
            flags.add(flag)
        else:
            notes.append(text)
    return sorted(flags), notes


def _reference_metrics(row: Mapping[str, Any]) -> dict[str, Any]:
    references = row.get("references")
    references = references if isinstance(references, list) else []
    valid_source_ids: set[str] = set()
    valid_references = 0
    for reference in references:
        if not isinstance(reference, dict):
            continue
        title = str(reference.get("title") or "").strip()
        url = str(reference.get("url") or "").strip()
        if title and url.casefold().startswith(("http://", "https://")) and "example.org" not in url.casefold():
            valid_references += 1
            source_id = str(reference.get("source_id") or "").strip().upper()
            if source_id:
                valid_source_ids.add(source_id)

    cited: set[str] = set()
    for field in EVIDENCE_FIELDS:
        for bracket in _BRACKET_RE.findall(str(row.get(field) or "")):
            cited.update(match.upper() for match in _CITATION_ID_RE.findall(bracket))
    closed = cited & valid_source_ids
    return {
        "reference_count": len(references),
        "valid_reference_count": valid_references,
        "citation_count": len(cited),
        "closed_citation_count": len(closed),
        "citation_closure": safe_div(len(closed), len(cited)),
    }


def _trace_metrics(row: Mapping[str, Any]) -> dict[str, Any]:
    trace = row.get("search_trace")
    trace = trace if isinstance(trace, list) else []
    valid = [item for item in trace if isinstance(item, dict)]
    tools = Counter(str(item.get("tool") or "missing") for item in valid)
    criteria = Counter(str(item.get("criterion") or "missing") for item in valid)
    complete = sum(
        bool(str(item.get("query") or "").strip())
        and bool(str(item.get("tool") or "").strip())
        and bool(str(item.get("criterion") or "").strip())
        for item in valid
    )
    return {
        "search_trace_count": len(valid),
        "search_trace_complete_count": complete,
        "search_trace_tools": dict(sorted(tools.items())),
        "search_trace_criteria": dict(sorted(criteria.items())),
    }


def _enrich_canonical(row: Mapping[str, Any], queue: Mapping[str, Any]) -> dict[str, Any]:
    value = dict(row)
    provenance = row.get("_agent2_provenance") or {}
    value.update({
        "entity_key": queue["entity_key"],
        "type": queue["type"],
        "type_raw": queue["type_raw"],
        "question_type": queue["question_type"],
        "question_type_raw": queue["question_type_raw"],
        "field": queue["field"],
        "subfield": queue["subfield"],
        "queue_source_question_types": queue["queue_source_question_types"],
        "queue_source_type_conflict": queue["queue_source_type_conflict"],
        "source_id": str(provenance.get("source_id") or "unknown"),
        "source_type": str(provenance.get("source_type") or "unknown"),
        "agent2_model": str(provenance.get("agent2_model") or "unknown"),
        "agent2_run_id": str(provenance.get("run_id") or ""),
    })
    for field in EVIDENCE_FIELDS:
        value[f"{field}_nonempty"] = bool(str(row.get(field) or "").strip())
    value["evidence_nonempty_count"] = sum(value[f"{field}_nonempty"] for field in EVIDENCE_FIELDS)
    value["evidence_nonempty_rate"] = safe_div(value["evidence_nonempty_count"], len(EVIDENCE_FIELDS))
    value["existing_ai_attempts_status"] = (
        "present"
        if value["existing_ai_attempts_nonempty"]
        else "not_collected_by_pipeline_version"
    )
    missing_flags, missing_notes = _split_missing(row.get("missing_evidence"))
    value["missing_flags"] = missing_flags
    value["missing_notes"] = missing_notes
    value["missing_note_count"] = len(missing_notes)
    value.update(_reference_metrics(row))
    value.update(_trace_metrics(row))
    return value


def _aggregate(rows: Sequence[Mapping[str, Any]], key: str) -> list[dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(key) or "missing")].append(row)
    output: list[dict[str, Any]] = []
    for name, group in sorted(grouped.items()):
        count = len(group)
        aggregate: dict[str, Any] = {key: name, "count": count}
        for field in EVIDENCE_FIELDS:
            filled = sum(bool(row.get(f"{field}_nonempty")) for row in group)
            aggregate[f"{field}_nonempty_count"] = filled
            aggregate[f"{field}_nonempty_rate"] = safe_div(filled, count)
        for metric in ("reference_count", "valid_reference_count", "search_trace_count"):
            total = sum(int(row.get(metric) or 0) for row in group)
            aggregate[f"{metric}_sum"] = total
            aggregate[f"{metric}_mean"] = safe_div(total, count)
        cited_rows = [row for row in group if int(row.get("citation_count") or 0) > 0]
        closures = [float(row["citation_closure"]) for row in cited_rows if row.get("citation_closure") is not None]
        aggregate["rows_with_citations"] = len(cited_rows)
        aggregate["citation_closure_mean"] = safe_div(sum(closures), len(closures))
        aggregate["rows_with_missing_notes"] = sum(bool(row.get("missing_notes")) for row in group)
        flag_counts = Counter(flag for row in group for flag in row.get("missing_flags", []))
        aggregate["missing_flag_counts"] = dict(sorted(flag_counts.items()))
        for flag in MISSING_FLAGS:
            aggregate[f"missing_{flag}_count"] = flag_counts.get(flag, 0)
        tools = Counter()
        criteria = Counter()
        for row in group:
            tools.update(row.get("search_trace_tools") or {})
            criteria.update(row.get("search_trace_criteria") or {})
        aggregate["search_trace_tools"] = dict(sorted(tools.items()))
        aggregate["search_trace_criteria"] = dict(sorted(criteria.items()))
        output.append(aggregate)
    return output


def analyze_agent2(
    input_path: str | Path,
    sources: Sequence[SourceSpec | Mapping[str, Any]],
    agent1_queue_rows: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """Analyze explicit Agent2 sources and reconcile them to the Agent1 queue.

    ``input_path`` only establishes the project/base directory for relative
    source and review paths.  ``agent1_queue_rows`` is the one explicit queue
    truth; this function does not independently reload or reinterpret that
    queue.  Every canonical dossier must join the Agent1 queue at the
    ``domain + normalized problem`` grain; an orphan causes a fail-closed
    :class:`AnalysisError` instead of being silently assigned to an unknown
    bucket.
    """

    base = _base_dir(input_path)
    specs = _coerce_specs(sources)
    queue = _queue_index(agent1_queue_rows)
    entries: list[tuple[dict[str, Any], SourceProvenance]] = []
    raw: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    source_counts: dict[str, dict[str, int]] = {}

    for spec in specs:
        source_path = resolve_path(base, spec.path)
        before = fingerprint_source(spec.source_id, "agent2_dossiers", source_path)
        if spec.expected_sha256 and before.sha256 != spec.expected_sha256.casefold():
            raise AnalysisError(f"Agent2 source SHA-256 mismatch: {spec.source_id}")
        audit_status = _actual_audit_status(spec, source_path, base)
        records, parse_errors = _json_records(source_path)
        counts = {
            "raw": len(records) + len(parse_errors),
            "parsed": len(records),
            "parse_exclusions": len(parse_errors),
            "canonical": 0,
            "duplicate": 0,
            "exclusion": 0,
        }
        source_counts[spec.source_id] = counts

        # A partial Agent2 *run* still contains individually completed dossier
        # records.  Preserve that lifecycle status in source_specs, but pass
        # completed row artifacts to the production canonicalizer.  Other
        # statuses remain fail-closed exclusions.
        row_artifact_status = (
            "completed" if spec.artifact_status in {"completed", "partial"} else spec.artifact_status
        )
        for line_number, reason in parse_errors:
            provenance = SourceProvenance(
                source_id=spec.source_id,
                source_type=spec.source_type,
                agent2_model=spec.agent2_model,
                run_id=spec.run_id,
                path=str(source_path.resolve()),
                line_number=line_number,
                file_sha256=before.sha256,
                audit_status=audit_status,
                artifact_status=row_artifact_status,
            )
            exclusions.append({
                "reason": audit_status if spec.audit_status == "sha_pass" and audit_status != "sha_pass" else reason,
                "provenance": asdict(provenance),
                "problem_name": "",
            })

        for line_number, row in records:
            provenance = SourceProvenance(
                source_id=spec.source_id,
                source_type=spec.source_type,
                agent2_model=spec.agent2_model,
                run_id=spec.run_id,
                path=str(source_path.resolve()),
                line_number=line_number,
                file_sha256=before.sha256,
                audit_status=audit_status,
                artifact_status=row_artifact_status,
            )
            raw.append(_raw_record(row, provenance))
            if spec.audit_status == "sha_pass" and audit_status != "sha_pass":
                exclusions.append({
                    "reason": audit_status,
                    "provenance": asdict(provenance),
                    "problem_name": str(row.get("problem_name") or ""),
                })
            else:
                entries.append((row, provenance))
        assert_source_unchanged(before)

    canonicalized = canonicalize_rows(entries)
    exclusions.extend(canonicalized.exclusions)
    joined: list[dict[str, Any]] = []
    canonical_keys: set[str] = set()
    item_to_key: dict[str, str] = {}
    orphaned: list[str] = []
    for row in canonicalized.canonical_rows:
        key = entity_key(row.get("domain"), row.get("problem_name"))
        metadata = queue.get(key)
        if metadata is None:
            orphaned.append(key)
            continue
        enriched = _enrich_canonical(row, metadata)
        enriched["source_artifact_status"] = next(
            spec.artifact_status for spec in specs if spec.source_id == enriched["source_id"]
        )
        joined.append(enriched)
        canonical_keys.add(key)
        item_to_key[str(enriched["item_id"])] = key
        source_counts[enriched["source_id"]]["canonical"] += 1
    if orphaned:
        sample = ", ".join(repr(value) for value in orphaned[:3])
        raise AnalysisError(
            f"Agent2-to-Agent1 join is not 100%: {len(orphaned)} orphan canonical rows; sample={sample}"
        )

    duplicates: list[dict[str, Any]] = []
    for duplicate in canonicalized.duplicates:
        value = dict(duplicate)
        value["entity_key"] = item_to_key.get(str(value.get("item_id") or ""))
        duplicates.append(value)
        duplicate_source = str((value.get("excluded_duplicate") or {}).get("source_id") or "")
        if duplicate_source in source_counts:
            source_counts[duplicate_source]["duplicate"] += 1
    pending = [
        {
            **{key: value for key, value in metadata.items() if key != "agent1_row"},
            "status": "pending_agent2",
        }
        for key, metadata in sorted(queue.items())
        if key not in canonical_keys
    ]
    exclusions.sort(
        key=lambda row: (
            str((row.get("provenance") or {}).get("source_id") or ""),
            int((row.get("provenance") or {}).get("line_number") or 0),
            str(row.get("reason") or ""),
        )
    )
    for exclusion in exclusions:
        exclusion_source = str((exclusion.get("provenance") or {}).get("source_id") or "")
        if exclusion_source in source_counts:
            source_counts[exclusion_source]["exclusion"] += 1
    joined.sort(key=lambda row: str(row.get("item_id") or ""))
    raw.sort(key=lambda row: (str(row.get("source_id") or ""), int(row.get("source_line_number") or 0)))

    queue_count = len(queue)
    input_count = queue_count
    canonical_count = len(joined)
    return {
        "summary": {
            "queue_count": queue_count,
            "input_count": input_count,
            "raw_count": sum(item["raw"] for item in source_counts.values()),
            "parsed_raw_count": len(raw),
            "canonical_count": canonical_count,
            "completed_count": canonical_count,
            "duplicate_count": len(duplicates),
            "exclusion_count": len(exclusions),
            "pending_count": len(pending),
            "agent2_to_agent1_joined": canonical_count,
            "agent2_to_agent1_orphans": 0,
            "agent2_to_agent1_join_coverage": 1.0 if canonical_count else None,
            "agent1_type_join_coverage": 1.0 if canonical_count else None,
            "agent1_field_join_coverage": 1.0 if canonical_count else None,
            "agent1_subfield_join_coverage": 1.0 if canonical_count else None,
            "agent1_field_value_missing_count": sum(not row.get("field") for row in joined),
            "agent1_subfield_value_missing_count": sum(not row.get("subfield") for row in joined),
            "input_to_agent1_joined": input_count,
            "input_to_agent1_orphans": 0,
            "input_to_agent1_join_coverage": 1.0,
            "queue_coverage": safe_div(canonical_count, queue_count),
        },
        "source_specs": [spec.to_dict() for spec in specs],
        "source_counts": source_counts,
        "raw": raw,
        "canonical": joined,
        "duplicates": duplicates,
        "exclusions": exclusions,
        "pending": pending,
        "aggregates": {
            "by_type": _aggregate(joined, "question_type"),
            "by_field": _aggregate(joined, "field"),
            "by_subfield": _aggregate(joined, "subfield"),
            "by_source": _aggregate(joined, "source_id"),
        },
    }


__all__ = [
    "EVIDENCE_FIELDS",
    "MISSING_FLAGS",
    "SourceSpec",
    "analyze_agent2",
]
