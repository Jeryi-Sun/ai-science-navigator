"""Build an immutable, auditable Agent3 + Solved input bundle for Gap runs.

The preparation command is deliberately read-only with respect to its sources.
It validates everything before creating a sibling staging directory, validates
the staged manifests through the normal Gap input seam, and publishes exactly
once by renaming the staging directory into place.
"""
from __future__ import annotations

import hashlib
import ctypes
import errno
import json
import os
import shutil
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from ..agent3.managed import _ranked_row
from ..agent3.ranker import rank_problems
from ..shared.models import EvidenceDossier, JudgeResult
from .inputs import file_sha256, freeze_input, join_inputs
from .inputs import validate_solved_record
from .routing import is_enabling_gap, route_record


PREPARATION_SCHEMA_VERSION = "gap-frozen-input-bundle-v1"
EXPECTATIONS_SCHEMA_VERSION = "gap-prepare-production-expectations-v1"
SAMPLING_SCHEMA_VERSION = "gap-smoke-sampling-v2-risk-context-and-posthoc-controls"


@dataclass(frozen=True)
class PrepareInputsOptions:
    agent3_assessments: tuple[str, ...]
    agent3_sha256: tuple[str, ...]
    solved_manifest: str
    expected_count: int
    smoke_size: int
    output_dir: str
    solved_sha256: str | None = None
    expectations_json: str | None = None
    agent3_reference_ranked: str | None = None
    agent3_reference_sha256: str | None = None


@dataclass(frozen=True)
class PrepareInputsResult:
    status: str
    output_dir: str
    record_count: int
    smoke_count: int
    bundle_manifest: str


@dataclass(frozen=True)
class _Agent3Source:
    path: Path
    sha256: str
    manifest_path: Path
    manifest_sha256: str
    run_id: str
    status: str
    requested_model: str
    prompt_version: str
    rubric_version: str
    canonical_path: Path
    canonical_sha256: str
    assessment_ids: frozenset[str]
    canonical_ids: frozenset[str]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _rename_noreplace(source: Path, target: Path) -> None:
    """Atomically publish a directory without ever replacing an existing target.

    Production runs are Linux-only and use renameat2(RENAME_NOREPLACE).  The
    conservative fallback retains the explicit existence check for platforms
    whose C library does not expose renameat2.
    """
    try:
        renameat2 = ctypes.CDLL(None, use_errno=True).renameat2
    except AttributeError:
        if target.exists():
            raise FileExistsError(f"refusing to overwrite existing output directory: {target}")
        os.rename(source, target)
        return
    renameat2.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    renameat2.restype = ctypes.c_int
    result = renameat2(
        -100,
        os.fsencode(source),
        -100,
        os.fsencode(target),
        1,
    )
    if result == 0:
        return
    error_number = ctypes.get_errno()
    if error_number == errno.EEXIST:
        raise FileExistsError(f"refusing to overwrite existing output directory: {target}")
    if error_number in {errno.ENOSYS, errno.EINVAL}:
        if target.exists():
            raise FileExistsError(f"refusing to overwrite existing output directory: {target}")
        os.rename(source, target)
        return
    raise OSError(error_number, os.strerror(error_number), str(target))


def _load_json_object(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} is invalid JSON: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain a JSON object: {path}")
    return value


def _read_jsonl(path: Path, label: str) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{label} has invalid JSON at {path}:{line_number}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{label} row is not an object at {path}:{line_number}")
            rows.append(value)
    return rows


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _required_text(mapping: dict[str, Any], key: str, label: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} lacks {key}")
    return value.strip()


def _resolve_relative(path_value: str, parent: Path) -> Path:
    path = Path(path_value)
    return path.resolve() if path.is_absolute() else (parent / path).resolve()


def _unique_ids(rows: Iterable[dict[str, Any]], label: str) -> frozenset[str]:
    result: set[str] = set()
    for index, row in enumerate(rows, start=1):
        item_id = _required_text(row, "item_id", f"{label} row {index}")
        if item_id in result:
            raise ValueError(f"duplicate {label} item_id: {item_id}")
        result.add(item_id)
    return frozenset(result)


def _load_agent3_sources(
    paths: tuple[str, ...],
    expected_hashes: tuple[str, ...],
) -> tuple[list[dict[str, Any]], list[_Agent3Source], list[dict[str, Any]]]:
    if not paths:
        raise ValueError("at least one --agent3-assessments source is required")
    if len(paths) != len(expected_hashes):
        raise ValueError("--agent3-assessments and --agent3-sha256 counts must match")

    assessments: list[dict[str, Any]] = []
    sources: list[_Agent3Source] = []
    record_sources: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    common_contract: tuple[str, str, str] | None = None

    for source_index, (raw_path, expected_sha) in enumerate(zip(paths, expected_hashes), start=1):
        path = Path(raw_path).resolve()
        actual_sha = file_sha256(path)
        if actual_sha != expected_sha:
            raise ValueError(f"Agent3 source SHA-256 mismatch: {path}")
        manifest_path = path.parent / "run_manifest.json"
        manifest = _load_json_object(manifest_path, "Agent3 run manifest")
        status = _required_text(manifest, "status", "Agent3 run manifest")
        if status not in {"complete", "incomplete"}:
            raise ValueError(f"unsupported Agent3 source status {status!r}: {manifest_path}")
        run_id = _required_text(manifest, "run_id", "Agent3 run manifest")
        contract = manifest.get("contract")
        if not isinstance(contract, dict):
            raise ValueError(f"Agent3 source lacks contract: {manifest_path}")
        requested_model = _required_text(contract, "requested_model", "Agent3 source contract")
        prompt_version = _required_text(contract, "prompt_version", "Agent3 source contract")
        rubric_version = _required_text(contract, "rubric_version", "Agent3 source contract")
        source_contract = (requested_model, prompt_version, rubric_version)
        if common_contract is None:
            common_contract = source_contract
        elif source_contract != common_contract:
            raise ValueError("Agent3 sources have incompatible model/prompt/rubric contracts")

        input_contract = contract.get("input")
        if not isinstance(input_contract, dict):
            raise ValueError(f"Agent3 source lacks input contract: {manifest_path}")
        canonical_path = _resolve_relative(
            _required_text(input_contract, "canonical_path", "Agent3 input contract"),
            manifest_path.parent,
        )
        canonical_sha = file_sha256(canonical_path)
        if canonical_sha != _required_text(
            input_contract, "canonical_sha256", "Agent3 input contract"
        ):
            raise ValueError(f"Agent3 canonical input SHA-256 mismatch: {canonical_path}")
        canonical_rows = _read_jsonl(canonical_path, "Agent3 canonical input")
        canonical_ids = _unique_ids(canonical_rows, "Agent3 canonical input")
        dossier_fields = {field.name for field in fields(EvidenceDossier)}
        canonical_by_id = {
            _required_text(row, "item_id", "Agent3 canonical input"): EvidenceDossier(
                **{key: value for key, value in row.items() if key in dossier_fields}
            )
            for row in canonical_rows
        }
        canonical_raw_by_id = {
            _required_text(row, "item_id", "Agent3 canonical input"): row
            for row in canonical_rows
        }
        if input_contract.get("count") != len(canonical_rows):
            raise ValueError(f"Agent3 canonical input count mismatch: {canonical_path}")

        source_rows = _read_jsonl(path, "Agent3 assessments")
        source_ids = _unique_ids(source_rows, "Agent3 assessment")
        extra_ids = source_ids - canonical_ids
        if extra_ids:
            raise ValueError(
                f"Agent3 assessments contain non-canonical item_ids: {sorted(extra_ids)}"
            )
        if manifest.get("completed") != len(source_rows):
            raise ValueError(f"Agent3 completed count mismatch: {manifest_path}")
        if manifest.get("total") != len(canonical_rows):
            raise ValueError(f"Agent3 total count mismatch: {manifest_path}")
        missing_ids = canonical_ids - source_ids
        if int(manifest.get("unresolved_failures", -1)) != len(missing_ids):
            raise ValueError(f"Agent3 unresolved failure count mismatch: {manifest_path}")
        if status == "complete" and missing_ids:
            raise ValueError(f"complete Agent3 source has missing assessments: {manifest_path}")

        for line_number, row in enumerate(source_rows, start=1):
            item_id = _required_text(row, "item_id", "Agent3 assessment")
            if item_id in seen_ids:
                raise ValueError(f"duplicate Agent3 item_id: {item_id}")
            seen_ids.add(item_id)
            if row.get("run_id") != run_id:
                raise ValueError(f"Agent3 assessment run_id mismatch: {item_id}")
            if row.get("prompt_version") != prompt_version:
                raise ValueError(f"Agent3 assessment prompt contract mismatch: {item_id}")
            if row.get("rubric_version") != rubric_version:
                raise ValueError(f"Agent3 assessment rubric contract mismatch: {item_id}")
            request = row.get("request")
            if not isinstance(request, dict):
                raise ValueError(f"Agent3 assessment lacks request metadata: {item_id}")
            if request.get("requested_model") != requested_model:
                raise ValueError(f"Agent3 assessment requested model mismatch: {item_id}")
            if request.get("returned_model") != requested_model:
                raise ValueError(f"Agent3 assessment returned model mismatch: {item_id}")
            dossier_raw = row.get("dossier")
            judge_raw = row.get("judge")
            if not isinstance(dossier_raw, dict) or not isinstance(judge_raw, dict):
                raise ValueError(f"Agent3 assessment lacks dossier/judge: {item_id}")
            dossier = EvidenceDossier(**dossier_raw)
            JudgeResult(**judge_raw)
            if dossier.item_id != item_id:
                raise ValueError(f"Agent3 assessment/dossier item_id mismatch: {item_id}")
            if asdict(dossier) != asdict(canonical_by_id[item_id]):
                raise ValueError(
                    f"Agent3 assessment dossier differs from canonical input: {item_id}"
                )
            canonical_raw = canonical_raw_by_id[item_id]
            canonical_provenance = canonical_raw.get("_agent2_provenance")
            if (
                canonical_provenance is not None
                and row.get("provenance") != canonical_provenance
            ):
                raise ValueError(
                    f"Agent3 assessment provenance differs from canonical input: {item_id}"
                )
            canonical_content_sha = canonical_raw.get("_agent2_content_sha256")
            if (
                canonical_content_sha is not None
                and row.get("input_content_sha256") != canonical_content_sha
            ):
                raise ValueError(
                    f"Agent3 assessment content SHA differs from canonical input: {item_id}"
                )
            assessments.append(row)
            record_sources.append({
                "item_id": item_id,
                "source_index": source_index,
                "source_run_id": run_id,
                "source_status": status,
                "assessment_path": str(path),
                "assessment_sha256": actual_sha,
                "assessment_line_number": line_number,
                "requested_model": requested_model,
                "returned_model": requested_model,
                "prompt_version": prompt_version,
                "rubric_version": rubric_version,
            })

        sources.append(_Agent3Source(
            path=path,
            sha256=actual_sha,
            manifest_path=manifest_path.resolve(),
            manifest_sha256=file_sha256(manifest_path),
            run_id=run_id,
            status=status,
            requested_model=requested_model,
            prompt_version=prompt_version,
            rubric_version=rubric_version,
            canonical_path=canonical_path,
            canonical_sha256=canonical_sha,
            assessment_ids=source_ids,
            canonical_ids=canonical_ids,
        ))
    return assessments, sources, record_sources


def _recovery_audit(sources: list[_Agent3Source]) -> dict[str, Any]:
    recoveries: list[dict[str, str]] = []
    unrecovered: list[str] = []
    for index, source in enumerate(sources):
        missing_ids = sorted(source.canonical_ids - source.assessment_ids)
        later_sources = sources[index + 1:]
        for item_id in missing_ids:
            recovered_by = next(
                (candidate for candidate in later_sources if item_id in candidate.assessment_ids),
                None,
            )
            if recovered_by is None:
                unrecovered.append(item_id)
            else:
                recoveries.append({
                    "item_id": item_id,
                    "incomplete_run_id": source.run_id,
                    "recovery_run_id": recovered_by.run_id,
                })
    if unrecovered:
        raise ValueError(f"Agent3 recovery has unrecovered item_ids: {sorted(unrecovered)}")
    recovered_ids = sorted(item["item_id"] for item in recoveries)
    return {
        "schema_version": PREPARATION_SCHEMA_VERSION,
        "status": "complete",
        "recovered_item_ids": recovered_ids,
        "unrecovered_item_ids": [],
        "recoveries": sorted(recoveries, key=lambda item: item["item_id"]),
        "sources": [
            {
                "run_id": source.run_id,
                "source_status": source.status,
                "canonical_count": len(source.canonical_ids),
                "successful_count": len(source.assessment_ids),
                "unresolved_count": len(source.canonical_ids - source.assessment_ids),
            }
            for source in sources
        ],
    }


def _flatten_assessments(
    assessments: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    pairs: list[tuple[EvidenceDossier, JudgeResult]] = []
    for assessment in assessments:
        dossier = EvidenceDossier(**assessment["dossier"])
        judge = JudgeResult(**assessment["judge"])
        by_id[dossier.item_id] = assessment
        pairs.append((dossier, judge))
    return [
        _ranked_row(
            rank=rank,
            assessment=by_id[dossier.item_id],
            dossier=dossier,
            judge=judge,
        )
        for rank, dossier, judge in rank_problems(pairs)
    ]


def _resolve_solved_manifest(
    manifest_path: Path,
    explicit_sha: str | None,
) -> tuple[list[dict[str, Any]], Path, str, dict[str, Any]]:
    manifest = _load_json_object(manifest_path, "Solved merge manifest")
    if manifest.get("status") != "complete":
        raise ValueError(f"Solved input manifest is not complete: {manifest_path}")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict):
        raise ValueError("Solved merge manifest lacks outputs")
    output = outputs.get("solved_assessments.jsonl")
    if not isinstance(output, dict):
        raise ValueError("Solved merge manifest lacks solved_assessments.jsonl")
    raw_path = output.get("path") or "solved_assessments.jsonl"
    if not isinstance(raw_path, str):
        raise ValueError("Solved assessment output path is invalid")
    assessments_path = _resolve_relative(raw_path, manifest_path.parent)
    actual_sha = file_sha256(assessments_path)
    declared_sha = _required_text(output, "sha256", "Solved assessment output")
    if actual_sha != declared_sha:
        raise ValueError("Solved assessment SHA-256 does not match its manifest")
    if explicit_sha and actual_sha != explicit_sha:
        raise ValueError("Solved assessment SHA-256 does not match the frozen expectation")
    rows = _read_jsonl(assessments_path, "Solved assessments")
    _unique_ids(rows, "Solved assessment")
    for index, row in enumerate(rows, start=1):
        try:
            validate_solved_record(row)
        except ValueError as exc:
            raise ValueError(f"invalid Solved assessment row {index}: {exc}") from exc
    if output.get("rows") != len(rows):
        raise ValueError("Solved assessment output count does not match its manifest")
    validation = manifest.get("validation")
    if not isinstance(validation, dict):
        raise ValueError("Solved merge manifest lacks validation")
    if validation.get("assessment_rows") != len(rows):
        raise ValueError("Solved validation count mismatch")
    if validation.get("unique_item_ids") != len(rows):
        raise ValueError("Solved unique item count mismatch")
    if int(validation.get("unresolved_failures", -1)) != 0:
        raise ValueError("Solved merge has unresolved failures")
    return rows, assessments_path, actual_sha, manifest


def _compare_identity(
    ranked_rows: list[dict[str, Any]],
    solved_rows: list[dict[str, Any]],
) -> tuple[list[Any], dict[str, Any]]:
    joined, audit = join_inputs(tuple(ranked_rows), tuple(solved_rows))
    if audit["match_counts"] != {
        "item_id": len(ranked_rows),
        "exact_fallback": 0,
        "unmatched": 0,
    }:
        raise ValueError(f"Gap input join is not a complete item_id join: {audit['match_counts']}")
    if audit["unmatched_solved"]:
        raise ValueError("Gap input join contains Solved-only records")
    for row in joined:
        assert row.solved is not None
        checks = (
            ("problem", row.agent3.get("problem_name"), row.solved.get("canonical_problem")),
            ("domain", row.agent3.get("domain"), row.solved.get("domain")),
            ("topic", row.agent3.get("topic_id"), row.solved.get("topic_id")),
        )
        for label, agent3_value, solved_value in checks:
            if str(agent3_value or "").strip() != str(solved_value or "").strip():
                raise ValueError(
                    f"Agent3/Solved identity {label} conflict for {row.agent3.get('item_id')}"
                )
    return joined, audit


def _distribution(values: Iterable[Any]) -> dict[str, int]:
    return dict(sorted(Counter(str(value) for value in values).items()))


def _validation_summary(joined: list[Any], audit: dict[str, Any]) -> dict[str, Any]:
    decisions = [route_record(row.agent3, row.solved) for row in joined]
    return {
        "join": audit,
        "agent3_class_distribution": _distribution(
            row.agent3["overall_class"] for row in joined
        ),
        "solved_level_distribution": _distribution(
            row.solved["solved_level"] for row in joined if row.solved is not None
        ),
        "intervention_stage_distribution": _distribution(
            decision.intervention_stage for decision in decisions
        ),
        "enabling_gap_count": sum(
            1
            for row, decision in zip(joined, decisions)
            if is_enabling_gap(decision, row.solved)
        ),
    }


def _join_counts(audit: dict[str, Any]) -> dict[str, int]:
    return {
        "agent3_count": int(audit["agent3_count"]),
        "solved_count": int(audit["solved_count"]),
        "joined_count": int(audit["joined_count"]),
        "item_id": int(audit["match_counts"]["item_id"]),
        "exact_fallback": int(audit["match_counts"]["exact_fallback"]),
        "unmatched_agent3": int(audit["match_counts"]["unmatched"]),
        "unmatched_solved": len(audit["unmatched_solved"]),
    }


def _load_expectations(path: str | None) -> tuple[dict[str, Any], Path | None, str | None]:
    if not path:
        return {}, None, None
    resolved = Path(path).resolve()
    value = _load_json_object(resolved, "Gap preparation expectations")
    if value.get("schema_version") != EXPECTATIONS_SCHEMA_VERSION:
        raise ValueError("Gap preparation expectations schema_version mismatch")
    return value, resolved, file_sha256(resolved)


def _expect_equal(actual: Any, expected: Any, label: str) -> None:
    if actual != expected:
        raise ValueError(f"production expectation mismatch for {label}: {actual!r} != {expected!r}")


def _validate_expectations(
    expectations: dict[str, Any],
    *,
    expected_count: int,
    sources: list[_Agent3Source],
    solved_manifest_path: Path,
    solved_manifest_sha256: str,
    solved_assessments_path: Path,
    solved_sha256: str,
    solved_manifest: dict[str, Any],
    solved_count: int,
    source_contract: tuple[str, str, str],
    recovery_audit: dict[str, Any],
    validation: dict[str, Any],
) -> None:
    if not expectations:
        return
    allowed_keys = {
        "schema_version",
        "profile",
        "bundle_id",
        "record_count",
        "agent3_contract",
        "agent3_sources",
        "agent3_source_sha256",
        "agent3_source_counts",
        "agent3_source_statuses",
        "agent3_reference_ranked_sha256",
        "agent3_reference_ranked_path",
        "agent3_reference_ranked_count",
        "agent3_reference_source_run_ids",
        "solved_assessments_sha256",
        "solved_source",
        "solved_returned_models",
        "recovered_item_ids",
        "agent3_class_distribution",
        "solved_level_distribution",
        "intervention_stage_distribution",
        "enabling_gap_count",
        "join_counts",
        "smoke_coverage",
    }
    unknown = sorted(set(expectations) - allowed_keys)
    if unknown:
        raise ValueError(f"unknown production expectation fields: {unknown}")
    profile = expectations.get("profile")
    if profile not in {None, "production"}:
        raise ValueError(f"unsupported Gap preparation profile: {profile!r}")
    if profile == "production":
        required = allowed_keys - {"schema_version", "profile"}
        missing = sorted(required - set(expectations))
        if missing:
            raise ValueError(f"production expectation profile lacks required fields: {missing}")
    if "record_count" in expectations:
        _expect_equal(expected_count, expectations["record_count"], "record_count")
    if "agent3_source_sha256" in expectations:
        _expect_equal(
            [source.sha256 for source in sources],
            expectations["agent3_source_sha256"],
            "Agent3 source SHA",
        )
    if "agent3_sources" in expectations:
        _expect_equal(
            [_source_identity(source) for source in sources],
            expectations["agent3_sources"],
            "Agent3 source identities",
        )
    if "agent3_source_counts" in expectations:
        _expect_equal(
            [len(source.assessment_ids) for source in sources],
            expectations["agent3_source_counts"],
            "Agent3 source counts",
        )
    if "agent3_source_statuses" in expectations:
        _expect_equal(
            [source.status for source in sources],
            expectations["agent3_source_statuses"],
            "Agent3 source statuses",
        )
    if "solved_assessments_sha256" in expectations:
        _expect_equal(
            solved_sha256,
            expectations["solved_assessments_sha256"],
            "Solved assessment SHA",
        )
    if "solved_source" in expectations:
        _expect_equal(
            {
                "manifest_path": str(solved_manifest_path),
                "manifest_sha256": solved_manifest_sha256,
                "assessments_path": str(solved_assessments_path),
                "assessments_sha256": solved_sha256,
                "record_count": solved_count,
            },
            expectations["solved_source"],
            "Solved source identity",
        )
    if "agent3_contract" in expectations:
        contract = expectations["agent3_contract"]
        if not isinstance(contract, dict):
            raise ValueError("production expectation agent3_contract must be an object")
        actual_contract = {
            "requested_model": source_contract[0],
            "returned_model": source_contract[0],
            "prompt_version": source_contract[1],
            "rubric_version": source_contract[2],
        }
        _expect_equal(actual_contract, contract, "Agent3 contract")
    if "recovered_item_ids" in expectations:
        _expect_equal(
            recovery_audit["recovered_item_ids"],
            expectations["recovered_item_ids"],
            "recovered item IDs",
        )
    if "solved_returned_models" in expectations:
        returned_models = solved_manifest.get("validation", {}).get("returned_models")
        _expect_equal(
            returned_models,
            expectations["solved_returned_models"],
            "Solved returned models",
        )
    for key in (
        "agent3_class_distribution",
        "solved_level_distribution",
        "intervention_stage_distribution",
        "enabling_gap_count",
    ):
        if key in expectations:
            _expect_equal(validation[key], expectations[key], key)
    if "join_counts" in expectations:
        _expect_equal(_join_counts(validation["join"]), expectations["join_counts"], "join counts")


def _compare_reference_ranked(
    ranked_by_id: dict[str, dict[str, Any]],
    reference_path: str | None,
    expected_sha: str | None,
    expected_count: int | None = None,
    expected_item_ids: set[str] | None = None,
) -> dict[str, Any] | None:
    if not reference_path:
        if expected_sha:
            raise ValueError("reference-ranked SHA expectation requires --agent3-reference-ranked")
        return None
    path = Path(reference_path).resolve()
    actual_sha = file_sha256(path)
    if expected_sha and actual_sha != expected_sha:
        raise ValueError("Agent3 reference-ranked SHA-256 mismatch")
    seen: set[str] = set()
    for reference in _read_jsonl(path, "Agent3 reference ranked"):
        item_id = _required_text(reference, "item_id", "Agent3 reference ranked row")
        if item_id in seen:
            raise ValueError(f"duplicate Agent3 reference ranked item_id: {item_id}")
        seen.add(item_id)
        flattened = ranked_by_id.get(item_id)
        if flattened is None:
            raise ValueError(f"Agent3 reference ranked item is absent after flatten: {item_id}")
        flattened_without_rank = {key: value for key, value in flattened.items() if key != "rank"}
        reference_without_rank = {key: value for key, value in reference.items() if key != "rank"}
        if flattened_without_rank != reference_without_rank:
            raise ValueError(f"Agent3 reference ranked flatten mismatch: {item_id}")
    if expected_count is not None and len(seen) != expected_count:
        raise ValueError(
            f"Agent3 reference ranked count mismatch: {len(seen)} != {expected_count}"
        )
    if expected_item_ids is not None and seen != expected_item_ids:
        missing = sorted(expected_item_ids - seen)
        extra = sorted(seen - expected_item_ids)
        raise ValueError(
            "Agent3 reference ranked item universe mismatch: "
            f"missing={missing[:10]}, extra={extra[:10]}"
        )
    return {
        "path": str(path),
        "sha256": actual_sha,
        "record_count": len(seen),
        "comparison": "all fields equal except global rank",
    }


def _stable_key(seed: str, item_id: str) -> tuple[str, str]:
    return hashlib.sha256(f"{seed}\0{item_id}".encode()).hexdigest(), item_id


def _smoke_candidates(
    joined: list[Any],
    record_source_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for row in joined:
        decision = route_record(row.agent3, row.solved)
        item_id = str(row.agent3["item_id"])
        candidates.append({
            "item_id": item_id,
            "intervention_stage": decision.intervention_stage,
            "source_run_id": record_source_by_id[item_id]["source_run_id"],
            "solved_level": int(row.solved["solved_level"]),
            "risk_context_topic": (
                "risk_context_topic"
                if decision.risk_context_indicators
                else "no_risk_context_topic"
            ),
            "domain": str(row.agent3.get("domain") or ""),
            "agent3": row.agent3,
            "solved": row.solved,
        })
    return candidates


def _coverage_requirements(
    coverage: dict[str, Any],
    candidates: list[dict[str, Any]],
) -> tuple[dict[str, list[Any]], str]:
    seed = str(coverage.get("selection_seed") or "20260829")
    required: dict[str, list[Any]] = {}
    for key in (
        "intervention_stages",
        "source_run_ids",
        "solved_levels",
        "risk_context_topics",
        "domains",
    ):
        value = coverage.get(key)
        if value is not None:
            if not isinstance(value, list) or not value:
                raise ValueError(f"smoke coverage {key} must be a non-empty array")
            required[key] = list(value)
    legacy_risk_buckets = coverage.get("risk_buckets")
    if legacy_risk_buckets is not None:
        if "risk_context_topics" in required:
            raise ValueError(
                "smoke coverage cannot specify both risk_buckets and risk_context_topics"
            )
        if not isinstance(legacy_risk_buckets, list) or not legacy_risk_buckets:
            raise ValueError("smoke coverage risk_buckets must be a non-empty array")
        compatibility = {
            "controlled_risk": "risk_context_topic",
            "no_controlled_risk": "no_risk_context_topic",
        }
        try:
            required["risk_context_topics"] = [
                compatibility[str(value)] for value in legacy_risk_buckets
            ]
        except KeyError as exc:
            raise ValueError(
                "legacy risk_buckets must contain only controlled_risk or no_controlled_risk"
            ) from exc
    if "major_domain_count" in coverage:
        count = coverage["major_domain_count"]
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise ValueError("smoke coverage major_domain_count must be a positive integer")
        domain_counts = Counter(candidate["domain"] for candidate in candidates)
        major = sorted(domain_counts, key=lambda domain: (-domain_counts[domain], domain))[:count]
        required["domains"] = major
    return required, seed


def _dimension_value(candidate: dict[str, Any], dimension: str) -> Any:
    mapping = {
        "intervention_stages": "intervention_stage",
        "source_run_ids": "source_run_id",
        "solved_levels": "solved_level",
        "risk_context_topics": "risk_context_topic",
        "domains": "domain",
    }
    return candidate[mapping[dimension]]


def _select_smoke(
    candidates: list[dict[str, Any]],
    smoke_size: int,
    coverage_contract: dict[str, Any] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not 1 <= smoke_size <= len(candidates):
        raise ValueError("smoke-size must be between 1 and the prepared record count")
    contract = coverage_contract or {}
    if "size" in contract and contract["size"] != smoke_size:
        raise ValueError("smoke coverage size does not match --smoke-size")
    required, seed = _coverage_requirements(contract, candidates)
    universe = {
        (dimension, json.dumps(value, ensure_ascii=False, sort_keys=True))
        for dimension, values in required.items()
        for value in values
    }
    uncovered = set(universe)
    remaining = list(candidates)
    selected: list[dict[str, Any]] = []
    while uncovered and len(selected) < smoke_size:
        ranked_choices: list[tuple[int, tuple[str, str], dict[str, Any], set[tuple[str, str]]]] = []
        for candidate in remaining:
            covers = {
                (dimension, json.dumps(_dimension_value(candidate, dimension), ensure_ascii=False, sort_keys=True))
                for dimension in required
            } & uncovered
            ranked_choices.append((
                len(covers),
                _stable_key(seed, candidate["item_id"]),
                candidate,
                covers,
            ))
        ranked_choices.sort(key=lambda item: (-item[0], item[1]))
        if not ranked_choices or ranked_choices[0][0] == 0:
            break
        _, _, chosen, covers = ranked_choices[0]
        selected.append(chosen)
        remaining.remove(chosen)
        uncovered -= covers
    if uncovered:
        missing = sorted(f"{dimension}={value}" for dimension, value in uncovered)
        raise ValueError(f"smoke coverage is unsatisfiable: {missing}")
    for candidate in sorted(remaining, key=lambda item: _stable_key(seed, item["item_id"])):
        if len(selected) >= smoke_size:
            break
        selected.append(candidate)

    coverage_audit: dict[str, Any] = {}
    for dimension, required_values in required.items():
        covered_values = [
            value
            for value in required_values
            if any(_dimension_value(candidate, dimension) == value for candidate in selected)
        ]
        coverage_audit[dimension] = {
            "required_values": required_values,
            "covered_values": covered_values,
            "missing_values": [value for value in required_values if value not in covered_values],
        }
    selections: list[dict[str, Any]] = []
    for candidate in selected:
        reasons = [
            {"dimension": dimension, "value": value}
            for dimension, values in required.items()
            for value in values
            if _dimension_value(candidate, dimension) == value
        ]
        if not reasons:
            reasons = [{"dimension": "deterministic_fill", "value": seed}]
        selections.append({
            "item_id": candidate["item_id"],
            "intervention_stage": candidate["intervention_stage"],
            "source_run_id": candidate["source_run_id"],
            "solved_level": candidate["solved_level"],
            "risk_context_topic": candidate["risk_context_topic"],
            "posthoc_activity_controls": "not_yet_observed",
            "domain": candidate["domain"],
            "selection_reasons": reasons,
        })
    manifest = {
        "schema_version": SAMPLING_SCHEMA_VERSION,
        "selection_seed": seed,
        "population_count": len(candidates),
        "sample_count": len(selected),
        "selected_item_ids": [candidate["item_id"] for candidate in selected],
        "selections": selections,
        "coverage": coverage_audit,
        "posthoc_activity_control_coverage": {
            "status": "pending_route_execution",
            "source_artifact": "research_routes.jsonl",
            "controlled_bucket": "activity_controlled",
            "uncontrolled_bucket": "no_activity_controlled",
            "observed_counts": None,
        },
    }
    return selected, manifest


def _input_manifest(
    *,
    role: str,
    run_id: str,
    artifact_name: str,
    artifact_sha256: str,
    count: int,
    contract: dict[str, Any],
) -> dict[str, Any]:
    key = "ranked_jsonl" if role == "agent3" else "solved_assessments_jsonl"
    return {
        "kind": f"gap_frozen_{role}_input",
        "schema_version": PREPARATION_SCHEMA_VERSION,
        "run_id": run_id,
        "status": "complete",
        key: artifact_name,
        "total": count,
        "completed": count,
        "unresolved_failures": 0,
        "contract": contract,
        "artifact": {
            "path": artifact_name,
            "sha256": artifact_sha256,
            "record_count": count,
        },
    }


def _source_identity(source: _Agent3Source) -> dict[str, Any]:
    return {
        "run_id": source.run_id,
        "status": source.status,
        "assessments_path": str(source.path),
        "assessments_sha256": source.sha256,
        "assessments_count": len(source.assessment_ids),
        "manifest_path": str(source.manifest_path),
        "manifest_sha256": source.manifest_sha256,
        "canonical_path": str(source.canonical_path),
        "canonical_sha256": source.canonical_sha256,
        "canonical_count": len(source.canonical_ids),
        "requested_model": source.requested_model,
        "prompt_version": source.prompt_version,
        "rubric_version": source.rubric_version,
    }


def _artifact_inventory(
    root: Path,
    record_counts: dict[str, int],
) -> dict[str, dict[str, Any]]:
    inventory: dict[str, dict[str, Any]] = {}
    for path in sorted(candidate for candidate in root.rglob("*") if candidate.is_file()):
        relative = path.relative_to(root).as_posix()
        if relative == "bundle_manifest.json":
            continue
        record = {
            "sha256": file_sha256(path),
            "size_bytes": path.stat().st_size,
        }
        if relative in record_counts:
            record["record_count"] = record_counts[relative]
        inventory[relative] = record
    return inventory


def _verify_unchanged(
    sources: list[_Agent3Source],
    solved_manifest_path: Path,
    solved_manifest_sha: str,
    solved_path: Path,
    solved_sha: str,
    reference: dict[str, Any] | None,
    expectations_path: Path | None,
    expectations_sha: str | None,
) -> None:
    for source in sources:
        checks = (
            (source.path, source.sha256),
            (source.manifest_path, source.manifest_sha256),
            (source.canonical_path, source.canonical_sha256),
        )
        for path, expected in checks:
            if file_sha256(path) != expected:
                raise RuntimeError(f"frozen Agent3 source changed during preparation: {path}")
    if file_sha256(solved_manifest_path) != solved_manifest_sha:
        raise RuntimeError("frozen Solved manifest changed during preparation")
    if file_sha256(solved_path) != solved_sha:
        raise RuntimeError("frozen Solved assessments changed during preparation")
    if reference and file_sha256(Path(reference["path"])) != reference["sha256"]:
        raise RuntimeError("frozen Agent3 reference ranked changed during preparation")
    if expectations_path and expectations_sha and file_sha256(expectations_path) != expectations_sha:
        raise RuntimeError("frozen production expectations changed during preparation")


def prepare_inputs(options: PrepareInputsOptions) -> PrepareInputsResult:
    """Validate, stage, and atomically publish a Gap input bundle."""
    if options.expected_count < 1:
        raise ValueError("expected-count must be positive")
    output_dir = Path(options.output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing output directory: {output_dir}")

    expectations, expectations_path, expectations_sha = _load_expectations(
        options.expectations_json
    )
    expected_agent3_hashes = list(options.agent3_sha256)
    if "agent3_source_sha256" in expectations:
        _expect_equal(
            expected_agent3_hashes,
            expectations["agent3_source_sha256"],
            "Agent3 CLI/source SHA contract",
        )
    configured_solved_sha = expectations.get("solved_assessments_sha256")
    if options.solved_sha256 and configured_solved_sha:
        _expect_equal(
            options.solved_sha256,
            configured_solved_sha,
            "Solved CLI/config SHA contract",
        )
    solved_expected_sha = options.solved_sha256 or configured_solved_sha
    configured_reference_sha = expectations.get("agent3_reference_ranked_sha256")
    if options.agent3_reference_sha256 and configured_reference_sha:
        _expect_equal(
            options.agent3_reference_sha256,
            configured_reference_sha,
            "reference-ranked CLI/config SHA contract",
        )
    reference_expected_sha = options.agent3_reference_sha256 or configured_reference_sha
    configured_reference_path = expectations.get("agent3_reference_ranked_path")
    if configured_reference_path:
        actual_reference_path = (
            str(Path(options.agent3_reference_ranked).resolve())
            if options.agent3_reference_ranked
            else None
        )
        _expect_equal(
            actual_reference_path,
            configured_reference_path,
            "reference-ranked path contract",
        )

    assessments, sources, record_sources = _load_agent3_sources(
        options.agent3_assessments,
        options.agent3_sha256,
    )
    recovery_audit = _recovery_audit(sources)
    ranked_rows = _flatten_assessments(assessments)
    ranked_by_id = {str(row["item_id"]): row for row in ranked_rows}
    reference_run_ids = expectations.get("agent3_reference_source_run_ids")
    expected_reference_ids: set[str] | None = None
    if reference_run_ids is not None:
        if not isinstance(reference_run_ids, list) or not reference_run_ids:
            raise ValueError("agent3_reference_source_run_ids must be a non-empty array")
        known_runs = {source.run_id for source in sources}
        unknown_runs = sorted(set(reference_run_ids) - known_runs)
        if unknown_runs:
            raise ValueError(f"unknown Agent3 reference source run_ids: {unknown_runs}")
        expected_reference_ids = {
            item_id
            for source in sources
            if source.run_id in set(reference_run_ids)
            for item_id in source.assessment_ids
        }
    expected_reference_count = expectations.get("agent3_reference_ranked_count")
    if expected_reference_count is not None:
        if (
            not isinstance(expected_reference_count, int)
            or isinstance(expected_reference_count, bool)
            or expected_reference_count < 1
        ):
            raise ValueError("agent3_reference_ranked_count must be a positive integer")
    reference = _compare_reference_ranked(
        ranked_by_id,
        options.agent3_reference_ranked,
        str(reference_expected_sha) if reference_expected_sha else None,
        expected_count=expected_reference_count,
        expected_item_ids=expected_reference_ids,
    )

    solved_manifest_path = Path(options.solved_manifest).resolve()
    solved_manifest_sha = file_sha256(solved_manifest_path)
    solved_rows, solved_path, solved_sha, solved_manifest = _resolve_solved_manifest(
        solved_manifest_path,
        str(solved_expected_sha) if solved_expected_sha else None,
    )
    if len(ranked_rows) != options.expected_count or len(solved_rows) != options.expected_count:
        raise ValueError(
            "prepared Agent3/Solved counts do not match --expected-count: "
            f"{len(ranked_rows)}/{len(solved_rows)} != {options.expected_count}"
        )
    joined, join_audit = _compare_identity(ranked_rows, solved_rows)
    validation = _validation_summary(joined, join_audit)
    source_contract = (
        sources[0].requested_model,
        sources[0].prompt_version,
        sources[0].rubric_version,
    )
    _validate_expectations(
        expectations,
        expected_count=options.expected_count,
        sources=sources,
        solved_manifest_path=solved_manifest_path,
        solved_manifest_sha256=solved_manifest_sha,
        solved_assessments_path=solved_path,
        solved_sha256=solved_sha,
        solved_manifest=solved_manifest,
        solved_count=len(solved_rows),
        source_contract=source_contract,
        recovery_audit=recovery_audit,
        validation=validation,
    )

    record_source_by_id = {str(row["item_id"]): row for row in record_sources}
    candidates = _smoke_candidates(joined, record_source_by_id)
    coverage_contract = expectations.get("smoke_coverage")
    if coverage_contract is not None and not isinstance(coverage_contract, dict):
        raise ValueError("production expectation smoke_coverage must be an object")
    selected, sampling_manifest = _select_smoke(
        candidates,
        options.smoke_size,
        coverage_contract,
    )

    _verify_unchanged(
        sources,
        solved_manifest_path,
        solved_manifest_sha,
        solved_path,
        solved_sha,
        reference,
        expectations_path,
        expectations_sha,
    )

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(
        prefix=f".{output_dir.name}.staging-",
        dir=output_dir.parent,
    ))
    try:
        agent3_dir = staging / "agent3"
        solved_dir = staging / "solved"
        smoke_agent3_dir = staging / "smoke32" / "agent3"
        smoke_solved_dir = staging / "smoke32" / "solved"
        agent3_path = agent3_dir / "ranked.jsonl"
        solved_copy = solved_dir / "solved_assessments.jsonl"
        smoke_agent3_path = smoke_agent3_dir / "ranked.jsonl"
        smoke_solved_path = smoke_solved_dir / "solved_assessments.jsonl"
        _write_jsonl(agent3_path, ranked_rows)
        solved_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(solved_path, solved_copy)
        if file_sha256(solved_copy) != solved_sha:
            raise RuntimeError("staged Solved exact copy failed its SHA-256 gate")
        _write_jsonl(smoke_agent3_path, [candidate["agent3"] for candidate in selected])
        _write_jsonl(smoke_solved_path, [candidate["solved"] for candidate in selected])

        common_contract = {
            "requested_model": source_contract[0],
            "prompt_version": source_contract[1],
            "rubric_version": source_contract[2],
            "source_bundle_schema_version": PREPARATION_SCHEMA_VERSION,
        }
        _write_json(agent3_dir / "run_manifest.json", _input_manifest(
            role="agent3",
            run_id=f"{expectations.get('bundle_id') or output_dir.name}-agent3",
            artifact_name="ranked.jsonl",
            artifact_sha256=file_sha256(agent3_path),
            count=len(ranked_rows),
            contract=common_contract,
        ))
        _write_json(solved_dir / "run_manifest.json", _input_manifest(
            role="solved",
            run_id=f"{expectations.get('bundle_id') or output_dir.name}-solved",
            artifact_name="solved_assessments.jsonl",
            artifact_sha256=file_sha256(solved_copy),
            count=len(solved_rows),
            contract={
                "source_manifest_path": str(solved_manifest_path),
                "source_manifest_sha256": solved_manifest_sha,
                "source_assessments_sha256": solved_sha,
                "source_returned_models": solved_manifest.get("validation", {}).get(
                    "returned_models"
                ),
            },
        ))
        _write_json(smoke_agent3_dir / "run_manifest.json", _input_manifest(
            role="agent3",
            run_id=f"{expectations.get('bundle_id') or output_dir.name}-smoke-agent3",
            artifact_name="ranked.jsonl",
            artifact_sha256=file_sha256(smoke_agent3_path),
            count=len(selected),
            contract=common_contract,
        ))
        _write_json(smoke_solved_dir / "run_manifest.json", _input_manifest(
            role="solved",
            run_id=f"{expectations.get('bundle_id') or output_dir.name}-smoke-solved",
            artifact_name="solved_assessments.jsonl",
            artifact_sha256=file_sha256(smoke_solved_path),
            count=len(selected),
            contract={"source_assessments_sha256": solved_sha},
        ))
        _write_json(staging / "smoke32" / "sampling_manifest.json", sampling_manifest)
        _write_jsonl(staging / "record_sources.jsonl", record_sources)
        _write_jsonl(staging / "conflicts.jsonl", [])
        _write_jsonl(staging / "exclusions.jsonl", [])
        _write_json(staging / "recovery_audit.json", recovery_audit)
        reconciliation = {
            "schema_version": PREPARATION_SCHEMA_VERSION,
            "status": "complete",
            "record_count": len(ranked_rows),
            "validation": validation,
            "join_counts": _join_counts(join_audit),
            "identity_conflicts": {"problem": 0, "domain": 0, "topic": 0},
        }
        _write_json(staging / "reconciliation_report.json", reconciliation)

        staged_a3 = freeze_input(agent3_dir / "run_manifest.json", "agent3")
        staged_solved = freeze_input(solved_dir / "run_manifest.json", "solved")
        _, staged_audit = join_inputs(staged_a3.rows, staged_solved.rows)
        if staged_audit["match_counts"]["item_id"] != options.expected_count:
            raise ValueError("staged full manifests failed the item_id join gate")
        staged_smoke_a3 = freeze_input(smoke_agent3_dir / "run_manifest.json", "agent3")
        staged_smoke_solved = freeze_input(smoke_solved_dir / "run_manifest.json", "solved")
        _, staged_smoke_audit = join_inputs(staged_smoke_a3.rows, staged_smoke_solved.rows)
        if staged_smoke_audit["match_counts"]["item_id"] != len(selected):
            raise ValueError("staged smoke manifests failed the item_id join gate")

        artifact_inventory = _artifact_inventory(staging, {
            "agent3/ranked.jsonl": len(ranked_rows),
            "solved/solved_assessments.jsonl": len(solved_rows),
            "smoke32/agent3/ranked.jsonl": len(selected),
            "smoke32/solved/solved_assessments.jsonl": len(selected),
            "record_sources.jsonl": len(record_sources),
            "conflicts.jsonl": 0,
            "exclusions.jsonl": 0,
        })
        bundle_manifest = {
            "kind": "gap_frozen_input_bundle",
            "schema_version": PREPARATION_SCHEMA_VERSION,
            "bundle_id": expectations.get("bundle_id") or output_dir.name,
            "status": "complete",
            "created_at": _now(),
            "record_count": len(ranked_rows),
            "smoke_count": len(selected),
            "sources": {
                "agent3": [_source_identity(source) for source in sources],
                "solved": {
                    "manifest_path": str(solved_manifest_path),
                    "manifest_sha256": solved_manifest_sha,
                    "assessments_path": str(solved_path),
                    "assessments_sha256": solved_sha,
                    "record_count": len(solved_rows),
                },
                "agent3_reference_ranked": reference,
                "expectations": (
                    {
                        "path": str(expectations_path),
                        "sha256": expectations_sha,
                    }
                    if expectations_path
                    else None
                ),
            },
            "artifacts": {
                "agent3_manifest": "agent3/run_manifest.json",
                "solved_manifest": "solved/run_manifest.json",
                "smoke_agent3_manifest": "smoke32/agent3/run_manifest.json",
                "smoke_solved_manifest": "smoke32/solved/run_manifest.json",
                "sampling_manifest": "smoke32/sampling_manifest.json",
            },
            "outputs": artifact_inventory,
            "validation": validation,
        }
        _write_json(staging / "bundle_manifest.json", bundle_manifest)
        _verify_unchanged(
            sources,
            solved_manifest_path,
            solved_manifest_sha,
            solved_path,
            solved_sha,
            reference,
            expectations_path,
            expectations_sha,
        )
        if output_dir.exists():
            raise FileExistsError(f"refusing to overwrite existing output directory: {output_dir}")
        _rename_noreplace(staging, output_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    return PrepareInputsResult(
        status="complete",
        output_dir=str(output_dir),
        record_count=len(ranked_rows),
        smoke_count=len(selected),
        bundle_manifest=str(output_dir / "bundle_manifest.json"),
    )
