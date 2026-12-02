"""Frozen input loading and auditable Agent3/Solved matching."""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCORE_FIELDS = (
    "search_space_score",
    "objective_clarity_score",
    "data_or_simulator_score",
    "incumbent_bottleneck_score",
    "evidence_quality_score",
)


def _score(record: dict[str, Any], field: str) -> int:
    value = record.get(field)
    if isinstance(value, bool):
        raise ValueError(f"{field} must be an integer from 1 to 5")
    try:
        score = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be an integer from 1 to 5") from exc
    if not 1 <= score <= 5:
        raise ValueError(f"{field} must be an integer from 1 to 5")
    return score


def validate_agent3_record(record: dict[str, Any]) -> None:
    if not str(record.get("problem_name") or "").strip():
        raise ValueError("Agent3 record has an empty problem_name")
    for field in SCORE_FIELDS:
        _score(record, field)
    overall = str(record.get("overall_class") or "").strip()
    if overall not in {"A", "B", "C", "D"}:
        raise ValueError("overall_class must be one of A/B/C/D")


def validate_solved_record(record: dict[str, Any]) -> None:
    if not str(record.get("canonical_problem") or "").strip():
        raise ValueError("Solved record has an empty canonical_problem")
    level = record.get("solved_level")
    if isinstance(level, bool):
        raise ValueError("solved_level must be an integer from 1 to 5")
    try:
        parsed = int(level)
    except (TypeError, ValueError) as exc:
        raise ValueError("solved_level must be an integer from 1 to 5") from exc
    if not 1 <= parsed <= 5:
        raise ValueError("solved_level must be an integer from 1 to 5")


@dataclass(frozen=True)
class FrozenRows:
    role: str
    rows: tuple[dict[str, Any], ...]
    identity: dict[str, Any]


@dataclass(frozen=True)
class JoinedRow:
    agent3: dict[str, Any]
    solved: dict[str, Any] | None
    match_method: str


class GapInputContractError(ValueError):
    """One fatal, zero-token error containing every discoverable input issue."""

    def __init__(self, issues: list[dict[str, Any]]) -> None:
        ordered = sorted(
            (dict(issue) for issue in issues),
            key=lambda issue: (
                str(issue.get("role") or ""),
                str(issue.get("path") or ""),
                list(issue.get("line_numbers") or []),
                str(issue.get("code") or ""),
            ),
        )
        if not ordered:
            raise ValueError("GapInputContractError requires at least one issue")
        self.issues = tuple(ordered)
        preview = "; ".join(
            f"{issue['role']}:{issue['code']}"
            + (
                f"@{','.join(str(value) for value in issue['line_numbers'])}"
                if issue.get("line_numbers") else ""
            )
            for issue in ordered[:8]
        )
        suffix = "" if len(ordered) <= 8 else f"; +{len(ordered) - 8} more"
        super().__init__(
            f"{len(ordered)} input-contract issues found before any LLM call: "
            f"{preview}{suffix}"
        )


@dataclass(frozen=True)
class _ResolvedInputFile:
    path: Path
    manifest_path: Path | None = None
    manifest_sha256: str | None = None
    declared_sha256: str | None = None
    declared_count: int | None = None


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_hash(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _read_jsonl_strict(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"JSONL row is not an object at {path}:{line_number}")
            rows.append(row)
    return rows


def _issue(
    *,
    code: str,
    role: str,
    path: Path,
    line_numbers: list[int] | tuple[int, ...] = (),
    item_id: str | None = None,
    safe_message: str,
) -> dict[str, Any]:
    return {
        "code": code,
        "role": role,
        "path": str(path.resolve()),
        "line_numbers": sorted({int(value) for value in line_numbers}),
        "item_id": item_id or None,
        "safe_message": safe_message,
        "fatal_scope": "input_contract",
    }


def _valid_score(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return False
    return 1 <= parsed <= 5


def _collect_row_contract_issues(
    row: dict[str, Any],
    *,
    role: str,
    path: Path,
    line_number: int,
) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    item_id = str(row.get("item_id") or "").strip() or None
    if role == "agent3":
        if not str(row.get("problem_name") or "").strip():
            issues.append(_issue(
                code="empty_problem_name",
                role=role,
                path=path,
                line_numbers=[line_number],
                item_id=item_id,
                safe_message="Agent3 problem_name is empty.",
            ))
        overall = str(row.get("overall_class") or "").strip()
        if overall not in {"A", "B", "C", "D"}:
            issues.append(_issue(
                code="invalid_overall_class",
                role=role,
                path=path,
                line_numbers=[line_number],
                item_id=item_id,
                safe_message="Agent3 overall_class must be one of A/B/C/D.",
            ))
        for field in (
            "search_space_score",
            "objective_clarity_score",
            "data_or_simulator_score",
            "incumbent_bottleneck_score",
            "evidence_quality_score",
        ):
            if not _valid_score(row.get(field)):
                issues.append(_issue(
                    code=f"invalid_{field}",
                    role=role,
                    path=path,
                    line_numbers=[line_number],
                    item_id=item_id,
                    safe_message=f"Agent3 {field} must be an integer from 1 to 5.",
                ))
    else:
        if not str(row.get("canonical_problem") or "").strip():
            issues.append(_issue(
                code="empty_canonical_problem",
                role=role,
                path=path,
                line_numbers=[line_number],
                item_id=item_id,
                safe_message="Solved canonical_problem is empty.",
            ))
        if not _valid_score(row.get("solved_level")):
            issues.append(_issue(
                code="invalid_solved_level",
                role=role,
                path=path,
                line_numbers=[line_number],
                item_id=item_id,
                safe_message="Solved solved_level must be an integer from 1 to 5.",
            ))
    return issues


@dataclass(frozen=True)
class _CollectedRoleInput:
    rows: tuple[dict[str, Any], ...]
    row_locations: tuple[tuple[Path, int], ...]
    issues: tuple[dict[str, Any], ...]


def _collect_role_input_issues(
    path: str | Path,
    role: str,
    *,
    legacy_scan_all: bool,
) -> _CollectedRoleInput:
    source = Path(path)
    issues: list[dict[str, Any]] = []
    try:
        resolved_files = (
            _resolve_legacy(source, role)
            if legacy_scan_all
            else _resolve_single(source, role)
        )
    except Exception as exc:
        return _CollectedRoleInput((), (), (_issue(
            code="input_resolution_error",
            role=role,
            path=source,
            safe_message=(
                f"Input could not be resolved as JSONL or a complete manifest "
                f"({type(exc).__name__})."
            ),
        ),))

    parsed: list[tuple[dict[str, Any], Path, int]] = []
    per_file: list[list[tuple[dict[str, Any], Path, int]]] = []
    for resolved in resolved_files:
        artifact = resolved.path
        try:
            raw = artifact.read_bytes()
        except OSError as exc:
            issues.append(_issue(
                code="input_read_error",
                role=role,
                path=artifact,
                safe_message=f"Input artifact could not be read ({type(exc).__name__}).",
            ))
            per_file.append([])
            continue
        actual_sha = hashlib.sha256(raw).hexdigest()
        if resolved.declared_sha256 is not None and actual_sha != resolved.declared_sha256:
            issues.append(_issue(
                code="manifest_sha256_mismatch",
                role=role,
                path=artifact,
                safe_message="Input artifact SHA-256 does not match its manifest.",
            ))
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            issues.append(_issue(
                code="invalid_utf8",
                role=role,
                path=artifact,
                safe_message="Input artifact is not valid UTF-8.",
            ))
            per_file.append([])
            continue
        # JSON permits literal U+2028/U+2029 characters inside strings.  Python's
        # str.splitlines() treats those characters as record boundaries even though
        # JSONL is delimited by LF bytes, which corrupts otherwise valid rows.
        lines = text.split("\n")
        nonempty_count = sum(1 for line in lines if line.strip())
        if (
            resolved.declared_count is not None
            and nonempty_count != resolved.declared_count
        ):
            issues.append(_issue(
                code="manifest_record_count_mismatch",
                role=role,
                path=artifact,
                safe_message="Input artifact record count does not match its manifest.",
            ))
        current: list[tuple[dict[str, Any], Path, int]] = []
        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                issues.append(_issue(
                    code="invalid_json",
                    role=role,
                    path=artifact,
                    line_numbers=[line_number],
                    safe_message="JSONL line is not valid JSON.",
                ))
                continue
            if not isinstance(value, dict):
                issues.append(_issue(
                    code="row_not_object",
                    role=role,
                    path=artifact,
                    line_numbers=[line_number],
                    safe_message="JSONL row must be an object.",
                ))
                continue
            issues.extend(_collect_row_contract_issues(
                value,
                role=role,
                path=artifact,
                line_number=line_number,
            ))
            current.append((value, artifact, line_number))
        per_file.append(current)

    if legacy_scan_all and len(per_file) > 1:
        latest: dict[tuple[str, ...], tuple[dict[str, Any], Path, int]] = {}
        for current in per_file:
            seen: dict[tuple[str, ...], list[int]] = defaultdict(list)
            file_path = current[0][1] if current else source
            for row, artifact, line_number in current:
                key = _legacy_key(row, role)
                seen[key].append(line_number)
                latest[key] = (row, artifact, line_number)
            for key, line_numbers in seen.items():
                if len(line_numbers) > 1:
                    issues.append(_issue(
                        code="duplicate_legacy_record_key",
                        role=role,
                        path=file_path,
                        line_numbers=line_numbers,
                        item_id=key[1] if key and key[0] == "item_id" else None,
                        safe_message="Legacy input file contains a duplicate record key.",
                    ))
        parsed = list(latest.values())
    else:
        parsed = [entry for current in per_file for entry in current]

    by_id: dict[str, list[tuple[Path, int]]] = defaultdict(list)
    for row, artifact, line_number in parsed:
        item_id = str(row.get("item_id") or "").strip()
        if item_id:
            by_id[item_id].append((artifact, line_number))
    for item_id, locations in by_id.items():
        if len(locations) <= 1:
            continue
        by_path: dict[Path, list[int]] = defaultdict(list)
        for artifact, line_number in locations:
            by_path[artifact].append(line_number)
        for artifact, line_numbers in by_path.items():
            issues.append(_issue(
                code="duplicate_item_id",
                role=role,
                path=artifact,
                line_numbers=line_numbers,
                item_id=item_id,
                safe_message=f"{role} contains a duplicate item_id.",
            ))

    return _CollectedRoleInput(
        rows=tuple(row for row, _, _ in parsed),
        row_locations=tuple((artifact, line_number) for _, artifact, line_number in parsed),
        issues=tuple(issues),
    )


def _collect_join_issues(
    agent3: _CollectedRoleInput,
    solved: _CollectedRoleInput,
) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    solved_ids: dict[str, list[int]] = defaultdict(list)
    solved_keys: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index, row in enumerate(solved.rows):
        item_id = str(row.get("item_id") or "").strip()
        if item_id:
            solved_ids[item_id].append(index)
        solved_keys[_fallback_key(
            row.get("canonical_problem"), row.get("domain")
        )].append(index)

    claimed_solved: dict[int, list[int]] = defaultdict(list)
    for a3_index, row in enumerate(agent3.rows):
        item_id = str(row.get("item_id") or "").strip()
        key = _fallback_key(row.get("problem_name"), row.get("domain"))
        id_candidates = solved_ids.get(item_id, []) if item_id else []
        candidates = list(id_candidates)
        if not candidates:
            candidates = list(solved_keys.get(key, []))
            if item_id:
                candidates = [
                    index for index in candidates
                    if not str(solved.rows[index].get("item_id") or "").strip()
                ]
        if len(candidates) > 1:
            artifact, line_number = agent3.row_locations[a3_index]
            issues.append(_issue(
                code="ambiguous_exact_fallback" if not id_candidates else "ambiguous_item_id_match",
                role="join",
                path=artifact,
                line_numbers=[line_number],
                item_id=item_id or None,
                safe_message="Agent3 row has multiple exact Solved match candidates.",
            ))
            continue
        if candidates:
            claimed_solved[candidates[0]].append(a3_index)
    for solved_index, a3_indices in claimed_solved.items():
        if len(a3_indices) <= 1:
            continue
        artifact, line_number = solved.row_locations[solved_index]
        issues.append(_issue(
            code="solved_record_matched_multiple_agent3",
            role="join",
            path=artifact,
            line_numbers=[line_number],
            item_id=str(solved.rows[solved_index].get("item_id") or "").strip() or None,
            safe_message="One Solved record would match multiple Agent3 rows.",
        ))
    return issues


def collect_gap_input_issues(
    agent3_path: str | Path,
    solved_path: str | Path,
    *,
    legacy_scan_all: bool = False,
) -> list[dict[str, Any]]:
    """Collect every discoverable zero-token input and join contract issue."""
    agent3 = _collect_role_input_issues(
        agent3_path, "agent3", legacy_scan_all=legacy_scan_all
    )
    solved = _collect_role_input_issues(
        solved_path, "solved", legacy_scan_all=legacy_scan_all
    )
    issues = [*agent3.issues, *solved.issues]
    issues.extend(_collect_join_issues(agent3, solved))
    return sorted(
        issues,
        key=lambda issue: (
            issue["role"], issue["path"], issue["line_numbers"], issue["code"]
        ),
    )


def preflight_gap_inputs(
    agent3_path: str | Path,
    solved_path: str | Path,
    *,
    legacy_scan_all: bool = False,
) -> None:
    """Raise once with all input issues before run state or LLM work begins."""
    issues = collect_gap_input_issues(
        agent3_path,
        solved_path,
        legacy_scan_all=legacy_scan_all,
    )
    if issues:
        raise GapInputContractError(issues)


def _artifact_filename(role: str) -> str:
    return "ranked.jsonl" if role == "agent3" else "solved_assessments.jsonl"


def _manifest_artifact(manifest_path: Path, role: str) -> _ResolvedInputFile:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("status") != "complete":
        raise ValueError(f"input manifest is not complete: {manifest_path}")
    keys = (
        ("ranked_jsonl", "output_jsonl", "artifact")
        if role == "agent3"
        else ("solved_assessments_jsonl", "output_jsonl", "artifact")
    )
    candidate = ""
    for key in keys:
        value = manifest.get(key)
        if isinstance(value, str) and value.strip():
            candidate = value.strip()
            break
    if not candidate and isinstance(manifest.get("artifacts"), dict):
        artifacts = manifest["artifacts"]
        value = artifacts.get("jsonl") or artifacts.get(role)
        if isinstance(value, str):
            candidate = value
    artifact_record = manifest.get("artifact")
    if not candidate and isinstance(artifact_record, dict):
        value = artifact_record.get("path")
        if isinstance(value, str):
            candidate = value
    output_record: dict[str, Any] | None = None
    outputs = manifest.get("outputs")
    if isinstance(outputs, dict):
        value = outputs.get(_artifact_filename(role))
        if isinstance(value, dict):
            output_record = value
            if not candidate and isinstance(value.get("path"), str):
                candidate = str(value["path"])
    path = Path(candidate) if candidate else manifest_path.parent / _artifact_filename(role)
    if not path.is_absolute():
        path = manifest_path.parent / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    declaration = artifact_record if isinstance(artifact_record, dict) else output_record
    declared_sha = None
    declared_count = None
    if isinstance(declaration, dict):
        raw_sha = declaration.get("sha256")
        if raw_sha is not None:
            if not isinstance(raw_sha, str) or len(raw_sha) != 64:
                raise ValueError(f"input manifest has an invalid artifact SHA-256: {manifest_path}")
            declared_sha = raw_sha
        raw_count = (
            declaration.get("record_count")
            if "record_count" in declaration
            else declaration.get("rows")
        )
        if raw_count is not None:
            if not isinstance(raw_count, int) or isinstance(raw_count, bool) or raw_count < 0:
                raise ValueError(f"input manifest has an invalid artifact count: {manifest_path}")
            declared_count = raw_count
    if str(manifest.get("kind") or "").startswith("gap_frozen_"):
        if declared_sha is None or declared_count is None:
            raise ValueError(f"Gap frozen input manifest lacks artifact hash/count: {manifest_path}")
    return _ResolvedInputFile(
        path=path,
        manifest_path=manifest_path.resolve(),
        manifest_sha256=file_sha256(manifest_path),
        declared_sha256=declared_sha,
        declared_count=declared_count,
    )


def _resolve_single(path: Path, role: str) -> list[_ResolvedInputFile]:
    if path.is_dir():
        manifest = path / "run_manifest.json"
        if not manifest.is_file():
            raise ValueError(f"run directory lacks a complete run_manifest.json: {path}")
        return [_manifest_artifact(manifest, role)]
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix == ".jsonl":
        return [_ResolvedInputFile(path=path.resolve())]
    if path.suffix == ".json":
        return [_manifest_artifact(path.resolve(), role)]
    raise ValueError(f"input must be JSONL, a completed manifest, or a completed run directory: {path}")


def _resolve_legacy(path: Path, role: str) -> list[_ResolvedInputFile]:
    if path.is_file():
        return _resolve_single(path, role)
    if not path.is_dir():
        raise FileNotFoundError(path)
    filename = _artifact_filename(role)
    files: list[_ResolvedInputFile] = []
    direct = path / filename
    if direct.is_file():
        files.append(_ResolvedInputFile(path=direct.resolve()))
    files.extend(
        _ResolvedInputFile(path=candidate.resolve())
        for candidate in sorted(path.glob(f"*/{filename}"))
        if candidate.is_file()
    )
    if not files:
        raise FileNotFoundError(f"no {filename} files under {path}")
    return files


def _legacy_key(row: dict[str, Any], role: str) -> tuple[str, ...]:
    item_id = str(row.get("item_id") or "").strip()
    if item_id:
        return ("item_id", item_id)
    text_field = "problem_name" if role == "agent3" else "canonical_problem"
    return (
        "exact",
        str(row.get(text_field) or "").strip(),
        str(row.get("domain") or "").strip(),
    )


def freeze_input(path: str | Path, role: str, *, legacy_scan_all: bool = False) -> FrozenRows:
    if role not in {"agent3", "solved"}:
        raise ValueError("role must be agent3 or solved")
    source = Path(path)
    resolved_files = _resolve_legacy(source, role) if legacy_scan_all else _resolve_single(source, role)
    records: list[dict[str, Any]] = []
    if legacy_scan_all and len(resolved_files) > 1:
        latest: dict[tuple[str, ...], dict[str, Any]] = {}
        for resolved in resolved_files:
            artifact = resolved.path
            seen_in_file: set[tuple[str, ...]] = set()
            for row in _read_jsonl_strict(artifact):
                key = _legacy_key(row, role)
                if key in seen_in_file:
                    raise ValueError(f"duplicate record key in {artifact}: {key}")
                seen_in_file.add(key)
                latest[key] = row
        records = list(latest.values())
    else:
        records = _read_jsonl_strict(resolved_files[0].path)

    for resolved in resolved_files:
        actual_sha = file_sha256(resolved.path)
        if resolved.declared_sha256 is not None and actual_sha != resolved.declared_sha256:
            raise ValueError(f"input artifact SHA-256 does not match its manifest: {resolved.path}")
        if resolved.declared_count is not None:
            with resolved.path.open(encoding="utf-8") as handle:
                actual_count = sum(1 for line in handle if line.strip())
            if actual_count != resolved.declared_count:
                raise ValueError(f"input artifact count does not match its manifest: {resolved.path}")

    validator = validate_agent3_record if role == "agent3" else validate_solved_record
    for index, row in enumerate(records, start=1):
        try:
            validator(row)
        except ValueError as exc:
            raise ValueError(f"invalid {role} row {index}: {exc}") from exc

    files = []
    for resolved in resolved_files:
        artifact = resolved.path
        item = {
            "path": str(artifact),
            "sha256": file_sha256(artifact),
            "size_bytes": artifact.stat().st_size,
        }
        if resolved.manifest_path is not None:
            item.update({
                "manifest_path": str(resolved.manifest_path),
                "manifest_sha256": resolved.manifest_sha256,
                "declared_sha256": resolved.declared_sha256,
                "declared_count": resolved.declared_count,
            })
        files.append(item)
    identity = {
        "role": role,
        "mode": "legacy_scan_all" if legacy_scan_all else "frozen",
        "files": files,
        "record_count": len(records),
    }
    identity["identity_sha256"] = _canonical_hash(identity)
    return FrozenRows(role=role, rows=tuple(records), identity=identity)


def verify_frozen_input(frozen: FrozenRows) -> None:
    """Fail if any frozen artifact changed after startup."""
    for item in frozen.identity.get("files", []):
        path = Path(str(item["path"]))
        if not path.is_file():
            raise RuntimeError(f"frozen {frozen.role} input disappeared: {path}")
        actual = file_sha256(path)
        if actual != item["sha256"]:
            raise RuntimeError(f"frozen {frozen.role} input hash changed during the run: {path}")
        manifest_value = item.get("manifest_path")
        manifest_sha = item.get("manifest_sha256")
        if manifest_value and manifest_sha:
            manifest_path = Path(str(manifest_value))
            if not manifest_path.is_file():
                raise RuntimeError(
                    f"frozen {frozen.role} input manifest disappeared: {manifest_path}"
                )
            if file_sha256(manifest_path) != manifest_sha:
                raise RuntimeError(
                    f"frozen {frozen.role} input manifest hash changed during the run: "
                    f"{manifest_path}"
                )


def _fallback_key(text: Any, domain: Any) -> tuple[str, str]:
    return (str(text or "").strip(), str(domain or "").strip())


def join_inputs(
    agent3_rows: tuple[dict[str, Any], ...],
    solved_rows: tuple[dict[str, Any], ...],
) -> tuple[list[JoinedRow], dict[str, Any]]:
    """Join by item_id first, then exact canonical text/domain, with conflict checks."""
    a3_ids: dict[str, int] = {}
    for index, row in enumerate(agent3_rows):
        item_id = str(row.get("item_id") or "").strip()
        if item_id:
            if item_id in a3_ids:
                raise ValueError(f"duplicate Agent3 item_id: {item_id}")
            a3_ids[item_id] = index

    solved_ids: dict[str, int] = {}
    solved_keys: dict[tuple[str, str], list[int]] = {}
    for index, row in enumerate(solved_rows):
        item_id = str(row.get("item_id") or "").strip()
        key = _fallback_key(row.get("canonical_problem"), row.get("domain"))
        if item_id:
            if item_id in solved_ids:
                raise ValueError(f"duplicate Solved item_id: {item_id}")
            solved_ids[item_id] = index
        solved_keys.setdefault(key, []).append(index)

    joined: list[JoinedRow] = []
    matched_solved: set[int] = set()
    counts = {"item_id": 0, "exact_fallback": 0, "unmatched": 0}
    conflicts: list[dict[str, Any]] = []
    unmatched_agent3: list[dict[str, Any]] = []
    for a3 in agent3_rows:
        item_id = str(a3.get("item_id") or "").strip()
        key = _fallback_key(a3.get("problem_name"), a3.get("domain"))
        id_index = solved_ids.get(item_id) if item_id else None
        if id_index is not None:
            index = id_index
            method = "item_id"
        else:
            exact_candidates = solved_keys.get(key, [])
            # A modern Agent3 row may fall back only to a legacy Solved row.
            # Different non-empty IDs are distinct identities, even if their
            # current canonical text happens to be identical.
            if item_id:
                exact_candidates = [
                    index for index in exact_candidates
                    if not str(solved_rows[index].get("item_id") or "").strip()
                ]
            if len(exact_candidates) > 1:
                conflict = {
                    "item_id": item_id or None,
                    "exact_key": list(key),
                    "candidate_indices": exact_candidates,
                }
                conflicts.append(conflict)
                raise ValueError(f"ambiguous exact fallback match: {conflict}")
            if exact_candidates:
                index = exact_candidates[0]
                method = "exact_fallback"
            else:
                joined.append(JoinedRow(agent3=a3, solved=None, match_method="unmatched"))
                counts["unmatched"] += 1
                unmatched_agent3.append({
                    "item_id": item_id or None,
                    "canonical_problem": key[0],
                    "domain": key[1] or None,
                })
                continue
        if index in matched_solved:
            conflict = {
                "solved_index": index,
                "item_id": item_id or None,
                "exact_key": list(key),
            }
            conflicts.append(conflict)
            raise ValueError(f"one Solved record matched multiple Agent3 rows: {conflict}")
        matched_solved.add(index)
        counts[method] += 1
        joined.append(JoinedRow(agent3=a3, solved=solved_rows[index], match_method=method))

    unmatched_solved = [
        {
            "item_id": str(row.get("item_id") or "").strip() or None,
            "canonical_problem": str(row.get("canonical_problem") or "").strip(),
            "domain": str(row.get("domain") or "").strip() or None,
            "solved_level": int(row["solved_level"]),
        }
        for index, row in enumerate(solved_rows)
        if index not in matched_solved
    ]
    audit = {
        "agent3_count": len(agent3_rows),
        "solved_count": len(solved_rows),
        "joined_count": len(joined),
        "match_counts": counts,
        "unmatched_agent3": unmatched_agent3,
        "unmatched_solved": unmatched_solved,
        "conflicts": conflicts,
    }
    return joined, audit
