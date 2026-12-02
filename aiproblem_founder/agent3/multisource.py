"""Strict multi-source input preparation for Agent3-L1.

The module deliberately operates on the original Agent2 dossier JSON.  It
does not truncate evidence, stringify structured fields, or perform semantic
deduplication.  Every accepted row carries a provenance envelope and every
rejection/duplicate is emitted as an auditable record.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

from ..shared.storage import write_jsonl


_TEXT_FIELDS = (
    "problem_name",
    "domain",
    "problem_description",
    "search_space_evidence",
    "objective_function_evidence",
    "data_or_simulator_evidence",
    "existing_ai_attempts",
    "current_bottlenecks",
    "validation_path",
)
_CORE_EVIDENCE_FIELDS = _TEXT_FIELDS[2:]
_CITATION_RE = re.compile(r"\[(S\d+)\]", re.IGNORECASE)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalized_identity(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value)
    return " ".join(normalized.casefold().split())


@dataclass(frozen=True)
class SourceProvenance:
    source_id: str
    source_type: str
    agent2_model: str
    run_id: str
    path: str
    line_number: int
    file_sha256: str
    audit_status: str = "not_required"
    artifact_status: str = "completed"


@dataclass(frozen=True)
class SourceSpec:
    source_id: str
    source_type: str
    agent2_model: str
    run_id: str
    path: str
    artifact_status: str = "completed"
    audit_status: str = "not_required"
    review_path: str | None = None
    expected_sha256: str | None = None

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "SourceSpec":
        allowed = {field.name for field in cls.__dataclass_fields__.values()}
        unknown = sorted(set(value) - allowed)
        if unknown:
            raise ValueError(f"unknown source fields: {', '.join(unknown)}")
        return cls(**value)


@dataclass
class CanonicalizationResult:
    canonical_rows: list[dict[str, Any]] = field(default_factory=list)
    duplicates: list[dict[str, Any]] = field(default_factory=list)
    exclusions: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class _Candidate:
    dossier: dict[str, Any]
    provenance: SourceProvenance
    problem_key: str
    content_hash: str
    stable_item_id: str
    quality: tuple[int, int, int, int, int, float, int]


def _validation_error(row: Any, provenance: SourceProvenance) -> str | None:
    if not isinstance(row, dict):
        return "invalid_json_object"
    if provenance.artifact_status != "completed":
        return "artifact_not_completed"
    path_lower = provenance.path.casefold()
    source_lower = provenance.source_type.casefold()
    if "pre_review" in path_lower:
        return "pre_review_artifact"
    if "canary" in path_lower or "canary" in source_lower:
        return "canary_artifact"
    if str(row.get("status", "")).casefold() in {"failed", "stub", "error"}:
        return "failed_or_stub_output"
    for name in _TEXT_FIELDS:
        value = row.get(name)
        if not isinstance(value, str):
            return f"invalid_{name}"
        if name in {"problem_name", "domain", "problem_description"} and not value.strip():
            return f"empty_{name}"
    missing = row.get("missing_evidence", [])
    if not isinstance(missing, list) or any(not isinstance(item, str) for item in missing):
        return "invalid_missing_evidence"
    references = row.get("references", [])
    if not isinstance(references, list) or any(not isinstance(item, dict) for item in references):
        return "invalid_references"
    trace = row.get("search_trace", [])
    if not isinstance(trace, list) or any(not isinstance(item, dict) for item in trace):
        return "invalid_search_trace"
    for reference in references:
        url = str(reference.get("url") or "").casefold()
        if "example.org" in url:
            return "placeholder_example_org"
    return None


def _dossier_payload(row: dict[str, Any]) -> dict[str, Any]:
    return {
        **{name: row[name] for name in _TEXT_FIELDS},
        "missing_evidence": list(row.get("missing_evidence", [])),
        "references": list(row.get("references", [])),
        "search_trace": list(row.get("search_trace", [])),
        "topic_id": str(row.get("topic_id") or ""),
    }


def _real_references(references: list[dict[str, Any]]) -> tuple[int, set[str]]:
    count = 0
    source_ids: set[str] = set()
    for reference in references:
        url = str(reference.get("url") or "").strip().casefold()
        title = str(reference.get("title") or "").strip()
        if title and url.startswith(("http://", "https://")) and "example.org" not in url:
            count += 1
            source_id = str(reference.get("source_id") or "").strip().upper()
            if source_id:
                source_ids.add(source_id)
    return count, source_ids


def _citation_closure(dossier: dict[str, Any], source_ids: set[str]) -> float:
    cited = {
        match.upper()
        for name in _CORE_EVIDENCE_FIELDS
        for match in _CITATION_RE.findall(dossier[name])
    }
    if not cited:
        return 0.0
    return len(cited & source_ids) / len(cited)


def _make_candidate(
    row: dict[str, Any], provenance: SourceProvenance
) -> tuple[_Candidate | None, dict[str, Any] | None]:
    reason = _validation_error(row, provenance)
    if reason:
        return None, {
            "reason": reason,
            "provenance": asdict(provenance),
            "problem_name": row.get("problem_name", "") if isinstance(row, dict) else "",
        }
    dossier = _dossier_payload(row)
    problem_key = "\0".join(
        (_normalized_identity(dossier["domain"]), _normalized_identity(dossier["problem_name"]))
    )
    content_hash = _sha256_bytes(_canonical_json(dossier).encode("utf-8"))
    stable_item_id = "a3_" + _sha256_bytes(
        ("agent3-item-v1\0" + problem_key).encode("utf-8")
    )[:24]
    real_refs, source_ids = _real_references(dossier["references"])
    missing_count = len(dossier["missing_evidence"])
    complete_fields = sum(bool(dossier[name].strip()) for name in _CORE_EVIDENCE_FIELDS)
    evidence_chars = sum(len(dossier[name].strip()) for name in _CORE_EVIDENCE_FIELDS)
    quality = (
        int(provenance.audit_status == "sha_pass"),
        int(provenance.artifact_status == "completed"),
        -missing_count,
        complete_fields,
        real_refs,
        _citation_closure(dossier, source_ids),
        evidence_chars,
    )
    return _Candidate(
        dossier=dossier,
        provenance=provenance,
        problem_key=problem_key,
        content_hash=content_hash,
        stable_item_id=stable_item_id,
        quality=quality,
    ), None


def _components(candidates: list[_Candidate]) -> list[list[_Candidate]]:
    parent = list(range(len(candidates)))

    def find(value: int) -> int:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    seen_problem: dict[str, int] = {}
    seen_content: dict[str, int] = {}
    for index, candidate in enumerate(candidates):
        for lookup, key in (
            (seen_problem, candidate.problem_key),
            (seen_content, candidate.content_hash),
        ):
            if key in lookup:
                union(index, lookup[key])
            else:
                lookup[key] = index
    grouped: dict[int, list[_Candidate]] = {}
    for index, candidate in enumerate(candidates):
        grouped.setdefault(find(index), []).append(candidate)
    return list(grouped.values())


def _winner(component: list[_Candidate]) -> _Candidate:
    # Quality criteria are descending.  The content hash is the final stable,
    # ascending tie-break and is deliberately not a proxy for semantic quality.
    return min(component, key=lambda item: tuple(-value for value in item.quality) + (item.content_hash,))


def canonicalize_rows(
    entries: Iterable[tuple[dict[str, Any], SourceProvenance]],
) -> CanonicalizationResult:
    result = CanonicalizationResult()
    candidates: list[_Candidate] = []
    for row, provenance in entries:
        candidate, exclusion = _make_candidate(row, provenance)
        if exclusion is not None:
            result.exclusions.append(exclusion)
        elif candidate is not None:
            candidates.append(candidate)

    for component in _components(candidates):
        selected = _winner(component)
        canonical = dict(selected.dossier)
        canonical["item_id"] = selected.stable_item_id
        canonical["_agent2_provenance"] = asdict(selected.provenance)
        canonical["_agent2_content_sha256"] = selected.content_hash
        result.canonical_rows.append(canonical)
        for duplicate in component:
            if duplicate is selected:
                continue
            result.duplicates.append({
                "item_id": selected.stable_item_id,
                "selected": asdict(selected.provenance),
                "excluded_duplicate": asdict(duplicate.provenance),
                "same_problem_key": duplicate.problem_key == selected.problem_key,
                "same_content_hash": duplicate.content_hash == selected.content_hash,
            })

    result.canonical_rows.sort(key=lambda row: row["item_id"])
    result.duplicates.sort(
        key=lambda row: (row["item_id"], row["excluded_duplicate"]["source_id"])
    )
    result.exclusions.sort(
        key=lambda row: (row["provenance"]["source_id"], row["provenance"]["line_number"])
    )
    return result


def _resolve(base: Path, value: str | None) -> Path | None:
    if value is None:
        return None
    path = Path(value)
    return path if path.is_absolute() else base / path


def _audit_status(spec: SourceSpec, source_path: Path, base: Path) -> str:
    if spec.audit_status != "sha_pass":
        return spec.audit_status
    review_path = _resolve(base, spec.review_path)
    if review_path is None or not review_path.is_file():
        return "sha_review_missing"
    review = json.loads(review_path.read_text(encoding="utf-8"))
    reviewed_sha = str(
        review.get("raw_sha256") or review.get("current_raw_sha256") or ""
    ).strip().casefold()
    if str(review.get("verdict") or "").casefold() != "pass":
        return "review_not_pass"
    if reviewed_sha != file_sha256(source_path):
        return "sha_mismatch"
    return "sha_pass"


def discover_reviewed_sha_pass_sources(
    raw_root: str | Path,
    reviews_root: str | Path,
    *,
    run_id: str = "reviewed-evidence",
    agent2_model: str = "reviewed-local",
) -> tuple[list[SourceSpec], list[dict[str, Any]]]:
    """Discover only final reviewer worker files with a matching pass review.

    Returned pending rows are deliberately kept separate so later review can
    promote them without changing the already-frozen source manifest.
    """
    raw_root = Path(raw_root)
    reviews_root = Path(reviews_root)
    accepted: list[SourceSpec] = []
    pending: list[dict[str, Any]] = []
    for raw_path in sorted(raw_root.glob("wave_*/worker_*.jsonl")):
        if ".pre_review." in raw_path.name:
            continue
        raw_path = raw_path.resolve()
        relative = raw_path.relative_to(raw_root.resolve())
        wave = relative.parent.name
        worker = raw_path.stem
        actual_sha = file_sha256(raw_path)
        review_dir = reviews_root / wave
        matching_review: Path | None = None
        reasons: list[str] = []
        for review_path in sorted(review_dir.glob(f"{worker}.*review*.json")):
            if "initial_fail" in review_path.name:
                continue
            try:
                review = json.loads(review_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                reasons.append(f"invalid_review:{review_path.name}")
                continue
            reviewed_sha = str(
                review.get("raw_sha256") or review.get("current_raw_sha256") or ""
            ).strip().casefold()
            if str(review.get("verdict") or "").casefold() != "pass":
                reasons.append(f"review_not_pass:{review_path.name}")
                continue
            if reviewed_sha != actual_sha:
                reasons.append(f"sha_mismatch:{review_path.name}")
                continue
            matching_review = review_path.resolve()
        source_id = f"reviewed_{wave}_{worker}"
        if matching_review is None:
            pending.append({
                "source_id": source_id,
                "path": str(raw_path),
                "file_sha256": actual_sha,
                "reason": reasons[-1] if reasons else "matching_pass_review_missing",
            })
            continue
        accepted.append(SourceSpec(
            source_id=source_id,
            source_type="local_reviewed_agent2",
            agent2_model=agent2_model,
            run_id=run_id,
            path=str(raw_path),
            artifact_status="completed",
            audit_status="sha_pass",
            review_path=str(matching_review),
            expected_sha256=actual_sha,
        ))
    return accepted, pending


def prepare_manifest(manifest_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
    """Build canonical, lossless Agent3 input artifacts from a source manifest."""
    manifest_path = Path(manifest_path)
    output_dir = Path(output_dir)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if int(manifest.get("version", 0)) != 1:
        raise ValueError("source manifest version must be 1")
    specs = [SourceSpec.from_dict(item) for item in manifest.get("sources", [])]
    if not specs:
        raise ValueError("source manifest has no sources")

    entries: list[tuple[dict[str, Any], SourceProvenance]] = []
    source_counts: dict[str, dict[str, int]] = {}
    parse_exclusions: list[dict[str, Any]] = []
    for spec in specs:
        source_path = _resolve(manifest_path.parent, spec.path)
        assert source_path is not None
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        actual_sha = file_sha256(source_path)
        if spec.expected_sha256 and actual_sha != spec.expected_sha256.casefold():
            raise ValueError(f"source SHA-256 mismatch: {spec.source_id}")
        audit_status = _audit_status(spec, source_path, manifest_path.parent)
        counts = source_counts.setdefault(spec.source_id, {"raw": 0, "accepted": 0})
        with source_path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                counts["raw"] += 1
                provenance = SourceProvenance(
                    source_id=spec.source_id,
                    source_type=spec.source_type,
                    agent2_model=spec.agent2_model,
                    run_id=spec.run_id,
                    path=str(source_path),
                    line_number=line_number,
                    file_sha256=actual_sha,
                    audit_status=audit_status,
                    artifact_status=spec.artifact_status,
                )
                if spec.audit_status == "sha_pass" and audit_status != "sha_pass":
                    parse_exclusions.append({
                        "reason": audit_status,
                        "provenance": asdict(provenance),
                        "problem_name": "",
                    })
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    parse_exclusions.append({
                        "reason": "invalid_json",
                        "provenance": asdict(provenance),
                        "problem_name": "",
                    })
                    continue
                entries.append((row, provenance))

    result = canonicalize_rows(entries)
    result.exclusions.extend(parse_exclusions)
    result.exclusions.sort(
        key=lambda row: (
            row["provenance"]["source_id"],
            row["provenance"]["line_number"],
            row["reason"],
        )
    )
    for row in result.canonical_rows:
        source_counts[row["_agent2_provenance"]["source_id"]]["accepted"] += 1

    output_dir.mkdir(parents=True, exist_ok=True)
    canonical_path = write_jsonl(output_dir / "canonical_dossiers.jsonl", result.canonical_rows)
    duplicates_path = write_jsonl(output_dir / "duplicates.jsonl", result.duplicates)
    exclusions_path = write_jsonl(output_dir / "exclusions.jsonl", result.exclusions)
    output_manifest = {
        "version": 1,
        "kind": "agent3_canonical_input",
        "source_manifest": str(manifest_path.resolve()),
        "source_manifest_sha256": file_sha256(manifest_path),
        "canonical_dossiers": str(canonical_path.resolve()),
        "canonical_dossiers_sha256": file_sha256(canonical_path),
        "duplicates": str(duplicates_path.resolve()),
        "exclusions": str(exclusions_path.resolve()),
        "canonical_count": len(result.canonical_rows),
        "duplicate_count": len(result.duplicates),
        "exclusion_count": len(result.exclusions),
        "source_counts": source_counts,
    }
    manifest_out = output_dir / "input_manifest.json"
    manifest_out.write_text(
        json.dumps(output_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return output_manifest
