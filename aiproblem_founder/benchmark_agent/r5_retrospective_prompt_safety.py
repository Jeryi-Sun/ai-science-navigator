"""Remove target-paper identity strings before RQ5.5 proxy packet export."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .r5_io import R5DataError, artifact_manifest, read_jsonl, sha256_file, write_json, write_jsonl
from .r5_schema import normalize_space


VERSION = "r5-retrospective-proxy-prompt-safety-v1"
VISIBLE_TEXT_FIELDS = (
    "pre_solution_research_question",
    "methods_excerpt",
    "results_excerpt",
)


def _canonical_doi(value: Any) -> str:
    doi = normalize_space(value).lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if doi.startswith(prefix):
            doi = doi[len(prefix):].strip()
    return doi.rstrip(".,;)")


def _title_pattern(title: str) -> re.Pattern[str]:
    tokens = normalize_space(title).split()
    if not tokens:
        raise R5DataError("retrospective prompt safety requires a target_title")
    return re.compile(r"\s+".join(re.escape(token) for token in tokens), re.IGNORECASE)


def _redact_identity(text: Any, *, title: str, doi: str) -> tuple[str, list[str]]:
    redacted = str(text or "")
    matches: list[str] = []
    if doi:
        redacted, count = re.subn(re.escape(doi), "[TARGET_DOI_REDACTED]", redacted, flags=re.I)
        if count:
            matches.extend(["target_doi"] * count)
    redacted, count = _title_pattern(title).subn("[TARGET_TITLE_REDACTED]", redacted)
    if count:
        matches.extend(["target_title"] * count)
    return redacted, matches


def _remaining_identity_matches(text: Any, *, title: str, doi: str) -> list[str]:
    value = str(text or "")
    matches: list[str] = []
    if doi and doi in value.lower():
        matches.append("target_doi")
    normalized_title = normalize_space(title).casefold()
    if normalized_title and normalized_title in normalize_space(value).casefold():
        matches.append("target_title")
    return matches


def sanitize_retrospective_proxy_source(
    *, source_path: Path, output_dir: Path, expected_items: int = 26,
) -> dict[str, Any]:
    """Write a hash-bound source snapshot whose prompt-visible fields contain no target identity."""
    rows = read_jsonl(source_path)
    if len(rows) != expected_items:
        raise R5DataError(
            f"retrospective prompt safety expected {expected_items} rows, found {len(rows)}"
        )
    seen: set[str] = set()
    sanitized: list[dict[str, Any]] = []
    provenance: list[dict[str, Any]] = []
    remaining: list[dict[str, Any]] = []
    for row in rows:
        annotation_id = normalize_space(row.get("annotation_id"))
        if not annotation_id or annotation_id in seen:
            raise R5DataError("retrospective prompt safety found a missing or duplicate annotation_id")
        seen.add(annotation_id)
        title = normalize_space(row.get("target_title"))
        doi = _canonical_doi(row.get("target_doi"))
        if not title:
            raise R5DataError(f"{annotation_id}: target_title is required for identity audit")
        clean = dict(row)
        item_redactions: list[dict[str, Any]] = []
        for field in VISIBLE_TEXT_FIELDS:
            clean[field], match_types = _redact_identity(
                row.get(field), title=title, doi=doi
            )
            if match_types:
                item_redactions.append({
                    "field": field,
                    "match_types": match_types,
                    "redaction_count": len(match_types),
                })
            for match_type in _remaining_identity_matches(
                clean[field], title=title, doi=doi
            ):
                remaining.append({
                    "annotation_id": annotation_id,
                    "field": field,
                    "match_type": match_type,
                })
        sanitized.append(clean)
        provenance.append({
            "annotation_id": annotation_id,
            "redactions": item_redactions,
            "redaction_count": sum(item["redaction_count"] for item in item_redactions),
            "post_sanitization_identity_leak_count": sum(
                item["annotation_id"] == annotation_id for item in remaining
            ),
        })
    if remaining:
        raise R5DataError(
            f"retrospective prompt safety left {len(remaining)} target-identity matches"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    source_output = write_jsonl(output_dir / "source_snapshot.prompt_safe.jsonl", sanitized)
    provenance_path = write_jsonl(
        output_dir / "identity_redaction_provenance.jsonl", provenance
    )
    redaction_count = sum(row["redaction_count"] for row in provenance)
    manifest = artifact_manifest(
        {
            "input_source": source_path,
            "prompt_safe_source": source_output,
            "redaction_provenance": provenance_path,
        },
        version=VERSION,
        item_count=len(sanitized),
        visible_text_fields=list(VISIBLE_TEXT_FIELDS),
        redacted_identity_types=["target_doi", "target_title"],
        redaction_count=redaction_count,
        redacted_item_count=sum(row["redaction_count"] > 0 for row in provenance),
        remaining_identity_leak_count=0,
        target_identity_visible=False,
        in_place_edit=False,
        complete=True,
    )
    manifest["source_sha256"] = sha256_file(source_output)
    write_json(output_dir / "identity_leakage_audit.json", manifest)
    return manifest
