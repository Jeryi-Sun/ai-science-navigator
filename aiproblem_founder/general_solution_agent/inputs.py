"""Strict input projection for the independent General Solution branch."""
from __future__ import annotations

import hashlib
import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any


IDENTITY_FIELDS = ("item_id", "canonical_problem", "domain", "topic_id")


@dataclass(frozen=True)
class LoadedInput:
    records: list[dict[str, str]]
    source_path: str
    source_sha256: str
    source_format: str


def _text(value: Any, field: str, position: int) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"input row {position} has empty {field}")
    return text


def _normalized_identity(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def stable_item_id(domain: str, canonical_problem: str) -> str:
    """Return the Agent3-compatible stable identifier without reading Agent3 data."""

    problem_key = "\0".join(
        (_normalized_identity(domain), _normalized_identity(canonical_problem))
    )
    digest = hashlib.sha256(("agent3-item-v1\0" + problem_key).encode("utf-8")).hexdigest()
    return "a3_" + digest[:24]


def _rows_from_bytes(raw: bytes, path: Path) -> tuple[list[dict[str, Any]], str]:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        rows: list[dict[str, Any]] = []
        for line_number, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"input JSONL row {line_number} must be an object")
            rows.append(row)
        return rows, "jsonl"
    if isinstance(parsed, dict) and isinstance(parsed.get("clusters"), list):
        rows = parsed["clusters"]
        source_format = "filtered_clusters_json"
    elif isinstance(parsed, dict) and path.suffix.casefold() == ".jsonl":
        rows = [parsed]
        source_format = "jsonl"
    elif isinstance(parsed, list):
        rows = parsed
        source_format = "json_array"
    else:
        raise ValueError("input must be JSONL, a JSON array, or an object with clusters")
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError("every input row must be an object")
    return list(rows), source_format


def load_input_records(path: str | Path, *, expected_count: int | None = None) -> LoadedInput:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    raw = source.read_bytes()
    rows, source_format = _rows_from_bytes(raw, source)
    if expected_count is not None and len(rows) != expected_count:
        raise ValueError(f"expected {expected_count} input rows, found {len(rows)}")
    records: list[dict[str, str]] = []
    seen: set[str] = set()
    for position, row in enumerate(rows, start=1):
        canonical_problem = _text(
            row.get("canonical_problem")
            or (row.get("canonical") or {}).get("canonical_problem"),
            "canonical_problem",
            position,
        )
        domain = _text(
            row.get("domain") or (row.get("canonical") or {}).get("domain"),
            "domain",
            position,
        )
        topic_id = _text(
            row.get("topic_id") or (row.get("canonical") or {}).get("topic_id"),
            "topic_id",
            position,
        )
        item_id = str(row.get("item_id") or "").strip() or stable_item_id(
            domain, canonical_problem
        )
        if item_id in seen:
            raise ValueError(f"duplicate item_id at input row {position}: {item_id}")
        seen.add(item_id)
        records.append({
            "item_id": item_id,
            "canonical_problem": canonical_problem,
            "domain": domain,
            "topic_id": topic_id,
        })
    return LoadedInput(
        records=records,
        source_path=str(source.resolve()),
        source_sha256=hashlib.sha256(raw).hexdigest(),
        source_format=source_format,
    )
