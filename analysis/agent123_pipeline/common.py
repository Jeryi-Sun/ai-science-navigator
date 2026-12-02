"""Shared deterministic utilities for the Agent1-Agent3 analysis pipeline."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import tempfile
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence


VALID_QUESTION_TYPES: tuple[str, ...] = (
    "empirical",
    "methodological",
    "mechanistic",
    "applied",
    "theoretical",
)
QUALITY_QUESTION_TYPES: tuple[str, ...] = ("missing", "invalid")
ALL_QUESTION_TYPES: tuple[str, ...] = VALID_QUESTION_TYPES + QUALITY_QUESTION_TYPES


class AnalysisError(RuntimeError):
    """Fail-closed exception for source, schema, or reconciliation errors."""


def normalize_identity(value: Any) -> str:
    """Normalize identity text without changing the preserved raw value."""

    normalized = unicodedata.normalize("NFKC", str(value or ""))
    return " ".join(normalized.casefold().split())


def entity_key(domain: Any, question: Any) -> str:
    """Stable cross-stage identity at domain + problem grain."""

    domain_norm = normalize_identity(domain)
    question_norm = normalize_identity(question)
    if not domain_norm or not question_norm:
        raise AnalysisError("entity_key requires non-empty domain and question")
    return f"{domain_norm}\0{question_norm}"


def stable_item_id(domain: Any, question: Any) -> str:
    digest = hashlib.sha256(
        ("agent3-item-v1\0" + entity_key(domain, question)).encode("utf-8")
    ).hexdigest()
    return "a3_" + digest[:24]


def classify_question_type(raw: Any) -> tuple[str, str]:
    """Return (analysis_type, raw_text) with no silent typo correction."""

    raw_text = str(raw or "").strip()
    if not raw_text:
        return "missing", raw_text
    if raw_text in VALID_QUESTION_TYPES:
        return raw_text, raw_text
    return "invalid", raw_text


def safe_div(numerator: int | float, denominator: int | float) -> float | None:
    if not denominator:
        return None
    return float(numerator) / float(denominator)


def pct(numerator: int | float, denominator: int | float) -> float | None:
    ratio = safe_div(numerator, denominator)
    return None if ratio is None else ratio * 100.0


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: str | Path) -> Any:
    source = Path(path)
    try:
        return json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AnalysisError(f"cannot read valid JSON from {source}: {exc}") from exc


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    source = Path(path)
    try:
        with source.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise AnalysisError(
                        f"invalid JSONL at {source}:{line_number}: {exc}"
                    ) from exc
                if not isinstance(value, dict):
                    raise AnalysisError(
                        f"expected JSON object at {source}:{line_number}, got {type(value).__name__}"
                    )
                yield value
    except OSError as exc:
        raise AnalysisError(f"cannot read JSONL {source}: {exc}") from exc


def resolve_path(project_root: str | Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else Path(project_root) / path


def atomic_write_text(path: str | Path, text: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, target)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def atomic_write_json(path: str | Path, value: Any) -> None:
    atomic_write_text(
        path,
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple, set)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True).replace(
            "\0", "\\0"
        )
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return ""
    if isinstance(value, str):
        # Python 3.10's csv writer rejects NUL even with standard quoting.
        # Entity keys intentionally use NUL internally, so export a visible,
        # reversible escape while keeping the working SQLite value unchanged.
        return value.replace("\0", "\\0")
    return value


def write_csv(
    path: str | Path,
    rows: Sequence[Mapping[str, Any]],
    fieldnames: Sequence[str] | None = None,
) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        seen: set[str] = set()
        columns: list[str] = []
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.add(key)
                    columns.append(key)
        fieldnames = columns
    fd, temp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({key: _csv_value(row.get(key)) for key in fieldnames})
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, target)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def count_by(rows: Iterable[Mapping[str, Any]], *keys: str) -> list[dict[str, Any]]:
    counts: dict[tuple[Any, ...], int] = {}
    for row in rows:
        group = tuple(row.get(key) for key in keys)
        counts[group] = counts.get(group, 0) + 1
    result = [
        {**dict(zip(keys, group)), "count": count}
        for group, count in counts.items()
    ]
    return sorted(result, key=lambda row: tuple(str(row.get(key, "")) for key in keys))


@dataclass(frozen=True)
class SourceFingerprint:
    source_id: str
    role: str
    path: str
    size_bytes: int
    mtime_ns: int
    sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fingerprint_source(source_id: str, role: str, path: str | Path) -> SourceFingerprint:
    source = Path(path)
    if not source.is_file():
        raise AnalysisError(f"required source is missing: {source}")
    stat = source.stat()
    return SourceFingerprint(
        source_id=source_id,
        role=role,
        path=str(source.resolve()),
        size_bytes=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
        sha256=sha256_file(source),
    )


def assert_source_unchanged(before: SourceFingerprint) -> SourceFingerprint:
    after = fingerprint_source(before.source_id, before.role, before.path)
    if (
        before.size_bytes != after.size_bytes
        or before.mtime_ns != after.mtime_ns
        or before.sha256 != after.sha256
    ):
        raise AnalysisError(f"source_changed_during_snapshot: {before.path}")
    return after
