"""Strict, deterministic I/O helpers for the R5 benchmark."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


class R5DataError(ValueError):
    """Raised when an R5 artifact is malformed or violates a frozen invariant."""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(source)
    rows: list[dict[str, Any]] = []
    with source.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                raise R5DataError(f"invalid JSON at {source}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise R5DataError(
                    f"expected JSON object at {source}:{line_number}, got {type(row).__name__}"
                )
            rows.append(row)
    return rows


def read_json(path: str | Path) -> Any:
    source = Path(path)
    try:
        return json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise R5DataError(f"invalid JSON at {source}: {exc}") from exc


def atomic_write_text(path: str | Path, text: str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(target)
    return target


def write_json(path: str | Path, value: Any) -> Path:
    return atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> Path:
    encoded = [json.dumps(row, ensure_ascii=False, sort_keys=True) for row in rows]
    return atomic_write_text(path, "\n".join(encoded) + ("\n" if encoded else ""))


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    return {
        "path": str(source.resolve()),
        "bytes": source.stat().st_size,
        "sha256": sha256_file(source),
    }


def artifact_manifest(paths: dict[str, str | Path], **metadata: Any) -> dict[str, Any]:
    return {
        "created_at": now_iso(),
        "artifacts": {name: file_record(path) for name, path in sorted(paths.items())},
        **metadata,
    }


RUN_CONTRACT_VERSION = "r5-hash-bound-run-contract-v1"


def ensure_hash_bound_run_contract(
    path: str | Path,
    *,
    inputs: dict[str, str | Path],
    config: dict[str, Any],
    existing_outputs: Iterable[str | Path] = (),
) -> Path:
    """Freeze resumable-run inputs before the first external call.

    A cell identifier alone cannot prove that an existing output was produced from the
    current frozen inputs. The contract deliberately excludes absolute paths so an
    identical run can be synchronized between machines, while binding every logical
    input by byte count and SHA256 plus all caller-supplied run parameters.
    """
    target = Path(path)
    normalized_config = json.loads(
        json.dumps(config, ensure_ascii=False, sort_keys=True)
    )
    current = {
        "contract_version": RUN_CONTRACT_VERSION,
        "inputs": {
            name: {
                "bytes": Path(source).stat().st_size,
                "sha256": sha256_file(source),
            }
            for name, source in sorted(inputs.items())
        },
        "config": normalized_config,
    }
    if target.exists():
        existing = read_json(target)
        if existing != current:
            raise R5DataError(
                f"run contract mismatch at {target}; use a new output directory"
            )
        return target
    nonempty_outputs = [
        str(output)
        for output in existing_outputs
        if Path(output).exists() and Path(output).stat().st_size > 0
    ]
    if nonempty_outputs:
        raise R5DataError(
            "existing resumable outputs have no hash-bound run contract: "
            + ", ".join(nonempty_outputs)
        )
    return write_json(target, current)
