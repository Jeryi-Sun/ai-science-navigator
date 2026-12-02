"""JSONL companion exports for General Solution managed runs."""
from __future__ import annotations

import csv
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

from ..shared.http_utils import sanitize_diagnostic


CSV_FIELDS = (
    "item_id", "canonical_problem", "domain", "topic_id",
    "general_solution_level", "general_solution_label", "scope_coverage",
    "dominant_solution_method", "independent_validation", "key_paper_titles",
    "key_paper_dois", "key_paper_urls", "solved_components",
    "remaining_named_scope", "reasoning", "confidence", "retrieved_at",
    "retrieval_cutoff",
)


def _atomic_text(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            value = dict(row)
            papers = value.get("key_papers") or []
            value["key_paper_titles"] = "; ".join(str(p.get("title") or "") for p in papers)
            value["key_paper_dois"] = "; ".join(str(p.get("doi") or "") for p in papers)
            value["key_paper_urls"] = "; ".join(str(p.get("url") or "") for p in papers)
            value["solved_components"] = "; ".join(value.get("solved_components") or [])
            value["remaining_named_scope"] = "; ".join(value.get("remaining_named_scope") or [])
            writer.writerow({field: value.get(field, "") for field in CSV_FIELDS})
    os.replace(temporary, path)


def write_summary(
    path: Path,
    rows: list[dict[str, Any]],
    *,
    status: str,
    total: int,
    failed: int,
    failed_items: dict[str, dict[str, Any]] | None = None,
    retry_attempts: dict[str, int] | None = None,
) -> None:
    levels = Counter(int(row["general_solution_level"]) for row in rows)
    methods = Counter(str(row["dominant_solution_method"]) for row in rows)
    lines = [
        "General Solution Agent (experimental fact-check branch)",
        f"status: {status}",
        f"completed: {len(rows)}/{total}",
        f"failed: {failed}",
        "levels: " + ", ".join(f"L{level}={levels[level]}" for level in range(1, 6)),
        "methods: " + ", ".join(f"{key}={value}" for key, value in sorted(methods.items())),
    ]
    if failed_items:
        lines.append("manual_review_items:")
        for item_id, failure in sorted(failed_items.items()):
            lines.append(
                f"  {item_id}: {failure.get('error_type', 'unknown')} "
                f"(extra_attempts={(retry_attempts or {}).get(item_id, 0)}): "
                f"{sanitize_diagnostic(failure.get('error', ''))}"
            )
    _atomic_text(path, "\n".join(lines) + "\n")


def write_json(path: Path, value: dict[str, Any]) -> None:
    _atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")
