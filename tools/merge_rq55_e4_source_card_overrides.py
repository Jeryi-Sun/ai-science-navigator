#!/usr/bin/env python3
"""Replace empty RQ5.5 E4 cards with hash-bound supplemental cards."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aiproblem_founder.benchmark_agent.r5_io import (
    R5DataError,
    artifact_manifest,
    read_jsonl,
    write_json,
    write_jsonl,
)
from aiproblem_founder.benchmark_agent.r5_schema import normalize_space


VERSION = "r5-rq55-e4-source-card-empty-override-merge-v1"


def _index(path: Path) -> dict[str, dict[str, Any]]:
    rows = read_jsonl(path)
    indexed = {
        normalize_space(row.get("item_id")): row
        for row in rows
        if normalize_space(row.get("item_id"))
    }
    if not rows or len(indexed) != len(rows):
        raise R5DataError(f"missing or duplicate E4 item_id in {path}")
    return indexed


def merge_empty_source_card_overrides(
    *,
    base_path: Path,
    override_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    base = _index(base_path)
    override = _index(override_path)
    if not set(override).issubset(base):
        raise R5DataError("E4 override contains unknown item IDs")
    for item_id, row in override.items():
        if base[item_id].get("sources"):
            raise R5DataError(f"{item_id}: E4 override may replace only an empty base card")
        sources = row.get("sources")
        if not isinstance(sources, list) or len(sources) < 2:
            raise R5DataError(f"{item_id}: E4 override requires at least two sources")
        base[item_id] = row

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = write_jsonl(
        output_dir / "e4_source_cards.jsonl",
        [base[item_id] for item_id in sorted(base)],
    )
    manifest = artifact_manifest(
        {
            "base_source_cards": base_path,
            "override_source_cards": override_path,
            "merged_source_cards": output_path,
        },
        version=VERSION,
        item_count=len(base),
        override_count=len(override),
        eligible_item_count=sum(
            len(row.get("sources") or []) >= 2 for row in base.values()
        ),
        override_policy="replace_empty_base_cards_only",
        effect_statistics_used=False,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--override", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    result = merge_empty_source_card_overrides(
        base_path=Path(args.base),
        override_path=Path(args.override),
        output_dir=Path(args.output_dir),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
