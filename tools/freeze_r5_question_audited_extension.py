#!/usr/bin/env python3
"""Freeze retained and excluded queues after an R5 question-only audit."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aiproblem_founder.benchmark_agent.r5_io import (  # noqa: E402
    R5DataError,
    artifact_manifest,
    read_jsonl,
    write_json,
    write_jsonl,
)


VERSION = "r5-question-audited-extension-freeze-v1"


def _item_id(row: dict[str, Any]) -> str:
    return str((row.get("_r5") or {}).get("stable_problem_id") or "").strip()


def freeze_question_audited_extension(
    *, queue_path: Path, final_labels_path: Path, output_dir: Path
) -> dict[str, Any]:
    queue = read_jsonl(queue_path)
    labels = read_jsonl(final_labels_path)
    queue_ids = [_item_id(row) for row in queue]
    if not queue or any(not item_id for item_id in queue_ids):
        raise R5DataError("question-audited extension queue is empty or lacks item IDs")
    if len(queue_ids) != len(set(queue_ids)):
        raise R5DataError("question-audited extension queue repeats item IDs")
    by_label: dict[str, dict[str, Any]] = {}
    for row in labels:
        item_id = str(row.get("item_id") or "").strip()
        if not item_id or item_id in by_label:
            raise R5DataError(f"question-audit labels repeat item {item_id!r}")
        if row.get("question_only_review") is not True:
            raise R5DataError(f"{item_id}: leakage label is not question-only")
        disclosure = row.get("question_discloses_target_method")
        risk = str(row.get("method_disclosure_risk") or "").strip().lower()
        phrase = str(row.get("disclosed_method_phrase") or "").strip()
        if type(disclosure) is not bool:
            raise R5DataError(f"{item_id}: disclosure must be boolean")
        if disclosure and (risk not in {"medium", "high"} or not phrase):
            raise R5DataError(f"{item_id}: invalid disclosed-method label")
        if not disclosure and (risk not in {"none", "low"} or phrase):
            raise R5DataError(f"{item_id}: invalid retained label")
        by_label[item_id] = row
    if set(by_label) != set(queue_ids):
        raise R5DataError("question-audit labels do not exactly cover the extension queue")

    retained = []
    excluded = []
    for row, item_id in zip(queue, queue_ids):
        label = by_label[item_id]
        annotated = {
            **row,
            "_r5_pre_evidence": {
                **(row.get("_r5_pre_evidence") or {}),
                "question_only_leakage_review": {
                    "complete": True,
                    "question_discloses_target_method": label[
                        "question_discloses_target_method"
                    ],
                    "disclosed_method_phrase": label["disclosed_method_phrase"],
                    "method_disclosure_risk": label["method_disclosure_risk"],
                    "decision_source": label.get("decision_source"),
                    "review_model_ids": label.get("review_model_ids") or [],
                },
            },
        }
        (excluded if label["question_discloses_target_method"] else retained).append(
            annotated
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    retained_path = write_jsonl(output_dir / "retained_queue.jsonl", retained)
    retained_json_path = write_json(
        output_dir / "retained_queue.filtered.json", retained
    )
    excluded_path = write_jsonl(output_dir / "excluded_target_method_leakage.jsonl", excluded)
    field_counts = Counter(
        str((row.get("_r5") or {}).get("broad_field") or "") for row in retained
    )
    tractability_counts = Counter(
        int((row.get("_r5") or {}).get("agent1_tractability") or 0) for row in retained
    )
    manifest = artifact_manifest(
        {
            "input_queue": queue_path,
            "final_question_labels": final_labels_path,
            "retained_queue": retained_path,
            "retained_agent_input": retained_json_path,
            "excluded_queue": excluded_path,
        },
        version=VERSION,
        input_count=len(queue),
        retained_count=len(retained),
        excluded_count=len(excluded),
        retained_field_counts=dict(sorted(field_counts.items())),
        retained_tractability_counts={str(key): value for key, value in sorted(tractability_counts.items())},
        exact_label_coverage=True,
        probability_sample=False,
        permitted_use="class-balanced benchmark enrichment only",
        forbidden_use="maturity or bottleneck prevalence estimation",
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--final-labels", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(freeze_question_audited_extension(
        queue_path=args.queue,
        final_labels_path=args.final_labels,
        output_dir=args.output_dir,
    ), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
