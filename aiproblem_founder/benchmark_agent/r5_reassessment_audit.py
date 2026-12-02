"""Blind human-audit packet exports for repaired R5 reassessment outputs."""
from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from .r5_io import R5DataError, artifact_manifest, read_jsonl, write_json, write_jsonl
from .r5_reassessment import ENABLING_DIMENSIONS, REASSESSMENT_VERSION
from .r5_schema import normalize_space


AUDIT_SCHEMA_VERSION = "r5-reassessment-human-audit-v1"


_AUDIT_README = """# R5 reassessment human audit

This directory contains three independent double-review packets:

- `breakthrough/`: every exact, high-quality source card marked as breakthrough evidence.
- `duplicates/`: every cross-family duplicate candidate considered by the deduplication gate.
- `ordinary_stratified/`: an ordinary-problem sample stratified by sample role, maturity class, and broad domain.

Reviewer A and reviewer B must work independently. Edit only the `human_*` fields and `notes` in the assigned `reviewer_*.jsonl` file. Do not open `annotation_key.hidden.jsonl` before both reviews are frozen.

For solvedness, assess the exact scientific question twice: first for any scientific method, then for AI-primary methods only. A level of 4 or 5 requires exact evidence of a major breakthrough. For enabling conditions, use only `absent`, `partial_or_weak`, or `sufficient`; `sufficient` means the condition can support an executable AI method now, not merely that a paper mentions it.

For duplicate candidates, mark the same family only when the scientific objective and endpoint match and the evaluation protocols are materially compatible. Shared DOI or similar wording alone is not sufficient.

Machine labels remain provisional until both reviewers agree or an adjudicator resolves the disagreement. Prevalence estimates remain blocked until the audit is complete.
"""


def _blind_id(kind: str, identity: str, seed: int) -> str:
    digest = hashlib.sha256(f"{seed}:{kind}:{identity}".encode("utf-8")).hexdigest()
    return f"audit_{digest[:16]}"


def _index(
    paths: list[Path], *, key_fn, source: str
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for path in paths:
        for row in read_jsonl(path):
            key = normalize_space(key_fn(row))
            if not key or key in result:
                raise R5DataError(f"{source}: missing or duplicate key {key!r}")
            result[key] = row
    return result


def _evidence_packet(
    row: dict[str, Any],
    card: dict[str, Any],
    dossier: dict[str, Any],
) -> dict[str, Any]:
    return {
        "research_question": row["research_question"],
        "broad_domain": row["broad_domain"],
        "domain": row["domain"],
        "sources": card.get("sources") or [],
        "evidence_dossier": {
            field: dossier.get(field)
            for field in (
                "problem_description",
                "search_space_evidence",
                "objective_function_evidence",
                "data_or_simulator_evidence",
                "existing_ai_attempts",
                "current_bottlenecks",
                "validation_path",
            )
        },
    }


def _ordinary_sample(
    rows: list[dict[str, Any]], *, target_n: int, seed: int
) -> list[dict[str, Any]]:
    if target_n <= 0 or target_n > len(rows):
        raise R5DataError(
            f"ordinary audit target_n={target_n} is invalid for {len(rows)} rows"
        )
    rng = random.Random(seed)
    strata: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        strata[
            (
                normalize_space(row.get("sample_role")),
                normalize_space(row.get("maturity_class")).upper(),
                normalize_space(row.get("broad_domain")),
            )
        ].append(row)
    for values in strata.values():
        values.sort(key=lambda row: row["item_id"])
        rng.shuffle(values)
    keys = sorted(strata)
    rng.shuffle(keys)
    selected: list[dict[str, Any]] = []
    while len(selected) < target_n:
        progress = False
        for key in keys:
            if strata[key] and len(selected) < target_n:
                selected.append(strata[key].pop())
                progress = True
        if not progress:
            break
    if len(selected) != target_n:
        raise R5DataError(f"ordinary audit sampled {len(selected)} of {target_n}")
    return selected


def _write_double_blind(
    *,
    output_dir: Path,
    packets: list[dict[str, Any]],
    key_rows: list[dict[str, Any]],
    source_name: str,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    reviewer_a = write_jsonl(output_dir / "reviewer_a.jsonl", packets)
    reviewer_b = write_jsonl(output_dir / "reviewer_b.jsonl", packets)
    source_snapshot = write_jsonl(
        output_dir / "source_snapshot.jsonl",
        [
            {
                key: value
                for key, value in row.items()
                if not key.startswith("human_") and key not in {"notes"}
            }
            for row in packets
        ],
    )
    hidden_key = write_jsonl(output_dir / "annotation_key.hidden.jsonl", key_rows)
    paths = {
        "reviewer_a": reviewer_a,
        "reviewer_b": reviewer_b,
        "source_snapshot": source_snapshot,
        "annotation_key": hidden_key,
    }
    manifest = artifact_manifest(
        paths,
        audit_schema_version=AUDIT_SCHEMA_VERSION,
        audit_type=source_name,
        item_count=len(packets),
        independent_reviewers=2,
        labels_initially_blank=True,
    )
    write_json(output_dir / "manifest.json", manifest)
    return paths


def export_reassessment_audit_packets(
    *,
    reassessments_path: Path,
    duplicate_candidates_path: Path,
    source_card_paths: list[Path],
    dossier_paths: list[Path],
    output_dir: Path,
    ordinary_n: int = 80,
    seed: int = 20260717,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    readme_path = output_dir / "README.md"
    readme_path.write_text(_AUDIT_README, encoding="utf-8")
    rows = read_jsonl(reassessments_path)
    by_id = {
        normalize_space(row.get("item_id")): row for row in rows
    }
    if not rows or len(by_id) != len(rows) or "" in by_id:
        raise R5DataError("reassessment audit input has missing or duplicate item IDs")
    if any(row.get("reassessment_version") != REASSESSMENT_VERSION for row in rows):
        raise R5DataError("reassessment audit input mixes schema versions")
    cards = _index(
        source_card_paths,
        key_fn=lambda row: row.get("item_id"),
        source="audit source cards",
    )
    dossiers = _index(
        dossier_paths,
        key_fn=lambda row: (row.get("_r5_web_evidence") or {}).get("item_id"),
        source="audit dossiers",
    )
    if not set(by_id) <= set(cards) or not set(by_id) <= set(dossiers):
        raise R5DataError("audit source-card or dossier coverage is incomplete")

    breakthrough_rows = sorted(
        [row for row in rows if row.get("breakthrough_review_required") is True],
        key=lambda row: row["item_id"],
    )
    breakthrough_packets: list[dict[str, Any]] = []
    breakthrough_keys: list[dict[str, Any]] = []
    for row in breakthrough_rows:
        item_id = row["item_id"]
        annotation_id = _blind_id("breakthrough", item_id, seed)
        breakthrough_packets.append({
            "annotation_id": annotation_id,
            **_evidence_packet(row, cards[item_id], dossiers[item_id]),
            "human_scientific_problem_solvedness": None,
            "human_ai_solvedness": None,
            "human_breakthrough_is_exact_solution": None,
            "human_disposition": "",
            "human_evidence_urls": [],
            "human_confidence": None,
            "notes": "",
        })
        breakthrough_keys.append({
            "annotation_id": annotation_id,
            "item_id": item_id,
            "machine_scientific_problem_solvedness": row[
                "scientific_problem_solvedness"
            ],
            "machine_ai_solvedness": row["ai_solvedness"],
            "machine_opportunity_category": row["opportunity_category"],
            "breakthrough_source_urls": row["breakthrough_source_urls"],
        })

    duplicate_rows = read_jsonl(duplicate_candidates_path)
    duplicate_packets: list[dict[str, Any]] = []
    duplicate_keys: list[dict[str, Any]] = []
    duplicate_item_ids: set[str] = set()
    for pair in duplicate_rows:
        left_id = normalize_space(pair.get("left_item_id"))
        right_id = normalize_space(pair.get("right_item_id"))
        if left_id not in by_id or right_id not in by_id:
            raise R5DataError("duplicate audit pair references an unknown item")
        duplicate_item_ids.update((left_id, right_id))
        identity = "::".join(sorted((left_id, right_id)))
        annotation_id = _blind_id("duplicate", identity, seed)
        visible_fields = (
            "research_question",
            "broad_domain",
            "domain",
            "scientific_objective",
            "target_endpoint",
            "evaluation_protocol",
            "source_dois",
        )
        duplicate_packets.append({
            "annotation_id": annotation_id,
            "candidate_reasons": pair.get("candidate_reasons") or [],
            "shared_dois": pair.get("shared_dois") or [],
            "semantic_similarity": pair.get("semantic_similarity"),
            "left_item": {
                field: by_id[left_id].get(field) for field in visible_fields
            },
            "right_item": {
                field: by_id[right_id].get(field) for field in visible_fields
            },
            "human_same_family": None,
            "human_matched_objective": None,
            "human_matched_endpoint": None,
            "human_matched_evaluation_protocol": None,
            "human_confidence": None,
            "notes": "",
        })
        duplicate_keys.append({
            "annotation_id": annotation_id,
            "left_item_id": left_id,
            "right_item_id": right_id,
            "machine_same_family": pair.get("same_family"),
            "machine_confidence": pair.get("confidence"),
            "machine_reasoning": pair.get("reasoning"),
        })

    excluded_ids = {
        row["item_id"] for row in breakthrough_rows
    } | duplicate_item_ids
    ordinary_pool = [row for row in rows if row["item_id"] not in excluded_ids]
    ordinary_rows = _ordinary_sample(ordinary_pool, target_n=ordinary_n, seed=seed)
    ordinary_packets: list[dict[str, Any]] = []
    ordinary_keys: list[dict[str, Any]] = []
    for row in ordinary_rows:
        item_id = row["item_id"]
        annotation_id = _blind_id("ordinary", item_id, seed)
        ordinary_packets.append({
            "annotation_id": annotation_id,
            **_evidence_packet(row, cards[item_id], dossiers[item_id]),
            "human_scientific_problem_solvedness": None,
            "human_ai_solvedness": None,
            "human_enabling_conditions": {
                dimension: "" for dimension in ENABLING_DIMENSIONS
            },
            "human_maturity_class": "",
            "human_primary_bottleneck": "",
            "human_confidence": None,
            "notes": "",
        })
        ordinary_keys.append({
            "annotation_id": annotation_id,
            "item_id": item_id,
            "sample_role": row["sample_role"],
            "machine_scientific_problem_solvedness": row[
                "scientific_problem_solvedness"
            ],
            "machine_ai_solvedness": row["ai_solvedness"],
            "machine_enabling_conditions": row["enabling_conditions"],
            "machine_maturity_class": row["maturity_class"],
            "machine_opportunity_category": row["opportunity_category"],
        })

    random.Random(seed).shuffle(breakthrough_packets)
    random.Random(seed + 1).shuffle(duplicate_packets)
    random.Random(seed + 2).shuffle(ordinary_packets)
    breakthrough_paths = _write_double_blind(
        output_dir=output_dir / "breakthrough",
        packets=breakthrough_packets,
        key_rows=breakthrough_keys,
        source_name="all_exact_breakthrough_candidates",
    )
    duplicate_paths = _write_double_blind(
        output_dir=output_dir / "duplicates",
        packets=duplicate_packets,
        key_rows=duplicate_keys,
        source_name="all_cross_family_duplicate_candidates",
    )
    ordinary_paths = _write_double_blind(
        output_dir=output_dir / "ordinary_stratified",
        packets=ordinary_packets,
        key_rows=ordinary_keys,
        source_name="stratified_ordinary_reassessment_audit",
    )
    manifest = artifact_manifest(
        {
            "audit_protocol": readme_path,
            "reassessments": reassessments_path,
            "duplicate_candidates": duplicate_candidates_path,
            "breakthrough_reviewer_a": breakthrough_paths["reviewer_a"],
            "duplicate_reviewer_a": duplicate_paths["reviewer_a"],
            "ordinary_reviewer_a": ordinary_paths["reviewer_a"],
        },
        audit_schema_version=AUDIT_SCHEMA_VERSION,
        seed=seed,
        breakthrough_audit_n=len(breakthrough_packets),
        duplicate_pair_audit_n=len(duplicate_packets),
        ordinary_stratified_audit_n=len(ordinary_packets),
        ordinary_target_range_satisfied=60 <= len(ordinary_packets) <= 100,
        all_breakthrough_candidates_included=(
            len(breakthrough_packets) == len(breakthrough_rows)
        ),
        all_duplicate_candidates_included=(
            len(duplicate_packets) == len(duplicate_rows)
        ),
        human_audit_pending=True,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest
