"""Fail-closed acceptance report for the repaired R5 reassessment pipeline."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .r5_io import R5DataError, read_json, read_jsonl, write_json
from .r5_schema import normalize_space


ACCEPTANCE_VERSION = "r5-reassessment-acceptance-v1"


def _breakthrough_item_ids(source_card_paths: list[Path]) -> set[str]:
    result: set[str] = set()
    seen: set[str] = set()
    for path in source_card_paths:
        for card in read_jsonl(path):
            item_id = normalize_space(card.get("item_id"))
            if not item_id or item_id in seen:
                raise R5DataError(
                    f"acceptance source cards have missing or duplicate ID {item_id!r}"
                )
            seen.add(item_id)
            if any(
                isinstance(source, dict)
                and normalize_space(source.get("relevance")).lower() == "exact"
                and normalize_space(source.get("source_quality")).lower() == "high"
                and source.get("breakthrough_evidence") is True
                for source in card.get("sources") or []
            ):
                result.add(item_id)
    return result


def build_reassessment_acceptance_report(
    *,
    reassessments_path: Path,
    dedup_dir: Path,
    aggregate_dir: Path,
    audit_dir: Path,
    extension2_source_card_paths: list[Path],
    output_path: Path,
    expected_extension2_breakthrough_n: int = 15,
    ordinary_audit_min: int = 60,
    ordinary_audit_max: int = 100,
) -> dict[str, Any]:
    rows = read_jsonl(reassessments_path)
    if not rows:
        raise R5DataError("acceptance cannot inspect an empty reassessment set")
    by_id = {normalize_space(row.get("item_id")): row for row in rows}
    if "" in by_id or len(by_id) != len(rows):
        raise R5DataError("acceptance reassessments have missing or duplicate item IDs")

    dedup_manifest = read_json(dedup_dir / "manifest.json")
    aggregate_manifest = read_json(aggregate_dir / "manifest.json")
    audit_manifest = read_json(audit_dir / "manifest.json")
    candidates = read_jsonl(dedup_dir / "candidate_pairs.jsonl")
    adjudications = read_jsonl(dedup_dir / "pair_adjudications.jsonl")
    duplicate_audit = read_jsonl(dedup_dir / "duplicate_candidate_audit.jsonl")
    breakthrough_keys = read_jsonl(
        audit_dir / "breakthrough/annotation_key.hidden.jsonl"
    )
    duplicate_keys = read_jsonl(
        audit_dir / "duplicates/annotation_key.hidden.jsonl"
    )

    extension2_breakthrough_ids = _breakthrough_item_ids(
        extension2_source_card_paths
    )
    audited_breakthrough_ids = {
        normalize_space(row.get("item_id")) for row in breakthrough_keys
    }
    candidate_pairs = {
        tuple(sorted((row["left_item_id"], row["right_item_id"])))
        for row in candidates
    }
    adjudicated_pairs = {
        tuple(sorted((row["left_item_id"], row["right_item_id"])))
        for row in adjudications
    }
    duplicate_audit_pairs = {
        tuple(sorted((row["left_item_id"], row["right_item_id"])))
        for row in duplicate_audit
    }
    blinded_duplicate_pairs = {
        tuple(sorted((row["left_item_id"], row["right_item_id"])))
        for row in duplicate_keys
    }

    invalid_open_ids = [
        row["item_id"]
        for row in rows
        if row.get("opportunity_category") == "ai_ready_open"
        and (
            normalize_space(row.get("maturity_class")).upper() not in {"A", "B"}
            or int(row["scientific_problem_solvedness"]["level"]) >= 4
        )
    ]
    non_ai_level4_ids = [
        item_id
        for item_id in extension2_breakthrough_ids
        if item_id in by_id
        and int(by_id[item_id]["scientific_problem_solvedness"]["level"]) >= 4
        and int(by_id[item_id]["ai_solvedness"]["level"])
        < int(by_id[item_id]["scientific_problem_solvedness"]["level"])
    ]
    sufficient_fractions = aggregate_manifest.get(
        "enabling_sufficient_fractions"
    ) or {}
    ordinary_n = int(audit_manifest.get("ordinary_stratified_audit_n") or 0)

    gates = {
        "extension2_breakthrough_count_matches_frozen_15": (
            len(extension2_breakthrough_ids)
            == expected_extension2_breakthrough_n
        ),
        "all_extension2_breakthrough_items_blind_audited": (
            extension2_breakthrough_ids <= audited_breakthrough_ids
        ),
        "non_ai_breakthrough_can_reach_scientific_level4": bool(
            non_ai_level4_ids
        ),
        "already_solved_never_marked_open": not invalid_open_ids,
        "solvedness_not_structurally_capped_below_level4": max(
            int(row["scientific_problem_solvedness"]["level"]) for row in rows
        ) >= 4,
        "enabling_sufficiency_not_near_saturated": bool(sufficient_fractions)
        and all(float(value) < 0.95 for value in sufficient_fractions.values()),
        "exact_duplicate_count_zero": int(
            dedup_manifest.get("exact_duplicates_remaining", -1)
        ) == 0,
        "family_split_leak_count_zero": int(
            dedup_manifest.get("family_split_leak_count", -1)
        ) == 0,
        "all_duplicate_candidates_machine_adjudicated": (
            candidate_pairs == adjudicated_pairs
        ),
        "all_duplicate_candidates_blind_audited": (
            candidate_pairs == duplicate_audit_pairs == blinded_duplicate_pairs
        ),
        "prevalence_and_enrichment_strictly_separated": (
            aggregate_manifest.get("role_separation_enforced") is True
            and aggregate_manifest.get("mixed_prevalence_summary_emitted") is False
            and aggregate_manifest.get(
                "enrichment_prevalence_interpretation_prohibited"
            ) is True
        ),
        "ordinary_audit_size_in_60_to_100": (
            ordinary_audit_min <= ordinary_n <= ordinary_audit_max
        ),
    }
    failed = sorted(name for name, passed in gates.items() if not passed)
    publication_blockers = [
        "two independent human reviews and disagreement adjudication pending"
    ]
    if dedup_manifest.get("prevalence_design_repair_required") is True:
        publication_blockers.append(
            "machine deduplication found at least one duplicate prevalence family; "
            "human duplicate adjudication and sampling-design repair are pending"
        )
    report = {
        "acceptance_version": ACCEPTANCE_VERSION,
        "machine_acceptance_pass": not failed,
        "publication_ready": False,
        "publication_blockers": publication_blockers,
        "gates": gates,
        "failed_machine_gates": failed,
        "counts": {
            "reassessment_items": len(rows),
            "extension2_breakthrough_items": len(extension2_breakthrough_ids),
            "extension2_non_ai_scientific_level4_items": len(non_ai_level4_ids),
            "duplicate_candidate_pairs": len(candidate_pairs),
            "prevalence_duplicate_families": int(
                dedup_manifest.get("prevalence_duplicate_family_count") or 0
            ),
            "ordinary_audit_items": ordinary_n,
        },
        "diagnostics": {
            "invalid_open_item_ids": invalid_open_ids,
            "extension2_breakthrough_item_ids": sorted(
                extension2_breakthrough_ids
            ),
            "extension2_non_ai_scientific_level4_item_ids": sorted(
                non_ai_level4_ids
            ),
            "extension2_breakthrough_missing_from_audit": sorted(
                extension2_breakthrough_ids - audited_breakthrough_ids
            ),
            "enabling_sufficient_fractions": sufficient_fractions,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_path, report)
    if failed:
        raise R5DataError(
            "R5 reassessment failed machine acceptance gates: "
            + ", ".join(failed)
        )
    return report
