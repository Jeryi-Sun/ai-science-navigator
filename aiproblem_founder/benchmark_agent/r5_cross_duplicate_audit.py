"""Blind audit packet for every candidate from a joint family-dedup run."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from .r5_family_dedup import materialize_family_assignments
from .r5_io import (
    R5DataError,
    artifact_manifest,
    read_jsonl,
    write_json,
    write_jsonl,
)
from .r5_reassessment_audit import (
    AUDIT_SCHEMA_VERSION,
    _blind_id,
    _write_double_blind,
)
from .r5_schema import normalize_space


VERSION = "r5-cross-family-duplicate-audit-v1"
VISIBLE_FIELDS = (
    "research_question",
    "broad_domain",
    "domain",
    "scientific_objective",
    "target_endpoint",
    "evaluation_protocol",
    "source_dois",
)


def export_cross_duplicate_audit(
    *,
    reassessments_path: Path,
    duplicate_candidates_path: Path,
    output_dir: Path,
    seed: int = 20260723,
) -> dict[str, Any]:
    reassessments = read_jsonl(reassessments_path)
    by_id = {
        normalize_space(row.get("item_id")): row for row in reassessments
    }
    if not reassessments or "" in by_id or len(by_id) != len(reassessments):
        raise R5DataError("joint reassessments have missing or duplicate item IDs")
    pairs = read_jsonl(duplicate_candidates_path)
    if not pairs:
        raise R5DataError("joint family dedup produced no duplicate candidates")

    packets: list[dict[str, Any]] = []
    keys: list[dict[str, Any]] = []
    identities: set[str] = set()
    for pair in pairs:
        left_id = normalize_space(pair.get("left_item_id"))
        right_id = normalize_space(pair.get("right_item_id"))
        if left_id not in by_id or right_id not in by_id or left_id == right_id:
            raise R5DataError("duplicate candidate references invalid joint item IDs")
        identity = "::".join(sorted((left_id, right_id)))
        if identity in identities:
            raise R5DataError(f"duplicate candidate pair repeats: {identity}")
        identities.add(identity)
        annotation_id = _blind_id("cross_duplicate", identity, seed)
        packets.append({
            "annotation_id": annotation_id,
            "candidate_reasons": pair.get("candidate_reasons") or [],
            "shared_dois": pair.get("shared_dois") or [],
            "semantic_similarity": pair.get("semantic_similarity"),
            "left_item": {
                field: by_id[left_id].get(field) for field in VISIBLE_FIELDS
            },
            "right_item": {
                field: by_id[right_id].get(field) for field in VISIBLE_FIELDS
            },
            "human_same_family": None,
            "human_matched_objective": None,
            "human_matched_endpoint": None,
            "human_matched_evaluation_protocol": None,
            "human_confidence": None,
            "notes": "",
        })
        keys.append({
            "annotation_id": annotation_id,
            "left_item_id": left_id,
            "right_item_id": right_id,
            "machine_same_family": pair.get("same_family"),
            "machine_confidence": pair.get("confidence"),
            "machine_reasoning": pair.get("reasoning"),
        })

    random.Random(seed).shuffle(packets)
    paths = _write_double_blind(
        output_dir=output_dir / "duplicates",
        packets=packets,
        key_rows=keys,
        source_name="all_joint_cross_family_duplicate_candidates",
    )
    manifest = artifact_manifest(
        {
            "joint_reassessments": reassessments_path,
            "duplicate_candidates": duplicate_candidates_path,
            "source_snapshot": paths["source_snapshot"],
            "annotation_key": paths["annotation_key"],
        },
        version=VERSION,
        audit_schema_version=AUDIT_SCHEMA_VERSION,
        seed=seed,
        joint_item_count=len(reassessments),
        duplicate_pair_audit_n=len(packets),
        all_duplicate_candidates_included=len(packets) == len(pairs),
        model_proxy_audit_pending=True,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def apply_cross_duplicate_audit(
    *,
    reassessments_path: Path,
    duplicate_candidates_path: Path,
    audit_root: Path,
    output_dir: Path,
    targeted_override_path: Path | None = None,
) -> dict[str, Any]:
    """Re-materialize families from complete blind-review duplicate decisions."""
    packet_dir = audit_root / "duplicates"
    keys = read_jsonl(packet_dir / "annotation_key.hidden.jsonl")
    agreements = read_jsonl(packet_dir / "agreed_labels.jsonl")
    disagreement_sources = read_jsonl(
        packet_dir / "adjudicator_source_snapshot.jsonl"
    )
    adjudicated = read_jsonl(packet_dir / "adjudicator.jsonl")
    key_by_id = {
        normalize_space(row.get("annotation_id")): row for row in keys
    }
    label_rows = [*agreements, *adjudicated]
    label_by_id = {
        normalize_space(row.get("annotation_id")): row for row in label_rows
    }
    override_ids: set[str] = set()
    if targeted_override_path is not None:
        overrides = read_jsonl(targeted_override_path)
        override_by_id = {
            normalize_space(row.get("annotation_id")): row for row in overrides
        }
        if (
            not overrides
            or "" in override_by_id
            or len(override_by_id) != len(overrides)
            or not set(override_by_id) <= set(label_by_id)
        ):
            raise R5DataError("targeted duplicate overrides are missing or unknown")
        label_by_id.update(override_by_id)
        override_ids = set(override_by_id)
    disagreement_ids = {
        normalize_space(row.get("annotation_id")) for row in disagreement_sources
    }
    adjudicated_ids = {
        normalize_space(row.get("annotation_id")) for row in adjudicated
    }
    if (
        not keys
        or "" in key_by_id
        or len(key_by_id) != len(keys)
        or "" in label_by_id
        or len(label_by_id) != len(label_rows)
        or set(key_by_id) != set(label_by_id)
        or disagreement_ids != adjudicated_ids
    ):
        raise R5DataError("cross-duplicate final labels do not cover hidden keys")

    candidates = read_jsonl(duplicate_candidates_path)
    candidate_by_pair = {
        tuple(sorted((
            normalize_space(row.get("left_item_id")),
            normalize_space(row.get("right_item_id")),
        ))): row
        for row in candidates
    }
    if (
        not candidates
        or any(not all(pair) for pair in candidate_by_pair)
        or len(candidate_by_pair) != len(candidates)
    ):
        raise R5DataError("duplicate candidates have missing or repeated pairs")

    decisions: list[dict[str, Any]] = []
    for annotation_id, key in key_by_id.items():
        pair = tuple(sorted((
            normalize_space(key.get("left_item_id")),
            normalize_space(key.get("right_item_id")),
        )))
        if pair not in candidate_by_pair:
            raise R5DataError(f"hidden duplicate key references unknown pair {pair}")
        label = label_by_id[annotation_id]
        same_family = label.get("human_same_family")
        facets = (
            label.get("human_matched_objective"),
            label.get("human_matched_endpoint"),
            label.get("human_matched_evaluation_protocol"),
        )
        confidence = label.get("human_confidence")
        if (
            type(same_family) is not bool
            or any(type(value) is not bool for value in facets)
            or (same_family and not all(facets))
            or isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not 0 <= float(confidence) <= 1
        ):
            raise R5DataError(f"invalid final duplicate label {annotation_id}")
        decisions.append({
            **candidate_by_pair[pair],
            "same_family": same_family,
            "matched_objective": facets[0],
            "matched_endpoint": facets[1],
            "matched_evaluation_protocol": facets[2],
            "confidence": float(confidence),
            "reasoning": normalize_space(label.get("notes")),
            "adjudication_backend": label.get("decision_source") or (
                "targeted_exact_duplicate_reaudit"
                if annotation_id in override_ids
                else
                "independent_model_adjudication"
                if annotation_id in disagreement_ids
                else "independent_review_agreement"
            ),
            "annotation_id": annotation_id,
        })
    if len(decisions) != len(candidate_by_pair):
        raise R5DataError("final duplicate decisions do not cover all candidates")

    family = materialize_family_assignments(
        read_jsonl(reassessments_path), decisions, merge_confidence=0.0
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    decision_path = write_jsonl(output_dir / "final_pair_decisions.jsonl", decisions)
    all_path = write_jsonl(
        output_dir / "all_items_with_family.jsonl", family["all_items"]
    )
    retained_path = write_jsonl(
        output_dir / "deduplicated_items.jsonl", family["retained_items"]
    )
    merged_path = write_jsonl(
        output_dir / "merged_duplicates.jsonl", family["merged_duplicates"]
    )
    manifest = artifact_manifest(
        ({
            "reassessments": reassessments_path,
            "duplicate_candidates": duplicate_candidates_path,
            "annotation_key": packet_dir / "annotation_key.hidden.jsonl",
            "agreed_labels": packet_dir / "agreed_labels.jsonl",
            "adjudicator_labels": packet_dir / "adjudicator.jsonl",
            "final_pair_decisions": decision_path,
            "all_items_with_family": all_path,
            "deduplicated_items": retained_path,
            "merged_duplicates": merged_path,
        } | ({"targeted_override_labels": targeted_override_path}
             if targeted_override_path is not None else {})),
        version=VERSION,
        audit_complete=True,
        candidate_pair_count=len(decisions),
        review_agreement_count=len(agreements),
        adjudicated_disagreement_count=len(adjudicated),
        targeted_override_count=len(override_ids),
        final_same_family_count=sum(row["same_family"] for row in decisions),
        input_item_count=len(family["all_items"]),
        retained_item_count=family["retained_item_count"],
        merged_duplicate_item_count=family["merged_duplicate_item_count"],
        exact_duplicates_remaining=family["exact_duplicates_remaining"],
        family_split_leak_count=family["family_split_leak_count"],
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest
