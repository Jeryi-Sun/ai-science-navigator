"""Cross-field family deduplication and family-safe split assignment for R5."""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

from ..shared.settings import ApiSettings
from .r5_io import R5DataError, artifact_manifest, read_jsonl, write_json, write_jsonl
from .r5_llm import preflight_exact_model, strict_validated_chat_json
from .r5_schema import normalize_doi, normalize_space


FAMILY_DEDUP_VERSION = "r5-cross-field-family-dedup-v3"
_PAIR_FIELDS = {
    "same_family",
    "confidence",
    "reasoning",
    "matched_objective",
    "matched_endpoint",
    "matched_evaluation_protocol",
}


def normalized_research_question(value: Any) -> str:
    text = normalize_space(value).casefold()
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def _pair_key(left: str, right: str) -> tuple[str, str]:
    return tuple(sorted((left, right)))


def _item_text(row: dict[str, Any]) -> str:
    return " ".join(
        normalize_space(row.get(field))
        for field in (
            "research_question",
            "scientific_objective",
            "target_endpoint",
            "evaluation_protocol",
        )
    )


def build_family_candidate_pairs(
    rows: list[dict[str, Any]],
    *,
    semantic_threshold: float = 0.82,
    nearest_neighbors: int = 12,
) -> list[dict[str, Any]]:
    if not 0.0 <= semantic_threshold <= 1.0:
        raise R5DataError("semantic_threshold must be in [0, 1]")
    if nearest_neighbors < 2:
        raise R5DataError("nearest_neighbors must be at least 2")
    by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        item_id = normalize_space(row.get("item_id"))
        if not item_id or item_id in by_id:
            raise R5DataError(f"missing or duplicate dedup item ID: {item_id!r}")
        by_id[item_id] = row
    item_ids = list(by_id)
    candidates: dict[tuple[str, str], dict[str, Any]] = {}

    def include(
        left: str,
        right: str,
        *,
        reason: str,
        shared_dois: list[str] | None = None,
        semantic_similarity: float | None = None,
    ) -> None:
        if left == right:
            return
        key = _pair_key(left, right)
        entry = candidates.setdefault(
            key,
            {
                "left_item_id": key[0],
                "right_item_id": key[1],
                "candidate_reasons": [],
                "shared_dois": [],
                "semantic_similarity": 0.0,
            },
        )
        if reason not in entry["candidate_reasons"]:
            entry["candidate_reasons"].append(reason)
        if shared_dois:
            entry["shared_dois"] = sorted(
                set(entry["shared_dois"]) | set(shared_dois)
            )
        if semantic_similarity is not None:
            entry["semantic_similarity"] = max(
                float(entry["semantic_similarity"]), float(semantic_similarity)
            )

    exact_groups: dict[str, list[str]] = defaultdict(list)
    for item_id, row in by_id.items():
        exact_groups[normalized_research_question(row.get("research_question"))].append(
            item_id
        )
    for normalized, group in exact_groups.items():
        if not normalized or len(group) < 2:
            continue
        for index, left in enumerate(sorted(group)):
            for right in sorted(group)[index + 1 :]:
                include(left, right, reason="normalized_question_exact")

    doi_groups: dict[str, list[str]] = defaultdict(list)
    for item_id, row in by_id.items():
        for doi in row.get("source_dois") or []:
            normalized = normalize_doi(doi)
            if normalized:
                doi_groups[normalized].append(item_id)
    for doi, group in doi_groups.items():
        unique = sorted(set(group))
        if len(unique) < 2:
            continue
        for index, left in enumerate(unique):
            for right in unique[index + 1 :]:
                include(left, right, reason="shared_source_doi", shared_dois=[doi])

    if len(item_ids) >= 2:
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.pipeline import FeatureUnion
            from sklearn.neighbors import NearestNeighbors
        except ImportError as exc:
            raise R5DataError(
                "scikit-learn is required for semantic family candidate generation"
            ) from exc
        vectorizer = FeatureUnion([
            (
                "word",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, 2),
                    min_df=1,
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    lowercase=True,
                    ngram_range=(3, 5),
                    min_df=1,
                    sublinear_tf=True,
                ),
            ),
        ])
        matrix = vectorizer.fit_transform([_item_text(by_id[item_id]) for item_id in item_ids])
        neighbor_n = min(nearest_neighbors, len(item_ids))
        model = NearestNeighbors(metric="cosine", algorithm="brute", n_neighbors=neighbor_n)
        model.fit(matrix)
        distances, indices = model.kneighbors(matrix, return_distance=True)
        for left_index, (row_distances, row_indices) in enumerate(zip(distances, indices)):
            left = item_ids[left_index]
            for distance, right_index in zip(row_distances, row_indices):
                if right_index == left_index:
                    continue
                similarity = max(0.0, min(1.0, 1.0 - float(distance)))
                if similarity >= semantic_threshold:
                    include(
                        left,
                        item_ids[int(right_index)],
                        reason="semantic_nearest_neighbor",
                        semantic_similarity=similarity,
                    )

    return [
        {
            **entry,
            "candidate_reasons": sorted(entry["candidate_reasons"]),
            "high_similarity_shared_doi": bool(entry["shared_dois"])
            and float(entry["semantic_similarity"]) >= 0.80,
        }
        for _, entry in sorted(candidates.items())
    ]


def validate_family_adjudication(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict) or set(payload) != _PAIR_FIELDS:
        raise R5DataError(
            f"family adjudication fields must be exactly {sorted(_PAIR_FIELDS)}"
        )
    same_family = payload.get("same_family")
    if type(same_family) is not bool:
        raise R5DataError("same_family must be boolean")
    confidence = payload.get("confidence")
    if isinstance(confidence, str):
        try:
            confidence = float(confidence.strip())
        except ValueError as exc:
            raise R5DataError("family confidence must be numeric") from exc
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise R5DataError("family confidence must be numeric")
    confidence = float(confidence)
    if not 0.0 <= confidence <= 1.0:
        raise R5DataError("family confidence must be in [0, 1]")
    reasoning = normalize_space(payload.get("reasoning"))
    if not reasoning:
        raise R5DataError("family adjudication reasoning is empty")
    result = {
        "same_family": same_family,
        "confidence": confidence,
        "reasoning": reasoning,
    }
    for field in (
        "matched_objective",
        "matched_endpoint",
        "matched_evaluation_protocol",
    ):
        if type(payload.get(field)) is not bool:
            raise R5DataError(f"{field} must be boolean")
        result[field] = payload[field]
    if same_family and not (
        result["matched_objective"] and result["matched_endpoint"]
    ):
        raise R5DataError(
            "same-family decisions require matching scientific objective and endpoint"
        )
    return result


def materialize_family_assignments(
    rows: list[dict[str, Any]],
    adjudications: list[dict[str, Any]],
    *,
    merge_confidence: float = 0.80,
) -> dict[str, Any]:
    """Apply frozen pair decisions and return family-safe item assignments."""
    if not 0.0 <= merge_confidence <= 1.0:
        raise R5DataError("merge_confidence must be in [0, 1]")
    by_id = {normalize_space(row.get("item_id")): row for row in rows}
    if not rows or len(by_id) != len(rows) or "" in by_id:
        raise R5DataError("family materialization has missing or duplicate item IDs")
    seen_pairs: set[tuple[str, str]] = set()
    for decision in adjudications:
        left_id = normalize_space(decision.get("left_item_id"))
        right_id = normalize_space(decision.get("right_item_id"))
        if left_id not in by_id or right_id not in by_id or left_id == right_id:
            raise R5DataError(
                f"family decision references invalid pair {left_id!r}/{right_id!r}"
            )
        pair = _pair_key(left_id, right_id)
        if pair in seen_pairs:
            raise R5DataError(f"duplicate family decision for {pair}")
        seen_pairs.add(pair)
        if type(decision.get("same_family")) is not bool:
            raise R5DataError(f"family decision {pair} has invalid same_family")
        confidence = decision.get("confidence")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise R5DataError(f"family decision {pair} has invalid confidence")
        if not 0 <= float(confidence) <= 1:
            raise R5DataError(f"family decision {pair} confidence is outside [0,1]")

    union_find = _UnionFind(list(by_id))
    for decision in adjudications:
        if decision["same_family"] is True and float(decision["confidence"]) >= merge_confidence:
            union_find.union(decision["left_item_id"], decision["right_item_id"])
    groups: dict[str, list[str]] = defaultdict(list)
    for item_id in by_id:
        groups[union_find.find(item_id)].append(item_id)

    all_rows: list[dict[str, Any]] = []
    retained_rows: list[dict[str, Any]] = []
    duplicate_rows: list[dict[str, Any]] = []
    prevalence_duplicate_families = 0
    for members in groups.values():
        member_rows = [by_id[item_id] for item_id in members]
        family_id = _family_id(members)
        has_prevalence = any(row["sample_role"] == "prevalence" for row in member_rows)
        if sum(row["sample_role"] == "prevalence" for row in member_rows) > 1:
            prevalence_duplicate_families += 1
        representative = sorted(
            member_rows,
            key=lambda row: (
                row["sample_role"] != "prevalence",
                row["enabling_conditions"]["evidence_quality"]["status"]
                != "sufficient",
                -len(row.get("source_urls") or []),
                row["item_id"],
            ),
        )[0]
        split = _split_assignment(family_id, has_prevalence=has_prevalence)
        for row in member_rows:
            enriched = {
                **row,
                "deduplicated_problem_family_id": family_id,
                "family_member_count": len(members),
                "family_representative_item_id": representative["item_id"],
                "dedup_status": (
                    "retained_representative"
                    if row["item_id"] == representative["item_id"]
                    else "merged_duplicate"
                ),
                "split_assignment": split,
                "family_dedup_version": FAMILY_DEDUP_VERSION,
            }
            all_rows.append(enriched)
            if enriched["dedup_status"] == "retained_representative":
                retained_rows.append(enriched)
            else:
                duplicate_rows.append(enriched)

    exact_counts = defaultdict(int)
    for row in retained_rows:
        exact_counts[normalized_research_question(row["research_question"])] += 1
    exact_duplicates_remaining = sum(
        count - 1 for count in exact_counts.values() if count > 1
    )
    if exact_duplicates_remaining:
        raise R5DataError(
            f"deduplication left {exact_duplicates_remaining} exact question duplicates"
        )
    split_by_family: dict[str, set[str]] = defaultdict(set)
    for row in all_rows:
        split_by_family[row["deduplicated_problem_family_id"]].add(
            row["split_assignment"]
        )
    split_leaks = {
        family: sorted(splits)
        for family, splits in split_by_family.items()
        if len(splits) > 1
    }
    if split_leaks:
        raise R5DataError(f"family split leakage detected: {split_leaks}")
    return {
        "all_items": all_rows,
        "retained_items": retained_rows,
        "merged_duplicates": duplicate_rows,
        "merged_family_count": sum(len(members) > 1 for members in groups.values()),
        "merged_duplicate_item_count": len(duplicate_rows),
        "retained_item_count": len(retained_rows),
        "exact_duplicates_remaining": exact_duplicates_remaining,
        "prevalence_duplicate_family_count": prevalence_duplicate_families,
        "prevalence_design_repair_required": prevalence_duplicate_families > 0,
        "family_split_leak_count": 0,
    }


def _adjudication_prompt(
    left: dict[str, Any], right: dict[str, Any], candidate: dict[str, Any]
) -> tuple[str, str]:
    system = (
        "You are adjudicating scientific problem families for benchmark leakage control. "
        "Two items are the same family only when they concern the same scientific objective, "
        "target endpoint, system or population, and materially compatible evaluation protocol. "
        "Shared citations alone are insufficient. Wording or disciplinary labels alone do not "
        "make distinct families. Return one JSON object only."
    )
    fields = (
        "item_id",
        "research_question",
        "broad_domain",
        "domain",
        "scientific_objective",
        "target_endpoint",
        "evaluation_protocol",
        "source_dois",
    )
    schema = {
        "same_family": "boolean",
        "confidence": "number 0-1",
        "reasoning": "string",
        "matched_objective": "boolean",
        "matched_endpoint": "boolean",
        "matched_evaluation_protocol": "boolean",
    }
    user = (
        f"Candidate signals:\n{json.dumps(candidate, ensure_ascii=False, sort_keys=True)}\n\n"
        f"Left item:\n{json.dumps({field: left.get(field) for field in fields}, ensure_ascii=False, sort_keys=True)}\n\n"
        f"Right item:\n{json.dumps({field: right.get(field) for field in fields}, ensure_ascii=False, sort_keys=True)}\n\n"
        f"Required schema:\n{json.dumps(schema, ensure_ascii=False, sort_keys=True)}"
    )
    return system, user


class _UnionFind:
    def __init__(self, values: list[str]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[max(left_root, right_root)] = min(left_root, right_root)


def _family_id(member_ids: list[str]) -> str:
    digest = hashlib.sha256("\n".join(sorted(member_ids)).encode("utf-8")).hexdigest()
    return f"r5fam_{digest[:20]}"


def _split_assignment(family_id: str, *, has_prevalence: bool) -> str:
    if has_prevalence:
        return "prevalence_estimation"
    bucket = int(hashlib.sha256(family_id.encode("utf-8")).hexdigest()[:8], 16) % 100
    if bucket < 10:
        return "calibration_pilot_pool"
    if bucket < 85:
        return "benchmark_candidate_pool"
    return "holdout_audit_pool"


def run_family_deduplication(
    *,
    reassessments_path: Path,
    output_dir: Path,
    model: str,
    settings: ApiSettings,
    semantic_threshold: float = 0.82,
    nearest_neighbors: int = 12,
    merge_confidence: float = 0.80,
    max_workers: int = 5,
    checkpoint_every: int = 5,
    chat_fn: Callable[..., tuple[dict[str, Any], dict[str, Any]]] = strict_validated_chat_json,
    preflight_fn: Callable[..., dict[str, Any]] = preflight_exact_model,
) -> dict[str, Any]:
    if not 0.0 <= merge_confidence <= 1.0:
        raise R5DataError("merge_confidence must be in [0, 1]")
    rows = read_jsonl(reassessments_path)
    by_id = {
        normalize_space(row.get("item_id")): row for row in rows
    }
    if not rows or len(by_id) != len(rows) or "" in by_id:
        raise R5DataError("reassessment rows have missing or duplicate item IDs")
    candidates = build_family_candidate_pairs(
        rows,
        semantic_threshold=semantic_threshold,
        nearest_neighbors=nearest_neighbors,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    candidate_path = write_jsonl(output_dir / "candidate_pairs.jsonl", candidates)
    adjudication_path = output_dir / "pair_adjudications.jsonl"
    calls_path = output_dir / "model_calls.jsonl"
    existing = read_jsonl(adjudication_path) if adjudication_path.exists() else []
    calls = read_jsonl(calls_path) if calls_path.exists() else []
    existing_by_pair = {
        _pair_key(row["left_item_id"], row["right_item_id"]): row for row in existing
    }
    candidate_by_pair = {
        _pair_key(row["left_item_id"], row["right_item_id"]): row
        for row in candidates
    }
    if not set(existing_by_pair) <= set(candidate_by_pair):
        raise R5DataError("resume adjudications contain unknown candidate pairs")

    adjudications = list(existing)
    for candidate in candidates:
        pair = _pair_key(candidate["left_item_id"], candidate["right_item_id"])
        if pair in existing_by_pair:
            continue
        if "normalized_question_exact" in candidate["candidate_reasons"]:
            adjudications.append({
                **candidate,
                "same_family": True,
                "confidence": 1.0,
                "reasoning": "Normalized research questions are exactly identical.",
                "matched_objective": True,
                "matched_endpoint": True,
                "matched_evaluation_protocol": True,
                "adjudication_backend": "deterministic_exact_question",
            })

    existing_by_pair = {
        _pair_key(row["left_item_id"], row["right_item_id"]): row
        for row in adjudications
    }
    pending = [
        candidate for candidate in candidates
        if _pair_key(candidate["left_item_id"], candidate["right_item_id"])
        not in existing_by_pair
    ]
    preflight = preflight_fn(model, settings) if pending else {
        "verification_method": "not_needed",
        "model": model,
    }

    def adjudicate(candidate: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        left = by_id[candidate["left_item_id"]]
        right = by_id[candidate["right_item_id"]]
        system, user = _adjudication_prompt(left, right, candidate)
        payload, call_meta = chat_fn(
            model=model,
            system_prompt=system,
            user_prompt=user,
            settings=settings,
            max_tokens=min(settings.judge_max_tokens, 1200),
            validator=validate_family_adjudication,
            temperature=0.0,
            retries=settings.retries,
            validation_retries=2,
            seed=20264716 + candidates.index(candidate),
            extra_payload={
                "chat_template_kwargs": {
                    "enable_thinking": False,
                }
            },
        )
        return {
            **candidate,
            **payload,
            "adjudication_backend": model,
        }, {
            "left_item_id": candidate["left_item_id"],
            "right_item_id": candidate["right_item_id"],
            "stage": "family_adjudication",
            "model": model,
            **call_meta,
        }

    if pending:
        executor = ThreadPoolExecutor(max_workers=max_workers)
        futures = {
            executor.submit(adjudicate, candidate): candidate
            for candidate in pending
        }
        try:
            for completed_n, future in enumerate(as_completed(futures), start=1):
                candidate = futures[future]
                try:
                    adjudication, call = future.result()
                except Exception as exc:
                    raise R5DataError(
                        "family adjudication failed for "
                        f"{candidate['left_item_id']}/{candidate['right_item_id']}: {exc}"
                    ) from exc
                adjudications.append(adjudication)
                calls.append(call)
                if completed_n % checkpoint_every == 0:
                    write_jsonl(adjudication_path, adjudications)
                    write_jsonl(calls_path, calls)
        except BaseException:
            for future in futures:
                future.cancel()
            executor.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            executor.shutdown(wait=True)
    adjudication_by_pair = {
        _pair_key(row["left_item_id"], row["right_item_id"]): row
        for row in adjudications
    }
    if set(adjudication_by_pair) != set(candidate_by_pair):
        raise R5DataError("family adjudication coverage is incomplete")
    ordered_adjudications = [
        adjudication_by_pair[
            _pair_key(candidate["left_item_id"], candidate["right_item_id"])
        ]
        for candidate in candidates
    ]
    write_jsonl(adjudication_path, ordered_adjudications)
    write_jsonl(calls_path, calls)

    materialized = materialize_family_assignments(
        rows,
        ordered_adjudications,
        merge_confidence=merge_confidence,
    )
    all_rows = materialized["all_items"]
    retained_rows = materialized["retained_items"]
    duplicate_rows = materialized["merged_duplicates"]

    all_path = write_jsonl(output_dir / "all_items_with_family.jsonl", all_rows)
    retained_path = write_jsonl(output_dir / "deduplicated_items.jsonl", retained_rows)
    duplicates_path = write_jsonl(output_dir / "merged_duplicates.jsonl", duplicate_rows)
    audit_pairs = [
        {
            **row,
            "human_review_required": True,
            "human_same_family": None,
            "human_notes": "",
        }
        for row in ordered_adjudications
    ]
    audit_path = write_jsonl(output_dir / "duplicate_candidate_audit.jsonl", audit_pairs)
    manifest = artifact_manifest(
        {
            "reassessments": reassessments_path,
            "candidate_pairs": candidate_path,
            "pair_adjudications": adjudication_path,
            "model_calls": calls_path,
            "all_items_with_family": all_path,
            "deduplicated_items": retained_path,
            "merged_duplicates": duplicates_path,
            "duplicate_candidate_audit": audit_path,
        },
        family_dedup_version=FAMILY_DEDUP_VERSION,
        model=model,
        model_preflight=preflight,
        input_item_count=len(rows),
        candidate_pair_count=len(candidates),
        exact_question_candidate_count=sum(
            "normalized_question_exact" in row["candidate_reasons"] for row in candidates
        ),
        shared_doi_candidate_count=sum(
            "shared_source_doi" in row["candidate_reasons"] for row in candidates
        ),
        high_similarity_shared_doi_candidate_count=sum(
            row["high_similarity_shared_doi"] for row in candidates
        ),
        merged_family_count=materialized["merged_family_count"],
        merged_duplicate_item_count=materialized["merged_duplicate_item_count"],
        retained_item_count=materialized["retained_item_count"],
        exact_duplicates_remaining=materialized["exact_duplicates_remaining"],
        prevalence_duplicate_family_count=materialized[
            "prevalence_duplicate_family_count"
        ],
        prevalence_design_repair_required=materialized[
            "prevalence_design_repair_required"
        ],
        family_split_leak_count=materialized["family_split_leak_count"],
        human_duplicate_audit_pending=True,
        semantic_threshold=semantic_threshold,
        merge_confidence=merge_confidence,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest
