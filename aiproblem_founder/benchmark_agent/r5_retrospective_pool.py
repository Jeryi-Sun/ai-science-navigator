"""Effect-blind candidate-universe preparation for the RQ5.5 final set."""
from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.parse import urlencode

from ..shared.http_utils import http_get
from ..shared.settings import ApiSettings
from .r5_io import (
    R5DataError,
    artifact_manifest,
    read_jsonl,
    write_json,
    write_jsonl,
)
from .r5_schema import normalize_doi, normalize_space, normalize_text


UNIVERSE_VERSION = "r5-retrospective-final-universe-v1"
TAXONOMY_VERSION = "r5-retrospective-openalex-taxonomy-v1"
FAMILY_VERSION = "r5-retrospective-semantic-family-v1"
ELIGIBLE_POOL_VERSION = "r5-retrospective-final-eligible-pool-v1"
EVIDENCE_QUEUE_VERSION = "r5-retrospective-final-evidence-queue-v1"
SHARD_VERSION = "r5-retrospective-final-universe-shards-v1"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _index(
    rows: Iterable[dict[str, Any]], field: str, source: str
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = normalize_space(row.get(field))
        if not key or key in result:
            raise R5DataError(f"{source} has missing or duplicate {field}: {key!r}")
        result[key] = row
    return result


def _has_verified_dual_proxy_consensus(row: dict[str, Any] | None) -> bool:
    if not isinstance(row, dict) or row.get("ai_core_review_status") != "verified":
        return False
    consensus = row.get("r5_ai_core_consensus")
    if not isinstance(consensus, dict) or consensus.get("accepted") is not True:
        return False
    if consensus.get("policy") != "unanimous_include_otherwise_exclude":
        return False
    model_a = normalize_space(consensus.get("reviewer_a_model"))
    model_b = normalize_space(consensus.get("reviewer_b_model"))
    return bool(model_a and model_b and model_a != model_b)


def prepare_retrospective_final_universe(
    *,
    candidates_path: Path,
    pilot_rows_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Freeze every raw-covered target before final-set quality screening."""
    candidates = _index(
        read_jsonl(candidates_path), "item_id", "retrospective candidates"
    )
    pilot_rows = read_jsonl(pilot_rows_path)
    pilot_ids = {
        normalize_space(row.get("item_id")) for row in pilot_rows
        if normalize_space(row.get("item_id"))
    }
    pilot_dois = {
        normalize_doi(row.get("doi")) for row in pilot_rows
        if normalize_doi(row.get("doi"))
    }
    if not pilot_ids or not pilot_dois:
        raise R5DataError("pilot rows must expose item_id and DOI")

    universe: list[dict[str, Any]] = []
    seen_dois: set[str] = set()
    for item_id, row in sorted(candidates.items()):
        outcome = row.get("outcome_packet") or {}
        if outcome.get("raw_available") is not True:
            continue
        doi = normalize_doi(row.get("doi"))
        if not doi:
            continue
        if doi in seen_dois:
            raise R5DataError(f"raw-covered universe has duplicate target DOI: {doi}")
        seen_dois.add(doi)
        universe.append({
            **row,
            "doi": doi,
            "selection_role": (
                "pilot" if item_id in pilot_ids or doi in pilot_dois else "fresh_candidate"
            ),
        })
    universe_ids = {normalize_space(row.get("item_id")) for row in universe}
    universe_dois = {normalize_doi(row.get("doi")) for row in universe}
    if not pilot_ids <= universe_ids or not pilot_dois <= universe_dois:
        raise R5DataError("the raw-covered universe does not contain every frozen pilot identity")

    output_dir.mkdir(parents=True, exist_ok=True)
    universe_path = write_jsonl(output_dir / "raw_candidate_universe.jsonl", universe)
    manifest = artifact_manifest(
        {
            "candidates": candidates_path,
            "pilot_rows": pilot_rows_path,
            "raw_candidate_universe": universe_path,
        },
        version=UNIVERSE_VERSION,
        raw_covered_count=len(universe),
        pilot_count=sum(row["selection_role"] == "pilot" for row in universe),
        fresh_candidate_count=sum(
            row["selection_role"] == "fresh_candidate" for row in universe
        ),
        unique_item_count=len(universe_ids),
        unique_doi_count=len(universe_dois),
        effect_statistics_used=False,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def shard_retrospective_final_universe(
    *,
    universe_path: Path,
    output_dir: Path,
    shard_count: int = 2,
) -> dict[str, Any]:
    """Create stable item-ID hash shards for bounded external model calls."""
    if not 1 <= shard_count <= 16:
        raise R5DataError("retrospective universe shard_count must be in [1, 16]")
    universe = _index(
        read_jsonl(universe_path), "item_id", "retrospective final universe"
    )
    shards: list[list[dict[str, Any]]] = [[] for _ in range(shard_count)]
    for item_id, row in sorted(universe.items()):
        shard_index = int(hashlib.sha256(item_id.encode()).hexdigest(), 16) % shard_count
        shards[shard_index].append(row)
    if any(not shard for shard in shards):
        raise R5DataError("retrospective universe sharding produced an empty shard")
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {"universe": universe_path}
    for index, rows in enumerate(shards):
        paths[f"shard_{index:02d}"] = write_jsonl(
            output_dir / f"shard_{index:02d}.jsonl", rows
        )
    manifest = artifact_manifest(
        paths,
        version=SHARD_VERSION,
        shard_count=shard_count,
        shard_counts=[len(rows) for rows in shards],
        total_count=sum(len(rows) for rows in shards),
        unique_item_count=len({
            normalize_space(row.get("item_id")) for shard in shards for row in shard
        }),
        assignment="sha256(item_id) modulo shard_count",
        effect_statistics_used=False,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def _openalex_id(value: Any) -> str:
    return normalize_space(value).rstrip("/").rsplit("/", 1)[-1].upper()


def _taxonomy_row(item_id: str, work: dict[str, Any]) -> dict[str, Any]:
    topic = work.get("primary_topic") or {}
    subfield = topic.get("subfield") or {}
    field = topic.get("field") or {}
    domain = topic.get("domain") or {}
    topic_id = _openalex_id(topic.get("id"))
    broad_domain = normalize_space(field.get("display_name"))
    narrow_family = normalize_space(topic.get("display_name"))
    if not topic_id or not broad_domain or not narrow_family:
        raise R5DataError(f"{item_id}: OpenAlex primary-topic taxonomy is incomplete")
    return {
        "item_id": item_id,
        "paper_id": _openalex_id(work.get("id")),
        "doi": normalize_doi(work.get("doi")),
        "target_title": normalize_space(work.get("title") or work.get("display_name")),
        "target_publication_date": normalize_space(work.get("publication_date")),
        "broad_domain": broad_domain,
        "broad_domain_id": _openalex_id(field.get("id")),
        "subfield": normalize_space(subfield.get("display_name")),
        "subfield_id": _openalex_id(subfield.get("id")),
        "narrow_family": narrow_family,
        "topic_id": topic_id,
        "openalex_domain": normalize_space(domain.get("display_name")),
        "openalex_domain_id": _openalex_id(domain.get("id")),
        "topic_score": topic.get("score"),
    }


def fetch_retrospective_openalex_taxonomy(
    *,
    universe_path: Path,
    output_dir: Path,
    settings: ApiSettings,
    batch_size: int = 50,
    get_fn: Callable[..., bytes] = http_get,
) -> dict[str, Any]:
    """Fetch reproducible OpenAlex field/topic strata with exact-ID batches."""
    if not 1 <= batch_size <= 100:
        raise R5DataError("OpenAlex taxonomy batch_size must be in [1, 100]")
    universe = _index(
        read_jsonl(universe_path), "item_id", "retrospective final universe"
    )
    paper_to_item: dict[str, str] = {}
    for item_id, row in universe.items():
        paper_id = _openalex_id(row.get("paper_id"))
        if not paper_id or paper_id in paper_to_item:
            raise R5DataError(f"universe has missing or duplicate OpenAlex ID: {paper_id!r}")
        paper_to_item[paper_id] = item_id

    output_dir.mkdir(parents=True, exist_ok=True)
    taxonomy_path = output_dir / "candidate_taxonomy.jsonl"
    errors_path = output_dir / "errors.jsonl"
    existing = (
        _index(read_jsonl(taxonomy_path), "item_id", "existing taxonomy")
        if taxonomy_path.exists() else {}
    )
    unknown_existing = set(existing) - set(universe)
    if unknown_existing:
        raise R5DataError(f"taxonomy resume contains unknown items: {sorted(unknown_existing)[:5]}")

    pending_ids = [
        paper_id for paper_id, item_id in sorted(paper_to_item.items())
        if item_id not in existing
    ]
    errors: list[dict[str, Any]] = []
    for start in range(0, len(pending_ids), batch_size):
        batch = pending_ids[start:start + batch_size]
        params = {
            "filter": "openalex_id:" + "|".join(batch),
            "per-page": str(len(batch)),
            "select": "id,doi,title,publication_date,primary_topic",
        }
        if settings.openalex_email:
            params["mailto"] = settings.openalex_email
        endpoint = settings.openalex_endpoint.rstrip("/") + "/works?" + urlencode(
            params, safe="|:,"
        )
        payload: dict[str, Any] | None = None
        last_error: Exception | None = None
        for attempt in range(max(2, settings.retries + 1)):
            try:
                payload = json.loads(
                    get_fn(
                        endpoint,
                        headers={"User-Agent": settings.user_agent},
                        timeout=settings.timeout_seconds,
                        retries=0,
                    )
                )
                break
            except Exception as exc:
                last_error = exc
                status = getattr(exc, "code", None) or getattr(
                    getattr(exc, "response", None), "status_code", None
                )
                if status != 429 and "429" not in str(exc):
                    break
                time.sleep(attempt + 1)
        results = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(results, list):
            raise R5DataError(
                "OpenAlex exact-ID taxonomy retrieval failed: "
                f"{type(last_error).__name__ if last_error else 'invalid_payload'}"
            )
        returned: set[str] = set()
        for work in results:
            if not isinstance(work, dict):
                continue
            paper_id = _openalex_id(work.get("id"))
            item_id = paper_to_item.get(paper_id)
            if not item_id:
                continue
            returned.add(paper_id)
            try:
                existing[item_id] = _taxonomy_row(item_id, work)
            except Exception as exc:
                errors.append({
                    "item_id": item_id,
                    "paper_id": paper_id,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                })
        for missing in sorted(set(batch) - returned):
            errors.append({
                "item_id": paper_to_item[missing],
                "paper_id": missing,
                "error_type": "MissingOpenAlexWork",
                "error": "exact OpenAlex ID was not returned",
            })
        write_jsonl(taxonomy_path, [existing[key] for key in sorted(existing)])
        if start + batch_size < len(pending_ids):
            time.sleep(0.25)

    write_jsonl(errors_path, errors)
    domains = Counter(row["broad_domain"] for row in existing.values())
    topics = Counter(row["topic_id"] for row in existing.values())
    manifest = artifact_manifest(
        {
            "universe": universe_path,
            "taxonomy": taxonomy_path,
            "errors": errors_path,
        },
        version=TAXONOMY_VERSION,
        requested_count=len(universe),
        completed_count=len(existing),
        error_count=len(errors),
        broad_domain_count=len(domains),
        broad_domain_counts=dict(sorted(domains.items())),
        topic_count=len(topics),
        batch_size=batch_size,
        effect_statistics_used=False,
    )
    write_json(output_dir / "manifest.json", manifest)
    if errors or len(existing) != len(universe):
        raise R5DataError(
            f"OpenAlex taxonomy is incomplete: {len(existing)}/{len(universe)}, "
            f"errors={len(errors)}"
        )
    return manifest


class _UnionFind:
    def __init__(self, keys: Iterable[str]) -> None:
        self.parent = {key: key for key in keys}

    def find(self, key: str) -> str:
        root = key
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[key] != key:
            parent = self.parent[key]
            self.parent[key] = root
            key = parent
        return root

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[max(left_root, right_root)] = min(left_root, right_root)


def _default_embedder(texts: list[str], model_name: str) -> Any:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, local_files_only=True)
    return model.encode(
        texts,
        batch_size=64,
        show_progress_bar=False,
        normalize_embeddings=True,
    )


def assign_retrospective_semantic_families(
    *,
    universe_path: Path,
    taxonomy_path: Path,
    output_dir: Path,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    same_field_threshold: float = 0.75,
    same_topic_threshold: float = 0.82,
    cross_topic_threshold: float = 0.90,
    audit_threshold: float = 0.75,
    embedder: Callable[[list[str], str], Any] = _default_embedder,
) -> dict[str, Any]:
    """Assign global families across pilot and fresh targets before any proposal scoring."""
    if not (
        0 <= audit_threshold <= same_field_threshold
        <= same_topic_threshold <= cross_topic_threshold <= 1
    ):
        raise R5DataError("semantic-family thresholds are inconsistent")
    universe = _index(
        read_jsonl(universe_path), "item_id", "retrospective final universe"
    )
    taxonomy = _index(
        read_jsonl(taxonomy_path), "item_id", "retrospective taxonomy"
    )
    if set(universe) != set(taxonomy):
        raise R5DataError("semantic-family universe and taxonomy item sets do not match")
    item_ids = sorted(universe)
    texts = [
        normalize_space(
            f"{universe[item_id].get('title', '')}. "
            f"{universe[item_id].get('research_question_seed', '')}"
        )
        for item_id in item_ids
    ]
    if any(not text for text in texts):
        raise R5DataError("semantic-family assignment requires title/question text")

    import numpy as np

    vectors = np.asarray(embedder(texts, embedding_model), dtype=float)
    if vectors.ndim != 2 or vectors.shape[0] != len(item_ids):
        raise R5DataError("semantic embedder returned an invalid matrix")
    norms = np.linalg.norm(vectors, axis=1)
    if np.any(norms == 0):
        raise R5DataError("semantic embedder returned a zero vector")
    vectors = vectors / norms[:, None]
    similarities = vectors @ vectors.T
    union = _UnionFind(item_ids)
    normalized_questions = {
        item_id: normalize_text(universe[item_id].get("research_question_seed"))
        for item_id in item_ids
    }
    pairs: list[dict[str, Any]] = []
    for left_index, left_id in enumerate(item_ids):
        for right_index in range(left_index + 1, len(item_ids)):
            right_id = item_ids[right_index]
            similarity = float(similarities[left_index, right_index])
            exact_question = (
                bool(normalized_questions[left_id])
                and normalized_questions[left_id] == normalized_questions[right_id]
            )
            same_topic = taxonomy[left_id]["topic_id"] == taxonomy[right_id]["topic_id"]
            same_subfield = (
                bool(taxonomy[left_id].get("subfield_id"))
                and taxonomy[left_id].get("subfield_id")
                == taxonomy[right_id].get("subfield_id")
            )
            same_field = (
                bool(taxonomy[left_id].get("broad_domain_id"))
                and taxonomy[left_id].get("broad_domain_id")
                == taxonomy[right_id].get("broad_domain_id")
            )
            same_family = (
                exact_question
                or (same_field and similarity >= same_field_threshold)
                or (same_topic and similarity >= same_topic_threshold)
                or (same_subfield and similarity >= (same_topic_threshold + 0.03))
                or similarity >= cross_topic_threshold
            )
            if same_family:
                union.union(left_id, right_id)
            if exact_question or similarity >= audit_threshold:
                pairs.append({
                    "left_item_id": left_id,
                    "right_item_id": right_id,
                    "cosine_similarity": similarity,
                    "normalized_question_exact_match": exact_question,
                    "same_openalex_topic": same_topic,
                    "same_openalex_subfield": same_subfield,
                    "same_openalex_field": same_field,
                    "family_merged": same_family,
                    "left_title": normalize_space(universe[left_id].get("title")),
                    "right_title": normalize_space(universe[right_id].get("title")),
                    "left_research_question": normalize_space(
                        universe[left_id].get("research_question_seed")
                    ),
                    "right_research_question": normalize_space(
                        universe[right_id].get("research_question_seed")
                    ),
                })

    groups: dict[str, list[str]] = {}
    for item_id in item_ids:
        groups.setdefault(union.find(item_id), []).append(item_id)
    family_ids: dict[str, str] = {}
    for members in groups.values():
        digest = hashlib.sha256("\x1f".join(sorted(members)).encode()).hexdigest()[:16]
        family_id = f"r5a_family_{digest}"
        for item_id in members:
            family_ids[item_id] = family_id

    enriched: list[dict[str, Any]] = []
    pilot_rows: list[dict[str, Any]] = []
    for item_id in item_ids:
        row = {
            **universe[item_id],
            **taxonomy[item_id],
            "problem_family_id": family_ids[item_id],
            "semantic_family_version": FAMILY_VERSION,
        }
        enriched.append(row)
        if row["selection_role"] == "pilot":
            pilot_rows.append({
                "item_id": item_id,
                "doi": row["doi"],
                "problem_family_id": family_ids[item_id],
                "broad_domain": row["broad_domain"],
                "narrow_family": row["topic_id"],
            })

    pilot_families = {row["problem_family_id"] for row in pilot_rows}
    fresh_pilot_overlap = sum(
        row["selection_role"] == "fresh_candidate"
        and row["problem_family_id"] in pilot_families
        for row in enriched
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    enriched_path = write_jsonl(
        output_dir / "candidate_universe_with_families.jsonl", enriched
    )
    pairs_path = write_jsonl(output_dir / "semantic_pair_audit.jsonl", pairs)
    pilot_path = write_jsonl(output_dir / "pilot_family_rows.jsonl", pilot_rows)
    family_sizes = Counter(family_ids.values())
    manifest = artifact_manifest(
        {
            "universe": universe_path,
            "taxonomy": taxonomy_path,
            "candidate_universe_with_families": enriched_path,
            "semantic_pair_audit": pairs_path,
            "pilot_family_rows": pilot_path,
        },
        version=FAMILY_VERSION,
        embedding_model=embedding_model,
        same_field_threshold=same_field_threshold,
        same_topic_threshold=same_topic_threshold,
        cross_topic_threshold=cross_topic_threshold,
        audit_threshold=audit_threshold,
        item_count=len(enriched),
        family_count=len(family_sizes),
        multi_item_family_count=sum(size > 1 for size in family_sizes.values()),
        maximum_family_size=max(family_sizes.values(), default=0),
        audit_pair_count=len(pairs),
        pilot_count=len(pilot_rows),
        fresh_candidate_pilot_family_overlap_count=fresh_pilot_overlap,
        effect_statistics_used=False,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def build_retrospective_final_eligible_pool(
    *,
    reviewed_candidates_path: Path,
    validated_evidence_path: Path,
    family_rows_path: Path,
    output_dir: Path,
    minimum_outcome_characters: int = 500,
) -> dict[str, Any]:
    """Join quality-screened candidates to validated evidence and global families."""
    if minimum_outcome_characters <= 0:
        raise R5DataError("minimum outcome evidence characters must be positive")
    reviewed = _index(
        read_jsonl(reviewed_candidates_path), "item_id", "AI-core reviews"
    )
    evidence = _index(
        read_jsonl(validated_evidence_path), "item_id", "validated pre-solution evidence"
    )
    families = _index(
        read_jsonl(family_rows_path), "item_id", "semantic-family rows"
    )
    eligible: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    for item_id, row in sorted(families.items()):
        reasons: list[str] = []
        review = reviewed.get(item_id)
        packet = evidence.get(item_id)
        if row.get("selection_role") != "fresh_candidate":
            reasons.append("pilot_identity")
        if not _has_verified_dual_proxy_consensus(review):
            reasons.append("ai_core_consensus_not_verified")
        outcome = (review or {}).get("outcome_packet") or {}
        outcome_characters = len(normalize_space(outcome.get("methods_excerpt"))) + len(
            normalize_space(outcome.get("results_excerpt"))
        )
        if outcome_characters < minimum_outcome_characters:
            reasons.append("insufficient_target_outcome_evidence")
        if packet is None:
            reasons.append("missing_validated_pre_solution_evidence")
        if reasons:
            exclusions.append({"item_id": item_id, "reasons": reasons})
            continue
        eligible.append({
            **review,
            **packet,
            "doi": normalize_doi(row.get("doi")),
            "problem_family_id": row["problem_family_id"],
            "broad_domain": row["broad_domain"],
            "narrow_family": row["topic_id"],
            "topic_id": row["topic_id"],
            "openalex_topic": row["narrow_family"],
            "openalex_subfield": row["subfield"],
            "selection_role": row["selection_role"],
            "target_outcome_evidence_characters": outcome_characters,
        })
    output_dir.mkdir(parents=True, exist_ok=True)
    eligible_path = write_jsonl(
        output_dir / "remaining_retrospective_candidates.jsonl", eligible
    )
    exclusions_path = write_jsonl(output_dir / "exclusions.jsonl", exclusions)
    domains = Counter(row["broad_domain"] for row in eligible)
    manifest = artifact_manifest(
        {
            "reviewed_candidates": reviewed_candidates_path,
            "validated_evidence": validated_evidence_path,
            "family_rows": family_rows_path,
            "remaining_retrospective_candidates": eligible_path,
            "exclusions": exclusions_path,
        },
        version=ELIGIBLE_POOL_VERSION,
        eligible_count=len(eligible),
        exclusion_count=len(exclusions),
        broad_domain_count=len(domains),
        broad_domain_counts=dict(sorted(domains.items())),
        unique_family_count=len({row["problem_family_id"] for row in eligible}),
        unique_doi_count=len({row["doi"] for row in eligible}),
        minimum_outcome_characters=minimum_outcome_characters,
        effect_statistics_used=False,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def build_retrospective_final_evidence_queue(
    *,
    reviewed_candidates_path: Path,
    family_rows_path: Path,
    output_dir: Path,
    minimum_outcome_characters: int = 500,
) -> dict[str, Any]:
    """Freeze the effect-blind candidate queue that merits evidence retrieval."""
    if minimum_outcome_characters <= 0:
        raise R5DataError("minimum outcome evidence characters must be positive")
    reviewed = _index(
        read_jsonl(reviewed_candidates_path), "item_id", "AI-core consensus reviews"
    )
    families = _index(
        read_jsonl(family_rows_path), "item_id", "semantic-family rows"
    )
    if set(reviewed) != set(families):
        raise R5DataError("evidence queue AI-core and family coverage mismatch")

    queued: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    for item_id in sorted(families):
        family = families[item_id]
        review = reviewed[item_id]
        reasons: list[str] = []
        if family.get("selection_role") != "fresh_candidate":
            reasons.append("pilot_identity")
        if not _has_verified_dual_proxy_consensus(review):
            reasons.append("ai_core_consensus_not_verified")
        outcome = review.get("outcome_packet") or {}
        outcome_characters = len(normalize_space(outcome.get("methods_excerpt"))) + len(
            normalize_space(outcome.get("results_excerpt"))
        )
        if outcome_characters < minimum_outcome_characters:
            reasons.append("insufficient_target_outcome_evidence")
        if reasons:
            exclusions.append({"item_id": item_id, "reasons": reasons})
            continue
        queued.append({
            **review,
            "selection_role": family["selection_role"],
            "problem_family_id": family["problem_family_id"],
            "broad_domain": family["broad_domain"],
            "narrow_family": family["topic_id"],
            "topic_id": family["topic_id"],
            "openalex_topic": family["narrow_family"],
            "openalex_subfield": family["subfield"],
            "target_outcome_evidence_characters": outcome_characters,
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    queue_path = write_jsonl(output_dir / "evidence_queue.jsonl", queued)
    exclusions_path = write_jsonl(output_dir / "exclusions.jsonl", exclusions)
    domains = Counter(row["broad_domain"] for row in queued)
    manifest = artifact_manifest(
        {
            "reviewed_candidates": reviewed_candidates_path,
            "family_rows": family_rows_path,
            "evidence_queue": queue_path,
            "exclusions": exclusions_path,
        },
        version=EVIDENCE_QUEUE_VERSION,
        queued_count=len(queued),
        exclusion_count=len(exclusions),
        broad_domain_count=len(domains),
        broad_domain_counts=dict(sorted(domains.items())),
        unique_family_count=len({row["problem_family_id"] for row in queued}),
        unique_doi_count=len({normalize_doi(row.get("doi")) for row in queued}),
        minimum_outcome_characters=minimum_outcome_characters,
        ai_core_policy="dual_proxy_unanimous_include",
        selection_role="fresh_candidate",
        effect_statistics_used=False,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest
