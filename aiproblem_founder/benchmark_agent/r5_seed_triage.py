"""Blind seed-evidence triage for prioritizing R5 enrichment web retrieval."""
from __future__ import annotations

import hashlib
import random
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

from .r5_io import (
    R5DataError,
    artifact_manifest,
    read_json,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from .r5_schema import normalize_space


VERSION = "r5-seed-evidence-triage-v1"
STATUSES = {"yes", "no", "uncertain"}
PRIORITIES = {"high", "medium", "low"}
CLASSES = {"A", "B", "C", "D"}


def _item_id(row: dict[str, Any]) -> str:
    return normalize_space((row.get("_r5") or {}).get("stable_problem_id"))


def _blind_id(item_id: str, seed: int) -> str:
    return "st_" + hashlib.sha256(f"{seed}:{item_id}".encode()).hexdigest()[:16]


def export_seed_triage_packet(
    *, queue_path: Path, seed_evidence_path: Path, output_dir: Path,
    seed: int = 20260719,
) -> dict[str, Any]:
    queue = read_jsonl(queue_path)
    evidence = read_jsonl(seed_evidence_path)
    queue_by_id = {_item_id(row): row for row in queue}
    evidence_by_id = {normalize_space(row.get("item_id")): row for row in evidence}
    if (
        not queue_by_id or "" in queue_by_id or len(queue_by_id) != len(queue)
        or "" in evidence_by_id or len(evidence_by_id) != len(evidence)
        or not set(queue_by_id) <= set(evidence_by_id)
    ):
        raise R5DataError("seed-triage evidence must uniquely cover the queue")
    source_rows = []
    key_rows = []
    for item_id, row in queue_by_id.items():
        seed_row = evidence_by_id[item_id]
        sources = []
        for source in seed_row.get("seed_sources") or []:
            sources.append({
                "title": normalize_space(source.get("title")),
                "abstract": normalize_space(source.get("abstract")),
                "doi": normalize_space(source.get("doi")),
                "venue": normalize_space(source.get("venue")),
                "publication_year": source.get("publication_year"),
            })
        if not sources or any(not source["title"] or not source["abstract"] for source in sources):
            raise R5DataError(f"{item_id}: seed triage lacks usable seed sources")
        annotation_id = _blind_id(item_id, seed)
        source_rows.append({
            "annotation_id": annotation_id,
            "research_question": normalize_space(row.get("canonical_problem")),
            "broad_domain": normalize_space((row.get("_r5") or {}).get("broad_field")),
            "seed_sources": sources,
        })
        key_rows.append({"annotation_id": annotation_id, "item_id": item_id})
    random.Random(seed).shuffle(source_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    source_path = write_jsonl(output_dir / "source_snapshot.jsonl", source_rows)
    key_path = write_jsonl(output_dir / "annotation_key.hidden.jsonl", key_rows)
    manifest = artifact_manifest(
        {"source_snapshot": source_path, "annotation_key": key_path},
        version=VERSION,
        item_count=len(source_rows),
        seed_evidence_source_count=len(evidence),
        seed_evidence_used_count=len(queue),
        seed=seed,
        permitted_use="web-retrieval prioritization only",
        forbidden_use="maturity truth, prevalence, or final benchmark labels",
        hidden_keys_exposed=False,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def _index(rows: list[dict[str, Any]], field: str, source: str) -> dict[str, dict[str, Any]]:
    result = {}
    for row in rows:
        value = normalize_space(row.get(field))
        if not value or value in result:
            raise R5DataError(f"{source}: missing or duplicate {field}")
        result[value] = row
    return result


def validate_seed_triage_reviews(
    source_rows: list[dict[str, Any]], review_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    source_by_id = _index(source_rows, "annotation_id", "seed-triage source")
    review_by_id = _index(review_rows, "annotation_id", "seed-triage reviews")
    if set(source_by_id) != set(review_by_id):
        raise R5DataError("seed-triage review coverage mismatch")
    required = {
        "annotation_id", "search_space_plausible", "objective_plausible",
        "feedback_signal_plausible", "incumbent_bottleneck_plausible",
        "preliminary_class", "evidence_priority", "confidence", "rationale",
    }
    for annotation_id, row in review_by_id.items():
        if set(row) != required:
            raise R5DataError(f"{annotation_id}: seed-triage fields are not exact")
        for field in (
            "search_space_plausible", "objective_plausible",
            "feedback_signal_plausible", "incumbent_bottleneck_plausible",
        ):
            if normalize_space(row.get(field)).lower() not in STATUSES:
                raise R5DataError(f"{annotation_id}: invalid {field}")
        if row.get("preliminary_class") not in CLASSES:
            raise R5DataError(f"{annotation_id}: invalid preliminary class")
        if normalize_space(row.get("evidence_priority")).lower() not in PRIORITIES:
            raise R5DataError(f"{annotation_id}: invalid evidence priority")
        confidence = row.get("confidence")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise R5DataError(f"{annotation_id}: confidence must be numeric")
        if not 0 <= float(confidence) <= 1 or not normalize_space(row.get("rationale")):
            raise R5DataError(f"{annotation_id}: invalid confidence/rationale")
    return [review_by_id[row["annotation_id"]] for row in source_rows]


def select_seed_triage_candidates(
    *, audit_dir: Path, queue_path: Path, review_path: Path,
    review_manifest_path: Path, output_dir: Path, target_n: int,
) -> dict[str, Any]:
    source_path = audit_dir / "source_snapshot.jsonl"
    source = read_jsonl(source_path)
    reviews = validate_seed_triage_reviews(source, read_jsonl(review_path))
    manifest = read_json(review_manifest_path)
    model_id = normalize_space(manifest.get("actual_model_id"))
    if (
        manifest.get("complete") is not True
        or manifest.get("reviewer_kind") != "seed_evidence_triage_model_proxy"
        or not model_id
        or manifest.get("source_sha256") != sha256_file(source_path)
        or manifest.get("output_sha256") != sha256_file(review_path)
        or int(manifest.get("total_items") or -1) != len(reviews)
    ):
        raise R5DataError("invalid seed-triage model manifest")
    keys = _index(
        read_jsonl(audit_dir / "annotation_key.hidden.jsonl"),
        "annotation_id", "seed-triage key",
    )
    queue = read_jsonl(queue_path)
    queue_by_id = {_item_id(row): row for row in queue}
    if len(queue_by_id) != len(queue) or "" in queue_by_id:
        raise R5DataError("seed-triage queue repeats or lacks item IDs")
    labeled = []
    for source_row, review in zip(source, reviews):
        item_id = normalize_space(keys[source_row["annotation_id"]].get("item_id"))
        if item_id not in queue_by_id:
            raise R5DataError(f"seed-triage key has unknown item {item_id}")
        labeled.append((queue_by_id[item_id], review))
    if len(labeled) != len(queue):
        raise R5DataError("seed-triage labels do not cover queue")
    priority_score = {"high": 3, "medium": 2, "low": 1}
    class_score = {"A": 4, "B": 3, "C": 2, "D": 1}
    groups: dict[str, deque[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for domain in sorted({normalize_space((row.get("_r5") or {}).get("broad_field")) for row, _ in labeled}):
        values = [value for value in labeled if normalize_space((value[0].get("_r5") or {}).get("broad_field")) == domain]
        values.sort(key=lambda value: (
            -priority_score[normalize_space(value[1]["evidence_priority"]).lower()],
            -class_score[value[1]["preliminary_class"]],
            -float(value[1]["confidence"]),
            _item_id(value[0]),
        ))
        groups[domain] = deque(values)
    if target_n <= 0 or target_n > len(labeled):
        raise R5DataError(f"invalid seed-triage target_n={target_n}")
    selected = []
    selected_ids = set()
    while len(selected) < target_n:
        progressed = False
        for domain in sorted(groups):
            if groups[domain]:
                selected.append(groups[domain].popleft())
                selected_ids.add(_item_id(selected[-1][0]))
                progressed = True
                if len(selected) == target_n:
                    break
        if not progressed:
            raise R5DataError("seed-triage round robin exhausted early")
    def annotate(value: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
        row, review = value
        return {
            **row,
            "_r5_pre_evidence": {
                **(row.get("_r5_pre_evidence") or {}),
                "seed_evidence_triage": {
                    **review,
                    "actual_model_id": model_id,
                    "permitted_use": "web-retrieval prioritization only",
                    "forbidden_use": "maturity truth or final labels",
                },
            },
        }
    selected_rows = [annotate(value) for value in selected]
    reserve_rows = [annotate(value) for value in labeled if _item_id(value[0]) not in selected_ids]
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_path = write_jsonl(output_dir / "selected_evidence_queue.jsonl", selected_rows)
    selected_json = write_json(output_dir / "selected_evidence_queue.filtered.json", selected_rows)
    reserve_path = write_jsonl(output_dir / "reserve_queue.jsonl", reserve_rows)
    output_manifest = artifact_manifest(
        {
            "input_queue": queue_path,
            "triage_source": source_path,
            "triage_reviews": review_path,
            "triage_review_manifest": review_manifest_path,
            "selected_queue": selected_path,
            "selected_agent_input": selected_json,
            "reserve_queue": reserve_path,
        },
        version=VERSION,
        actual_model_id=model_id,
        input_count=len(queue),
        selected_count=len(selected_rows),
        reserve_count=len(reserve_rows),
        selected_preliminary_class_counts=dict(Counter(value[1]["preliminary_class"] for value in selected)),
        selected_priority_counts=dict(Counter(value[1]["evidence_priority"] for value in selected)),
        selected_field_counts=dict(Counter(normalize_space((value[0].get("_r5") or {}).get("broad_field")) for value in selected)),
        permitted_use="web-retrieval prioritization only",
        forbidden_use="maturity truth, prevalence, or final benchmark labels",
    )
    write_json(output_dir / "manifest.json", output_manifest)
    return output_manifest


def merge_seed_triage_shards(
    *, audit_dir: Path, model_id: str, shard_count: int,
) -> dict[str, Any]:
    source_path = audit_dir / "source_snapshot.jsonl"
    source = read_jsonl(source_path)
    if not source or shard_count <= 0:
        raise R5DataError("seed-triage merge needs source rows and positive shard count")
    source_hash = sha256_file(source_path)
    merged: dict[str, dict[str, Any]] = {}
    artifacts: dict[str, Path] = {"source_snapshot": source_path}
    for shard_index in range(shard_count):
        stem = f"reviews.shard_{shard_index:03d}_of_{shard_count:03d}"
        output_path = audit_dir / f"{stem}.jsonl"
        manifest_path = audit_dir / f"{stem}.run_manifest.json"
        manifest = read_json(manifest_path)
        if (
            manifest.get("complete") is not True
            or manifest.get("reviewer_kind") != "seed_evidence_triage_model_proxy"
            or normalize_space(manifest.get("actual_model_id")) != model_id
            or manifest.get("source_sha256") != source_hash
            or manifest.get("output_sha256") != sha256_file(output_path)
            or manifest.get("shard_index") != shard_index
            or manifest.get("shard_count") != shard_count
        ):
            raise R5DataError(f"invalid seed-triage shard manifest {shard_index}")
        expected_source = [
            row for index, row in enumerate(source)
            if index % shard_count == shard_index
        ]
        rows = validate_seed_triage_reviews(
            expected_source, read_jsonl(output_path)
        )
        if int(manifest.get("total_items") or -1) != len(rows):
            raise R5DataError(f"seed-triage shard {shard_index} count mismatch")
        for row in rows:
            if row["annotation_id"] in merged:
                raise R5DataError("seed-triage shards overlap")
            merged[row["annotation_id"]] = row
        artifacts[f"shard_{shard_index:03d}"] = output_path
        artifacts[f"shard_manifest_{shard_index:03d}"] = manifest_path
    source_ids = [row["annotation_id"] for row in source]
    if set(merged) != set(source_ids):
        raise R5DataError("seed-triage shards do not cover the source")
    output_path = write_jsonl(
        audit_dir / "reviews.jsonl", [merged[annotation_id] for annotation_id in source_ids]
    )
    manifest = artifact_manifest(
        {**artifacts, "reviews": output_path},
        version=VERSION,
        reviewer_kind="seed_evidence_triage_model_proxy",
        actual_model_id=model_id,
        source_sha256=source_hash,
        output_sha256=sha256_file(output_path),
        total_items=len(source),
        shard_count=shard_count,
        complete=True,
        tools_disabled=True,
        permitted_use="web-retrieval prioritization only",
        forbidden_use="maturity truth, prevalence, or final benchmark labels",
    )
    write_json(audit_dir / "reviews.run_manifest.json", manifest)
    return manifest
