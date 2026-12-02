"""Non-destructive, source-traceable target-outcome repair for RQ5.5."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from pathlib import Path
import re
from typing import Any

from .r5_io import R5DataError, artifact_manifest, read_jsonl, write_json, write_jsonl
from .r5_schema import normalize_doi, normalize_space, normalize_text, parse_iso_date


OUTCOME_REPAIR_VERSION = "r5-retrospective-target-outcome-repair-v1"
SOURCE_REPAIR_VERSION = "r5-retrospective-target-source-repair-v1"
ALLOWED_RETRIEVAL_BACKENDS = {
    "integrated_search",
    "local_fulltext_recovery",
    "publisher_api",
}
ALLOWED_SOURCE_QUALITIES = {
    "publisher_full_text",
    "publisher_supplement",
    "author_manuscript",
    "repository_full_text",
}
ALLOWED_SECTIONS = {"methods", "results"}


def _title_key(value: Any) -> str:
    without_markup = re.sub(r"<[^>]+>", "", normalize_space(value))
    return re.sub(r"\s+", "", normalize_text(without_markup))


def _valid_retrieval_timestamp(value: Any) -> bool:
    text = normalize_space(value)
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return False
    return parsed.tzinfo is not None


def _unique_by_doi(rows: list[dict[str, Any]], source: str) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for row in rows:
        doi = normalize_doi(row.get("doi") or row.get("target_doi"))
        if not doi or doi in output:
            raise R5DataError(f"{source} has missing or duplicate target DOI: {doi!r}")
        output[doi] = row
    return output


def _papers_by_doi(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for row in rows:
        doi = normalize_doi(row.get("doi"))
        if not doi:
            continue
        current = output.get(doi)
        if current is None or len(str(row)) > len(str(current)):
            output[doi] = row
    return output


def _validated_card(
    card: dict[str, Any], paper: dict[str, Any]
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    target_doi = normalize_doi(card.get("target_doi"))
    paper_doi = normalize_doi(paper.get("doi"))
    if target_doi != paper_doi:
        raise R5DataError(f"repair card DOI {target_doi!r} does not match target {paper_doi!r}")
    target_title = _title_key(card.get("target_title"))
    if not target_title or target_title != _title_key(paper.get("title")):
        raise R5DataError(f"{target_doi}: repair-card title does not match the target paper")
    backend = normalize_space(card.get("retrieval_backend"))
    retrieved_at = normalize_space(card.get("retrieved_at"))
    if (
        backend not in ALLOWED_RETRIEVAL_BACKENDS
        or not _valid_retrieval_timestamp(retrieved_at)
    ):
        raise R5DataError(f"{target_doi}: invalid retrieval backend or retrieval time")
    sources = card.get("sources")
    if not isinstance(sources, list) or not sources:
        raise R5DataError(f"{target_doi}: repair card requires target-paper source excerpts")
    if len(sources) > 12:
        raise R5DataError(f"{target_doi}: repair card has more than 12 source excerpts")

    excerpts: dict[str, list[str]] = {"methods": [], "results": []}
    frozen_sources: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for source in sources:
        if not isinstance(source, dict):
            raise R5DataError(f"{target_doi}: source excerpt must be an object")
        source_doi = normalize_doi(source.get("doi"))
        section = normalize_space(source.get("section")).lower()
        excerpt = normalize_space(source.get("excerpt"))
        url = normalize_space(source.get("url"))
        title = normalize_space(source.get("title"))
        source_locator = normalize_space(source.get("source_locator"))
        quality = normalize_space(source.get("source_quality"))
        version_status = normalize_space(source.get("target_version_status"))
        publication_date = normalize_space(source.get("publication_date"))
        if source_doi != target_doi or version_status != "exact_target_version":
            raise R5DataError(f"{target_doi}: outcome evidence must be the exact target version")
        if section not in ALLOWED_SECTIONS:
            raise R5DataError(f"{target_doi}: source section must be methods or results")
        if quality not in ALLOWED_SOURCE_QUALITIES:
            raise R5DataError(f"{target_doi}: unsupported target-outcome source quality")
        if _title_key(title) != _title_key(paper.get("title")):
            raise R5DataError(f"{target_doi}: source title does not match the target paper")
        if not url.startswith(("https://", "http://")) or not source_locator or len(excerpt) < 40:
            raise R5DataError(
                f"{target_doi}: source needs URL, source_locator, and a >=40-character excerpt"
            )
        parse_iso_date(publication_date, field=f"{target_doi} publication_date")
        key = (section, normalize_text(excerpt))
        if key in seen:
            raise R5DataError(f"{target_doi}: duplicate target-outcome excerpt")
        seen.add(key)
        excerpts[section].append(excerpt)
        frozen_sources.append({
            "doi": source_doi,
            "url": url,
            "title": title,
            "publication_date": publication_date,
            "section": section,
            "source_locator": source_locator,
            "excerpt": excerpt,
            "source_quality": quality,
            "target_version_status": version_status,
        })
    return excerpts, {
        "target_doi": target_doi,
        "target_title": normalize_space(card.get("target_title")),
        "retrieval_backend": backend,
        "retrieved_at": retrieved_at,
        "sources": frozen_sources,
    }


def _merge_excerpt(existing: Any, additions: list[str]) -> str:
    parts: list[str] = []
    seen: set[str] = set()
    for value in (normalize_space(existing), *additions):
        normalized = normalize_space(value)
        key = normalize_text(normalized)
        if normalized and key not in seen:
            parts.append(normalized)
            seen.add(key)
    return "\n\n".join(parts)


def repair_retrospective_source_snapshot(
    *,
    source_snapshot_path: Path,
    repair_cards_path: Path,
    output_dir: Path,
    expected_items: int = 26,
    minimum_evidence_ready: int = 20,
    minimum_excerpt_characters: int = 80,
) -> dict[str, Any]:
    """Create a repaired proxy source directly from the frozen annotation snapshot."""
    if expected_items <= 0 or not 0 < minimum_evidence_ready <= expected_items:
        raise R5DataError("invalid target-outcome coverage thresholds")
    if minimum_excerpt_characters <= 0:
        raise R5DataError("minimum excerpt characters must be positive")
    snapshot_rows = read_jsonl(source_snapshot_path)
    snapshot = _unique_by_doi(snapshot_rows, "target source snapshot")
    if len(snapshot) != expected_items:
        raise R5DataError(
            f"target source snapshot expected {expected_items} items, found {len(snapshot)}"
        )
    cards = _unique_by_doi(read_jsonl(repair_cards_path), "target outcome repair cards")
    unknown_cards = sorted(set(cards) - set(snapshot))
    if unknown_cards:
        raise R5DataError(f"repair cards contain non-pilot target DOIs: {unknown_cards[:5]}")

    repaired_rows: list[dict[str, Any]] = []
    provenance_rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    for doi, source in sorted(snapshot.items()):
        repaired = dict(source)
        if doi in cards:
            paper_identity = {"doi": doi, "title": source.get("target_title")}
            excerpts, provenance = _validated_card(cards[doi], paper_identity)
            repaired["methods_excerpt"] = _merge_excerpt(
                repaired.get("methods_excerpt"), excerpts["methods"]
            )
            repaired["results_excerpt"] = _merge_excerpt(
                repaired.get("results_excerpt"), excerpts["results"]
            )
            repaired["outcome_repair_version"] = SOURCE_REPAIR_VERSION
            provenance_rows.append({
                "annotation_id": normalize_space(source.get("annotation_id")),
                **provenance,
            })
        methods = normalize_space(repaired.get("methods_excerpt"))
        results = normalize_space(repaired.get("results_excerpt"))
        admissible_characters = len(methods) + len(results)
        coverage_rows.append({
            "annotation_id": normalize_space(source.get("annotation_id")),
            "target_doi": doi,
            "methods_characters": len(methods),
            "results_characters": len(results),
            "admissible_characters": admissible_characters,
            "necessary_evidence_ready": admissible_characters >= minimum_excerpt_characters,
            "repaired": doi in cards,
        })
        repaired_rows.append(repaired)

    evidence_ready = sum(row["necessary_evidence_ready"] for row in coverage_rows)
    passed = evidence_ready >= minimum_evidence_ready
    output_dir.mkdir(parents=True, exist_ok=True)
    repaired_source_path = write_jsonl(
        output_dir / "source_snapshot.repaired.jsonl", repaired_rows
    )
    provenance_path = write_jsonl(
        output_dir / "target_outcome_repair_provenance.jsonl", provenance_rows
    )
    coverage_path = output_dir / "target_outcome_coverage.json"
    write_json(coverage_path, {
        "version": SOURCE_REPAIR_VERSION,
        "expected_items": expected_items,
        "minimum_evidence_ready": minimum_evidence_ready,
        "minimum_excerpt_characters": minimum_excerpt_characters,
        "repair_card_count": len(cards),
        "necessary_evidence_ready_count": evidence_ready,
        "passed": passed,
        "items": coverage_rows,
    })
    manifest = artifact_manifest(
        {
            "source_snapshot": source_snapshot_path,
            "repair_cards": repair_cards_path,
            "repaired_source_snapshot": repaired_source_path,
            "repair_provenance": provenance_path,
            "coverage": coverage_path,
        },
        version=SOURCE_REPAIR_VERSION,
        expected_items=expected_items,
        repair_card_count=len(cards),
        necessary_evidence_ready_count=evidence_ready,
        minimum_evidence_ready=minimum_evidence_ready,
        complete=passed,
        in_place_edit=False,
        method_summary_seed_used_as_evidence=False,
    )
    write_json(output_dir / "manifest.json", manifest)
    if not passed:
        raise R5DataError(
            f"target-outcome source repair coverage is {evidence_ready}/{expected_items}; "
            f"at least {minimum_evidence_ready} are required"
        )
    return manifest


def repair_retrospective_outcomes(
    *,
    papers_path: Path,
    raw_papers_path: Path,
    source_snapshot_path: Path,
    repair_cards_path: Path,
    output_dir: Path,
    expected_items: int = 26,
    minimum_evidence_ready: int = 20,
    minimum_excerpt_characters: int = 80,
) -> dict[str, Any]:
    """Append repaired raw rows and fail unless the necessary 26-item coverage gate passes."""
    if expected_items <= 0 or not 0 < minimum_evidence_ready <= expected_items:
        raise R5DataError("invalid target-outcome coverage thresholds")
    if minimum_excerpt_characters <= 0:
        raise R5DataError("minimum excerpt characters must be positive")

    papers = read_jsonl(papers_path)
    papers_by_doi = _papers_by_doi(papers)
    raw_rows = read_jsonl(raw_papers_path)
    raw_by_paper_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in raw_rows:
        paper_id = normalize_space(row.get("paper_id")).upper()
        if paper_id:
            raw_by_paper_id[paper_id].append(row)
    snapshot = _unique_by_doi(read_jsonl(source_snapshot_path), "target source snapshot")
    if len(snapshot) != expected_items:
        raise R5DataError(
            f"target source snapshot expected {expected_items} items, found {len(snapshot)}"
        )
    missing_papers = sorted(set(snapshot) - set(papers_by_doi))
    if missing_papers:
        raise R5DataError(f"target DOI is missing from papers artifact: {missing_papers[:5]}")
    cards = _unique_by_doi(read_jsonl(repair_cards_path), "target outcome repair cards")
    unknown_cards = sorted(set(cards) - set(snapshot))
    if unknown_cards:
        raise R5DataError(f"repair cards contain non-pilot target DOIs: {unknown_cards[:5]}")

    repaired_rows: list[dict[str, Any]] = []
    repair_provenance: list[dict[str, Any]] = []
    for doi, card in sorted(cards.items()):
        paper = papers_by_doi[doi]
        paper_id = normalize_space(paper.get("paper_id")).upper()
        if not paper_id:
            raise R5DataError(f"{doi}: target paper has no paper_id")
        existing_rows = raw_by_paper_id.get(paper_id) or []
        base = dict(max(existing_rows, key=lambda row: len(str(row)), default={"paper_id": paper_id}))
        excerpts, provenance = _validated_card(card, paper)
        base["paper_id"] = paper_id
        base["methods_excerpt"] = _merge_excerpt(base.get("methods_excerpt"), excerpts["methods"])
        base["results_excerpt"] = _merge_excerpt(base.get("results_excerpt"), excerpts["results"])
        base["outcome_repair_version"] = OUTCOME_REPAIR_VERSION
        base["outcome_repair_target_doi"] = doi
        repaired_rows.append(base)
        repair_provenance.append({"paper_id": paper_id, **provenance})

    combined_raw = [*raw_rows, *repaired_rows]
    best_raw: dict[str, dict[str, Any]] = {}
    for row in combined_raw:
        paper_id = normalize_space(row.get("paper_id")).upper()
        if paper_id and (
            paper_id not in best_raw or len(str(row)) > len(str(best_raw[paper_id]))
        ):
            best_raw[paper_id] = row

    coverage_rows: list[dict[str, Any]] = []
    for doi, target in sorted(snapshot.items()):
        paper = papers_by_doi[doi]
        paper_id = normalize_space(paper.get("paper_id")).upper()
        raw = best_raw.get(paper_id) or {}
        methods = normalize_space(raw.get("methods_excerpt"))
        results = normalize_space(raw.get("results_excerpt"))
        admissible_characters = len(methods) + len(results)
        coverage_rows.append({
            "target_doi": doi,
            "target_title": normalize_space(target.get("target_title")),
            "paper_id": paper_id,
            "methods_characters": len(methods),
            "results_characters": len(results),
            "admissible_characters": admissible_characters,
            "necessary_evidence_ready": admissible_characters >= minimum_excerpt_characters,
            "repaired": doi in cards,
        })
    evidence_ready = sum(row["necessary_evidence_ready"] for row in coverage_rows)
    passed = evidence_ready >= minimum_evidence_ready

    output_dir.mkdir(parents=True, exist_ok=True)
    pilot_papers_path = write_jsonl(
        output_dir / "pilot_papers.jsonl",
        [papers_by_doi[doi] for doi in sorted(snapshot)],
    )
    repaired_raw_path = write_jsonl(output_dir / "raw_papers.repaired.jsonl", combined_raw)
    provenance_path = write_jsonl(
        output_dir / "target_outcome_repair_provenance.jsonl", repair_provenance
    )
    coverage_path = output_dir / "target_outcome_coverage.json"
    coverage = {
        "version": OUTCOME_REPAIR_VERSION,
        "expected_items": expected_items,
        "minimum_evidence_ready": minimum_evidence_ready,
        "minimum_excerpt_characters": minimum_excerpt_characters,
        "repair_card_count": len(cards),
        "necessary_evidence_ready_count": evidence_ready,
        "passed": passed,
        "items": coverage_rows,
    }
    write_json(coverage_path, coverage)
    manifest = artifact_manifest(
        {
            "papers": papers_path,
            "raw_papers": raw_papers_path,
            "source_snapshot": source_snapshot_path,
            "repair_cards": repair_cards_path,
            "pilot_papers": pilot_papers_path,
            "repaired_raw_papers": repaired_raw_path,
            "repair_provenance": provenance_path,
            "coverage": coverage_path,
        },
        version=OUTCOME_REPAIR_VERSION,
        original_raw_row_count=len(raw_rows),
        appended_repair_row_count=len(repaired_rows),
        combined_raw_row_count=len(combined_raw),
        necessary_evidence_ready_count=evidence_ready,
        minimum_evidence_ready=minimum_evidence_ready,
        complete=passed,
        in_place_edit=False,
        method_summary_seed_used_as_evidence=False,
    )
    write_json(output_dir / "manifest.json", manifest)
    if not passed:
        raise R5DataError(
            f"target-outcome repair coverage is {evidence_ready}/{expected_items}; "
            f"at least {minimum_evidence_ready} are required"
        )
    return manifest
