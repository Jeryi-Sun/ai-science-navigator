"""Offline audits and retrospective-candidate construction for R5."""
from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .r5_io import R5DataError, artifact_manifest, read_jsonl, write_json, write_jsonl
from .r5_schema import normalize_doi, normalize_space, normalize_text, parse_iso_date


_HASSABIS_FIELDS = (
    "search_space_evidence",
    "objective_function_evidence",
    "data_or_simulator_evidence",
)


def _nonempty(row: dict[str, Any], field: str) -> bool:
    value = row.get(field)
    return isinstance(value, str) and bool(value.strip())


def _duplicate_values(values: list[str]) -> dict[str, int]:
    return {value: count for value, count in Counter(v for v in values if v).items() if count > 1}


def _summary_total(path: Path | None) -> int | None:
    if path is None or not path.exists():
        return None
    match = re.search(r"Total papers\s*:\s*(\d+)", path.read_text(encoding="utf-8"))
    return int(match.group(1)) if match else None


def audit_benchmark_dataset(
    *,
    papers_path: Path,
    raw_papers_path: Path,
    feedback_profile_path: Path | None = None,
    summary_path: Path | None = None,
) -> dict[str, Any]:
    papers = read_jsonl(papers_path)
    raw_rows = read_jsonl(raw_papers_path)
    feedback_rows = read_jsonl(feedback_profile_path) if feedback_profile_path else []

    paper_ids = [str(row.get("paper_id") or "").upper() for row in papers]
    dois = [normalize_doi(row.get("doi")) for row in papers]
    raw_ids = [str(row.get("paper_id") or "").upper() for row in raw_rows]
    unique_paper_ids = {value for value in paper_ids if value}
    unique_raw_ids = {value for value in raw_ids if value}
    statuses = Counter(str(row.get("extraction_status") or "missing") for row in papers)
    venues = Counter(str(row.get("venue") or "unknown") for row in papers)
    tiers = Counter(str(row.get("venue_tier") or "unknown") for row in papers)
    dates = [str(row.get("publication_date")) for row in papers if row.get("publication_date")]
    required_all = sum(
        1
        for row in papers
        if _nonempty(row, "research_question")
        and all(_nonempty(row, field) for field in _HASSABIS_FIELDS)
        and _nonempty(row, "method_summary")
    )
    summary_total = _summary_total(summary_path)
    paths = {"papers": papers_path, "raw_papers": raw_papers_path}
    if feedback_profile_path:
        paths["feedback_profile"] = feedback_profile_path
    if summary_path and summary_path.exists():
        paths["summary"] = summary_path

    return {
        "source_manifest": artifact_manifest(paths),
        "counts": {
            "paper_rows": len(papers),
            "unique_paper_ids": len(unique_paper_ids),
            "raw_rows": len(raw_rows),
            "unique_raw_paper_ids": len(unique_raw_ids),
            "raw_coverage_unique_ids": len(unique_paper_ids & unique_raw_ids),
            "missing_raw_unique_ids": len(unique_paper_ids - unique_raw_ids),
            "feedback_rows": len(feedback_rows),
            "all_five_extracted_fields_nonempty": required_all,
        },
        "extraction_status": dict(sorted(statuses.items())),
        "venue_tier": dict(sorted(tiers.items())),
        "top_venues": dict(venues.most_common(20)),
        "date_range": {"min": min(dates) if dates else None, "max": max(dates) if dates else None},
        "duplicates": {
            "paper_ids": _duplicate_values(paper_ids),
            "normalized_dois": _duplicate_values(dois),
            "raw_paper_ids": _duplicate_values(raw_ids),
        },
        "summary": {
            "reported_total": summary_total,
            "is_stale": summary_total is not None and summary_total != len(papers),
        },
    }


def write_benchmark_audit(
    *,
    papers_path: Path,
    raw_papers_path: Path,
    output_dir: Path,
    feedback_profile_path: Path | None = None,
    summary_path: Path | None = None,
) -> dict[str, Any]:
    audit = audit_benchmark_dataset(
        papers_path=papers_path,
        raw_papers_path=raw_papers_path,
        feedback_profile_path=feedback_profile_path,
        summary_path=summary_path,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "audit.json", audit)
    return audit


def _candidate_precedence(row: dict[str, Any], raw_ids: set[str]) -> tuple[int, int, int, str]:
    paper_id = str(row.get("paper_id") or "").upper()
    status_rank = {"ok": 2, "partial": 1}.get(str(row.get("extraction_status") or ""), 0)
    field_count = sum(
        _nonempty(row, field)
        for field in ("research_question", *_HASSABIS_FIELDS, "method_summary")
    )
    return status_rank, int(paper_id in raw_ids), field_count, str(row.get("extracted_at") or "")


def _ai_core_review_status(row: dict[str, Any]) -> tuple[str, str]:
    decision = row.get("_filter") or row.get("r5_ai_core_review") or {}
    if not isinstance(decision, dict):
        return "needs_review", "missing structured AI-core review"
    keep = decision.get("keep")
    verdict = str(decision.get("verdict") or "")
    if keep is True and verdict == "ai4science_core":
        return "verified", str(decision.get("reason") or "")
    if keep is False:
        return "excluded", str(decision.get("reason") or verdict or "AI-core review rejected")
    return "needs_review", str(decision.get("reason") or "AI-core review incomplete")


def build_retrospective_candidates(
    *, papers_path: Path, raw_papers_path: Path, output_path: Path
) -> dict[str, Any]:
    papers = read_jsonl(papers_path)
    raw_rows = read_jsonl(raw_papers_path)
    raw_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in raw_rows:
        raw_by_id[str(row.get("paper_id") or "").upper()].append(row)
    raw_ids = set(raw_by_id)

    by_identity: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in papers:
        doi = normalize_doi(row.get("doi"))
        paper_id = str(row.get("paper_id") or "").upper()
        title_key = normalize_text(row.get("title"))
        identity = f"doi:{doi}" if doi else (f"id:{paper_id}" if paper_id else f"title:{title_key}")
        by_identity[identity].append(row)

    candidates: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    review_statuses: Counter[str] = Counter()
    for identity, group in sorted(by_identity.items()):
        row = max(group, key=lambda value: _candidate_precedence(value, raw_ids))
        paper_id = str(row.get("paper_id") or "").upper()
        reasons: list[str] = []
        if str(row.get("extraction_status") or "") != "ok":
            reasons.append("extraction_status_not_ok")
        if not paper_id or not normalize_text(row.get("title")):
            reasons.append("missing_paper_identity")
        try:
            first_public_date = parse_iso_date(row.get("publication_date"), field="publication_date")
        except ValueError:
            first_public_date = None
            reasons.append("missing_or_invalid_publication_date")
        if not _nonempty(row, "research_question"):
            reasons.append("missing_research_question")
        if not _nonempty(row, "method_summary") and paper_id not in raw_ids:
            reasons.append("missing_method_and_raw_outcome")

        ai_status, ai_reason = _ai_core_review_status(row)
        review_statuses[ai_status] += 1
        if ai_status == "excluded":
            reasons.append("ai_core_review_rejected")
        if reasons:
            exclusions.append({
                "identity": identity,
                "paper_id": paper_id,
                "reasons": reasons,
                "duplicate_rows": len(group),
            })
            continue

        raw_candidates = raw_by_id.get(paper_id) or []
        raw = max(raw_candidates, key=lambda value: len(str(value)), default={})
        item_id = "r5a_" + re.sub(r"[^A-Za-z0-9]", "", paper_id).lower()
        candidates.append({
            "item_id": item_id,
            "dataset_name": "retrospective_known_positive",
            "paper_id": paper_id,
            "title": str(row.get("title") or ""),
            "doi": normalize_doi(row.get("doi")),
            "url": str(row.get("url") or ""),
            "venue": str(row.get("venue") or ""),
            "venue_tier": str(row.get("venue_tier") or ""),
            "target_first_public_date": first_public_date.isoformat() if first_public_date else "",
            "evidence_cutoff_policy": "target_first_public_date_minus_90d",
            "research_question_seed": str(row.get("research_question") or ""),
            "hassabis_evidence_seed": {
                field: str(row.get(field) or "") for field in _HASSABIS_FIELDS
            },
            "ai_core_review_status": ai_status,
            "ai_core_review_reason": ai_reason,
            "requires_ai_core_review": ai_status != "verified",
            "outcome_packet": {
                "method_summary_seed": str(row.get("method_summary") or ""),
                "abstract": str(raw.get("abstract") or row.get("abstract") or ""),
                "intro_excerpt": str(raw.get("intro_excerpt") or row.get("intro_excerpt") or ""),
                "methods_excerpt": str(raw.get("methods_excerpt") or row.get("methods_excerpt") or ""),
                "results_excerpt": str(raw.get("results_excerpt") or row.get("results_excerpt") or ""),
                "raw_available": bool(raw),
            },
            "source_identity": identity,
            "duplicate_rows_collapsed": len(group),
        })

    write_jsonl(output_path, candidates)
    write_jsonl(output_path.with_name("retrospective_exclusions.jsonl"), exclusions)
    summary = {
        "input_rows": len(papers),
        "deduplicated_identities": len(by_identity),
        "candidate_rows": len(candidates),
        "excluded_rows": len(exclusions),
        "ai_core_review_status": dict(sorted(review_statuses.items())),
        "raw_outcome_coverage": sum(bool(row["outcome_packet"]["raw_available"]) for row in candidates),
        "output": str(output_path),
    }
    write_json(output_path.with_name("retrospective_candidates_summary.json"), summary)
    return summary


def sample_retrospective_candidates(
    *,
    input_path: Path,
    output_path: Path,
    target_n: int,
    seed: int = 20260716,
) -> dict[str, Any]:
    """Freeze a raw-covered review queue without using Agent3 or method quality."""
    if target_n <= 0:
        raise R5DataError("target_n must be positive")
    input_rows = read_jsonl(input_path)
    rows = [
        row for row in input_rows
        if (row.get("outcome_packet") or {}).get("raw_available") is True
    ]
    if len(rows) < target_n:
        raise R5DataError(f"only {len(rows)} raw-covered retrospective candidates; need {target_n}")
    by_tier: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_tier[normalize_space(row.get("venue_tier")) or "unknown"].append(row)
    rng = random.Random(seed)
    for tier_rows in by_tier.values():
        tier_rows.sort(key=lambda row: str(row.get("item_id")))
        rng.shuffle(tier_rows)
    tiers = sorted(by_tier)
    selected: list[dict[str, Any]] = []
    while len(selected) < target_n:
        progressed = False
        for tier in tiers:
            if by_tier[tier] and len(selected) < target_n:
                selected.append(by_tier[tier].pop())
                progressed = True
        if not progressed:
            break
    rng.shuffle(selected)
    write_jsonl(output_path, selected)
    summary = {
        "input_rows": len(input_rows),
        "raw_covered_rows": len(rows),
        "target_n": target_n,
        "seed": seed,
        "sampled_rows": len(selected),
        "venue_tier_sample": dict(Counter(normalize_space(row.get("venue_tier")) or "unknown" for row in selected)),
        "output": str(output_path),
    }
    write_json(output_path.with_name(output_path.stem + "_summary.json"), summary)
    return summary
