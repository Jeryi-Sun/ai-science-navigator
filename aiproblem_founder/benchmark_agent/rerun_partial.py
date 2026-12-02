"""Re-run extraction on papers whose status != "ok" in an existing run.

Reads papers.jsonl + raw_papers.jsonl from --input run dir, finds rows where
``extraction_status`` is "partial" or "failed" (configurable), reconstructs
a minimal VenueHit from each row, calls extract_all() again, and rewrites
both jsonls in place (preserving order). state.json counters refreshed.

This is the recovery path for cases where the original collect ran with a
weaker fulltext pipeline (no Unpaywall) or a flaky LLM run that returned
empty Hassabis fields. Re-running on the same paper is cheap because the
candidate filter and the OpenAlex search are skipped entirely.
"""
from __future__ import annotations

import json
import logging
import shutil
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from ..shared.models import BenchmarkPaper
from ..shared.settings import ApiSettings
from ..solved_agent.searcher import VenueHit
from .extractor import extract_all

logger = logging.getLogger(__name__)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _paper_to_hit(paper: BenchmarkPaper) -> VenueHit:
    """Reconstruct a VenueHit from a stored BenchmarkPaper.

    Only the fields read by fulltext.py / extractor.py are populated. We
    deliberately leave ``raw`` empty — Unpaywall and arXiv lookups go off
    the DOI alone, and we don't have the OpenAlex raw record cached.
    """
    return VenueHit(
        title=paper.title,
        url=paper.url,
        year=paper.publication_year,
        venue=paper.venue,
        venue_tier=paper.venue_tier,
        source_id=paper.source_id,
        cited_by_count=paper.cited_by_count,
        abstract=paper.abstract,
        doi=paper.doi,
        raw={},
    )


def _load_jsonl(path: Path) -> list[dict]:
    out: list[dict] = []
    if not path.exists():
        return out
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _atomic_rewrite_jsonl(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def rerun_partial(
    *,
    run_dir: Path,
    statuses_to_retry: set[str],
    paper_limit: int | None = None,
    intro_max: int = 2500,
    methods_max: int = 4000,
    results_max: int = 1500,
    settings: ApiSettings | None = None,
) -> dict:
    if settings is None:
        settings = ApiSettings.from_env()
    if not run_dir.exists():
        raise FileNotFoundError(run_dir)

    papers_path = run_dir / "papers.jsonl"
    raw_path = run_dir / "raw_papers.jsonl"
    state_path = run_dir / "state.json"

    papers_rows = _load_jsonl(papers_path)
    raw_rows = _load_jsonl(raw_path)
    if not papers_rows:
        raise RuntimeError(f"no papers.jsonl found in {run_dir}")
    logger.info("Loaded %d papers, %d raw rows from %s",
                len(papers_rows), len(raw_rows), run_dir)

    # Back up before any writes.
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    for p in (papers_path, raw_path, state_path):
        if p.exists():
            shutil.copy(p, p.with_suffix(p.suffix + f".bak.{ts}"))
    logger.info("Backed up papers/raw/state to .bak.%s", ts)

    # Index raw rows by paper_id for in-place update; rows that weren't
    # written in the previous run (legacy data) won't have a match.
    raw_by_id: dict[str, int] = {
        r.get("paper_id", ""): i for i, r in enumerate(raw_rows) if r.get("paper_id")
    }

    targets = [
        (i, row) for i, row in enumerate(papers_rows)
        if row.get("extraction_status") in statuses_to_retry
    ]
    if paper_limit:
        targets = targets[:paper_limit]
    logger.info("Retrying %d papers with status in %s", len(targets), sorted(statuses_to_retry))

    updated = 0
    upgraded_to_ok = 0
    upgraded_to_partial = 0
    still_failed = 0
    for n, (idx, row) in enumerate(targets, 1):
        try:
            paper = BenchmarkPaper(**row)
        except TypeError as exc:
            logger.warning("[%d/%d] cannot rebuild BenchmarkPaper for row %d: %s",
                           n, len(targets), idx, exc)
            continue
        prev_status = paper.extraction_status
        hit = _paper_to_hit(paper)
        logger.info("[%d/%d] re-extract paper_id=%s status=%s title=%r",
                    n, len(targets), paper.paper_id, prev_status, paper.title[:80])
        try:
            _, raw_sections = extract_all(
                paper, hit, settings,
                intro_max=intro_max,
                methods_max=methods_max,
                results_max=results_max,
            )
        except Exception as exc:
            logger.warning("  extract_all crashed: %s", exc)
            continue

        new_status = paper.extraction_status
        logger.info("  status %s → %s  rq=%d method=%d ss=%d obj=%d dat=%d",
                    prev_status, new_status,
                    len(paper.research_question), len(paper.method_summary),
                    len(paper.search_space_evidence),
                    len(paper.objective_function_evidence),
                    len(paper.data_or_simulator_evidence))

        new_row = asdict(paper)
        papers_rows[idx] = new_row
        # Update or append raw row.
        new_raw_row = dict(new_row)
        new_raw_row["intro_excerpt"] = raw_sections.get("intro_raw", paper.intro_excerpt)
        new_raw_row["methods_excerpt"] = raw_sections.get("methods_raw", paper.methods_excerpt)
        new_raw_row["results_excerpt"] = raw_sections.get("results_raw", paper.results_excerpt)
        if paper.paper_id in raw_by_id:
            raw_rows[raw_by_id[paper.paper_id]] = new_raw_row
        else:
            raw_rows.append(new_raw_row)
            raw_by_id[paper.paper_id] = len(raw_rows) - 1

        # Commit after every paper — never lose work to a mid-loop crash.
        _atomic_rewrite_jsonl(papers_path, papers_rows)
        _atomic_rewrite_jsonl(raw_path, raw_rows)

        updated += 1
        if new_status == "ok":
            upgraded_to_ok += 1
        elif new_status == "partial":
            upgraded_to_partial += 1
        elif new_status == "failed":
            still_failed += 1

    # Refresh state.json counters
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            state = {}
        counters = state.get("counters") or {}
        counters["extraction_ok"] = sum(1 for r in papers_rows if r.get("extraction_status") == "ok")
        counters["extraction_partial"] = sum(1 for r in papers_rows if r.get("extraction_status") == "partial")
        counters["extraction_failed"] = sum(1 for r in papers_rows if r.get("extraction_status") == "failed")
        state["counters"] = counters
        state.setdefault("rerun_partial_history", []).append({
            "ts": _now_iso(),
            "retried": len(targets),
            "updated": updated,
            "upgraded_to_ok": upgraded_to_ok,
            "upgraded_to_partial": upgraded_to_partial,
            "still_failed": still_failed,
            "statuses_to_retry": sorted(statuses_to_retry),
        })
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2),
                              encoding="utf-8")

    summary = {
        "retried": len(targets),
        "updated": updated,
        "upgraded_to_ok": upgraded_to_ok,
        "upgraded_to_partial": upgraded_to_partial,
        "still_failed": still_failed,
        "papers_total": len(papers_rows),
        "papers_ok": sum(1 for r in papers_rows if r.get("extraction_status") == "ok"),
        "papers_partial": sum(1 for r in papers_rows if r.get("extraction_status") == "partial"),
        "papers_failed": sum(1 for r in papers_rows if r.get("extraction_status") == "failed"),
    }
    logger.info("Re-run complete: %s", summary)
    return summary
