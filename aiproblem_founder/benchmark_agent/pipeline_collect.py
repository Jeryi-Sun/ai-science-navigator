"""Orchestrator for the `collect` subcommand.

Pulls Tier1/Tier2 AI papers in the time window, filters to AI-core method,
extracts ground-truth fields, and writes papers.jsonl. Streams progress to
``progress.json`` so the monitoring HTML can render a live dashboard.

Resume
------
A ``state.json`` is maintained next to ``papers.jsonl``:

  {
    "processed_ids":  [<work_id>, ...],   # every candidate we passed through
    "accepted_ids":   [<work_id>, ...],   # subset that passed the filter
    "target_papers":  1000,
    "days":           365,
    "min_date":       "2025-05-24",
    "started_at":     "...",
    "last_cursor":    "..."
  }

On startup, if ``state.json`` exists in ``output_dir``, the pipeline picks up
where it left off: skip_ids = processed_ids, target counts decrement by how
many accepted_ids we already have.
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from ..shared.models import BenchmarkPaper
from ..shared.settings import ApiSettings
from .extractor import extract_all, hit_to_paper
from .searcher import _days_ago_iso, iter_filtered_ai_core_papers

logger = logging.getLogger(__name__)


def _make_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:6]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _stream_append_jsonl(path: Path, paper: BenchmarkPaper) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(paper), ensure_ascii=False) + "\n")


def _stream_append_raw_jsonl(
    path: Path, paper: BenchmarkPaper, raw_sections: dict[str, str]
) -> None:
    """Write a copy of *paper* where the three section excerpts are the
    untruncated raw bodies (from raw_sections). Other fields unchanged.

    Schema matches BenchmarkPaper: ``intro_excerpt`` / ``methods_excerpt`` /
    ``results_excerpt`` are simply longer here than in ``papers.jsonl``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    d = asdict(paper)
    d["intro_excerpt"] = raw_sections.get("intro_raw", paper.intro_excerpt)
    d["methods_excerpt"] = raw_sections.get("methods_raw", paper.methods_excerpt)
    d["results_excerpt"] = raw_sections.get("results_raw", paper.results_excerpt)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")


def _count_jsonl_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


class _RunState:
    """In-memory + on-disk state used for resume and progress reporting."""

    def __init__(self, state_path: Path, *, target_papers: int,
                 days: int | None, min_date: str | None,
                 max_date: str | None, paper_limit: int | None):
        self.state_path = state_path
        self.processed_ids: set[str] = set()
        self.accepted_ids: set[str] = set()
        self.target_papers = target_papers
        self.days = days
        self.min_date = min_date
        self.max_date = max_date
        self.candidate_cap = paper_limit  # raw-candidate cap (None=unlimited)
        self.started_at = _now_iso()
        self.last_cursor: str | None = None
        self.openalex_total: int | None = None
        # Counters for progress.json
        self.pages_seen = 0
        self.candidates_seen = 0
        self.dropped_not_core = 0
        self.accepted_total = 0
        self.extraction_ok = 0
        self.extraction_partial = 0
        self.extraction_failed = 0

    @classmethod
    def load_or_init(cls, output_dir: Path, *, target_papers: int,
                     days: int | None, min_date: str | None,
                     max_date: str | None, paper_limit: int | None) -> "_RunState":
        state_path = output_dir / "state.json"
        if state_path.exists():
            data = json.loads(state_path.read_text(encoding="utf-8"))
            # On resume, time window is locked to the original run's, but
            # target_papers can be raised by the caller — letting users
            # "continue and grab N more" without restarting.
            old_target = data.get("target_papers", target_papers)
            new_target = max(target_papers, old_target)
            s = cls(state_path,
                    target_papers=new_target,
                    days=data.get("days", days),
                    min_date=data.get("min_date", min_date),
                    max_date=data.get("max_date", max_date),
                    paper_limit=data.get("candidate_cap", paper_limit))
            s.processed_ids = set(data.get("processed_ids", []))
            s.accepted_ids = set(data.get("accepted_ids", []))
            s.accepted_total = len(s.accepted_ids)
            s.started_at = data.get("started_at", _now_iso())
            s.last_cursor = data.get("last_cursor")
            counters = data.get("counters") or {}
            s.pages_seen = counters.get("pages_seen", 0)
            s.candidates_seen = counters.get("candidates_seen", len(s.processed_ids))
            s.dropped_not_core = counters.get("dropped_not_core", 0)
            s.extraction_ok = counters.get("extraction_ok", 0)
            s.extraction_partial = counters.get("extraction_partial", 0)
            s.extraction_failed = counters.get("extraction_failed", 0)
            logger.info(
                "Resuming from %s: %d processed, %d accepted, target=%d (was %d)",
                state_path, len(s.processed_ids), s.accepted_total,
                s.target_papers, old_target,
            )
            return s
        return cls(state_path,
                   target_papers=target_papers, days=days,
                   min_date=min_date, max_date=max_date,
                   paper_limit=paper_limit)

    def save(self) -> None:
        data = {
            "target_papers": self.target_papers,
            "days": self.days,
            "min_date": self.min_date,
            "max_date": self.max_date,
            "candidate_cap": self.candidate_cap,
            "started_at": self.started_at,
            "last_cursor": self.last_cursor,
            "openalex_total": self.openalex_total,
            "processed_ids": sorted(self.processed_ids),
            "accepted_ids": sorted(self.accepted_ids),
            "counters": {
                "pages_seen": self.pages_seen,
                "candidates_seen": self.candidates_seen,
                "dropped_not_core": self.dropped_not_core,
                "extraction_ok": self.extraction_ok,
                "extraction_partial": self.extraction_partial,
                "extraction_failed": self.extraction_failed,
            },
        }
        _atomic_write(self.state_path, json.dumps(data, ensure_ascii=False, indent=2))


def _write_progress(progress_path: Path, state: _RunState,
                    *, current_paper: str = "", phase: str = "running",
                    run_id: str = "", t_start: float = 0.0) -> None:
    elapsed = max(0.0, time.time() - t_start) if t_start else 0.0
    rate = state.accepted_total / elapsed if elapsed > 0 else 0.0
    remaining = max(0, state.target_papers - state.accepted_total)
    eta_seconds = (remaining / rate) if rate > 0 else None
    data = {
        "run_id": run_id,
        "phase": phase,
        "current_paper": current_paper,
        "started_at": state.started_at,
        "updated_at": _now_iso(),
        "target_papers": state.target_papers,
        "min_date": state.min_date,
        "max_date": state.max_date,
        "openalex_total": state.openalex_total,
        "pages_seen": state.pages_seen,
        "candidates_seen": state.candidates_seen,
        "dropped_not_core": state.dropped_not_core,
        "accepted_total": state.accepted_total,
        "extraction_ok": state.extraction_ok,
        "extraction_partial": state.extraction_partial,
        "extraction_failed": state.extraction_failed,
        "elapsed_seconds": int(elapsed),
        "eta_seconds": int(eta_seconds) if eta_seconds is not None else None,
        "papers_per_minute": round(rate * 60, 2) if rate > 0 else 0.0,
    }
    _atomic_write(progress_path, json.dumps(data, ensure_ascii=False, indent=2))


def run_collect(
    *,
    output_dir: Path | None = None,
    target_papers: int = 1000,
    days: int | None = 365,
    min_date: str | None = None,
    max_date: str | None = None,
    paper_limit: int | None = None,
    use_llm_filter: bool = True,
    include_tier2: bool = True,
    intro_max: int = 2500,
    methods_max: int = 4000,
    results_max: int = 1500,
    progress_save_every: int = 1,
    settings: ApiSettings | None = None,
) -> dict:
    """Collect AI-core papers in the time window, up to ``target_papers``.

    Picks up from ``output_dir/state.json`` if present (resume). Streams
    progress to ``output_dir/progress.json`` after every paper.

    ``paper_limit`` is a *raw OpenAlex candidate* cap (None = unlimited). Use
    it for smoke tests; for real runs leave it None and let ``target_papers``
    drive when we stop.
    """
    if settings is None:
        settings = ApiSettings.from_env()

    if output_dir is None:
        output_dir = Path("runs") / "benchmark" / _make_run_id()
    output_dir.mkdir(parents=True, exist_ok=True)
    papers_path = output_dir / "papers.jsonl"
    raw_papers_path = output_dir / "raw_papers.jsonl"
    progress_path = output_dir / "progress.json"

    state = _RunState.load_or_init(
        output_dir,
        target_papers=target_papers, days=days,
        min_date=min_date, max_date=max_date,
        paper_limit=paper_limit,
    )
    # Lock the time window to whatever the original run was using so a resume
    # never accidentally widens the search.
    if state.min_date is None and days is not None:
        state.min_date = _days_ago_iso(days)

    # On resume: if papers.jsonl already exists but raw_papers.jsonl is missing
    # (older run), we cannot reconstruct the untruncated sections — the PDFs
    # would have to be re-fetched. Warn and continue; new papers will get raw
    # appended, but older ones stay truncation-only.
    papers_count = _count_jsonl_lines(papers_path)
    raw_count = _count_jsonl_lines(raw_papers_path)
    if papers_count > raw_count:
        logger.warning(
            "resume: papers.jsonl has %d lines but raw_papers.jsonl has %d. "
            "Older papers cannot be backfilled (would require re-downloading PDFs). "
            "Going forward, both files will stay in sync.",
            papers_count, raw_count,
        )

    run_id = output_dir.name
    logger.info("Benchmark collect run_id=%s  target=%d  output=%s",
                run_id, state.target_papers, output_dir)
    t_start = time.time()
    _write_progress(progress_path, state, phase="searching",
                    run_id=run_id, t_start=t_start)

    def _on_page(page_num: int, next_cursor: str | None, total: int | None) -> None:
        state.pages_seen = max(state.pages_seen, page_num)
        state.last_cursor = next_cursor
        if state.openalex_total is None and total is not None:
            state.openalex_total = total
        _write_progress(progress_path, state, phase="searching",
                        run_id=run_id, t_start=t_start)

    def _on_filter(hit, accepted: bool, role: str, reason: str) -> None:
        state.candidates_seen += 1
        # Record every candidate we've made an LLM decision on — both
        # accepted and dropped — so a resumed run does not re-spend filter
        # tokens on papers we already ruled out.
        work_id = ""
        raw = hit.raw or {}
        work_id_full = raw.get("id") or ""
        if work_id_full:
            work_id = work_id_full.rsplit("/", 1)[-1].upper()
        if work_id:
            state.processed_ids.add(work_id)
        if not accepted:
            state.dropped_not_core += 1
        # Write progress every candidate decision (so the dashboard moves
        # even when most are being filtered out).
        _write_progress(progress_path, state, phase="filtering",
                        current_paper=hit.title[:120],
                        run_id=run_id, t_start=t_start)

    accepted_iter = iter_filtered_ai_core_papers(
        settings,
        days=days, min_date=state.min_date, max_date=state.max_date,
        use_llm_filter=use_llm_filter,
        include_tier2=include_tier2,
        candidate_cap=state.candidate_cap,
        skip_ids=state.processed_ids,
        on_filter=_on_filter,
        on_page=_on_page,
    )

    for hit in accepted_iter:
        if state.accepted_total >= state.target_papers:
            logger.info("Reached target of %d accepted papers", state.target_papers)
            break

        paper = hit_to_paper(hit)
        # Mark processed up-front so a crash mid-extraction doesn't re-process.
        state.processed_ids.add(paper.paper_id)
        state.accepted_ids.add(paper.paper_id)
        state.accepted_total += 1

        idx = state.accepted_total
        logger.info("[%d/%d] extracting: %s", idx, state.target_papers, hit.title[:90])
        _write_progress(progress_path, state, phase="extracting",
                        current_paper=hit.title[:120],
                        run_id=run_id, t_start=t_start)

        try:
            _, raw_sections = extract_all(
                paper, hit, settings,
                intro_max=intro_max,
                methods_max=methods_max,
                results_max=results_max,
            )
        except Exception as exc:
            logger.warning("extract_all crashed for %s: %s", hit.title[:60], exc)
            paper.extraction_status = "failed"
            paper.extracted_at = _now_iso()
            raw_sections = {"intro_raw": "", "methods_raw": "", "results_raw": ""}

        if paper.extraction_status == "ok":
            state.extraction_ok += 1
        elif paper.extraction_status == "partial":
            state.extraction_partial += 1
        else:
            state.extraction_failed += 1

        # Write raw first: if we crash between the two writes, raw has one
        # extra line for this paper_id but papers.jsonl is the source of
        # truth for "what's been processed", so resume stays consistent
        # (the paper_id was already added to processed_ids above).
        _stream_append_raw_jsonl(raw_papers_path, paper, raw_sections)
        _stream_append_jsonl(papers_path, paper)
        logger.info("  status=%s  rq=%d  method=%d chars",
                    paper.extraction_status,
                    len(paper.research_question),
                    len(paper.method_summary))

        if state.accepted_total % progress_save_every == 0:
            state.save()
        _write_progress(progress_path, state, phase="extracting",
                        current_paper=hit.title[:120],
                        run_id=run_id, t_start=t_start)

    state.save()
    _write_progress(progress_path, state, phase="done",
                    run_id=run_id, t_start=t_start)

    counts = {
        "total_accepted": state.accepted_total,
        "ok": state.extraction_ok,
        "partial": state.extraction_partial,
        "failed": state.extraction_failed,
        "candidates_seen": state.candidates_seen,
        "dropped_not_core": state.dropped_not_core,
    }

    # Final export of CSV/SQLite/summary (read all papers back from jsonl).
    papers_loaded: list[BenchmarkPaper] = []
    if papers_path.exists():
        with papers_path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                papers_loaded.append(BenchmarkPaper(**json.loads(line)))

    from .exporter import export_collect
    out_paths = export_collect(output_dir, papers_loaded, run_id)
    out_paths["state"] = state.state_path
    out_paths["progress"] = progress_path
    out_paths["raw_papers"] = raw_papers_path
    logger.info("Collect complete: %s", counts)
    return {"run_id": run_id, "output_paths": out_paths, "counts": counts}
