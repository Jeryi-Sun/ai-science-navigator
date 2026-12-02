"""Post-hoc filter pass for benchmark_agent.

After ``collect`` finishes, this pass re-screens every paper in
``papers.jsonl`` with a stronger LLM prompt that has access to the
*extracted* fields (research_question, method_summary, Hassabis evidence),
not just the OpenAlex abstract. The original filter only saw title+abstract;
the post-hoc filter sees the whole paper picture, so it can catch:

- Pure-AI papers that slipped through (e.g. ICLR-style video QA papers in
  Tier2 venues, before we tightened the venue whitelist).
- Auxiliary-tool papers where the LLM extractor noticed AI was peripheral.
- Papers whose extraction succeeded but the method is too vague to make a
  useful benchmark target.

Outputs (next to the input papers.jsonl):
- ``papers_filtered.jsonl``   — papers that pass the post-hoc filter
- ``papers_dropped.jsonl``    — papers that were dropped, with reason+verdict
- ``filter_progress.json``    — live progress for the monitor dashboard
- ``filter_state.json``       — resume key (list of processed paper_ids)

Resume: re-running with the same --input picks up where it left off.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..shared.http_utils import http_post_json
from ..shared.models import BenchmarkPaper
from ..shared.settings import ApiSettings

logger = logging.getLogger(__name__)


_POSTHOC_SCHEMA: dict[str, Any] = {
    "name": "benchmark_posthoc_filter",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "keep": {"type": "boolean"},
            "verdict": {
                "type": "string",
                "enum": [
                    "ai4science_core",      # KEEP — AI is core, applied to non-AI
                    "auxiliary_tool",        # DROP — AI used as analysis tool
                    "pure_ai",               # DROP — pure AI/ML paper
                    "no_real_method",        # DROP — method too vague to benchmark
                    "low_quality_extract",   # DROP — extracted fields too thin
                ],
            },
            "domain": {"type": "string"},
            "reason": {"type": "string"},
        },
        "required": ["keep", "verdict", "domain", "reason"],
    },
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _build_user_prompt(paper: BenchmarkPaper) -> str:
    return (
        f"Title: {paper.title}\n"
        f"Venue: {paper.venue} ({paper.venue_tier})\n"
        f"Publication date: {paper.publication_date}\n\n"
        f"=== ABSTRACT ===\n{paper.abstract[:1500]}\n\n"
        f"=== EXTRACTED RESEARCH QUESTION ===\n{paper.research_question}\n\n"
        f"=== EXTRACTED HASSABIS EVIDENCE ===\n"
        f"Search space: {paper.search_space_evidence[:400]}\n"
        f"Objective:    {paper.objective_function_evidence[:400]}\n"
        f"Data:         {paper.data_or_simulator_evidence[:400]}\n\n"
        f"=== EXTRACTED METHOD ===\n{paper.method_summary[:2500]}\n\n"
        "Classify this paper for the AI4Science benchmark and return JSON."
    )


_SYSTEM_PROMPT = (
    "You are the final gatekeeper for an AI4Science benchmark dataset. The "
    "benchmark tests whether LLMs can propose methods for problems where AI "
    "is applied to NON-AI scientific or applied domains.\n\n"
    "You MUST KEEP a paper only if ALL of the following hold:\n"
    "  1. AI / ML is the central method (not an analysis tool, not a side "
    "step).\n"
    "  2. It is applied to a problem in a non-AI domain (biology, chemistry, "
    "physics, medicine, materials, climate, neuroscience, mathematics, "
    "engineering, ecology, etc.).\n"
    "  3. The extracted method summary describes a concrete method that "
    "could be reproduced — model family, inputs/outputs, training, "
    "evaluation. Vague hand-waving is not enough.\n\n"
    "DROP the paper with the verdict shown:\n"
    "  pure_ai             — paper's contribution is to AI itself (new "
    "architecture, language modeling, video understanding, image gen, RL "
    "theory, AI safety, code-gen by LLMs, multi-agent without domain "
    "application, AI benchmarks/datasets, etc.). Even if it's in a Tier1 "
    "venue, if the contribution is AI-method-on-AI-task, drop it.\n"
    "  auxiliary_tool      — AI is used for analysis or measurement but the "
    "scientific contribution is the domain finding.\n"
    "  no_real_method      — the abstract / extracted method does not "
    "describe a concrete AI method.\n"
    "  low_quality_extract — extraction returned mostly empty fields; we "
    "can't reliably benchmark against this paper.\n"
    "Set keep=true ONLY for verdict=ai4science_core.\n\n"
    "Also output a short 'domain' string (e.g. 'protein structure', "
    "'cardiac MRI', 'neural-PDE solver', 'condensed matter'). Use 'unknown' "
    "if you really can't tell."
)


def _filter_one(paper: BenchmarkPaper, settings: ApiSettings) -> dict[str, Any] | None:
    """Run the post-hoc filter LLM call on one paper. Returns the parsed dict
    or None on error."""
    if not settings.openrouter_api_key:
        return None
    payload = {
        "model": settings.openrouter_model,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": _build_user_prompt(paper)},
        ],
        "temperature": 0.0,
        "max_tokens": settings.benchmark_max_tokens,
        "response_format": {"type": "json_schema", "json_schema": _POSTHOC_SCHEMA},
        "stream": False,
    }
    headers = {
        "Authorization": f"Bearer {settings.openrouter_api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": settings.user_agent,
    }
    # Reuse the robust JSON extractor + reasoning_content fallback from probes.
    from .probes import _extract_json_object
    last_exc: Exception | None = None
    for attempt in range(1, 4):
        try:
            raw = http_post_json(
                settings.openrouter_endpoint, payload, headers=headers,
                timeout=settings.llm_timeout_seconds,
            )
            resp = json.loads(raw)
            message = resp.get("choices", [{}])[0].get("message", {}) or {}
            text = message.get("content")
            if not (isinstance(text, str) and text.strip()):
                text = message.get("reasoning_content") or ""
            parsed = _extract_json_object(text) if text else None
            if parsed:
                return parsed
            logger.warning("post-hoc filter (attempt=%d) empty/unparseable", attempt)
        except Exception as exc:
            last_exc = exc
            logger.warning("post-hoc filter (attempt=%d) failed: %s", attempt, exc)
    if last_exc:
        logger.warning("post-hoc filter gave up: %s", last_exc)
    return None


class _FilterState:
    """Resume key + counters for the post-hoc filter."""

    def __init__(self, state_path: Path):
        self.state_path = state_path
        self.processed_ids: set[str] = set()
        self.kept = 0
        self.dropped = 0
        self.errors = 0
        self.verdict_counts: dict[str, int] = {}
        self.started_at = _now_iso()

    @classmethod
    def load_or_init(cls, state_path: Path) -> "_FilterState":
        if state_path.exists():
            data = json.loads(state_path.read_text(encoding="utf-8"))
            s = cls(state_path)
            s.processed_ids = set(data.get("processed_ids", []))
            s.kept = data.get("kept", 0)
            s.dropped = data.get("dropped", 0)
            s.errors = data.get("errors", 0)
            s.verdict_counts = dict(data.get("verdict_counts") or {})
            s.started_at = data.get("started_at", _now_iso())
            return s
        return cls(state_path)

    def save(self) -> None:
        data = {
            "started_at": self.started_at,
            "processed_ids": sorted(self.processed_ids),
            "kept": self.kept,
            "dropped": self.dropped,
            "errors": self.errors,
            "verdict_counts": self.verdict_counts,
        }
        _atomic_write(self.state_path, json.dumps(data, ensure_ascii=False, indent=2))


def _write_progress(progress_path: Path, state: _FilterState, *,
                    total: int, current: str, phase: str,
                    t_start: float) -> None:
    done = len(state.processed_ids)
    elapsed = max(0.0, time.time() - t_start) if t_start else 0.0
    rate = done / elapsed if elapsed > 0 else 0.0
    remaining = max(0, total - done)
    eta = (remaining / rate) if rate > 0 else None
    _atomic_write(progress_path, json.dumps({
        "phase": phase,
        "started_at": state.started_at,
        "updated_at": _now_iso(),
        "total_input": total,
        "processed": done,
        "kept": state.kept,
        "dropped": state.dropped,
        "errors": state.errors,
        "verdict_counts": state.verdict_counts,
        "current_paper": current,
        "elapsed_seconds": int(elapsed),
        "eta_seconds": int(eta) if eta is not None else None,
        "papers_per_minute": round(rate * 60, 2) if rate > 0 else 0.0,
    }, ensure_ascii=False, indent=2))


def run_filter(
    *,
    input_papers: Path,
    output_dir: Path | None = None,
    settings: ApiSettings | None = None,
) -> dict:
    """Apply the post-hoc filter to every paper in ``input_papers``.

    Streams to:
      - ``<output_dir>/papers_filtered.jsonl`` (kept papers, full record)
      - ``<output_dir>/papers_dropped.jsonl``  (dropped, full record + verdict + reason)
      - ``<output_dir>/filter_state.json``     (resume key)
      - ``<output_dir>/filter_progress.json``  (monitor source)
    """
    if settings is None:
        settings = ApiSettings.from_env()
    if output_dir is None:
        output_dir = input_papers.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    kept_path = output_dir / "papers_filtered.jsonl"
    dropped_path = output_dir / "papers_dropped.jsonl"
    state_path = output_dir / "filter_state.json"
    progress_path = output_dir / "filter_progress.json"

    state = _FilterState.load_or_init(state_path)
    if not state.processed_ids:
        # Fresh run — wipe any half-written kept/dropped files so they match state.
        kept_path.unlink(missing_ok=True)
        dropped_path.unlink(missing_ok=True)

    papers: list[BenchmarkPaper] = []
    with input_papers.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            papers.append(BenchmarkPaper(**json.loads(line)))
    total = len(papers)
    logger.info("Post-hoc filter input: %d papers (already-processed=%d)",
                total, len(state.processed_ids))

    t_start = time.time()
    _write_progress(progress_path, state, total=total, current="",
                    phase="running", t_start=t_start)

    for paper in papers:
        if paper.paper_id in state.processed_ids:
            continue
        logger.info("[%d/%d] filter: %s", len(state.processed_ids) + 1,
                    total, paper.title[:80])

        result = _filter_one(paper, settings)
        if result is None:
            state.errors += 1
            # Default to drop on filter failure (be conservative).
            verdict = "low_quality_extract"
            reason = "filter call failed after retries"
            keep = False
            domain = "unknown"
        else:
            keep = bool(result.get("keep"))
            verdict = str(result.get("verdict") or "low_quality_extract")
            reason = str(result.get("reason") or "")
            domain = str(result.get("domain") or "unknown")

        state.verdict_counts[verdict] = state.verdict_counts.get(verdict, 0) + 1

        record = asdict(paper)
        record["_filter"] = {
            "keep": keep,
            "verdict": verdict,
            "domain": domain,
            "reason": reason,
        }
        target_path = kept_path if keep else dropped_path
        with target_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        if keep:
            state.kept += 1
        else:
            state.dropped += 1
        state.processed_ids.add(paper.paper_id)
        state.save()
        _write_progress(progress_path, state, total=total,
                        current=paper.title[:120],
                        phase="running", t_start=t_start)

        logger.info("  → keep=%s  verdict=%s  domain=%s", keep, verdict, domain)

    _write_progress(progress_path, state, total=total, current="",
                    phase="done", t_start=t_start)
    state.save()

    return {
        "total_input": total,
        "kept": state.kept,
        "dropped": state.dropped,
        "errors": state.errors,
        "verdict_counts": state.verdict_counts,
        "output_paths": {
            "kept": kept_path,
            "dropped": dropped_path,
            "state": state_path,
            "progress": progress_path,
        },
    }
