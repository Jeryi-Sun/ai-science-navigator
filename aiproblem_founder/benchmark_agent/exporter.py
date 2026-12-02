"""Export helpers for benchmark_agent: papers and evaluations → jsonl/csv/sqlite/summary."""
from __future__ import annotations

import csv
import json
import logging
import sqlite3
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ..shared.models import BenchmarkEvaluation, BenchmarkPaper

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Papers (collect output)
# ---------------------------------------------------------------------------

_PAPERS_DDL = """
CREATE TABLE IF NOT EXISTS benchmark_papers (
    run_id TEXT,
    paper_id TEXT,
    title TEXT,
    doi TEXT,
    url TEXT,
    venue TEXT,
    venue_tier TEXT,
    source_id TEXT,
    publication_date TEXT,
    publication_year INTEGER,
    cited_by_count INTEGER,
    abstract TEXT,
    intro_excerpt TEXT,
    methods_excerpt TEXT,
    results_excerpt TEXT,
    research_question TEXT,
    search_space_evidence TEXT,
    objective_function_evidence TEXT,
    data_or_simulator_evidence TEXT,
    method_summary TEXT,
    extraction_status TEXT,
    extracted_at TEXT,
    PRIMARY KEY (run_id, paper_id)
);
"""

_PAPERS_INSERT = """
INSERT OR REPLACE INTO benchmark_papers VALUES (
    :run_id, :paper_id, :title, :doi, :url, :venue, :venue_tier, :source_id,
    :publication_date, :publication_year, :cited_by_count, :abstract,
    :intro_excerpt, :methods_excerpt, :results_excerpt, :research_question,
    :search_space_evidence, :objective_function_evidence,
    :data_or_simulator_evidence, :method_summary,
    :extraction_status, :extracted_at
);
"""

_PAPERS_CSV_FIELDS = [
    "paper_id", "title", "doi", "venue", "venue_tier", "publication_date",
    "cited_by_count", "extraction_status", "research_question",
    "method_summary_excerpt", "url",
]


def write_papers_jsonl(path: Path, papers: list[BenchmarkPaper]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for p in papers:
            f.write(json.dumps(asdict(p), ensure_ascii=False) + "\n")
    logger.info("Wrote %d papers to %s", len(papers), path)


def write_papers_csv(path: Path, papers: list[BenchmarkPaper]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_PAPERS_CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for p in papers:
            d = asdict(p)
            d["method_summary_excerpt"] = (d.get("method_summary") or "")[:240]
            writer.writerow({k: d.get(k, "") for k in _PAPERS_CSV_FIELDS})


def write_papers_sqlite(db_path: Path, papers: list[BenchmarkPaper], run_id: str) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path))
    try:
        con.executescript(_PAPERS_DDL)
        for p in papers:
            row = asdict(p)
            row["run_id"] = run_id
            con.execute(_PAPERS_INSERT, row)
        con.commit()
    finally:
        con.close()


def write_collect_summary(path: Path, papers: list[BenchmarkPaper]) -> None:
    status_counts = Counter(p.extraction_status or "missing" for p in papers)
    venue_counts = Counter(p.venue for p in papers)
    tier_counts = Counter(p.venue_tier or "unknown" for p in papers)
    lines = [
        f"Total papers      : {len(papers)}",
        f"  extraction ok   : {status_counts.get('ok', 0)}",
        f"  extraction part : {status_counts.get('partial', 0)}",
        f"  extraction fail : {status_counts.get('failed', 0)}",
        f"  Tier1           : {tier_counts.get('tier1', 0)}",
        f"  Tier2           : {tier_counts.get('tier2', 0)}",
        "",
        "Top venues:",
    ]
    for venue, n in venue_counts.most_common(20):
        lines.append(f"  {n:4d}  {venue}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_collect(
    output_dir: Path, papers: list[BenchmarkPaper], run_id: str,
) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    jsonl = output_dir / "papers.jsonl"
    write_papers_jsonl(jsonl, papers)
    paths["jsonl"] = jsonl
    csv_p = output_dir / "papers.csv"
    write_papers_csv(csv_p, papers)
    paths["csv"] = csv_p
    db = output_dir / "papers.sqlite3"
    write_papers_sqlite(db, papers, run_id)
    paths["sqlite"] = db
    summary = output_dir / "summary_collect.txt"
    write_collect_summary(summary, papers)
    paths["summary"] = summary
    return paths


# ---------------------------------------------------------------------------
# Evaluations (evaluate output)
# ---------------------------------------------------------------------------

_EVAL_CSV_FIELDS = [
    "paper_id", "paper_title", "model",
    "knowledge_cutoff_self_reported",
    "abstract_recall_score", "contamination_likely",
    "method_similarity_score",
    "goal_alignment", "technique_match", "evaluation_match", "novelty",
    "method_judge_reasoning_excerpt",
    "evaluated_at", "error",
]


def _eval_to_csv_row(ev: BenchmarkEvaluation) -> dict[str, Any]:
    d = asdict(ev)
    axes = d.get("method_judge_axes") or {}
    d["goal_alignment"] = axes.get("goal_alignment", 0)
    d["technique_match"] = axes.get("technique_match", 0)
    d["evaluation_match"] = axes.get("evaluation_match", 0)
    d["novelty"] = axes.get("novelty", 0)
    d["method_judge_reasoning_excerpt"] = (d.get("method_judge_reasoning") or "")[:240]
    return d


def write_evaluations_csv(path: Path, evs: list[BenchmarkEvaluation]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_EVAL_CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for ev in evs:
            writer.writerow({k: _eval_to_csv_row(ev).get(k, "") for k in _EVAL_CSV_FIELDS})
