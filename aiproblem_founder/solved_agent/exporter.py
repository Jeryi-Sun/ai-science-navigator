"""Exporter for SolvedAssessment records: JSONL, CSV, SQLite, summary."""
from __future__ import annotations

import csv
import json
import logging
import sqlite3
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ..shared.models import SolvedAssessment

logger = logging.getLogger(__name__)

_CSV_FIELDS = [
    "cluster_rank", "solved_level", "solved_label", "canonical_problem", "domain",
    "key_paper_url", "tier1_count", "tier2_count", "other_count",
    "tier1_titles", "tier2_titles", "other_titles",
    "confidence", "reasoning", "missing_evidence",
    "source_run_id", "assessed_at",
]


def write_jsonl(path: Path, items: list[SolvedAssessment]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for a in items:
            f.write(json.dumps(asdict(a), ensure_ascii=False) + "\n")
    logger.info("Wrote %d records to %s", len(items), path)


def _to_csv_row(a: SolvedAssessment) -> dict[str, Any]:
    d = asdict(a)
    d["tier1_count"] = len(d.get("tier1_hits") or [])
    d["tier2_count"] = len(d.get("tier2_hits") or [])
    d["other_count"] = len(d.get("other_hits") or [])
    d["tier1_titles"] = "; ".join(h.get("title", "") for h in (d.get("tier1_hits") or []))
    d["tier2_titles"] = "; ".join(h.get("title", "") for h in (d.get("tier2_hits") or []))
    d["other_titles"] = "; ".join(h.get("title", "") for h in (d.get("other_hits") or []))
    d["missing_evidence"] = "; ".join(d.get("missing_evidence") or [])
    return {k: d.get(k, "") for k in _CSV_FIELDS}


def write_csv(path: Path, items: list[SolvedAssessment]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=_CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for a in items:
            writer.writerow(_to_csv_row(a))
    logger.info("Wrote %d rows to %s", len(items), path)


_DDL = """
CREATE TABLE IF NOT EXISTS solved_assessments (
    run_id TEXT,
    cluster_rank INTEGER,
    canonical_problem TEXT NOT NULL,
    domain TEXT,
    solved_level INTEGER NOT NULL,
    solved_label TEXT,
    key_paper_url TEXT,
    tier1_hits_json TEXT,
    tier2_hits_json TEXT,
    other_hits_json TEXT,
    reasoning TEXT,
    missing_evidence_json TEXT,
    confidence REAL,
    source_run_id TEXT,
    assessed_at TEXT,
    PRIMARY KEY (run_id, cluster_rank, canonical_problem)
);
"""

_INSERT = """
INSERT OR REPLACE INTO solved_assessments (
    run_id, cluster_rank, canonical_problem, domain,
    solved_level, solved_label, key_paper_url,
    tier1_hits_json, tier2_hits_json, other_hits_json, reasoning,
    missing_evidence_json, confidence, source_run_id, assessed_at
) VALUES (
    :run_id, :cluster_rank, :canonical_problem, :domain,
    :solved_level, :solved_label, :key_paper_url,
    :tier1_hits_json, :tier2_hits_json, :other_hits_json, :reasoning,
    :missing_evidence_json, :confidence, :source_run_id, :assessed_at
);
"""


def write_sqlite(db_path: Path, items: list[SolvedAssessment], run_id: str) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path))
    try:
        con.executescript(_DDL)
        columns = {row[1] for row in con.execute("PRAGMA table_info(solved_assessments)")}
        if "other_hits_json" not in columns:
            con.execute("ALTER TABLE solved_assessments ADD COLUMN other_hits_json TEXT")
        for a in items:
            d = asdict(a)
            con.execute(_INSERT, {
                "run_id": run_id,
                "cluster_rank": d["cluster_rank"],
                "canonical_problem": d["canonical_problem"],
                "domain": d["domain"],
                "solved_level": d["solved_level"],
                "solved_label": d["solved_label"],
                "key_paper_url": d["key_paper_url"],
                "tier1_hits_json": json.dumps(d["tier1_hits"], ensure_ascii=False),
                "tier2_hits_json": json.dumps(d["tier2_hits"], ensure_ascii=False),
                "other_hits_json": json.dumps(d["other_hits"], ensure_ascii=False),
                "reasoning": d["reasoning"],
                "missing_evidence_json": json.dumps(d["missing_evidence"], ensure_ascii=False),
                "confidence": d["confidence"],
                "source_run_id": d["source_run_id"],
                "assessed_at": d["assessed_at"],
            })
        con.commit()
        logger.info("Wrote %d rows to %s", len(items), db_path)
    finally:
        con.close()


def write_summary(path: Path, items: list[SolvedAssessment]) -> None:
    level_counts = Counter(a.solved_level for a in items)
    domain_counts = Counter((a.domain or "unknown").strip() or "unknown" for a in items)
    tier1_total = sum(len(a.tier1_hits) for a in items)
    tier2_total = sum(len(a.tier2_hits) for a in items)
    other_total = sum(len(a.other_hits) for a in items)
    avg_conf = sum(a.confidence for a in items) / len(items) if items else 0.0

    lines = [
        f"Total assessments : {len(items)}",
        f"Average confidence: {avg_conf:.2f}",
        f"Tier1 paper hits  : {tier1_total}",
        f"Tier2 paper hits  : {tier2_total}",
        f"Other paper hits  : {other_total}",
        "",
        "Level distribution:",
    ]
    for lvl in (5, 4, 3, 2, 1):
        lines.append(f"  Level {lvl}: {level_counts.get(lvl, 0)}")
    lines.append("")
    lines.append("Top domains:")
    for d, n in domain_counts.most_common(15):
        lines.append(f"  {n:4d}  {d}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote summary to %s", path)


def export_all(
    output_dir: Path,
    items: list[SolvedAssessment],
    run_id: str,
    *,
    skip_jsonl: bool = False,
) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    jsonl_path = output_dir / "solved_assessments.jsonl"
    if not skip_jsonl:
        write_jsonl(jsonl_path, items)
    paths["jsonl"] = jsonl_path

    csv_path = output_dir / "solved_assessments.csv"
    write_csv(csv_path, items)
    paths["csv"] = csv_path

    db_path = output_dir / "solved.sqlite3"
    write_sqlite(db_path, items, run_id)
    paths["sqlite"] = db_path

    summary_path = output_dir / "summary.txt"
    write_summary(summary_path, items)
    paths["summary"] = summary_path
    return paths
