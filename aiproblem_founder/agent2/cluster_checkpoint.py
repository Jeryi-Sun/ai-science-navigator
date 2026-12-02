"""Cluster-internal checkpoint for Agent 2.

Single-cluster processing has three sequential stages with N+M independent
LLM calls inside:
  1. deep_search  — up to ``max_rounds`` planner LLM calls
  2. fulltext     — up to ``top_n_papers`` PDF fetches
  3. extract      — exactly 3 LLM calls (one per Hassabis criterion)

Without sub-checkpoint, a crash mid-cluster (kill -9, OOM, transient model-service
death) wastes ~1-2 minutes of work and ~6-10 LLM tokens. With sub-checkpoint,
each finished round / extracted criterion / fetched packet is persisted and
reloaded on resume.

Layout:
    runs/agent2/<run_id>/cluster_checkpoints/<sha1[:16]>.json

The file is atomically rewritten on every update. The pipeline ``unlink()``s
it after the dossier is appended to ``dossiers.jsonl`` — once we're committed,
the sub-checkpoint is redundant.

Snapshot schema (all keys optional, missing → start fresh):
{
  "canonical_problem": str,
  "buckets":     {"search_space": [VenueHit dict], "objective": [...], "data": [...],
                  "merged_top": [VenueHit dict], "rounds_used": int},
  "packets":     [paper dict, ...]  # fulltext-fetched packets
  "fulltext_ok": int,
  "evidence":    {"search_space_evidence": str, "objective_function_evidence": str,
                  "data_or_simulator_evidence": str}
}

VenueHit is stored as its ``raw`` dict + a few overlay fields so we can
reconstitute it without recursing into ``solved_agent.searcher``.
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from ..solved_agent.searcher import VenueHit

logger = logging.getLogger(__name__)


def cluster_cache_path(run_dir: Path, canonical_problem: str) -> Path:
    """sha1[:16] of canonical_problem → fixed-length safe filename."""
    digest = hashlib.sha1(canonical_problem.encode("utf-8")).hexdigest()[:16]
    return run_dir / "cluster_checkpoints" / f"{digest}.json"


def _hit_to_dict(hit: VenueHit) -> dict[str, Any]:
    return {
        "title": hit.title,
        "url": hit.url,
        "year": hit.year,
        "venue": hit.venue,
        "venue_tier": hit.venue_tier,
        "source_id": hit.source_id,
        "cited_by_count": hit.cited_by_count,
        "abstract": hit.abstract,
        "doi": hit.doi,
        "is_ai_paper": getattr(hit, "is_ai_paper", True),
        "raw": hit.raw if isinstance(hit.raw, dict) else {},
    }


def _dict_to_hit(d: dict[str, Any]) -> VenueHit:
    return VenueHit(
        title=d.get("title", ""),
        url=d.get("url", ""),
        year=d.get("year"),
        venue=d.get("venue", ""),
        venue_tier=d.get("venue_tier", "other"),
        source_id=d.get("source_id", ""),
        cited_by_count=int(d.get("cited_by_count") or 0),
        abstract=d.get("abstract", ""),
        doi=d.get("doi", ""),
        is_ai_paper=bool(d.get("is_ai_paper", True)),
        raw=d.get("raw") if isinstance(d.get("raw"), dict) else {},
    )


def serialize_buckets(buckets: dict[str, Any]) -> dict[str, Any]:
    """Convert deep_searcher buckets (with VenueHit lists) to JSON-safe dicts."""
    out: dict[str, Any] = {"rounds_used": int(buckets.get("rounds_used") or 0)}
    for key in ("search_space", "objective", "data", "merged_top"):
        out[key] = [_hit_to_dict(h) for h in (buckets.get(key) or [])]
    return out


def deserialize_buckets(data: dict[str, Any]) -> dict[str, Any]:
    return {
        "search_space": [_dict_to_hit(d) for d in data.get("search_space", [])],
        "objective":    [_dict_to_hit(d) for d in data.get("objective", [])],
        "data":         [_dict_to_hit(d) for d in data.get("data", [])],
        "merged_top":   [_dict_to_hit(d) for d in data.get("merged_top", [])],
        "rounds_used":  int(data.get("rounds_used") or 0),
    }


def load_checkpoint(path: Path) -> dict[str, Any] | None:
    """Return the snapshot dict or None if no checkpoint / unreadable."""
    if not path.exists():
        return None
    try:
        raw = path.read_text(encoding="utf-8")
        if not raw.strip():
            return None
        return json.loads(raw)
    except Exception as exc:
        logger.warning("cluster checkpoint %s unreadable: %s — starting fresh", path, exc)
        return None


def save_checkpoint(path: Path, snapshot: dict[str, Any]) -> None:
    """Atomic write — write to .tmp, then rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    try:
        tmp.write_text(json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
    except OSError as exc:
        logger.warning("save cluster checkpoint to %s failed: %s", path, exc)


def delete_checkpoint(path: Path) -> None:
    """Best-effort delete (dossier committed, no longer needed)."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass
