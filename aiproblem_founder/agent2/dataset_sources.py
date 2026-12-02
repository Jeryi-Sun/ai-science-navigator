"""Dataset-availability search sources for Agent 2's Hassabis `data` criterion.

Each source is an adapter ``(query, settings, *, limit) -> list[VenueHit]`` that
returns dataset/database hits as ``VenueHit(venue_tier="dataset")`` so they flow
through the same ``merge_hits`` / ``build_references`` / data-evidence-extraction
path as papers. All adapters are **soft-fail** (log + return ``[]``) so a flaky
repository never aborts a cluster; the deep-search planner just tries another.

Registry ``DATASET_SOURCES`` is consumed by ``deep_searcher._run_tool`` for the
``dataset_search`` tool. Adding a new repository = add one adapter + one entry.

Coverage rationale: HuggingFace (via the hf-mirror.com mirror) is ML-skewed;
RCSB PDB covers structural biology; NCBI GenBank covers sequence data. Domain
data for materials/clinical/cross-domain/etc. that has no programmatic API here
is reached via the planner's ``web_search`` fallback instead. (Zenodo was
removed 2026-06-07: its endpoint is unreachable from the dev server — DNS is
blackholed to 0.0.0.0 — and slow even through the proxy.)
"""
from __future__ import annotations

import json
import logging
import urllib.parse
from typing import Any, Callable

from ..shared.http_utils import http_get
from ..shared.settings import ApiSettings
from ..solved_agent.searcher import VenueHit

logger = logging.getLogger(__name__)

DatasetAdapter = Callable[..., list[VenueHit]]


def _year_of(date_str: str | None) -> int | None:
    if isinstance(date_str, str) and len(date_str) >= 4 and date_str[:4].isdigit():
        return int(date_str[:4])
    return None


# ---------------------------------------------------------------------------
# Hugging Face Datasets hub
# ---------------------------------------------------------------------------

def _hf_to_venue_hit(ds: dict[str, Any]) -> VenueHit | None:
    ds_id = (ds.get("id") or "").strip()
    if not ds_id:
        return None
    card = ds.get("cardData") if isinstance(ds.get("cardData"), dict) else {}
    tags = ds.get("tags") if isinstance(ds.get("tags"), list) else []
    desc = (ds.get("description") or "").strip()
    summary_bits: list[str] = []
    if tags:
        summary_bits.append("Tags: " + ", ".join(str(t) for t in tags[:12]))
    license_ = card.get("license") if isinstance(card, dict) else None
    if license_:
        summary_bits.append(f"License: {license_}")
    configs = card.get("configs") if isinstance(card, dict) else None
    if isinstance(configs, list) and configs:
        splits: list[str] = []
        for cfg in configs[:3]:
            for df in (cfg.get("data_files") or []) if isinstance(cfg, dict) else []:
                if isinstance(df, dict) and df.get("split"):
                    splits.append(str(df["split"]))
        if splits:
            summary_bits.append("Splits: " + ", ".join(sorted(set(splits))))
    abstract = desc
    if summary_bits:
        abstract = (desc + "\n\n" if desc else "") + " | ".join(summary_bits)
    if not abstract:
        abstract = f"Hugging Face dataset '{ds_id}' (no description provided)."
    downloads = ds.get("downloads")
    likes = ds.get("likes")
    rank_score = int(downloads if isinstance(downloads, int) else (likes or 0))
    return VenueHit(
        title=ds_id,
        url=f"https://huggingface.co/datasets/{ds_id}",
        year=_year_of(ds.get("lastModified") or ds.get("createdAt") or ""),
        venue="Hugging Face Datasets",
        venue_tier="dataset",
        source_id=f"hf:{ds_id}",
        cited_by_count=rank_score,
        abstract=abstract[:1200],
        doi="",
        raw={"hf_dataset": ds_id, "downloads": downloads, "likes": likes},
    )


def huggingface_search(query: str, settings: ApiSettings, *, limit: int = 25) -> list[VenueHit]:
    q = query.strip()
    if not q:
        return []
    params = urllib.parse.urlencode({
        "search": q, "limit": max(1, min(limit, 50)), "full": "true",
        "sort": "downloads", "direction": "-1",
    })
    url = f"{settings.huggingface_datasets_endpoint}?{params}"
    try:
        data = json.loads(http_get(url, timeout=settings.timeout_seconds, retries=2))
    except Exception:
        logger.exception("huggingface_search failed (query=%r)", q[:80])
        return []
    if not isinstance(data, list):
        return []
    out: list[VenueHit] = []
    for ds in data:
        if isinstance(ds, dict):
            hit = _hf_to_venue_hit(ds)
            if hit is not None:
                out.append(hit)
    return out


# ---------------------------------------------------------------------------
# RCSB Protein Data Bank (structural biology) — aggregate "data exists" hit
# ---------------------------------------------------------------------------

def pdb_search(query: str, settings: ApiSettings, *, limit: int = 25) -> list[VenueHit]:
    q = query.strip()
    if not q:
        return []
    rcsb_q = {
        "query": {"type": "terminal", "service": "full_text",
                  "parameters": {"value": q}},
        "return_type": "entry",
        "request_options": {"paginate": {"start": 0, "rows": min(limit, 10)}},
    }
    url = f"{settings.rcsb_search_endpoint}?json=" + urllib.parse.quote(json.dumps(rcsb_q))
    try:
        data = json.loads(http_get(url, timeout=settings.timeout_seconds, retries=1))
    except Exception:
        logger.exception("pdb_search failed (query=%r)", q[:80])
        return []
    total = int(data.get("total_count") or 0)
    ids = [x.get("identifier") for x in (data.get("result_set") or []) if x.get("identifier")][:10]
    if not total or not ids:
        return []
    abstract = (
        f"RCSB Protein Data Bank contains {total} experimentally-determined 3D "
        f"structures matching this query. Sample PDB IDs: {', '.join(ids)}. "
        f"All public and freely downloadable (mmCIF/PDB/PDBx)."
    )
    return [VenueHit(
        title=f"RCSB PDB — {total} structures for '{q[:50]}'",
        url="https://www.rcsb.org/search?request=" + urllib.parse.quote(json.dumps(rcsb_q)),
        year=None,
        venue="RCSB Protein Data Bank",
        venue_tier="dataset",
        source_id=f"pdb:{ids[0]}:{abs(hash(q)) % 100000}",
        cited_by_count=total,
        abstract=abstract,
        doi="",
        raw={"pdb_ids": ids, "total": total},
    )]


# ---------------------------------------------------------------------------
# NCBI GenBank (nuccore sequence data) — aggregate "data exists" hit
# ---------------------------------------------------------------------------

def ncbi_search(query: str, settings: ApiSettings, *, limit: int = 25) -> list[VenueHit]:
    q = query.strip()
    if not q:
        return []
    params = urllib.parse.urlencode({
        "db": "nuccore", "term": q, "retmax": 10, "retmode": "json",
    })
    url = f"{settings.ncbi_eutils_endpoint}/esearch.fcgi?{params}"
    try:
        data = json.loads(http_get(url, timeout=settings.timeout_seconds, retries=1))
    except Exception:
        logger.exception("ncbi_search failed (query=%r)", q[:80])
        return []
    er = data.get("esearchresult") or {}
    count = int(er.get("count") or 0)
    ids = er.get("idlist") or []
    if not count or not ids:
        return []
    abstract = (
        f"NCBI GenBank (nuccore) contains {count} public sequence records "
        f"matching this query. Sample UIDs: {', '.join(ids[:8])}. Freely "
        f"retrievable via Entrez E-utilities."
    )
    return [VenueHit(
        title=f"NCBI GenBank — {count} sequence records for '{q[:50]}'",
        url="https://www.ncbi.nlm.nih.gov/nuccore/?term=" + urllib.parse.quote(q),
        year=None,
        venue="NCBI GenBank",
        venue_tier="dataset",
        source_id=f"ncbi:{ids[0]}:{abs(hash(q)) % 100000}",
        cited_by_count=count,
        abstract=abstract,
        doi="",
        raw={"ncbi_ids": ids[:8], "total": count},
    )]


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

DATASET_SOURCES: dict[str, DatasetAdapter] = {
    "huggingface": huggingface_search,
    "pdb": pdb_search,
    "ncbi": ncbi_search,
}


def run_dataset_search(
    source: str, query: str, settings: ApiSettings, *, limit: int = 25,
) -> list[VenueHit]:
    """Dispatch to a dataset source adapter; unknown source → huggingface."""
    adapter = DATASET_SOURCES.get((source or "").strip().lower())
    if adapter is None:
        logger.warning("unknown dataset_source %r, defaulting to huggingface", source)
        adapter = huggingface_search
    return adapter(query, settings, limit=limit)
