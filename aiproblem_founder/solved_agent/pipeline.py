"""Solved-agent orchestrator.

Reads Agent1 `ranked_clusters.json`, runs searcher → fulltext → assessor for
each cluster, and writes JSONL/CSV/SQLite to ``runs/solved/<run_id>/``.

Each cluster's result is appended to ``solved_assessments.jsonl`` immediately
after assessment, so a killed run can be resumed with ``--resume <run_id>``.
A ``progress.json`` file is updated after every cluster so external monitors
(see ``tools/solved_monitor.html``) can poll status without parsing logs.

Performance / robustness features (2026-05):
  * Per-paper fulltext fetch in a ThreadPoolExecutor (cuts top-K stage from
    K×~3s to ~3-5s).
  * Optional cross-cluster parallelism via ``parallel_clusters``; jsonl /
    progress / counters are protected by a single threading.Lock.
  * Stage heartbeat via ``shared.stage_heartbeat.write_stage`` — monitor sees
    deep_search / fulltext(i/K) / assess granularly.
  * Transient LLM errors retried up to twice (see ``_llm_retry``).
"""
from __future__ import annotations

import json
import hashlib
import logging
import os
import fcntl
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..shared.models import SolvedAssessment
from ..shared.net_guard import NetworkUnavailableError
from ..shared.settings import ApiSettings
from ..shared.stage_heartbeat import write_stage
from .assessor import assess_problem
from .fulltext import fetch_paper_excerpt
from .openalex_client import OpenAlexClient, OpenAlexHttpError, OpenAlexQuotaExhausted
from .runtime_audit import item_audit, record_item_outcome
from .searcher import VenueHit, search_top_venue_ai_papers

logger = logging.getLogger(__name__)


_FULLTEXT_WORKERS = 5


def _load_clusters(path: Path) -> list[dict]:
    raw = path.read_text(encoding="utf-8")
    data = json.loads(raw)
    if isinstance(data, dict) and "clusters" in data:
        data = data["clusters"]
    if not isinstance(data, list):
        raise ValueError(f"Expected list at {path}, got {type(data).__name__}")
    return data


def _infer_run_id(input_path: Path) -> str:
    """Best-effort recover the source Agent1 run_id from the input file path."""
    parts = input_path.resolve().parts
    for p in parts:
        if p.startswith("20") and ("T" in p or "Z" in p):
            return p
    return ""


# ---------------------------------------------------------------------------
# Streaming JSONL + progress.json helpers
# ---------------------------------------------------------------------------

def _append_jsonl(path: Path, assessment: SolvedAssessment) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(assessment), ensure_ascii=False) + "\n")


def _append_audit_event(path: Path, event: dict[str, Any]) -> None:
    """Append one attempt-level audit event without serializing exception text."""
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _append_evidence_packet(path: Path, packet: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(packet, ensure_ascii=False) + "\n")


def _append_query_plan(path: Path, plan: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(plan, ensure_ascii=False) + "\n")


def _read_query_plans(path: Path) -> dict[str, dict[str, Any]]:
    plans: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return plans
    for line_number, line in enumerate(path.open(encoding="utf-8"), 1):
        if not line.strip():
            continue
        plan = json.loads(line)
        identity = str(plan.get("item_id") or "").strip()
        if not identity:
            raise RuntimeError(f"query plan missing item_id at {path}:{line_number}")
        if identity in plans:
            raise RuntimeError(f"duplicate query plan at {path}:{line_number}: {identity}")
        expected = str(plan.get("query_plan_sha256") or "")
        unsigned = dict(plan)
        unsigned.pop("query_plan_sha256", None)
        actual = _canonical_sha256(unsigned)
        if not expected or expected != actual:
            raise RuntimeError(f"query plan hash mismatch at {path}:{line_number}")
        plans[identity] = plan
    return plans


def _build_query_plan(
    *,
    identity: str,
    item_id: str,
    cluster_rank: int,
    problem: str,
    domain: str,
    queries: list[str],
    planner_model: str,
    planner_seed: int,
) -> dict[str, Any]:
    plan: dict[str, Any] = {
        "version": 1,
        "item_id": item_id or identity,
        "cluster_rank": cluster_rank,
        "canonical_problem": problem,
        "domain": domain,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "planner_model": planner_model,
        "planner_seed": planner_seed,
        "queries": list(queries),
    }
    plan["query_plan_sha256"] = _canonical_sha256(plan)
    return plan


def _restore_query_plan(
    plan: dict[str, Any],
    *,
    identity: str,
    problem: str,
    domain: str,
) -> list[str]:
    if str(plan.get("item_id") or "") != identity:
        raise RuntimeError(f"query plan identity mismatch for {identity}")
    if str(plan.get("canonical_problem") or "") != problem:
        raise RuntimeError(f"query plan problem mismatch for {identity}")
    if str(plan.get("domain") or "") != str(domain):
        raise RuntimeError(f"query plan domain mismatch for {identity}")
    queries = plan.get("queries")
    if (
        not isinstance(queries, list)
        or len(queries) != 2
        or any(not isinstance(query, str) or not query.strip() for query in queries)
        or len({query.casefold() for query in queries}) != 2
    ):
        raise RuntimeError(f"query plan must contain two distinct queries for {identity}")
    return [" ".join(query.split()).strip() for query in queries]


def _read_evidence_packets(path: Path) -> dict[str, dict[str, Any]]:
    packets: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return packets
    for line_number, line in enumerate(path.open(encoding="utf-8"), 1):
        if not line.strip():
            continue
        packet = json.loads(line)
        identity = str(packet.get("item_id") or "").strip()
        if not identity:
            raise RuntimeError(f"evidence packet missing item_id at {path}:{line_number}")
        if identity in packets:
            raise RuntimeError(f"duplicate evidence packet at {path}:{line_number}: {identity}")
        expected = str(packet.get("evidence_sha256") or "")
        unsigned = dict(packet)
        unsigned.pop("evidence_sha256", None)
        actual = _canonical_sha256(unsigned)
        if not expected or expected != actual:
            raise RuntimeError(f"evidence packet hash mismatch at {path}:{line_number}")
        packets[identity] = packet
    return packets


def _hit_evidence_payload(hit: VenueHit, excerpt: str) -> dict[str, Any]:
    payload = {
        "title": hit.title,
        "url": hit.url,
        "year": hit.year,
        "venue": hit.venue,
        "venue_tier": hit.venue_tier,
        "source_id": hit.source_id,
        "work_id": str(hit.raw.get("id") or ""),
        "cited_by_count": hit.cited_by_count,
        "abstract": hit.abstract,
        "doi": hit.doi,
        "is_ai_paper": hit.is_ai_paper,
        "ai_role": hit.ai_role,
        "ai_method_evidence": hit.ai_method_evidence,
        "addresses_problem": hit.addresses_problem,
        "relation_to_problem": hit.relation_to_problem,
        "relevance_reason": hit.relevance_reason,
        "relevance_score": hit.relevance_score,
        "retrieval_rank": hit.retrieval_rank,
        "retrieval_provenance": list(hit.raw.get("_solved_retrieval") or []),
        "excerpt": excerpt,
        "excerpt_sha256": hashlib.sha256(excerpt.encode("utf-8")).hexdigest(),
        "fulltext_success": _has_fulltext_evidence(excerpt),
    }
    return payload


def _has_fulltext_evidence(excerpt: str) -> bool:
    """Distinguish retrieved paper text from the explicit abstract fallback."""
    stripped = str(excerpt or "").lstrip()
    return bool(stripped and not stripped.startswith("[ABSTRACT]"))


def _build_evidence_packet(
    *,
    identity: str,
    item_id: str,
    cluster_rank: int,
    problem: str,
    domain: str,
    search_trace: dict[str, Any],
    hits: list[VenueHit],
    excerpts: dict[str, str],
) -> dict[str, Any]:
    packet: dict[str, Any] = {
        "version": 1,
        "item_id": item_id or identity,
        "cluster_rank": cluster_rank,
        "canonical_problem": problem,
        "domain": domain,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "search_trace": search_trace,
        "selected_candidates": [
            _hit_evidence_payload(hit, excerpts.get(hit.evidence_key()) or "")
            for hit in hits
        ],
    }
    packet["evidence_sha256"] = _canonical_sha256(packet)
    return packet


def _restore_evidence_packet(
    packet: dict[str, Any],
    *,
    identity: str,
    problem: str,
    domain: str,
) -> tuple[list[VenueHit], dict[str, str]]:
    if str(packet.get("item_id") or "") != identity:
        raise RuntimeError(f"evidence packet identity mismatch for {identity}")
    if str(packet.get("canonical_problem") or "") != problem:
        raise RuntimeError(f"evidence packet problem mismatch for {identity}")
    if str(packet.get("domain") or "") != str(domain):
        raise RuntimeError(f"evidence packet domain mismatch for {identity}")
    hits: list[VenueHit] = []
    excerpts: dict[str, str] = {}
    for row in packet.get("selected_candidates") or []:
        hit = VenueHit(
            title=str(row.get("title") or ""),
            url=str(row.get("url") or ""),
            year=row.get("year"),
            venue=str(row.get("venue") or ""),
            venue_tier=str(row.get("venue_tier") or "other"),
            source_id=str(row.get("source_id") or ""),
            cited_by_count=int(row.get("cited_by_count") or 0),
            abstract=str(row.get("abstract") or ""),
            doi=str(row.get("doi") or ""),
            is_ai_paper=bool(row.get("is_ai_paper")),
            ai_role=str(row.get("ai_role") or "central"),
            ai_method_evidence=str(row.get("ai_method_evidence") or ""),
            addresses_problem=bool(row.get("addresses_problem")),
            relation_to_problem=str(row.get("relation_to_problem") or "unrelated"),
            relevance_reason=str(row.get("relevance_reason") or ""),
            relevance_score=float(row.get("relevance_score") or 0.0),
            retrieval_rank=int(row.get("retrieval_rank") or 0),
            raw={
                "id": str(row.get("work_id") or ""),
                "_solved_retrieval": list(row.get("retrieval_provenance") or []),
            },
        )
        excerpt = str(row.get("excerpt") or "")
        if hashlib.sha256(excerpt.encode("utf-8")).hexdigest() != str(
            row.get("excerpt_sha256") or ""
        ):
            raise RuntimeError(f"evidence excerpt hash mismatch for {identity}")
        hits.append(hit)
        excerpts[hit.evidence_key()] = excerpt
    return hits, excerpts


def _read_existing_jsonl(path: Path) -> list[SolvedAssessment]:
    """Return previously-written assessments (for resume mode)."""
    if not path.exists():
        return []
    out: list[SolvedAssessment] = []
    seen: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
            assessment = SolvedAssessment(**d)
            identity = assessment.item_id or f"problem:{assessment.canonical_problem}"
            if identity in seen:
                raise RuntimeError(
                    f"duplicate checkpoint identity at {path}:{line_number}: {identity}"
                )
            seen.add(identity)
            out.append(assessment)
        except Exception as exc:
            raise RuntimeError(f"invalid checkpoint line {path}:{line_number}: {exc}") from exc
    return out


def _acquire_run_lock(output_dir: Path):
    """Hold an advisory lock for the lifetime of one pipeline process."""
    lock_path = output_dir / "pipeline.lock"
    handle = lock_path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise RuntimeError(f"Solved pipeline already active for output directory: {output_dir}")
    handle.seek(0)
    handle.truncate()
    handle.write(json.dumps({"pid": os.getpid(), "acquired_at": datetime.now(timezone.utc).isoformat()}))
    handle.flush()
    return handle


def _write_progress(path: Path, payload: dict) -> None:
    """Atomic-ish write of progress.json."""
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _level_counts(assessments: list[SolvedAssessment]) -> dict[str, int]:
    counts: dict[str, int] = {"total": len(assessments)}
    for lvl in (1, 2, 3, 4, 5):
        counts[f"level_{lvl}"] = sum(1 for a in assessments if a.solved_level == lvl)
    return counts


# ---------------------------------------------------------------------------
# Per-cluster work helpers
# ---------------------------------------------------------------------------

def _fetch_excerpts_parallel(
    hits: list[VenueHit],
    *,
    fulltext_max_chars: int,
    timeout: float,
    subfield: str,
    settings: ApiSettings,
    workers: int = _FULLTEXT_WORKERS,
) -> dict[str, str]:
    """Fetch fulltext excerpts for each hit on a small thread pool."""
    if not hits:
        return {}

    def _one(idx: int, h: VenueHit) -> tuple[str, str]:
        write_stage(
            "solved_fulltext", subfield=subfield,
            topic_done=idx, topic_total=len(hits),
            detail=h.title[:120],
        )
        try:
            ex = fetch_paper_excerpt(
                h,
                max_chars=fulltext_max_chars,
                timeout=timeout,
                settings=settings,
            )
        except Exception as exc:
            logger.warning("fulltext fetch failed for %r: %s", h.title[:60], exc)
            ex = ""
        return h.evidence_key(), ex

    excerpts: dict[str, str] = {}
    pool_size = min(workers, len(hits))
    with ThreadPoolExecutor(max_workers=pool_size) as pool:
        futures = {pool.submit(_one, i + 1, h): h for i, h in enumerate(hits)}
        for fut in as_completed(futures):
            try:
                sid, ex = fut.result()
                excerpts[sid] = ex
            except Exception as exc:
                logger.warning("fulltext worker crashed: %s", exc)
    return excerpts


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    *,
    input_clusters: str,
    output_dir: Path | None = None,
    top_k: int = 3,
    min_year: int = 2018,
    use_llm: bool = True,
    use_web_search: bool = True,
    use_deep_search: bool = True,
    max_rounds: int = 5,
    candidate_pool: int = 20,
    fulltext_max_chars: int = 6000,
    cluster_limit: int | None = None,
    resume_run_id: str | None = None,
    parallel_clusters: int = 1,
    settings: ApiSettings | None = None,
    openalex_client: OpenAlexClient | None = None,
    evidence_input: str | Path | None = None,
) -> dict:
    """Run the solved-assessment pipeline.

    Parameters
    ----------
    resume_run_id
        If given, reuse an existing ``runs/solved/<run_id>/`` directory and
        skip any cluster_rank that already appears in its ``solved_assessments.jsonl``.
    parallel_clusters
        Number of clusters to process concurrently. 1 = sequential (default).
        Higher values use a ThreadPoolExecutor; jsonl / progress / counters are
        protected by a single lock.

    Returns ``{"run_id", "output_paths", "counts"}``.
    """
    if settings is None:
        settings = ApiSettings.from_env()

    input_path = Path(input_clusters)
    if not input_path.exists():
        raise FileNotFoundError(f"Input clusters file not found: {input_path}")

    source_run_id = _infer_run_id(input_path)

    # --- resume vs new run --------------------------------------------------
    if resume_run_id:
        run_id = resume_run_id
        if output_dir is None:
            output_dir = Path("runs") / "solved" / run_id
        if not output_dir.exists():
            raise FileNotFoundError(
                f"--resume specified but run dir not found: {output_dir}"
            )
        logger.info("Resuming run_id=%s  output=%s", run_id, output_dir)
    else:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:6]
        if output_dir is None:
            output_dir = Path("runs") / "solved" / run_id
        output_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Solved run_id=%s  source_run_id=%s  output=%s",
                    run_id, source_run_id, output_dir)

    run_lock = _acquire_run_lock(output_dir)

    jsonl_path = output_dir / "solved_assessments.jsonl"
    attempts_path = output_dir / "runtime_attempts.jsonl"
    evidence_path = output_dir / "evidence_packets.jsonl"
    query_plans_path = output_dir / "query_plans.jsonl"
    progress_path = output_dir / "progress.json"

    clusters = _load_clusters(input_path)
    if cluster_limit:
        clusters = clusters[:cluster_limit]
    logger.info("Loaded %d clusters from %s", len(clusters), input_path)
    cluster_source_run_ids = {
        str(cluster.get("source_run_id") or "").strip()
        for cluster in clusters
        if str(cluster.get("source_run_id") or "").strip()
    }
    if len(cluster_source_run_ids) > 1:
        raise ValueError(f"input mixes source_run_id values: {sorted(cluster_source_run_ids)}")
    if cluster_source_run_ids:
        source_run_id = next(iter(cluster_source_run_ids))

    evidence_input_path: Path | None = None
    external_evidence_packets: dict[str, dict[str, Any]] = {}
    if evidence_input is not None:
        evidence_input_path = Path(evidence_input)
        if evidence_input_path.is_dir():
            evidence_input_path = evidence_input_path / "evidence_packets.jsonl"
        if not evidence_input_path.exists():
            raise FileNotFoundError(f"Frozen evidence input not found: {evidence_input_path}")
        external_evidence_packets = _read_evidence_packets(evidence_input_path)
        required_identities = {
            str(cluster.get("item_id") or "").strip()
            or f"problem:{str(cluster.get('canonical_problem') or cluster.get('canonical', {}).get('canonical_problem') or '')}"
            for cluster in clusters
        }
        missing_evidence = sorted(required_identities - set(external_evidence_packets))
        if missing_evidence:
            preview = ", ".join(missing_evidence[:3])
            raise RuntimeError(
                f"Frozen evidence input is missing {len(missing_evidence)} target items: {preview}"
            )
    client = openalex_client or OpenAlexClient(settings)

    # --- network preflight --------------------------------------------------
    # Probe OpenAlex (always required) and the LLM endpoint (when use_llm).
    # If anything is unreachable, abort the whole run instead of letting each
    # worker enter an infinite retry on first request — that wastes time and
    # produces no signal vs. failing fast.
    if evidence_input_path is None:
        write_stage("solved_preflight", subfield="net_guard", detail="probing OpenAlex")
        try:
            client.get_json("/works", {"per-page": "1", "filter": "has_abstract:true"})
        except OpenAlexQuotaExhausted:
            raise
        except Exception as exc:
            raise NetworkUnavailableError(
                "OpenAlex endpoint unreachable at run start. Check the configured HTTP "
                f"proxy tunnel and try again ({type(exc).__name__}: {exc})."
            ) from exc
    if use_llm and settings.openrouter_api_key:
        write_stage("solved_preflight", subfield="net_guard", detail="probing LLM")
        from ..shared.http_utils import http_post_json
        # 429 / timeouts here are usually relay backpressure from concurrent
        # agents sharing a model endpoint, not a dead tunnel — retry briefly before
        # aborting (worker-level calls already retry via _llm_retry).
        _probe_attempts = 4
        for _attempt in range(1, _probe_attempts + 1):
            try:
                http_post_json(
                    settings.openrouter_endpoint,
                    {
                        "model": settings.openrouter_review_model or settings.openrouter_model,
                        "messages": [{"role": "user", "content": "ping"}],
                        "max_tokens": 4,
                        "stream": False,
                    },
                    headers={
                        "Authorization": f"Bearer {settings.openrouter_api_key}",
                        "Content-Type": "application/json",
                    },
                    timeout=20.0,
                )
                break
            except Exception as exc:
                if _attempt == _probe_attempts:
                    raise NetworkUnavailableError(
                        f"LLM endpoint unreachable at run start ({type(exc).__name__}: {exc}). "
                        "Check the configured LLM endpoint, then resume with --resume."
                    )
                _backoff = 5 * 2 ** (_attempt - 1)
                logger.warning("LLM preflight attempt %d/%d failed (%s: %s); retry in %ds",
                               _attempt, _probe_attempts, type(exc).__name__, exc, _backoff)
                time.sleep(_backoff)

    # --- load already-completed assessments --------------------------------
    # Identity key = canonical_problem (same as agent2's resume key). rank is
    # NOT unique in merged multi-subfield inputs (each subfield restarts at 1),
    # so keying on it would silently skip almost everything.
    existing = _read_existing_jsonl(jsonl_path) if resume_run_id else []
    completed_ids: set[str] = {
        a.item_id or f"problem:{a.canonical_problem}" for a in existing
    }
    assessments: list[SolvedAssessment] = list(existing)
    evidence_packets = _read_evidence_packets(evidence_path)
    query_plans = _read_query_plans(query_plans_path)
    if existing:
        logger.info("Resume: %d clusters already completed", len(existing))

    started_at = datetime.now(timezone.utc).isoformat()
    failed_ranks: list[int] = []
    # Single lock protects: assessments / completed_ids / failed_ranks /
    # jsonl append / progress.json write. Heartbeat writes are per-thread files
    # and need no lock.
    state_lock = threading.Lock()

    def _flush_progress_locked(current_rank: int | None, status: str) -> None:
        _write_progress(progress_path, {
            "run_id": run_id,
            "source_run_id": source_run_id,
            "input_clusters": str(input_path),
            "started_at": started_at,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "total_clusters": len(clusters),
            "processed": len(assessments),
            "skipped_existing": len(existing),
            "failed_ranks": failed_ranks,
            "current_rank": current_rank,
            "status": status,
            "counts": _level_counts(assessments),
            "config": {
                "top_k": top_k,
                "min_year": min_year,
                "use_llm": use_llm,
                "use_web_search": use_web_search,
                "use_deep_search": use_deep_search,
                "max_rounds": max_rounds,
                "candidate_pool": candidate_pool,
                "fulltext_max_chars": fulltext_max_chars,
                "parallel_clusters": parallel_clusters,
                "evidence_mode": "frozen_replay" if evidence_input_path else "collect",
                "evidence_input": str(evidence_input_path) if evidence_input_path else "",
            },
        })

    with state_lock:
        _flush_progress_locked(current_rank=None, status="running")

    # ------------------------------------------------------------------ per-cluster
    def _process_one(i: int, cluster: dict[str, Any]) -> None:
        rank = int(cluster.get("rank") or i + 1)
        problem = (
            cluster.get("canonical_problem")
            or cluster.get("canonical", {}).get("canonical_problem")
            or ""
        )
        if not problem:
            logger.warning("Cluster %d has no canonical_problem; skipping", rank)
            return
        item_id = str(cluster.get("item_id") or "").strip()
        identity = item_id or f"problem:{problem}"
        topic_id = str(cluster.get("topic_id") or "").strip()
        item_source_run_id = str(cluster.get("source_run_id") or source_run_id)
        with state_lock:
            if identity in completed_ids:
                return
        domain = cluster.get("domain") or cluster.get("canonical", {}).get("domain") or ""

        logger.info("[%d/%d] rank=%d  %s", i + 1, len(clusters), rank, problem[:80])
        cluster_start = time.time()
        with state_lock:
            _flush_progress_locked(current_rank=rank, status="running")

        hb_subfield = f"rank{rank}:{problem[:60]}"
        write_stage("solved_cluster_start", subfield=hb_subfield, detail=problem[:120])

        try:
            attempt_audit = None
            attempt_status = "failed"
            attempt_error_type = ""
            try:
                with item_audit(item_id or identity) as audit:
                    attempt_audit = audit
                    packet = evidence_packets.get(identity)
                    if packet is None and evidence_input_path is not None:
                        packet = external_evidence_packets[identity]
                        _restore_evidence_packet(
                            packet, identity=identity, problem=problem, domain=domain,
                        )
                        with state_lock:
                            if identity in evidence_packets:
                                raise RuntimeError(f"duplicate evidence replay for {identity}")
                            _append_evidence_packet(evidence_path, packet)
                            evidence_packets[identity] = packet
                    evidence_reused = packet is not None
                    if packet is not None:
                        hits, excerpts = _restore_evidence_packet(
                            packet, identity=identity, problem=problem, domain=domain,
                        )
                        logger.info("  -> reused frozen evidence packet (rank=%d)", rank)
                    else:
                        query_plan = query_plans.get(identity)
                        planned_queries = (
                            _restore_query_plan(
                                query_plan,
                                identity=identity,
                                problem=problem,
                                domain=domain,
                            )
                            if query_plan is not None else None
                        )

                        def _freeze_query_plan(queries: list[str]) -> None:
                            plan = _build_query_plan(
                                identity=identity,
                                item_id=item_id,
                                cluster_rank=rank,
                                problem=problem,
                                domain=domain,
                                queries=queries,
                                planner_model=settings.deep_search_model,
                                planner_seed=settings.solved_seed,
                            )
                            with state_lock:
                                existing_plan = query_plans.get(identity)
                                if existing_plan is not None:
                                    restored = _restore_query_plan(
                                        existing_plan,
                                        identity=identity,
                                        problem=problem,
                                        domain=domain,
                                    )
                                    if restored != queries:
                                        raise RuntimeError(f"query plan changed for {identity}")
                                    return
                                _append_query_plan(query_plans_path, plan)
                                query_plans[identity] = plan

                        write_stage("solved_deep_search", subfield=hb_subfield, detail=problem[:120])
                        search_trace: dict[str, Any] = {}
                        hits = search_top_venue_ai_papers(
                            problem, settings,
                            top_k=top_k, min_year=min_year,
                            use_llm_filter=use_llm, candidate_pool=candidate_pool,
                            use_web_search=use_web_search,
                            use_deep_search=use_deep_search,
                            max_rounds=max_rounds,
                            openalex_client=client,
                            trace=search_trace,
                            planned_queries=planned_queries,
                            on_query_plan=_freeze_query_plan,
                        )
                        logger.info("  -> %d retained published-paper hits (rank=%d)", len(hits), rank)

                        excerpts = _fetch_excerpts_parallel(
                            hits,
                            fulltext_max_chars=fulltext_max_chars,
                            timeout=settings.agent2_fulltext_timeout_seconds,
                            subfield=hb_subfield,
                            settings=settings,
                        )
                        packet = _build_evidence_packet(
                            identity=identity,
                            item_id=item_id,
                            cluster_rank=rank,
                            problem=problem,
                            domain=domain,
                            search_trace=search_trace,
                            hits=hits,
                            excerpts=excerpts,
                        )
                        with state_lock:
                            if identity in evidence_packets:
                                raise RuntimeError(f"duplicate evidence creation for {identity}")
                            _append_evidence_packet(evidence_path, packet)
                            evidence_packets[identity] = packet

                    write_stage("solved_assess", subfield=hb_subfield, detail=problem[:120])
                    assessment = assess_problem(
                        cluster_rank=rank,
                        canonical_problem=problem,
                        domain=domain,
                        hits=hits,
                        excerpts=excerpts,
                        settings=settings,
                        use_llm=use_llm,
                        source_run_id=item_source_run_id,
                        item_id=item_id,
                        topic_id=topic_id,
                    )
                    elapsed = time.time() - cluster_start
                    record_item_outcome(
                        candidates_total=len(hits),
                        tier1_count=sum(hit.venue_tier == "tier1" for hit in hits),
                        tier2_count=sum(hit.venue_tier == "tier2" for hit in hits),
                        fulltext_attempted=0 if evidence_reused else len(hits),
                        fulltext_success=(
                            0 if evidence_reused
                            else sum(_has_fulltext_evidence(value) for value in excerpts.values())
                        ),
                        elapsed_seconds=elapsed,
                    )
                    assessment.runtime_metrics = audit.snapshot()
                    attempt_status = "success"
            except BaseException as exc:
                attempt_error_type = type(exc).__name__
                raise
            finally:
                if attempt_audit is not None:
                    attempt_elapsed = time.time() - cluster_start
                    event = {
                        "version": 1,
                        "run_id": run_id,
                        "item_id": item_id or identity,
                        "cluster_rank": rank,
                        "attempted_at": datetime.now(timezone.utc).isoformat(),
                        "status": attempt_status,
                        "error_type": attempt_error_type,
                        "elapsed_seconds": round(attempt_elapsed, 6),
                        "runtime_metrics": attempt_audit.snapshot(),
                    }
                    with state_lock:
                        _append_audit_event(attempts_path, event)
            logger.info("  -> rank=%d level=%d (%s)  confidence=%.2f  [%.1fs]",
                        rank, assessment.solved_level, assessment.solved_label,
                        assessment.confidence, elapsed)

            with state_lock:
                assessments.append(assessment)
                _append_jsonl(jsonl_path, assessment)
                completed_ids.add(identity)
                _flush_progress_locked(current_rank=rank, status="running")

            write_stage("solved_cluster_done", subfield=hb_subfield,
                        detail=f"level={assessment.solved_level}")
        except OpenAlexQuotaExhausted as exc:
            logger.error("OpenAlex daily quotas exhausted at rank=%d; checkpoint preserved", rank)
            with state_lock:
                failed_ranks.append(rank)
                _flush_progress_locked(current_rank=rank, status="incomplete_quota")
            write_stage("solved_quota_exhausted", subfield=hb_subfield, detail=str(exc))
            raise
        except NetworkUnavailableError as exc:
            logger.error("network unavailable at rank=%d; stopping run after retry exhaustion: %s",
                         rank, exc)
            with state_lock:
                failed_ranks.append(rank)
                _flush_progress_locked(current_rank=rank, status="incomplete_network")
            write_stage("solved_network_unavailable", subfield=hb_subfield, detail=str(exc)[:120])
            raise
        except OpenAlexHttpError as exc:
            logger.error("OpenAlex request rejected at rank=%d with HTTP %d; stopping run",
                         rank, exc.status_code)
            with state_lock:
                failed_ranks.append(rank)
                _flush_progress_locked(current_rank=rank, status="incomplete_openalex_request")
            write_stage("solved_openalex_request_failed", subfield=hb_subfield,
                        detail=f"HTTP {exc.status_code}")
            raise
        except Exception as exc:
            logger.exception("cluster rank=%d failed: %s", rank, exc)
            with state_lock:
                failed_ranks.append(rank)
                _flush_progress_locked(current_rank=rank, status="running")
            write_stage("solved_cluster_failed", subfield=hb_subfield, detail=str(exc)[:120])

    # ------------------------------------------------------------------ dispatch
    if parallel_clusters <= 1:
        for i, cluster in enumerate(clusters):
            try:
                _process_one(i, cluster)
            except OpenAlexQuotaExhausted:
                run_lock.close()
                raise
            except NetworkUnavailableError:
                run_lock.close()
                raise
            except OpenAlexHttpError:
                run_lock.close()
                raise
            except Exception as exc:
                logger.exception("cluster idx=%d crashed: %s", i, exc)
    else:
        logger.info("Running with parallel_clusters=%d workers", parallel_clusters)
        with ThreadPoolExecutor(max_workers=parallel_clusters) as pool:
            futures = [pool.submit(_process_one, i, c) for i, c in enumerate(clusters)]
            for fut in as_completed(futures):
                try:
                    fut.result()
                except OpenAlexQuotaExhausted:
                    run_lock.close()
                    raise
                except NetworkUnavailableError:
                    run_lock.close()
                    raise
                except OpenAlexHttpError:
                    run_lock.close()
                    raise
                except Exception as exc:
                    logger.exception("cluster worker crashed: %s", exc)

    # --- final exports (CSV / SQLite / summary) ----------------------------
    # jsonl was streamed during the loop, do not overwrite it.
    from .exporter import export_all
    output_paths = export_all(output_dir, assessments, run_id, skip_jsonl=True)
    output_paths["jsonl"] = jsonl_path
    output_paths["evidence_packets"] = evidence_path
    output_paths["query_plans"] = query_plans_path

    counts = _level_counts(assessments)
    if failed_ranks:
        counts["failed"] = len(failed_ranks)
    logger.info("Pipeline complete: %s  failed=%s", counts, failed_ranks)

    final_status = "done" if not failed_ranks and len(assessments) == len(clusters) else "incomplete"
    with state_lock:
        _flush_progress_locked(current_rank=None, status=final_status)
    write_stage("solved_pipeline_done" if final_status == "done" else "solved_pipeline_incomplete",
                detail=f"total={len(assessments)} failed={len(failed_ranks)}")
    result = {"run_id": run_id, "output_paths": output_paths, "counts": counts}
    run_lock.close()
    if final_status != "done":
        raise RuntimeError(f"AI solution review incomplete: {len(assessments)}/{len(clusters)} completed; inspect progress and resume")
    return result
