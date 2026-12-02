"""Agent 2 — Evidence Collection pipeline (deep-search + 3-criterion extraction).

For each cluster in the agent1 ``ranked_clusters.json`` input:

  1. Run a criterion-aware deep search loop (``deep_searcher.run_deep_search``)
     to collect Hassabis-criterion-tagged candidate papers.
  2. Fetch intro / methods / results for the top-N papers via pymupdf4llm
     (``fulltext.fetch_paper_sections``).
  3. Run three independent strict-schema LLM extractions
     (``extractor.extract_all_for_cluster``) to produce the three evidence
     fields.
  4. Assemble ``EvidenceDossier`` via ``dossier_builder.build_dossier``.
  5. Stream the dossier to ``dossiers.jsonl``, persist run state to
     ``state.json``, and update ``progress.json`` so the monitor HTML can
     render a live dashboard.

A killed run can be resumed with ``--resume <run_id>``: every cluster whose
``canonical_problem`` already lives in ``state.processed_problems`` is skipped.

The legacy fragment-based pipeline lives in ``pipeline_legacy.py`` and is
still reachable through ``run_pipeline(clusters=...)`` — used by the
AlphaEvolve regression test only.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..shared.models import EvidenceDossier, dataclass_to_dict
from ..shared.net_guard import NetworkUnavailableError, probe_connectivity
from ..shared.settings import ApiSettings
from ..shared.stage_heartbeat import write_stage
from .cluster_checkpoint import cluster_cache_path, delete_checkpoint, load_checkpoint
from .deep_searcher import run_deep_search
from .dossier_builder import (
    build_dossier,
    build_references,
    extract_existing_ai_attempts,
    filter_references_to_citations,
)
from .extractor import extract_all_for_cluster, fetch_paper_packets
from .pipeline_legacy import (
    EvidenceCollectionOptions,
    load_clusters_from_jsonl as _load_clusters_from_jsonl,  # re-export for test
    run_legacy_pipeline,
)

logger = logging.getLogger(__name__)

_EVIDENCE_FIELDS = (
    "search_space_evidence",
    "objective_function_evidence",
    "data_or_simulator_evidence",
    "current_bottlenecks",
)

_QUALITY_STOPWORDS = {
    "about", "above", "across", "after", "again", "against", "also", "among",
    "and", "are", "because", "been", "being", "between", "both", "can",
    "could", "does", "during", "each", "from", "have", "having", "how",
    "into", "its", "their", "these", "those", "through", "using", "what",
    "when", "where", "which", "while", "with", "within", "would", "the",
    "for", "that", "this", "why", "will", "was", "were", "is", "in",
    "of", "to", "a", "an", "or", "as", "by", "be", "on", "at",
}

_TOPIC_STOPWORDS = _QUALITY_STOPWORDS | {
    "analysis", "analyses", "approach", "approaches", "association",
    "associated", "based", "benchmark", "biological", "characteristics",
    "classification", "clinical", "data", "dataset", "datasets", "design",
    "designing", "determine", "determining", "disease", "dynamic",
    "dynamics", "effect", "effects", "evaluation", "evidence", "factors",
    "features", "feasibility", "framework", "human", "humans", "impact",
    "impacts", "improve", "improved", "mechanism", "mechanisms", "method",
    "methods", "model", "modeling", "models", "molecular", "new", "novel",
    "optimal", "optimization", "outcomes", "patients", "prediction",
    "process", "processes", "relationship", "review", "risk", "role",
    "roles", "state", "states", "structure", "structures", "studies",
    "study", "system", "systematic", "systems", "therapy", "treatment",
    "understand", "understanding", "use", "used",
}


def _quality_tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for token in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]{2,}", text.lower()):
        token = token.strip("-")
        if token and token not in _QUALITY_STOPWORDS and not token.isdigit():
            tokens.add(token)
    return tokens


def _topic_tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for token in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]{2,}", text.lower()):
        token = token.strip("-")
        if token and token not in _TOPIC_STOPWORDS and not token.isdigit():
            tokens.add(token)
    return tokens


def _filled_evidence_fields(evidence: dict[str, Any]) -> int:
    return sum(1 for field in _EVIDENCE_FIELDS if str(evidence.get(field) or "").strip())


def _max_reference_title_overlap(problem: str, references: list[dict[str, Any]]) -> float:
    problem_tokens = _quality_tokens(problem)
    if not problem_tokens:
        return 0.0
    best = 0.0
    for ref in references:
        title_tokens = _quality_tokens(str(ref.get("title") or ""))
        if not title_tokens:
            continue
        score = len(problem_tokens & title_tokens) / max(
            1, min(len(problem_tokens), len(title_tokens)),
        )
        best = max(best, score)
    return best


def _max_topic_reference_overlap(
    problem: str,
    references: list[dict[str, Any]],
    *,
    limit: int | None = None,
) -> float:
    problem_tokens = _topic_tokens(problem)
    if not problem_tokens:
        return 0.0
    best = 0.0
    refs = references[:limit] if limit is not None else references
    for ref in refs:
        title_tokens = _topic_tokens(str(ref.get("title") or ""))
        if not title_tokens:
            continue
        score = len(problem_tokens & title_tokens) / max(
            1, min(len(problem_tokens), len(title_tokens)),
        )
        best = max(best, score)
    return best


def _queries_have_openalex_zero_arxiv_positive(queries: list[Any]) -> bool:
    openalex_rounds = [
        q for q in queries
        if isinstance(q, dict) and q.get("tool") == "openalex_broad_search"
    ]
    if len(openalex_rounds) < 2:
        return False
    if any(int(q.get("got") or 0) > 0 for q in openalex_rounds):
        return False
    return any(
        isinstance(q, dict)
        and q.get("tool") == "arxiv_search"
        and int(q.get("got") or 0) > 0
        for q in queries
    )


def _is_sparse_offtopic_evidence(
    canonical_problem: str,
    evidence: dict[str, Any],
    references: list[dict[str, Any]],
    queries: list[Any],
) -> bool:
    """Reject the high-confidence bad shape that poisoned the old run.

    This intentionally targets only sparse dossiers. A partial dossier with
    two or more evidence dimensions can still be useful downstream and should
    stay auditable rather than being retried forever.
    """
    filled = _filled_evidence_fields(evidence)
    if not references or filled > 2:
        return False
    overlap = _max_reference_title_overlap(canonical_problem, references)
    if _queries_have_openalex_zero_arxiv_positive(queries) and overlap < 0.12:
        return True
    if overlap < 0.08:
        return True

    top3_topic_overlap = _max_topic_reference_overlap(
        canonical_problem, references, limit=3,
    )
    all_topic_overlap = _max_topic_reference_overlap(canonical_problem, references)
    if filled <= 1 and top3_topic_overlap < 0.15 and all_topic_overlap < 0.30:
        return True
    return filled <= 2 and top3_topic_overlap < 0.05 and all_topic_overlap < 0.15


def _is_empty_evidence_stale_openalex_checkpoint(
    checkpoint_path: Path,
    buckets: dict[str, Any],
) -> bool:
    """Detect old poisoned checkpoints from an OpenAlex outage/proxy misroute.

    Failure shape:
      1. extraction already ran and flushed all-empty evidence;
      2. every OpenAlex broad-search round returned 0;
      3. later arXiv rounds did return papers, so resume keeps retrying
         extraction on off-topic arXiv candidates instead of re-searching.
    """
    loaded = load_checkpoint(checkpoint_path)
    if not loaded:
        return False
    evidence = loaded.get("evidence")
    if not isinstance(evidence, dict) or any(str(v or "").strip() for v in evidence.values()):
        return False

    queries = buckets.get("queries_run") or loaded.get("queries_run") or []
    if not isinstance(queries, list):
        return False
    return _queries_have_openalex_zero_arxiv_positive(queries)


# ---------------------------------------------------------------------------
# Public re-exports (test imports rely on these names)
# ---------------------------------------------------------------------------

__all__ = [
    "EvidenceCollectionOptions",
    "_load_clusters_from_jsonl",
    "run_pipeline",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:6]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _stream_append_jsonl(path: Path, dossier: EvidenceDossier) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(asdict(dossier), ensure_ascii=False)
    # Keep one physical LF-delimited record per dossier even when upstream
    # metadata contains Unicode line/paragraph separators that some tools treat
    # as line breaks.
    payload = payload.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    with path.open("a", encoding="utf-8") as f:
        f.write(payload + "\n")


def _load_filtered_clusters(path: Path) -> list[dict[str, Any]]:
    """Load ``ranked_clusters.filtered.json`` produced by
    ``scripts/filter_ranked_clusters.py``.

    agent2 requires the *filtered* file (LLM-scored, tractability+evidence_gap
    pre-screened) — the raw ``ranked_clusters.json`` contains too many
    non-AI-tractable clusters and wastes deep_search budget. We enforce this
    by checking the filename suffix; anything not ending in ``.filtered.json``
    raises with a clear hint telling the user how to produce one.
    """
    if not str(path).endswith(".filtered.json"):
        raise ValueError(
            f"agent2 expects a filtered ranked_clusters file (must end in "
            f".filtered.json), got: {path}\n"
            f"Run `python scripts/filter_ranked_clusters.py "
            f"runs/agent1/<run_id>/ranked_clusters.json` first, then point "
            f"--input-clusters at the produced .filtered.json."
        )
    raw = path.read_text(encoding="utf-8")
    data = json.loads(raw)
    if isinstance(data, dict) and "clusters" in data:
        data = data["clusters"]
    if not isinstance(data, list):
        raise ValueError(f"Expected list at {path}, got {type(data).__name__}")
    if not data:
        raise ValueError(f"filtered file has 0 clusters: {path}")
    return data


# ---------------------------------------------------------------------------
# Run state
# ---------------------------------------------------------------------------

class _RunState:
    """In-memory + on-disk state for resume + monitor."""

    def __init__(
        self,
        state_path: Path,
        *,
        target_total: int,
        config: dict[str, Any],
    ) -> None:
        self.state_path = state_path
        self.target_total = target_total
        self.config = config
        self.processed_problems: set[str] = set()
        self.failed_problems: set[str] = set()
        # Counters
        self.clusters_processed = 0
        self.extraction_ok = 0
        self.extraction_partial = 0
        self.extraction_failed = 0
        self.deep_search_rounds_total = 0
        self.ss_evidence_count = 0
        self.obj_evidence_count = 0
        self.data_evidence_count = 0
        self.fulltext_ok_count = 0
        # Hard-error counters (cluster was attempted but a sub-step raised
        # and the cluster was skipped so --resume retries it next run).
        # Distinct from extraction_failed (= all 3 criteria came back empty,
        # which is a legitimate "no evidence found" signal, not an error).
        self.deep_search_errors = 0
        self.extraction_errors = 0
        self.started_at = _now_iso()
        self.last_cluster = ""
        self.last_cluster_rank = 0

    @classmethod
    def load_or_init(
        cls,
        output_dir: Path,
        *,
        target_total: int,
        config: dict[str, Any],
    ) -> "_RunState":
        state_path = output_dir / "state.json"
        if state_path.exists():
            data = json.loads(state_path.read_text(encoding="utf-8"))
            stored_config = data.get("config") or {}
            merged_config = {**stored_config, **config}
            s = cls(
                state_path,
                target_total=max(target_total, int(data.get("target_total") or 0)),
                config=merged_config,
            )
            s.processed_problems = set(data.get("processed_problems") or [])
            s.failed_problems = set(data.get("failed_problems") or [])
            counters = data.get("counters") or {}
            s.clusters_processed = counters.get("clusters_processed", len(s.processed_problems))
            s.extraction_ok = counters.get("extraction_ok", 0)
            s.extraction_partial = counters.get("extraction_partial", 0)
            s.extraction_failed = counters.get("extraction_failed", 0)
            s.deep_search_rounds_total = counters.get("deep_search_rounds_total", 0)
            s.ss_evidence_count = counters.get("ss_evidence_count", 0)
            s.obj_evidence_count = counters.get("obj_evidence_count", 0)
            s.data_evidence_count = counters.get("data_evidence_count", 0)
            s.fulltext_ok_count = counters.get("fulltext_ok_count", 0)
            s.deep_search_errors = counters.get("deep_search_errors", 0)
            s.extraction_errors = counters.get("extraction_errors", 0)
            s.started_at = data.get("started_at", _now_iso())
            s.last_cluster = data.get("last_cluster", "")
            s.last_cluster_rank = data.get("last_cluster_rank", 0)
            logger.info(
                "Resume: %d processed, %d failed, target=%d",
                len(s.processed_problems), len(s.failed_problems), s.target_total,
            )
            return s
        return cls(state_path, target_total=target_total, config=config)

    def save(self) -> None:
        data = {
            "target_total": self.target_total,
            "started_at": self.started_at,
            "last_cluster": self.last_cluster,
            "last_cluster_rank": self.last_cluster_rank,
            "config": self.config,
            "processed_problems": sorted(self.processed_problems),
            "failed_problems": sorted(self.failed_problems),
            "counters": {
                "clusters_processed": self.clusters_processed,
                "extraction_ok": self.extraction_ok,
                "extraction_partial": self.extraction_partial,
                "extraction_failed": self.extraction_failed,
                "deep_search_rounds_total": self.deep_search_rounds_total,
                "ss_evidence_count": self.ss_evidence_count,
                "obj_evidence_count": self.obj_evidence_count,
                "data_evidence_count": self.data_evidence_count,
                "fulltext_ok_count": self.fulltext_ok_count,
                "deep_search_errors": self.deep_search_errors,
                "extraction_errors": self.extraction_errors,
            },
        }
        _atomic_write(self.state_path, json.dumps(data, ensure_ascii=False, indent=2))


def _write_progress(
    progress_path: Path,
    state: _RunState,
    *,
    run_id: str,
    phase: str,
    current_cluster: str = "",
    current_cluster_rank: int = 0,
    t_start: float = 0.0,
) -> None:
    elapsed = max(0.0, time.time() - t_start) if t_start else 0.0
    done = state.clusters_processed
    rate = done / elapsed if elapsed > 0 else 0.0
    remaining = max(0, state.target_total - done)
    eta_seconds = (remaining / rate) if rate > 0 else None
    data = {
        "run_id": run_id,
        "phase": phase,
        "current_cluster": current_cluster or state.last_cluster,
        "current_cluster_rank": current_cluster_rank or state.last_cluster_rank,
        "started_at": state.started_at,
        "updated_at": _now_iso(),
        "target_total": state.target_total,
        "clusters_processed": state.clusters_processed,
        "extraction_ok": state.extraction_ok,
        "extraction_partial": state.extraction_partial,
        "extraction_failed": state.extraction_failed,
        "deep_search_rounds_total": state.deep_search_rounds_total,
        "ss_evidence_count": state.ss_evidence_count,
        "obj_evidence_count": state.obj_evidence_count,
        "data_evidence_count": state.data_evidence_count,
        "fulltext_ok_count": state.fulltext_ok_count,
        "deep_search_errors": state.deep_search_errors,
        "extraction_errors": state.extraction_errors,
        "failed_count": len(state.failed_problems),
        "elapsed_seconds": int(elapsed),
        "eta_seconds": int(eta_seconds) if eta_seconds is not None else None,
        "clusters_per_minute": round(rate * 60, 2) if rate > 0 else 0.0,
        "config": state.config,
    }
    _atomic_write(progress_path, json.dumps(data, ensure_ascii=False, indent=2))


def _wait_for_network_recovery(
    *,
    settings: ApiSettings,
    progress_path: Path,
    state: _RunState,
    state_lock: threading.Lock,
    run_id: str,
    t_start: float,
    current_cluster: str,
    current_cluster_rank: int,
    probe_seconds: float,
) -> None:
    """Block until the retrieval network recovers, updating monitor state.

    This is intentionally inside the Agent 2 process rather than an external
    watcher: rate limits such as OpenAlex 429 should pause the shard without
    turning a healthy run into phase=aborted or requiring manual --resume.
    """
    interval = max(0.0, float(probe_seconds))
    started = time.time()
    attempts = 0
    logger.error(
        "[net_guard] connectivity unavailable; entering auto-recovery wait "
        "(probe_interval=%.1fs, cluster_rank=%d)",
        interval,
        current_cluster_rank,
    )
    while True:
        attempts += 1
        elapsed = time.time() - started
        with state_lock:
            _write_progress(
                progress_path,
                state,
                run_id=run_id,
                phase="waiting_network",
                current_cluster=current_cluster,
                current_cluster_rank=current_cluster_rank,
                t_start=t_start,
            )
        write_stage(
            "network_wait",
            current_cluster,
            topic_done=0,
            topic_total=1,
            detail=f"attempt={attempts} waited={int(elapsed)}s",
        )
        if interval > 0:
            time.sleep(interval)
        if probe_connectivity(settings, timeout=10.0):
            elapsed = time.time() - started
            logger.info(
                "[net_guard] connectivity recovered after %.1fs "
                "(recovery probes=%d)",
                elapsed,
                attempts,
            )
            with state_lock:
                _write_progress(
                    progress_path,
                    state,
                    run_id=run_id,
                    phase="network_recovered",
                    current_cluster=current_cluster,
                    current_cluster_rank=current_cluster_rank,
                    t_start=t_start,
                )
            write_stage(
                "network_recovered",
                current_cluster,
                topic_done=1,
                topic_total=1,
                detail=f"waited={int(elapsed)}s",
            )
            return
        logger.warning(
            "[net_guard] connectivity still unavailable after %.1fs "
            "(recovery probes=%d); waiting %.1fs",
            elapsed,
            attempts,
            interval,
        )


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def _run_new_pipeline(
    *,
    input_clusters: str | Path,
    output_dir: Path | None = None,
    resume_run_id: str | None = None,
    cluster_limit: int | None = None,
    top_n_papers: int | None = None,
    max_rounds: int | None = None,
    min_year: int = 2018,
    target_per_criterion: int | None = None,
    use_deep_search: bool = True,
    use_fulltext: bool = True,
    parallel_clusters: int = 1,
    settings: ApiSettings | None = None,
) -> dict[str, Any]:
    if settings is None:
        settings = ApiSettings.from_env()

    top_n_papers = top_n_papers or settings.agent2_top_n_papers
    max_rounds = max_rounds or settings.agent2_max_rounds
    target_per_criterion = target_per_criterion or settings.agent2_target_per_criterion

    input_path = Path(input_clusters)
    if not input_path.exists():
        raise FileNotFoundError(f"Input clusters file not found: {input_path}")

    # --- resume vs new run ---
    if resume_run_id:
        run_id = resume_run_id
        if output_dir is None:
            output_dir = Path("runs") / "agent2" / run_id
        if not output_dir.exists():
            raise FileNotFoundError(f"--resume given but run dir not found: {output_dir}")
        logger.info("Resuming run_id=%s  output=%s", run_id, output_dir)
    else:
        run_id = _make_run_id()
        if output_dir is None:
            output_dir = Path("runs") / "agent2" / run_id
        output_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Agent2 run_id=%s  output=%s", run_id, output_dir)

    dossiers_path = output_dir / "dossiers.jsonl"
    progress_path = output_dir / "progress.json"

    # --- load input clusters ---
    raw_clusters = _load_filtered_clusters(input_path)
    if cluster_limit:
        raw_clusters = raw_clusters[:cluster_limit]
    logger.info("Loaded %d clusters from %s", len(raw_clusters), input_path)

    config = {
        "input_clusters_path": str(input_path.resolve()),
        "top_n_papers": top_n_papers,
        "max_rounds": max_rounds,
        "min_year": min_year,
        "target_per_criterion": target_per_criterion,
        "use_deep_search": use_deep_search,
        "use_fulltext": use_fulltext,
        "parallel_clusters": parallel_clusters,
    }

    state = _RunState.load_or_init(
        output_dir, target_total=len(raw_clusters), config=config,
    )
    state.save()

    t_start = time.time()
    _write_progress(progress_path, state, run_id=run_id,
                    phase="searching", t_start=t_start)

    if not settings.openrouter_api_key:
        logger.warning(
            "No OpenRouter API key — deep search and LLM extraction will be "
            "skipped; dossiers will be stub entries with empty evidence."
        )

    # --- net_guard circuit-breaker (mirrors agent1/pipeline.py) ---
    # Old behaviour: consecutive_failure ≥ MAX_NET_FAILURES set _abort_event
    # and the run raised NetworkUnavailableError. New default behaviour keeps
    # the shard alive: after the threshold, wait for OpenAlex/retrieval
    # connectivity to recover and then continue the same cluster. Set
    # AIPROBLEM_AGENT2_AUTO_RECOVER_NETWORK=false to restore fail-fast aborts.
    MAX_NET_FAILURES = 3
    _net_failures = [0]
    _net_lock = threading.Lock()
    _recovery_lock = threading.Lock()
    _abort_event = threading.Event()

    cluster_ckpt_dir = output_dir / "cluster_checkpoints"
    cluster_ckpt_dir.mkdir(parents=True, exist_ok=True)

    # --- main loop ---
    # `state_lock` guards: counter fields, processed_problems/failed_problems,
    # state.save(), dossiers.jsonl append, progress.json write. These are the
    # only mutating operations on shared state; deep_search / fulltext /
    # extract themselves do not touch shared state and run concurrently when
    # parallel_clusters > 1.
    state_lock = threading.Lock()

    def _normalize(cluster: dict[str, Any], default_rank: int) -> tuple[int, str, str, str]:
        rank = int(cluster.get("rank") or default_rank)
        canonical = (
            cluster.get("canonical_problem")
            or (cluster.get("canonical") or {}).get("canonical_problem")
            or ""
        )
        domain = (
            cluster.get("domain")
            or (cluster.get("canonical") or {}).get("domain")
            or ""
        )
        # Carry topic_id from the agent1 cluster so the dossier is traceable to
        # the specific question + OpenAlex topic (required for the gap report).
        topic_id = (
            cluster.get("topic_id")
            or (cluster.get("canonical") or {}).get("topic_id")
            or ""
        )
        return rank, canonical, domain, topic_id

    def _process_one(i: int, cluster: dict[str, Any]) -> None:
        if _abort_event.is_set():
            return  # another worker already triggered the circuit-breaker
        rank, canonical, domain, topic_id = _normalize(cluster, default_rank=i + 1)
        if not canonical:
            logger.warning("Cluster idx=%d rank=%d has no canonical_problem; skipping", i, rank)
            return
        with state_lock:
            if canonical in state.processed_problems:
                logger.info("[%d/%d] rank=%d  SKIP (already done): %s",
                            i + 1, len(raw_clusters), rank, canonical[:80])
                return
            state.last_cluster = canonical
            state.last_cluster_rank = rank

        # --- net_guard probe (skip when LLM-less / offline mode) ---
        if use_deep_search and settings.openrouter_api_key:
            while True:
                if probe_connectivity(settings, timeout=10.0):
                    with _net_lock:
                        _net_failures[0] = 0  # reset on success
                    break

                with _net_lock:
                    _net_failures[0] += 1
                    current = _net_failures[0]
                    should_recover = current >= MAX_NET_FAILURES
                    if should_recover and not settings.agent2_auto_recover_network:
                        _abort_event.set()
                if not settings.agent2_auto_recover_network:
                    logger.warning(
                        "[net_guard] probe failed %d/%d, skipping rank=%d "
                        "(will resume later)",
                        current, MAX_NET_FAILURES, rank,
                    )
                    return

                if not should_recover:
                    logger.warning(
                        "[net_guard] probe failed %d/%d for rank=%d; "
                        "retrying before recovery wait",
                        current,
                        MAX_NET_FAILURES,
                        rank,
                    )
                    retry_sleep = min(
                        5.0,
                        max(0.0, float(settings.agent2_recovery_probe_seconds)),
                    )
                    if retry_sleep > 0:
                        time.sleep(retry_sleep)
                    continue

                with _recovery_lock:
                    # Another worker may have recovered connectivity while we
                    # were waiting for the recovery lock.
                    if not probe_connectivity(settings, timeout=10.0):
                        _wait_for_network_recovery(
                            settings=settings,
                            progress_path=progress_path,
                            state=state,
                            state_lock=state_lock,
                            run_id=run_id,
                            t_start=t_start,
                            current_cluster=canonical,
                            current_cluster_rank=rank,
                            probe_seconds=settings.agent2_recovery_probe_seconds,
                        )
                    with _net_lock:
                        _net_failures[0] = 0
                break

        logger.info("[%d/%d] rank=%d  %s",
                    i + 1, len(raw_clusters), rank, canonical[:80])
        cluster_start = time.time()

        ckpt_path = cluster_cache_path(output_dir, canonical)

        with state_lock:
            _write_progress(progress_path, state, run_id=run_id, phase="deep_search",
                            current_cluster=canonical, current_cluster_rank=rank,
                            t_start=t_start)
        write_stage("cluster_start", canonical,
                    topic_done=0, topic_total=1,
                    detail=f"rank={rank}")

        # 1. Deep search (no shared state — runs concurrently).
        #
        # On uncaught exception we deliberately do NOT proceed with empty
        # buckets (the previous "silent stub" behaviour). Instead: bump the
        # per-cluster errors counter and skip — the cluster_checkpoint stays
        # on disk so `--resume` can retry it next run. This avoids the
        # failure mode where a transient OpenAlex/LLM blip silently produced
        # a 3-criteria-empty dossier that downstream evaluation treated as
        # legitimate "no evidence found" signal (see
        # [[feedback_no_silent_fallback]] for the agent1 precedent).
        deep_search_network_retries = 0
        while True:
            try:
                if use_deep_search:
                    buckets = run_deep_search(
                        canonical, settings,
                        max_rounds=max_rounds, min_year=min_year,
                        target_per_criterion=target_per_criterion,
                        top_n=top_n_papers,
                        checkpoint_path=ckpt_path,
                    )
                else:
                    buckets = {"search_space": [], "objective": [], "data": [],
                               "merged_top": [], "rounds_used": 0}
                break
            except NetworkUnavailableError as exc:
                if not settings.agent2_auto_recover_network:
                    logger.exception(
                        "deep search network unavailable for %r: %s — "
                        "skipping cluster, checkpoint preserved for resume",
                        canonical[:60], exc,
                    )
                    with state_lock:
                        state.deep_search_errors += 1
                        _write_progress(progress_path, state, run_id=run_id,
                                        phase="deep_search_error",
                                        current_cluster=canonical,
                                        current_cluster_rank=rank, t_start=t_start)
                    write_stage("cluster_error", canonical,
                                topic_done=0, topic_total=1,
                                detail=f"deep_search:{type(exc).__name__}")
                    return  # do NOT mark processed → resume will retry

                deep_search_network_retries += 1
                interval = max(0.0, float(settings.agent2_recovery_probe_seconds))
                logger.warning(
                    "deep search hit recoverable network error for %r "
                    "(retry #%d): %s; waiting for OpenAlex recovery",
                    canonical[:60], deep_search_network_retries, exc,
                )
                with state_lock:
                    _write_progress(progress_path, state, run_id=run_id,
                                    phase="waiting_network",
                                    current_cluster=canonical,
                                    current_cluster_rank=rank, t_start=t_start)
                write_stage(
                    "waiting_network",
                    canonical,
                    topic_done=deep_search_network_retries,
                    topic_total=deep_search_network_retries,
                    detail=f"deep_search:{type(exc).__name__}",
                )
                # If the lightweight probe happens to succeed while the actual
                # OpenAlex query is still in a keyed 429 bucket, an immediate
                # retry can burn through the whole shard. Give the rate limit
                # window one configured recovery interval before probing.
                if interval > 0:
                    time.sleep(interval)
                with _recovery_lock:
                    if not probe_connectivity(settings, timeout=10.0):
                        _wait_for_network_recovery(
                            settings=settings,
                            progress_path=progress_path,
                            state=state,
                            state_lock=state_lock,
                            run_id=run_id,
                            t_start=t_start,
                            current_cluster=canonical,
                            current_cluster_rank=rank,
                            probe_seconds=settings.agent2_recovery_probe_seconds,
                        )
                    with _net_lock:
                        _net_failures[0] = 0
                with state_lock:
                    _write_progress(progress_path, state, run_id=run_id,
                                    phase="deep_search",
                                    current_cluster=canonical,
                                    current_cluster_rank=rank, t_start=t_start)
                continue
            except Exception as exc:
                logger.exception(
                    "deep search crashed for %r: %s — skipping cluster, "
                    "checkpoint preserved for resume", canonical[:60], exc,
                )
                with state_lock:
                    state.deep_search_errors += 1
                    _write_progress(progress_path, state, run_id=run_id,
                                    phase="deep_search_error",
                                    current_cluster=canonical,
                                    current_cluster_rank=rank, t_start=t_start)
                write_stage("cluster_error", canonical,
                            topic_done=0, topic_total=1,
                            detail=f"deep_search:{type(exc).__name__}")
                return  # do NOT mark processed → resume will retry

        if use_deep_search and _is_empty_evidence_stale_openalex_checkpoint(ckpt_path, buckets):
            logger.warning(
                "checkpoint for %r has all-empty evidence after OpenAlex broad "
                "search returned 0 and arXiv returned candidates; clearing "
                "checkpoint so --resume re-runs retrieval from scratch.",
                canonical[:60],
            )
            delete_checkpoint(ckpt_path)
            with state_lock:
                state.deep_search_errors += 1
                _write_progress(progress_path, state, run_id=run_id,
                                phase="deep_search_stale_checkpoint",
                                current_cluster=canonical,
                                current_cluster_rank=rank, t_start=t_start)
            write_stage("cluster_error", canonical, topic_done=0, topic_total=1,
                        detail="deep_search_stale_checkpoint")
            return  # do NOT mark processed → resume will retry with fresh search

        top_hits = buckets.get("merged_top") or []

        # Guard: deep_search ran but returned ZERO references across ALL three
        # criteria. net_guard probes at cluster START only, so this is the
        # classic mid-cluster proxy-flap signature — the OpenAlex/arXiv HTTP
        # calls failed *during* the search and were caught as empty results,
        # not as a NetworkUnavailableError. Marking such a cluster processed
        # would write an empty "no evidence" dossier that downstream treats as
        # a legitimate negative — the silent-degradation failure mode
        # ([[feedback_no_silent_fallback]]). Instead: delete the deep_search
        # checkpoint (so the retry re-searches from scratch rather than
        # reloading the cached empty rounds), bump the error counter, and skip
        # so --resume retries once the proxy recovers. A genuinely unsearchable
        # problem keeps hitting this and is bounded by the caller's
        # plateau / round cap. Only applies when deep_search is enabled
        # (``--no-deep-search`` intentionally yields empty buckets).
        if use_deep_search and not top_hits and not (
            buckets.get("search_space") or buckets.get("objective")
            or buckets.get("data")
        ):
            logger.warning(
                "deep search returned 0 refs for %r (likely a transient "
                "retrieval/proxy outage; net_guard passed at cluster start) — "
                "clearing checkpoint and NOT marking processed so --resume "
                "retries.", canonical[:60],
            )
            delete_checkpoint(ckpt_path)
            with state_lock:
                state.deep_search_errors += 1
                _write_progress(progress_path, state, run_id=run_id,
                                phase="deep_search_empty",
                                current_cluster=canonical,
                                current_cluster_rank=rank, t_start=t_start)
            write_stage("cluster_error", canonical, topic_done=0, topic_total=1,
                        detail="deep_search_refs0")
            return  # do NOT mark processed → resume will retry

        with state_lock:
            state.deep_search_rounds_total += int(buckets.get("rounds_used") or 0)
            state.ss_evidence_count += len(buckets.get("search_space") or [])
            state.obj_evidence_count += len(buckets.get("objective") or [])
            state.data_evidence_count += len(buckets.get("data") or [])
            _write_progress(progress_path, state, run_id=run_id, phase="fulltext",
                            current_cluster=canonical, current_cluster_rank=rank,
                            t_start=t_start)

        # 2. Fulltext fetch (parallel inside; no shared state).
        #
        # PDF extraction is best-effort by design — a paper without a
        # reachable PDF just means abstract-only packets, not a hard failure.
        # In the evidence-routing path the per-dimension fetch happens INSIDE
        # extract_all_for_cluster (it triages each bucket first, then fetches
        # only the picks), so we skip the pre-fetch here and read fulltext_ok
        # back from the evidence dict afterwards.
        routed = bool(getattr(settings, "agent2_evidence_routing", False))
        packets: list[dict] = []
        fulltext_ok = 0
        if not routed:
            try:
                packets, fulltext_ok = fetch_paper_packets(
                    top_hits, settings, use_fulltext=use_fulltext,
                    canonical_problem=canonical,
                )
            except Exception as exc:
                logger.warning("fulltext fetch crashed for %r: %s", canonical[:60], exc)
                packets, fulltext_ok = [], 0
            with state_lock:
                state.fulltext_ok_count += fulltext_ok
                _write_progress(progress_path, state, run_id=run_id, phase="extracting",
                                current_cluster=canonical, current_cluster_rank=rank,
                                t_start=t_start)

        # 3. Extraction (3 LLM calls in parallel internally; no shared state).
        #
        # If the whole call raises (network outage, all 3 workers dead etc.)
        # we treat it like the deep_search crash above: do NOT write a stub
        # dossier and do NOT mark processed. The cluster_checkpoint already
        # holds any partial evidence flushed by extract_all_for_cluster, so
        # `--resume` continues from the half-completed state.
        try:
            evidence = extract_all_for_cluster(
                canonical, domain, packets, settings,
                checkpoint_path=ckpt_path,
                data_hits=buckets.get("data") or [],
                buckets=buckets if routed else None,
                use_fulltext=use_fulltext,
            )
            if routed:
                with state_lock:
                    state.fulltext_ok_count += int(evidence.pop("fulltext_ok", 0) or 0)
                    _write_progress(progress_path, state, run_id=run_id,
                                    phase="extracting", current_cluster=canonical,
                                    current_cluster_rank=rank, t_start=t_start)
        except Exception as exc:
            logger.exception(
                "extraction crashed for %r: %s — skipping cluster, "
                "checkpoint preserved for resume", canonical[:60], exc,
            )
            with state_lock:
                state.extraction_errors += 1
                _write_progress(progress_path, state, run_id=run_id,
                                phase="extract_error",
                                current_cluster=canonical,
                                current_cluster_rank=rank, t_start=t_start)
            write_stage("cluster_error", canonical,
                        topic_done=0, topic_total=3,
                        detail=f"extract:{type(exc).__name__}")
            return  # do NOT mark processed → resume will retry

        status = evidence.get("extraction_status", "failed")

        # 3b. Guard against silent extraction failure masquerading as "no
        # evidence". If deep search collected candidate papers but ALL FOUR
        # extractions (three Hassabis criteria + incumbent bottleneck) came
        # back empty, that is almost never a genuine
        # "this problem has no evidence" signal — it's a transient LLM /
        # relay hiccup (the model returned empty content, or the fulltext
        # context overflowed). Writing it as a status=failed dossier and
        # marking the cluster processed would poison the output with a fake
        # "no evidence" record that --resume can never fix (see
        # [[feedback_no_silent_fallback]]). Instead: bump extraction_errors,
        # leave the checkpoint, and skip — so --resume retries extraction.
        # A genuinely empty cluster (0 candidate papers) still flows through
        # as status=failed below, which IS a legitimate "no evidence" signal.
        bucket_total = (
            len(buckets.get("search_space") or [])
            + len(buckets.get("objective") or [])
            + len(buckets.get("data") or [])
        )
        if status == "failed" and bucket_total > 0:
            logger.error(
                "extraction returned ALL-EMPTY for %r despite %d candidate "
                "papers — treating as extraction failure, NOT 'no evidence'; "
                "checkpoint kept so --resume retries.",
                canonical[:60], bucket_total,
            )
            with state_lock:
                state.extraction_errors += 1
                _write_progress(progress_path, state, run_id=run_id,
                                phase="extract_empty",
                                current_cluster=canonical,
                                current_cluster_rank=rank, t_start=t_start)
            write_stage("cluster_error", canonical,
                        topic_done=0, topic_total=3,
                        detail="extract_all_empty")
            return  # do NOT mark processed → resume will retry

        # 4. Dossier
        references = build_references(buckets)
        if settings.agent2_require_citations:
            references, dangling_citations = filter_references_to_citations(
                references, evidence
            )
            if dangling_citations or not 4 <= len(references) <= 8:
                logger.error(
                    "citation quality gate rejected dossier for %r "
                    "(cited_refs=%d dangling=%s) — clearing checkpoint and "
                    "NOT marking processed so --resume retries.",
                    canonical[:60],
                    len(references),
                    dangling_citations[:3],
                )
                delete_checkpoint(ckpt_path)
                with state_lock:
                    state.extraction_errors += 1
                    _write_progress(
                        progress_path,
                        state,
                        run_id=run_id,
                        phase="quality_reject_citations",
                        current_cluster=canonical,
                        current_cluster_rank=rank,
                        t_start=t_start,
                    )
                write_stage(
                    "cluster_error",
                    canonical,
                    topic_done=0,
                    topic_total=1,
                    detail="quality_reject_citations",
                )
                return
        if _is_sparse_offtopic_evidence(
            canonical,
            evidence,
            references,
            buckets.get("queries_run") or [],
        ):
            logger.error(
                "quality gate rejected sparse/off-topic dossier for %r "
                "(filled_fields=%d refs=%d max_title_overlap=%.3f) — clearing "
                "checkpoint and NOT marking processed so --resume retries.",
                canonical[:60],
                _filled_evidence_fields(evidence),
                len(references),
                _max_reference_title_overlap(canonical, references),
            )
            delete_checkpoint(ckpt_path)
            with state_lock:
                state.extraction_errors += 1
                _write_progress(progress_path, state, run_id=run_id,
                                phase="quality_reject",
                                current_cluster=canonical,
                                current_cluster_rank=rank, t_start=t_start)
            write_stage("cluster_error", canonical,
                        topic_done=0, topic_total=1,
                        detail="quality_reject_sparse_offtopic")
            return  # do NOT mark processed → resume will retry fresh search

        dossier = build_dossier(
            canonical_problem=canonical,
            domain=domain,
            topic_id=topic_id,
            evidence=evidence,
            references=references,
            existing_ai_attempts=extract_existing_ai_attempts(packets),
            # current_bottlenecks now comes from the 4th LLM extraction inside
            # ``evidence`` (incumbent-method bottleneck); the keyword heuristic
            # remains only as a legacy-path helper in dossier_builder.
            search_trace=buckets.get("queries_run") or [],
        )

        # 5. Persist — single critical section: append + counters + state + progress
        with state_lock:
            _stream_append_jsonl(dossiers_path, dossier)
            if status == "ok":
                state.extraction_ok += 1
            elif status == "partial":
                state.extraction_partial += 1
            else:
                state.extraction_failed += 1
                state.failed_problems.add(canonical)
            state.clusters_processed += 1
            state.processed_problems.add(canonical)
            state.save()
            _write_progress(progress_path, state, run_id=run_id, phase="extracting",
                            current_cluster=canonical, current_cluster_rank=rank,
                            t_start=t_start)
        # Dossier committed to dossiers.jsonl — sub-checkpoint no longer needed.
        delete_checkpoint(ckpt_path)
        write_stage("cluster_done", canonical,
                    topic_done=1, topic_total=1,
                    detail=f"status={status}")

        elapsed = time.time() - cluster_start
        logger.info(
            "  -> rank=%d status=%s  refs=%d  ss=%d obj=%d data=%d  [%.1fs]",
            rank, status, len(references),
            len(buckets.get("search_space") or []),
            len(buckets.get("objective") or []),
            len(buckets.get("data") or []),
            elapsed,
        )

    if parallel_clusters <= 1:
        for i, cluster in enumerate(raw_clusters):
            try:
                _process_one(i, cluster)
            except Exception as exc:
                logger.exception("cluster idx=%d crashed: %s", i, exc)
    else:
        logger.info("Running with parallel_clusters=%d workers", parallel_clusters)
        with ThreadPoolExecutor(max_workers=parallel_clusters) as pool:
            futures = [
                pool.submit(_process_one, i, cluster)
                for i, cluster in enumerate(raw_clusters)
            ]
            for fut in as_completed(futures):
                try:
                    fut.result()
                except Exception as exc:
                    logger.exception("cluster worker crashed: %s", exc)

    # --- done ---
    state.save()
    aborted = _abort_event.is_set()
    _write_progress(progress_path, state, run_id=run_id,
                    phase="aborted" if aborted else "done",
                    t_start=t_start)
    if aborted:
        raise NetworkUnavailableError(
            f"Network unreachable after {MAX_NET_FAILURES} consecutive probes. "
            f"Use --resume {run_id} once tunnels are healthy to continue."
        )

    counts = {
        "total_processed": state.clusters_processed,
        "extraction_ok": state.extraction_ok,
        "extraction_partial": state.extraction_partial,
        "extraction_failed": state.extraction_failed,
        "failed": len(state.failed_problems),
    }
    if state.clusters_processed < len(raw_clusters) or state.extraction_failed:
        raise RuntimeError(
            f"Evidence run incomplete: {state.clusters_processed}/{len(raw_clusters)} processed; "
            f"{state.extraction_failed} failed. Check progress and resume from the saved run directory."
        )
    logger.info("Pipeline complete: %s", counts)
    return {
        "run_id": run_id,
        "output_paths": {
            "dossiers": dossiers_path,
            "state": state.state_path,
            "progress": progress_path,
        },
        "counts": counts,
    }


# ---------------------------------------------------------------------------
# Unified entry point — routes between legacy and new pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    clusters: list | None = None,
    input_jsonl: str | None = None,
    input_clusters: str | None = None,
    options: EvidenceCollectionOptions | None = None,
    *,
    output_dir: Path | None = None,
    resume_run_id: str | None = None,
    cluster_limit: int | None = None,
    top_n_papers: int | None = None,
    max_rounds: int | None = None,
    min_year: int = 2018,
    target_per_criterion: int | None = None,
    use_deep_search: bool = True,
    use_fulltext: bool = True,
    parallel_clusters: int = 1,
    settings: ApiSettings | None = None,
):
    """Route between legacy and new Agent 2 pipeline.

    Two entry modes:

    - **Legacy** (returns ``list[EvidenceDossier]``): pass ``clusters=`` (a
      list of in-memory ``ProblemCluster``) or ``input_jsonl=`` (an old-style
      ``clusters.jsonl`` from agent1 with ``candidates`` + ``source_records``
      baked in). Used by the AlphaEvolve test.

    - **New** (returns ``{"run_id", "output_paths", "counts"}``): pass
      ``input_clusters=`` (an agent1 ``ranked_clusters.json`` path). Runs
      deep search + 3-criterion extraction with resume + progress streaming.
    """
    if clusters is not None or input_jsonl is not None:
        return run_legacy_pipeline(
            clusters=clusters, input_jsonl=input_jsonl, options=options,
        )

    if input_clusters is None:
        raise ValueError(
            "Provide one of: clusters= (in-memory list), input_jsonl= "
            "(legacy clusters.jsonl), or input_clusters= "
            "(new ranked_clusters.json)."
        )

    return _run_new_pipeline(
        input_clusters=input_clusters,
        output_dir=output_dir,
        resume_run_id=resume_run_id,
        cluster_limit=cluster_limit,
        top_n_papers=top_n_papers,
        max_rounds=max_rounds,
        min_year=min_year,
        target_per_criterion=target_per_criterion,
        use_deep_search=use_deep_search,
        use_fulltext=use_fulltext,
        parallel_clusters=parallel_clusters,
        settings=settings,
    )
