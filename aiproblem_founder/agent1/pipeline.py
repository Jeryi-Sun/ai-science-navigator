"""End-to-end pipeline for Agent 1 (Problem Discovery).

Orchestrates domain selection, query generation, retrieval, filtering,
extraction, and clustering.  Persists raw records and a SQLite trace, then
returns a PipelineResult ready for Agent 2.
"""
from __future__ import annotations

import json
import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ..shared.config import (
    load_domain_configs,
    load_science_topics_index,
    select_domain_configs,
    select_topics_by_filter,
    domain_config_from_topics,
)
from ..shared.models import (
    CandidateProblem,
    DomainConfig,
    PipelineResult,
    ProblemCluster,
    SourceRecord,
    dataclass_to_dict,
)
from ..shared.settings import ApiSettings
from ..shared.net_guard import NetworkUnavailableError, probe_connectivity
from ..shared.stage_heartbeat import write_stage
from ..shared.storage import write_jsonl, write_pipeline_sqlite
from .dedupe import cluster_candidates, llm_merge_clusters
from .extract import extract_candidate_problems
from .filters import RetrievalFilterOptions, filter_records
from .intro_fetcher import enrich_records_with_introduction
from .queries import (
    CATEGORY_HIGHLY_CITED,
    CATEGORY_RECENT,
    CATEGORY_SURVEY,
    TaggedQuery,
    generate_queries,
    generate_tagged_queries,
)
from .ranker import RankedCluster, rank_clusters
from .retrievers import (
    ArxivRetriever,
    CombinedRetriever,
    OpenAlexRetriever,
    Retriever,
    SemanticScholarRetriever,
    StaticDemoRetriever,
)


@dataclass
class PipelineOptions:
    domain_names: list[str] | None = None
    # ---- New: direct topic / field / subfield targeting ----
    fields: list[str] | None = None        # e.g. ["Chemistry", "Medicine"]
    subfields: list[str] | None = None     # e.g. ["Oncology", "Organic Chemistry"]
    raw_topic_ids: list[str] | None = None # e.g. ["T10030", "T10078"]
    # --------------------------------------------------------
    offline_sample: bool = False
    max_queries_per_domain: int = 4
    max_sources_per_query: int = 8
    config_path: str | None = None
    env_file: str | None = None
    providers: list[str] | None = None
    include_demo_fallback: bool | None = None
    raw_records_path: str | None = None
    sqlite_db_path: str | None = None
    save_raw_records: bool = True
    require_abstract: bool = True
    min_abstract_chars: int = 80
    require_domain_keyword: bool = True
    require_signal_keyword: bool = True
    # ------------------------------------------------------------------
    # Stratified retrieval controls (Gap 1 fix)
    # ------------------------------------------------------------------
    use_stratified_retrieval: bool = True   # enable three-category retrieval
    limit_per_category: int = 5            # papers per category (A/C) per query
    recent_year_window: int = 2            # kept for backward compat (free-text path)
    yearly_start_year: int = 2020          # per-year slice start year (topic path)
    yearly_limit_per_year: int = 20        # papers per year in per-year slices
    # ------------------------------------------------------------------
    # LLM extraction controls
    # ------------------------------------------------------------------
    # LLM extraction is mandatory (rule fallback removed). Only knobs left:
    fetch_introduction: bool = False       # fetch arXiv Introduction section to enrich records
    topic_checkpoint_dir: str | None = None  # directory for per-paper LLM extraction checkpoints (stage 3)
    retrieve_checkpoint_dir: str | None = None  # directory for per-topic retrieval results (stage 1)
    # ------------------------------------------------------------------
    # Ranker controls
    # ------------------------------------------------------------------
    # Ranker is always LLM (rule fallback removed).
    max_network_failures: int = 3          # consecutive failures before aborting
    use_llm_merge: bool = True             # second-pass LLM cluster merge


def _make_run_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{timestamp}-{uuid.uuid4().hex[:8]}"


def build_retriever(
    offline_sample: bool,
    settings: ApiSettings,
    providers: list[str] | None = None,
) -> tuple[CombinedRetriever, list[str]]:
    demo = StaticDemoRetriever.from_path()
    if offline_sample:
        return CombinedRetriever([demo]), ["demo"]

    provider_names = providers or ["openalex", "semantic_scholar", "arxiv"]
    retrievers = []
    resolved_providers: list[str] = []
    for provider in provider_names:
        normalized = provider.strip().lower().replace("-", "_")
        if normalized == "openalex":
            retrievers.append(OpenAlexRetriever(settings))
            resolved_providers.append("openalex")
        elif normalized == "arxiv":
            retrievers.append(ArxivRetriever(settings))
            resolved_providers.append("arxiv")
        elif normalized in {"semantic_scholar", "semanticscholar", "s2"}:
            retrievers.append(SemanticScholarRetriever(settings))
            resolved_providers.append("semantic_scholar")
        elif normalized == "demo":
            retrievers.append(demo)
            resolved_providers.append("demo")
        else:
            raise ValueError(f"Unknown retriever provider: {provider}")

    if settings.include_demo_fallback and "demo" not in resolved_providers:
        retrievers.append(demo)
        resolved_providers.append("demo")

    return CombinedRetriever(retrievers), resolved_providers


def _build_openalex_retriever(settings: ApiSettings) -> OpenAlexRetriever | None:
    """Return an OpenAlexRetriever if openalex is in the default provider set."""
    return OpenAlexRetriever(settings)


def _retrieve_stratified(
    openalex: OpenAlexRetriever,
    tagged_queries: list[TaggedQuery],
    limit_per_category: int,
    recent_year_window: int,
    skip_topics: set[str] | None = None,
    on_topic_done: "Callable[[str, list[tuple[str, str, str, SourceRecord]]], None] | None" = None,
    global_seen: set[str] | None = None,
) -> list[tuple[str, str, str, SourceRecord]]:
    """Run stratified retrieval using the three category-specific methods.

    Returns a list of (category, query, provider, record) tuples.
    Deduplication is global across all categories and queries.

    skip_topics / on_topic_done / global_seen: same semantics as
    _retrieve_by_topics — checkpoint key is "<query>|<category>".
    """
    seen: set[str] = global_seen if global_seen is not None else set()
    results: list[tuple[str, str, str, SourceRecord]] = []

    for tq in tagged_queries:
        key_done = f"{tq.query}|{tq.category}"
        if skip_topics and key_done in skip_topics:
            continue
        if tq.category == CATEGORY_HIGHLY_CITED:
            records = openalex.search_highly_cited(tq.query, limit=limit_per_category)
        elif tq.category == CATEGORY_RECENT:
            records = openalex.search_recent(tq.query, limit=limit_per_category, year_window=recent_year_window)
        elif tq.category == CATEGORY_SURVEY:
            records = openalex.search_surveys(tq.query, limit=limit_per_category)
        else:
            records = openalex.search(tq.query, limit=limit_per_category)

        topic_new: list[tuple[str, str, str, SourceRecord]] = []
        for record in records:
            key = record.source_id or f"openalex:{record.title}"
            if key in seen:
                continue
            seen.add(key)
            tup = (tq.category, tq.query, "openalex", record)
            results.append(tup)
            topic_new.append(tup)
        if on_topic_done is not None:
            on_topic_done(key_done, topic_new)

    return results


def _retrieve_by_topics(
    openalex: OpenAlexRetriever,
    topic_ids: list[str],
    limit_per_category: int,
    recent_year_window: int,
    yearly_start_year: int = 2020,
    yearly_limit_per_year: int = 20,
    skip_topics: set[str] | None = None,
    on_topic_done: "Callable[[str, list[tuple[str, str, str, SourceRecord]]], None] | None" = None,
    global_seen: set[str] | None = None,
) -> list[tuple[str, str, str, SourceRecord]]:
    """Run stratified retrieval per OpenAlex topic ID.

    For each topic in topic_ids, fetches A/B/C categories using the
    precision ``filter=topics.id:TXXXXX`` endpoint instead of free-text
    search.  Returns (category, topic_id, provider, record) tuples with
    global deduplication.

    skip_topics: topic_ids to skip entirely (already in checkpoint)
    on_topic_done: callback fired after each topic completes, with its
                   freshly retrieved tuples — used to incrementally write
                   the per-topic resume checkpoint.
    global_seen: shared dedupe set across topics (mutated in place).
    """
    seen: set[str] = global_seen if global_seen is not None else set()
    results: list[tuple[str, str, str, SourceRecord]] = []

    for topic_id in topic_ids:
        if skip_topics and topic_id in skip_topics:
            continue
        topic_new: list[tuple[str, str, str, SourceRecord]] = []
        for record in openalex.search_topic_stratified(
            topic_id,
            limit_per_category=limit_per_category,
            year_window=recent_year_window,
            yearly_start_year=yearly_start_year,
            yearly_limit_per_year=yearly_limit_per_year,
        ):
            key = record.source_id or f"openalex:{record.title}"
            if key in seen:
                continue
            seen.add(key)
            tup = (
                record.raw.get("_paper_category", "topic"),
                topic_id,
                "openalex",
                record,
            )
            results.append(tup)
            topic_new.append(tup)
        if on_topic_done is not None:
            on_topic_done(topic_id, topic_new)

    return results


def _apply_hot_topic_filter(
    topics: list[dict],
    subfield_or_field_name: str,
    enabled: bool,
    threshold: int,
    target_count: int,
    settings: ApiSettings,
) -> list[dict]:
    """Optionally narrow a topic list to top N via LLM-based hot-topic selection.

    Triggered only when ``enabled`` and ``len(topics) > threshold``. Falls back
    to works_count ordering on LLM failure (see topic_selector).
    """
    if not enabled or len(topics) <= threshold:
        return topics

    write_stage(
        "hot_topic_select", subfield_or_field_name, 0, len(topics),
        detail=f"selecting {target_count}/{len(topics)}",
    )
    from .topic_selector import select_hot_topics
    picked = select_hot_topics(topics, target_count, settings,
                                subfield_name=subfield_or_field_name)
    write_stage(
        "hot_topic_select", subfield_or_field_name, len(picked), target_count,
        detail="done",
    )
    print(
        f"[hot_topic] '{subfield_or_field_name}': "
        f"narrowed {len(topics)} → {len(picked)} topics"
    )
    return picked


def run_pipeline(
    domain_names: list[str] | None = None,
    # ---- New direct targeting parameters ----
    fields: list[str] | None = None,
    subfields: list[str] | None = None,
    raw_topic_ids: list[str] | None = None,
    # -----------------------------------------
    offline_sample: bool = False,
    max_queries_per_domain: int = 4,
    max_sources_per_query: int = 8,
    config_path: str | None = None,
    env_file: str | None = None,
    providers: list[str] | None = None,
    include_demo_fallback: bool | None = None,
    raw_records_path: str | None = None,
    sqlite_db_path: str | None = None,
    save_raw_records: bool = True,
    require_abstract: bool = True,
    min_abstract_chars: int = 80,
    require_domain_keyword: bool = True,
    require_signal_keyword: bool = True,
    use_stratified_retrieval: bool = True,
    limit_per_category: int = 5,
    recent_year_window: int = 2,
    yearly_start_year: int = 2020,
    yearly_limit_per_year: int = 20,
    fetch_introduction: bool = False,
    max_network_failures: int = 3,
    use_llm_merge: bool = True,
    topic_checkpoint_dir: str | None = None,
    retrieve_checkpoint_dir: str | None = None,
    ranker_checkpoint_dir: str | None = None,
    hot_topic_threshold: int = 50,
    hot_topic_count: int = 50,
    hot_topic_enabled: bool = True,
    skip_rank_when_topics_gt: int = 0,
    from_publication_date: str | None = None,
    to_publication_date: str | None = None,
    monthly_limit: int = 10,
) -> PipelineResult:
    run_id = _make_run_id()
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")

    settings = ApiSettings.from_env(env_file=env_file, include_demo_fallback=include_demo_fallback)

    if from_publication_date or to_publication_date:
        OpenAlexRetriever(settings, from_publication_date=from_publication_date,
                          to_publication_date=to_publication_date, monthly_limit=monthly_limit)
        if (offline_sample or not use_stratified_retrieval
                or providers != ["openalex"] or not (raw_topic_ids or fields or subfields)):
            raise ValueError("Date-window discovery requires topic targeting and provider=['openalex']")
        # Old completed-topic markers must never suppress an incremental crawl.
        window = f"{from_publication_date}_{to_publication_date}_monthly{monthly_limit}"
        if retrieve_checkpoint_dir:
            retrieve_checkpoint_dir = str(Path(retrieve_checkpoint_dir) / window)
        if topic_checkpoint_dir:
            topic_checkpoint_dir = str(Path(topic_checkpoint_dir) / window)
        if ranker_checkpoint_dir:
            ranker_checkpoint_dir = str(Path(ranker_checkpoint_dir) / window)

    # ------------------------------------------------------------------
    # DOMAIN SELECTION
    # Priority: raw_topic_ids > fields/subfields > domain_names (domains.json)
    # ------------------------------------------------------------------
    selected_domains: list[DomainConfig] = []

    if raw_topic_ids or fields or subfields:
        # Direct topic / field / subfield targeting via science_topics_index.json
        science_index = load_science_topics_index()

        if raw_topic_ids:
            # Explicit topic IDs → one DomainConfig per unique field/subfield group
            matched = select_topics_by_filter(science_index, topic_ids=raw_topic_ids)
            if not matched:
                raise ValueError(f"No topics found in science_topics_index for IDs: {raw_topic_ids}")
            # Group by subfield so each group forms one DomainConfig
            from collections import defaultdict
            groups: dict[str, list] = defaultdict(list)
            for t in matched:
                key = t.get("subfield") or t.get("field") or "unknown"
                groups[key].append(t)
            for group_name, group_topics in groups.items():
                selected_domains.append(domain_config_from_topics(group_topics, name=group_name))

        elif subfields:
            # Each subfield becomes one DomainConfig
            for sf in subfields:
                matched = select_topics_by_filter(science_index, subfield=sf)
                if not matched:
                    raise ValueError(f"No topics found for subfield: '{sf}'")
                matched = _apply_hot_topic_filter(
                    matched, sf, hot_topic_enabled,
                    hot_topic_threshold, hot_topic_count, settings,
                )
                selected_domains.append(domain_config_from_topics(matched, name=sf))

        elif fields:
            # Each field becomes one DomainConfig (potentially large — many topics)
            for f in fields:
                matched = select_topics_by_filter(science_index, field=f)
                if not matched:
                    raise ValueError(f"No topics found for field: '{f}'")
                matched = _apply_hot_topic_filter(
                    matched, f, hot_topic_enabled,
                    hot_topic_threshold, hot_topic_count, settings,
                )
                selected_domains.append(domain_config_from_topics(matched, name=f))

        # When using direct topic targeting, domain-keyword filtering is
        # redundant — topic_ids already guarantee relevance.
        require_domain_keyword = False

    else:
        # Legacy path: load from domains.json
        configs = load_domain_configs(config_path)
        selected_domains = select_domain_configs(configs, domain_names)

    # Determine active provider list
    provider_names = providers or ["openalex", "semantic_scholar", "arxiv"]
    normalized_providers = [p.strip().lower().replace("-", "_") for p in provider_names]

    # Build retriever once to resolve provider names for reporting
    _, resolved_providers = build_retriever(
        offline_sample=offline_sample, settings=settings, providers=providers
    )

    filter_options = RetrievalFilterOptions(
        require_abstract=require_abstract,
        min_abstract_chars=min_abstract_chars,
        require_domain_keyword=require_domain_keyword,
        require_signal_keyword=require_signal_keyword,
    )

    queries_by_domain: dict[str, list[str]] = {}
    retrieved_records: list[SourceRecord] = []
    seen_record_keys: set[str] = set()
    raw_api_records: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # PARALLEL DOMAIN RETRIEVAL
    # Each domain's network I/O runs in its own thread (max 4 workers to
    # respect API rate limits).  Workers share no mutable state — results
    # are merged into the shared lists after each future resolves.
    # ------------------------------------------------------------------
    _net_lock = threading.Lock()
    _net_failures_count = [0]  # list so closure can mutate without nonlocal
    _abort_event = threading.Event()

    # ------------------------------------------------------------------
    # Stage 1 per-topic retrieve checkpoint (incremental)
    # Layout: <retrieve_checkpoint_dir>/<safe_subfield>.jsonl
    # Each line is either:
    #   {"_done": "<topic>|<category>"}   marker that this (topic, category) finished
    #   {"_raw": {...}}                   raw API record for storage layer
    #   {<SourceRecord fields>}           deduplicated record for downstream stages
    # File is append-only and fsync'd after each (topic, category) — so a kill
    # at any moment leaves a consistent prefix that the next run can resume from.
    # ------------------------------------------------------------------
    def _retrieve_ckpt_path(domain_name: str) -> Path | None:
        if not retrieve_checkpoint_dir:
            return None
        safe = domain_name.replace(" ", "_").replace("/", "_").replace(",", "_")
        return Path(retrieve_checkpoint_dir) / f"{safe}.jsonl"

    def _load_retrieve_checkpoint(
        domain_name: str,
    ) -> tuple[set[str], list[dict[str, Any]], list[SourceRecord], set[str]]:
        """Returns (done_keys, raw_dicts, records, seen_record_keys).

        done_keys are "<topic>|<category>" strings already fully retrieved.
        Empty result means nothing cached.
        """
        path = _retrieve_ckpt_path(domain_name)
        if not path or not path.exists():
            return set(), [], [], set()
        done: set[str] = set()
        raw_dicts: list[dict[str, Any]] = []
        records: list[SourceRecord] = []
        seen: set[str] = set()
        try:
            with path.open(encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        d = json.loads(line)
                    except json.JSONDecodeError:
                        # Last line may be partially written if kill landed mid-fsync; skip.
                        continue
                    if "_done" in d:
                        done.add(d["_done"])
                    elif "_raw" in d:
                        raw_dicts.append(d["_raw"])
                    else:
                        rec_fields = {k: v for k, v in d.items()
                                      if k in SourceRecord.__dataclass_fields__}
                        try:
                            rec = SourceRecord(**rec_fields)
                            records.append(rec)
                            key = rec.source_id or rec.url or f"{rec.source}:{rec.title}"
                            seen.add(key)
                        except Exception:
                            continue
        except OSError:
            return set(), [], [], set()
        return done, raw_dicts, records, seen

    # File handle is opened once per worker (one subfield = one file).
    # Append-mode with line-buffered writes + fsync after each topic boundary.
    _retrieve_ckpt_lock = threading.Lock()

    def _append_retrieve_checkpoint(
        domain_name: str,
        new_raw: list[dict[str, Any]],
        new_records: list[SourceRecord],
        done_marker: str,
    ) -> None:
        path = _retrieve_ckpt_path(domain_name)
        if not path:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with _retrieve_ckpt_lock:
            with path.open("a", encoding="utf-8") as fh:
                for raw in new_raw:
                    fh.write(json.dumps({"_raw": raw}, ensure_ascii=False) + "\n")
                for record in new_records:
                    fh.write(json.dumps(dataclass_to_dict(record), ensure_ascii=False) + "\n")
                fh.write(json.dumps({"_done": done_marker}, ensure_ascii=False) + "\n")
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass

    def _process_domain(
        domain: DomainConfig, domain_index: int
    ) -> tuple[str, list[str], list[dict[str, Any]], list[SourceRecord]]:
        if _abort_event.is_set():
            return domain.name, [], [], []

        n_topics = len(domain.topic_ids) if domain.topic_ids else 0
        write_stage("retrieve_start", domain.name, 0, n_topics, detail="loading_checkpoint")

        # ── Stage 1 resume: load any prior checkpoint for this subfield ──
        # done_keys: set of "<topic>" or "<query>|<category>" already finished
        # cached_raw / cached_records: previously retrieved data — reuse as-is
        # cached_seen: dedupe set carried over to skip duplicates against new fetches
        done_keys, cached_raw, cached_records, cached_seen = _load_retrieve_checkpoint(domain.name)
        if done_keys or cached_records:
            print(
                f"[retrieve_ckpt] resume '{domain.name}' — "
                f"{len(done_keys)} topic(s) done, {len(cached_records)} records cached"
            )

        # Filter cached data by the current run's topic subset (may be narrowed by
        # hot-topic selection) and yearly_start_year. Old checkpoint may contain
        # records from topics or years no longer in scope; drop them in-memory so
        # downstream stages see exactly what the current parameters would have
        # produced. The on-disk jsonl is untouched (append-only).
        if domain.topic_ids:
            hot_set = set(domain.topic_ids)
            n_before_done = len(done_keys)
            n_before_records = len(cached_records)
            n_before_raw = len(cached_raw)

            done_keys = {k for k in done_keys if k in hot_set}
            cached_records = [
                r for r in cached_records
                if r.topic_id in hot_set
                and (r.published_year or 0) >= yearly_start_year
            ]
            cached_raw = [
                r for r in cached_raw
                if r.get("query") in hot_set
                and (r.get("published_year") or 0) >= yearly_start_year
            ]
            cached_seen = {
                r.source_id or r.url or f"{r.source}:{r.title}"
                for r in cached_records
            }

            if (n_before_done != len(done_keys)
                    or n_before_records != len(cached_records)
                    or n_before_raw != len(cached_raw)):
                print(
                    f"[retrieve_ckpt] filtered cached data for '{domain.name}': "
                    f"done {n_before_done}→{len(done_keys)}, "
                    f"records {n_before_records}→{len(cached_records)}, "
                    f"raw {n_before_raw}→{len(cached_raw)} "
                    f"(hot_topics={len(hot_set)}, year>={yearly_start_year})"
                )

        if not offline_sample:
            if not probe_connectivity(settings, timeout=10.0):
                with _net_lock:
                    _net_failures_count[0] += 1
                    current_failures = _net_failures_count[0]
                print(
                    f"[net_guard] connectivity probe failed "
                    f"({current_failures}/{max_network_failures}) for domain '{domain.name}'"
                )
                if current_failures >= max_network_failures:
                    _abort_event.set()
                return domain.name, [], [], []
            with _net_lock:
                _net_failures_count[0] = 0

        local_seen: set[str] = set(cached_seen)
        local_raw: list[dict[str, Any]] = list(cached_raw)
        local_records: list[SourceRecord] = list(cached_records)
        local_queries: list[str] = []
        openalex_global_seen: set[str] = set()  # dedupe across topics within OpenAlex retrieval

        # Create a fresh OpenAlex retriever per worker (no shared state)
        local_openalex: OpenAlexRetriever | None = None
        if not offline_sample and use_stratified_retrieval and "openalex" in normalized_providers:
            local_openalex = OpenAlexRetriever(
                settings, from_publication_date=from_publication_date,
                to_publication_date=to_publication_date, monthly_limit=monthly_limit,
            )

        # ----------------------------------------------------------------
        # STRATIFIED RETRIEVAL (OpenAlex three-category: A / B / C)


        # ----------------------------------------------------------------
        if local_openalex is not None:


            for r in cached_records:
                k = r.source_id or f"openalex:{r.title}"
                openalex_global_seen.add(k)


            pending_raw_by_topic: dict[str, list[dict[str, Any]]] = {}
            pending_records_by_topic: dict[str, list[SourceRecord]] = {}

            def _record_to_raw(topic_key: str, category: str, query: str,
                               provider: str, record: SourceRecord) -> dict[str, Any]:
                record_key = record.source_id or record.url or f"{record.source}:{record.title}"
                return {
                    "run_id": run_id,
                    "domain": domain.name,
                    "domain_index": domain_index,
                    "query_index": 0,  # filled later if needed
                    "query": query,
                    "paper_category": category,
                    "rank_in_query": 0,
                    "provider": provider,
                    "record_key": record_key,
                    "source_id": record.source_id,
                    "title": record.title,
                    "abstract": record.abstract,
                    "url": record.url,
                    "published_year": record.published_year,
                    "score": record.score,
                    "raw": record.raw,
                }

            n_topic_total = len(domain.topic_ids) if domain.topic_ids else 0
            topic_done_counter = [len(done_keys)]  # Include topics completed before resuming.

            def _on_topic_done(topic_key: str,
                               topic_tuples: list[tuple[str, str, str, SourceRecord]]) -> None:
                # 1) Build raw rows + dedup records for this topic
                topic_raw: list[dict[str, Any]] = []
                topic_records: list[SourceRecord] = []
                for category, query, provider, record in topic_tuples:
                    raw_row = _record_to_raw(topic_key, category, query, provider, record)
                    topic_raw.append(raw_row)
                    record_key = raw_row["record_key"]
                    if record_key not in local_seen:
                        local_seen.add(record_key)
                        if not record.domain:
                            record.domain = domain.name
                        topic_records.append(record)
                # 2) Extend the worker-local in-memory state
                local_raw.extend(topic_raw)
                local_records.extend(topic_records)
                # 3) Persist immediately so a kill keeps this progress
                _append_retrieve_checkpoint(
                    domain.name, topic_raw, topic_records, topic_key
                )

                topic_done_counter[0] += 1
                write_stage(
                    "retrieve_topic", domain.name,
                    topic_done_counter[0], n_topic_total or topic_done_counter[0],
                    detail=str(topic_key),
                )

            if domain.topic_ids:
                _retrieve_by_topics(
                    local_openalex,
                    domain.topic_ids,
                    limit_per_category=limit_per_category,
                    recent_year_window=recent_year_window,
                    yearly_start_year=yearly_start_year,
                    yearly_limit_per_year=yearly_limit_per_year,
                    skip_topics=done_keys,
                    on_topic_done=_on_topic_done,
                    global_seen=openalex_global_seen,
                )
                local_queries = domain.topic_ids
            else:
                tagged_queries = generate_tagged_queries(domain, limit_per_category=max_queries_per_domain)
                local_queries = list({tq.query for tq in tagged_queries})
                _retrieve_stratified(
                    local_openalex, tagged_queries,
                    limit_per_category=limit_per_category,
                    recent_year_window=recent_year_window,
                    skip_topics=done_keys,
                    on_topic_done=_on_topic_done,
                    global_seen=openalex_global_seen,
                )

        # ----------------------------------------------------------------
        # FALLBACK / SUPPLEMENTARY RETRIEVAL (arXiv, Semantic Scholar, demo)
        # Skip when domain already used topic-based OpenAlex retrieval —
        # topic_ids give precision coverage so supplementary search is redundant.
        # ----------------------------------------------------------------
        plain_queries = generate_queries(domain, limit=max_queries_per_domain)
        if not local_queries:
            local_queries = plain_queries

        topic_based_done = (local_openalex is not None and bool(domain.topic_ids))

        fallback_provider_names = [
            p for p in normalized_providers
            if p not in ("openalex",) or local_openalex is None
        ]
        if offline_sample:
            fallback_provider_names = ["demo"]

        if fallback_provider_names and not topic_based_done:
            ordered_providers = [p for p in ["semantic_scholar", "arxiv", "demo"] if p in fallback_provider_names]
            if offline_sample:
                ordered_providers = ["demo"]

            single_retrievers: list[tuple[str, Retriever]] = []
            for pname in ordered_providers:
                _r, _ = build_retriever(offline_sample=offline_sample, settings=settings, providers=[pname])
                single_retrievers.append((pname, _r))

            for query_index, query in enumerate(plain_queries):
                query_seen: set[str] = set()
                rank_in_query = 0
                for provider_name, retriever in single_retrievers:
                    for record in retriever.search(query, limit=max_sources_per_query):
                        record_key = record.source_id or record.url or f"{record.source}:{record.title}"
                        if record_key in query_seen:
                            continue
                        query_seen.add(record_key)
                        local_raw.append({
                            "run_id": run_id,
                            "domain": domain.name,
                            "domain_index": domain_index,
                            "query_index": query_index,
                            "query": query,
                            "paper_category": "general",
                            "rank_in_query": rank_in_query,
                            "provider": record.source,
                            "record_key": record_key,
                            "source_id": record.source_id,
                            "title": record.title,
                            "abstract": record.abstract,
                            "url": record.url,
                            "published_year": record.published_year,
                            "score": record.score,
                            "raw": record.raw,
                        })
                        rank_in_query += 1
                        if record_key not in local_seen:
                            local_seen.add(record_key)
                            if not record.domain:
                                record.domain = domain.name
                            local_records.append(record)

        # Stage 1 checkpoint is written incrementally by _on_topic_done above.
        # The fallback (semantic_scholar / arxiv) path doesn't use checkpoint —
        # those providers only fire when topic_ids is empty, so subfield/topic
        # mode (the production path) is fully covered.
        write_stage("retrieve_done", domain.name, n_topics, n_topics,
                    detail=f"records={len(local_records)}")
        return domain.name, local_queries, local_raw, local_records

    n_domain_workers = min(len(selected_domains), 4)
    with ThreadPoolExecutor(max_workers=n_domain_workers) as executor:
        futures = {
            executor.submit(_process_domain, domain, i): domain.name
            for i, domain in enumerate(selected_domains)
        }
        for future in as_completed(futures):
            d_name, d_queries, d_raw, d_records = future.result()
            queries_by_domain[d_name] = d_queries
            raw_api_records.extend(d_raw)
            for record in d_records:
                key = record.source_id or record.url or f"{record.source}:{record.title}"
                if key not in seen_record_keys:
                    seen_record_keys.add(key)
                    retrieved_records.append(record)

    if _abort_event.is_set():
        raise NetworkUnavailableError(
            f"Network unreachable after {max_network_failures} consecutive probes. "
            f"Stopping pipeline."
        )

    all_candidates: list[CandidateProblem] = []

    # Optionally enrich retrieved_records with Introduction section from arXiv
    if fetch_introduction:
        enrich_records_with_introduction(
            retrieved_records,
            max_chars=3000,
            timeout=settings.timeout_seconds,
        )
        # Back-fill introduction into raw_api_records for storage
        intro_by_key: dict[str, str] = {
            (record.source_id or record.url or f"{record.source}:{record.title}"): record.introduction
            for record in retrieved_records
            if record.introduction
        }
        for raw in raw_api_records:
            intro = intro_by_key.get(raw.get("record_key", ""), "")
            if intro:
                raw["introduction"] = intro

    # ------------------------------------------------------------------
    # PARALLEL EXTRACTION
    # LLM extraction calls are network I/O bound (one call per paper).
    # Run up to 8 domain extractions concurrently.
    # ------------------------------------------------------------------
    def _extract_domain(domain: DomainConfig) -> list[CandidateProblem]:
        domain_records = [
            record
            for record in retrieved_records
            if not record.domain
            or record.domain == domain.name
            or domain.name.split()[0] in f"{record.title} {record.abstract}".lower()
        ]
        domain_records = filter_records(domain_records, domain, filter_options)
        checkpoint_path: Path | None = None
        if topic_checkpoint_dir:
            safe = domain.name.replace(" ", "_").replace("/", "_")
            checkpoint_path = Path(topic_checkpoint_dir) / f"{safe}.jsonl"
        write_stage("extract_start", domain.name, 0, len(domain_records),
                    detail=f"papers={len(domain_records)}")
        result = extract_candidate_problems(
            domain_records, domain,
            settings=settings,
            checkpoint_path=checkpoint_path,
            subfield_name=domain.name,
        )
        write_stage("extract_done", domain.name, len(domain_records), len(domain_records),
                    detail=f"candidates={len(result)}")
        return result

    n_extract_workers = min(len(selected_domains), 8)
    with ThreadPoolExecutor(max_workers=n_extract_workers) as executor:
        for candidates in executor.map(_extract_domain, selected_domains):
            all_candidates.extend(candidates)

    # Dedup candidates by title within this run (same paper can match multiple domains)
    seen_titles: set[str] = set()
    deduped_candidates: list[CandidateProblem] = []
    for c in all_candidates:
        key = c.candidate_problem.strip().lower()
        if key not in seen_titles:
            seen_titles.add(key)
            deduped_candidates.append(c)
    all_candidates = deduped_candidates

    _sf_name = selected_domains[0].name if selected_domains else ""
    write_stage("cluster_start", _sf_name, detail=f"candidates={len(all_candidates)}")
    clusters = cluster_candidates(all_candidates, retrieved_records)
    if use_llm_merge:
        clusters = llm_merge_clusters(clusters, settings)
    write_stage("cluster_done", _sf_name, detail=f"clusters={len(clusters)}")
    # ----------------------------------------------------------------
    # RANK clusters using the five-dimension preliminary ranker
    #
    # For large subfields (> skip_rank_when_topics_gt), skip LLM rank during
    # pipeline and rely on rerank_subfield.py to fill in scores later. We
    # write **placeholder** scores (backend="placeholder", all dims = 0) so
    # downstream consumers can distinguish "not yet scored" from "really 0".
    # ----------------------------------------------------------------
    _n_topics_for_rank = sum(len(d.topic_ids) for d in selected_domains if d.topic_ids)
    _skip_rank = (skip_rank_when_topics_gt > 0
                  and _n_topics_for_rank > skip_rank_when_topics_gt)
    if _skip_rank:
        write_stage(
            "rank_start", _sf_name, 0, len(clusters),
            detail=f"skipped (topics={_n_topics_for_rank}>{skip_rank_when_topics_gt}, will rerank)",
        )
        print(
            f"[skip_rank] {_sf_name} has {_n_topics_for_rank} topics > "
            f"{skip_rank_when_topics_gt}; emitting placeholder scores, run "
            f"tools/rerank_subfield.py later to fill LLM scores."
        )
        from .ranker import ProblemScore as _PScore, RankedCluster as _RC
        ranked_cluster_list: list[RankedCluster] = [
            _RC(
                rank=i + 1,
                cluster=cl,
                score=_PScore(backend="placeholder",
                              reasoning="awaiting rerank_subfield.py"),
            )
            for i, cl in enumerate(clusters)
        ]
    else:
        write_stage("rank_start", _sf_name, detail=f"clusters={len(clusters)}")
        rank_ckpt_path: Path | None = None
        if ranker_checkpoint_dir:
            _safe = _sf_name.replace(" ", "_").replace("/", "_").replace(",", "_")
            rank_ckpt_path = Path(ranker_checkpoint_dir) / f"{_safe}.jsonl"
        ranked_cluster_list = rank_clusters(
            clusters, settings=settings,
            checkpoint_path=rank_ckpt_path,
            subfield_name=_sf_name,
        )
    # Re-order clusters by rank so downstream tools receive them pre-sorted
    clusters = [rc.cluster for rc in ranked_cluster_list]
    write_stage("rank_done", _sf_name, detail=f"ranked={len(ranked_cluster_list)}")

    run_dir = Path(os.environ.get("AIPROBLEM_AGENT1_OUTPUT_ROOT", "runs/agent1")) / run_id
    write_stage("write_start", _sf_name, detail=f"run_id={run_id}")

    saved_raw_records_path = None
    if save_raw_records:
        target_path = Path(raw_records_path) if raw_records_path else run_dir / "raw_records.jsonl"
        saved_raw_records_path = str(write_jsonl(target_path, raw_api_records))

    def _majority_topic_id(cluster) -> str:
        counts: dict[str, int] = {}
        for cand in cluster.candidates:
            tid = (getattr(cand, "topic_id", "") or "").strip()
            if tid:
                counts[tid] = counts.get(tid, 0) + 1
        if not counts:
            return ""
        return max(counts.items(), key=lambda kv: kv[1])[0]

    # Write ranked clusters with full score details
    ranked_clusters_out = [
        {
            "rank": rc.rank,
            "canonical_problem": rc.cluster.canonical.canonical_problem,
            "domain": rc.cluster.canonical.domain,
            "topic_id": _majority_topic_id(rc.cluster),
            "candidate_count": len(rc.cluster.candidates),
            "source_count": len(rc.cluster.source_records),
            "score": {
                "total": rc.score.total,
                "novelty": rc.score.novelty,
                "importance": rc.score.importance,
                "tractability": rc.score.tractability,
                "evidence_gap": rc.score.evidence_gap,
                "cross_paper_support": rc.score.cross_paper_support,
                "reasoning": rc.score.reasoning,
                "backend": rc.score.backend,
            },
            "aliases": rc.cluster.canonical.aliases,
            "supporting_source_ids": rc.cluster.canonical.supporting_source_ids,
        }
        for rc in ranked_cluster_list
    ]
    ranked_clusters_path_obj = run_dir / "ranked_clusters.json"
    ranked_clusters_path_obj.parent.mkdir(parents=True, exist_ok=True)
    ranked_clusters_path_obj.write_text(
        json.dumps(ranked_clusters_out, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    saved_ranked_clusters_path = str(ranked_clusters_path_obj)

    # Write full ProblemCluster JSONL for Agent 2 consumption
    clusters_jsonl_path_obj = run_dir / "clusters.jsonl"
    write_jsonl(clusters_jsonl_path_obj, [dataclass_to_dict(rc.cluster) for rc in ranked_cluster_list])
    saved_clusters_jsonl_path = str(clusters_jsonl_path_obj)

    saved_sqlite_db_path = str(
        write_pipeline_sqlite(
            Path(sqlite_db_path) if sqlite_db_path else run_dir / "problem_observatory.sqlite3",
            run_id=run_id,
            created_at=created_at,
            domains=[domain.name for domain in selected_domains],
            providers=resolved_providers,
            queries_by_domain=queries_by_domain,
            filter_options={
                "require_abstract": require_abstract,
                "min_abstract_chars": min_abstract_chars,
                "require_domain_keyword": require_domain_keyword,
                "require_signal_keyword": require_signal_keyword,
                "use_stratified_retrieval": use_stratified_retrieval,
                "limit_per_category": limit_per_category,
                "recent_year_window": recent_year_window,
                "fetch_introduction": fetch_introduction,
                "from_publication_date": from_publication_date,
                "to_publication_date": to_publication_date,
                "monthly_limit": monthly_limit if from_publication_date else None,
            },
            raw_records=raw_api_records,
            source_record_count=len(retrieved_records),
            candidate_problems=all_candidates,
            cluster_entries=[],
            ranked_entries=[],
            raw_records_path=saved_raw_records_path,
            review_export_path=None,
            offline_sample=offline_sample,
            max_queries_per_domain=max_queries_per_domain,
            max_sources_per_query=max_sources_per_query,
            judge_provider="none",
            judge_model=None,
            judge_temperature=0.0,
            judge_max_tokens=0,
        )
    )

    write_stage("pipeline_done", _sf_name,
                detail=f"clusters={len(clusters)} candidates={len(all_candidates)}")

    return PipelineResult(
        domains=[domain.name for domain in selected_domains],
        queries=queries_by_domain,
        source_records=retrieved_records,
        candidate_problems=all_candidates,
        problem_clusters=clusters,
        ranked_problems=[],
        raw_records_path=saved_raw_records_path,
        sqlite_db_path=saved_sqlite_db_path,
        ranked_clusters_path=saved_ranked_clusters_path,
        clusters_jsonl_path=saved_clusters_jsonl_path,
        run_id=run_id,
        judge_provider=None,
        judge_model=None,
    )


def result_to_dict(result: PipelineResult) -> dict:
    return dataclass_to_dict(result)
