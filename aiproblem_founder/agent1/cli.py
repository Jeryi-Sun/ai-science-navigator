"""CLI entry-point for Agent 1 (Problem Discovery)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from ..shared.config import load_domain_configs
from ..shared.settings import ApiSettings
from .pipeline import result_to_dict, run_pipeline


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent1", description="Agent 1 – Problem Discovery")
    subparsers = parser.add_subparsers(dest="command")

    run_p = subparsers.add_parser("run", help="Run problem discovery pipeline")
    run_p.add_argument("--domain", action="append", dest="domains",
                       help="Domain name from domains.json (can repeat). "
                            "Ignored when --field/--subfield/--topic is used.")
    # ---- New: direct science topic targeting ----
    run_p.add_argument("--field", action="append", dest="fields",
                       help="OpenAlex field name, e.g. 'Chemistry' (can repeat). "
                            "Selects all science topics within that field.")
    run_p.add_argument("--subfield", action="append", dest="subfields",
                       help="OpenAlex subfield name, e.g. 'Oncology' (can repeat). "
                            "More precise than --field.")
    run_p.add_argument("--topic", action="append", dest="topic_ids",
                       help="OpenAlex topic ID, e.g. 'T10030' (can repeat). "
                            "Most precise; bypasses domain config entirely.")
    # ---------------------------------------------
    run_p.add_argument("--offline-sample", action="store_true")
    run_p.add_argument("--max-queries", type=int, default=4)
    run_p.add_argument("--max-sources", type=int, default=8)
    run_p.add_argument("--config", type=str, default=None)
    run_p.add_argument("--env-file", type=str, default=None)
    run_p.add_argument(
        "--provider",
        action="append",
        dest="providers",
        choices=["openalex", "arxiv", "semantic_scholar", "s2", "demo"],
    )
    run_p.add_argument("--no-demo-fallback", action="store_true")
    run_p.add_argument("--raw-records-output", type=str, default=None)
    run_p.add_argument("--sqlite-db", type=str, default=None)
    run_p.add_argument("--no-save-raw-records", action="store_true")
    run_p.add_argument("--allow-missing-abstract", action="store_true")
    run_p.add_argument("--min-abstract-chars", type=int, default=80)
    run_p.add_argument("--no-domain-keyword-filter", action="store_true")
    run_p.add_argument("--no-signal-keyword-filter", action="store_true")
    # Stratified retrieval controls
    run_p.add_argument("--no-stratified", action="store_true",
                       help="Disable three-category stratified retrieval (fall back to generic search)")
    run_p.add_argument("--limit-per-category", type=int, default=5,
                       help="Papers to fetch per category (A/B/C) per query (default 5)")
    run_p.add_argument("--recent-year-window", type=int, default=2,
                       help="Years back for 'recent' papers in category B (default 2)")
    run_p.add_argument("--yearly-start-year", type=int, default=2020,
                       help="Start year for per-year slices in category B (topic path, default 2020)")
    run_p.add_argument("--yearly-limit-per-year", type=int, default=20,
                       help="Papers per year in per-year slices (topic path, default 20)")
    # Hot-topic LLM pre-filter (Phase 1 acceleration)
    run_p.add_argument("--from-publication-date", help="Inclusive YYYY-MM-DD; use with --provider openalex and topic targeting")
    run_p.add_argument("--to-publication-date", help="Inclusive YYYY-MM-DD for incremental discovery")
    run_p.add_argument("--monthly-limit", type=int, default=10,
                       help="Papers per topic per calendar month inside the explicit date window")
    run_p.add_argument("--hot-topic-threshold", type=int, default=50,
                       help="Trigger LLM hot-topic selection when subfield/field has more than N topics (default 50)")
    run_p.add_argument("--hot-topic-count", type=int, default=50,
                       help="Number of hot topics to keep when threshold is exceeded (default 50)")
    run_p.add_argument("--no-hot-topic-selection", action="store_true",
                       help="Disable hot-topic LLM pre-filter; use all topics regardless of count")
    run_p.add_argument("--skip-rank-when-topics-gt", type=int, default=0,
                       help="If subfield has more than this many topics, skip LLM rank in pipeline "
                            "and use rules-based placeholder scores. Run tools/rerank_subfield.py "
                            "later to fill in proper LLM scores. 0 (default) disables this. "
                            "Recommended for large batches: 20.")
    # LLM extraction is mandatory — rule fallback was removed because it
    # silently degraded output quality. Same for the ranker.
    run_p.add_argument("--fetch-introduction", action="store_true",
                       help="Fetch the Introduction section from arXiv HTML to enrich each paper"
                            " (slower but gives richer extraction context)")
    # Network guard
    run_p.add_argument("--max-network-failures", type=int, default=3,
                       help="Abort pipeline after this many consecutive connectivity probe failures (default: 3)")
    run_p.add_argument("--no-llm-merge-clusters", action="store_true",
                       help="Disable second-pass LLM merge of semantic near-duplicate clusters (default: enabled)")
    run_p.add_argument("--topic-checkpoint-dir", type=str, default=None,
                       help="Directory for per-paper LLM extraction checkpoints (stage 3 resume). "
                            "Set to 'runs/logs/topic_checkpoints' by default in run_batch.sh.")
    run_p.add_argument("--retrieve-checkpoint-dir", type=str, default=None,
                       help="Directory for per-topic retrieval checkpoints (stage 1 resume). "
                            "Set to 'runs/logs/retrieve_checkpoints' by default in run_batch.sh.")
    run_p.add_argument("--ranker-checkpoint-dir", type=str, default=None,
                       help="Directory for per-batch ranker score checkpoints (stage 5 resume). "
                            "Each line is a cluster's score; kill mid-rank loses at most one batch.")
    run_p.add_argument("--format", choices=["text", "json"], default="text")
    run_p.add_argument("--output", type=str, default=None)

    domains_p = subparsers.add_parser("domains", help="List available domains (from domains.json)")
    domains_p.add_argument("--config", type=str, default=None)

    topics_p = subparsers.add_parser("topics", help="Browse available science topics")
    topics_p.add_argument("--list-fields", action="store_true",
                          help="List all available fields with topic counts")
    topics_p.add_argument("--list-subfields", action="store_true",
                          help="List all subfields, optionally filtered by --field")
    topics_p.add_argument("--field", type=str, default=None,
                          help="Filter subfields/topics by this field")
    topics_p.add_argument("--subfield", type=str, default=None,
                          help="Show topics within this subfield")
    topics_p.add_argument("--top", type=int, default=20,
                          help="Number of results to show (default 20)")

    config_p = subparsers.add_parser("config", help="Show resolved API settings")
    config_p.add_argument("--env-file", type=str, default=None)

    return parser


def _render_text(payload: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(f"Run ID: {payload.get('run_id', 'n/a')}")
    lines.append(f"Domains: {', '.join(payload['domains'])}")
    lines.append(f"Queries: {sum(len(v) for v in payload['queries'].values())}")
    lines.append(f"Sources: {len(payload['source_records'])}")
    lines.append(f"Candidates: {len(payload['candidate_problems'])}")
    lines.append(f"Clusters: {len(payload.get('problem_clusters', []))}")
    if payload.get("raw_records_path"):
        lines.append(f"Raw records: {payload['raw_records_path']}")
    if payload.get("ranked_clusters_path"):
        lines.append(f"Ranked clusters: {payload['ranked_clusters_path']}")
    if payload.get("clusters_jsonl_path"):
        lines.append(f"Clusters JSONL (Agent 2 input): {payload['clusters_jsonl_path']}")
    if payload.get("sqlite_db_path"):
        lines.append(f"SQLite: {payload['sqlite_db_path']}")
    lines.append("")
    lines.append("Top candidate problems (first 10):")
    for i, cluster in enumerate(payload.get("problem_clusters", [])[:10], start=1):
        canonical = cluster.get("canonical", {})
        lines.append(f"  {i}. {canonical.get('canonical_problem', '?')} [{canonical.get('domain', '?')}]")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "domains":
        for cfg in load_domain_configs(args.config).values():
            print(cfg.name)
        return

    if args.command == "topics":
        from collections import defaultdict
        from ..shared.config import load_science_topics_index, select_topics_by_filter

        index = load_science_topics_index()
        field_filter = getattr(args, "field", None)
        subfield_filter = getattr(args, "subfield", None)
        top = getattr(args, "top", 20)

        if getattr(args, "list_fields", False):
            counts: dict[str, int] = defaultdict(int)
            for t in index:
                counts[t["field"]] += 1
            print(f"{'Topics':>7}  Field")
            print("-" * 50)
            for f, c in sorted(counts.items(), key=lambda x: -x[1]):
                print(f"  {c:>5}  {f}")
            return

        if getattr(args, "list_subfields", False):
            filtered = select_topics_by_filter(index, field=field_filter) if field_filter else index
            sf_counts: dict[str, int] = defaultdict(int)
            sf_field: dict[str, str] = {}
            for t in filtered:
                sf = t["subfield"]
                sf_counts[sf] += 1
                sf_field[sf] = t["field"]
            print(f"{'Topics':>7}  {'Field':<42} Subfield")
            print("-" * 80)
            for sf, c in sorted(sf_counts.items(), key=lambda x: -x[1])[:top]:
                print(f"  {c:>5}  {sf_field[sf]:<42} {sf}")
            return

        if subfield_filter:
            matched = select_topics_by_filter(index, subfield=subfield_filter)
            print(f"\n[{subfield_filter}]  {len(matched)} topics\n")
            print(f"{'ID':<10} {'Works':>9}  Display Name")
            print("-" * 65)
            for t in matched[:top]:
                print(f"  {t['topic_id']:<10} {t['works_count']:>9,}  {t['display_name'][:50]}")
                if t.get("keywords"):
                    print(f"             keywords: {', '.join(t['keywords'][:6])}")
            return

        if field_filter:
            matched = select_topics_by_filter(index, field=field_filter)
            # Group by subfield
            sf_groups: dict[str, list] = defaultdict(list)
            for t in matched:
                sf_groups[t["subfield"]].append(t)
            print(f"\n[{field_filter}]  {len(matched)} topics across {len(sf_groups)} subfields\n")
            for sf, ts in sorted(sf_groups.items(), key=lambda x: -sum(t['works_count'] for t in x[1]))[:top]:
                print(f"  {len(ts):>4} topics  {sf}")
            return

        # Default: show overall summary
        print(f"Total science topics: {len(index)}")
        print("Use --list-fields, --list-subfields, --field, or --subfield to browse.")
        return

    if args.command == "config":
        settings = ApiSettings.from_env(env_file=args.env_file)
        print(json.dumps(settings.masked_dict(), indent=2, ensure_ascii=False))
        return

    result = run_pipeline(
        domain_names=getattr(args, "domains", None),
        fields=getattr(args, "fields", None),
        subfields=getattr(args, "subfields", None),
        raw_topic_ids=getattr(args, "topic_ids", None),
        offline_sample=getattr(args, "offline_sample", False),
        max_queries_per_domain=getattr(args, "max_queries", 4),
        max_sources_per_query=getattr(args, "max_sources", 8),
        config_path=getattr(args, "config", None),
        env_file=getattr(args, "env_file", None),
        providers=getattr(args, "providers", None),
        include_demo_fallback=False if getattr(args, "no_demo_fallback", False) else None,
        raw_records_path=getattr(args, "raw_records_output", None),
        sqlite_db_path=getattr(args, "sqlite_db", None),
        save_raw_records=not getattr(args, "no_save_raw_records", False),
        require_abstract=not getattr(args, "allow_missing_abstract", False),
        min_abstract_chars=getattr(args, "min_abstract_chars", 80),
        require_domain_keyword=not getattr(args, "no_domain_keyword_filter", False),
        require_signal_keyword=not getattr(args, "no_signal_keyword_filter", False),
        use_stratified_retrieval=not getattr(args, "no_stratified", False),
        limit_per_category=getattr(args, "limit_per_category", 5),
        recent_year_window=getattr(args, "recent_year_window", 2),
        yearly_start_year=getattr(args, "yearly_start_year", 2020),
        yearly_limit_per_year=getattr(args, "yearly_limit_per_year", 20),
        fetch_introduction=getattr(args, "fetch_introduction", False),
        max_network_failures=getattr(args, "max_network_failures", 3),
        use_llm_merge=not getattr(args, "no_llm_merge_clusters", False),
        topic_checkpoint_dir=getattr(args, "topic_checkpoint_dir", None),
        retrieve_checkpoint_dir=getattr(args, "retrieve_checkpoint_dir", None),
        ranker_checkpoint_dir=getattr(args, "ranker_checkpoint_dir", None),
        hot_topic_threshold=getattr(args, "hot_topic_threshold", 50),
        hot_topic_count=getattr(args, "hot_topic_count", 50),
        hot_topic_enabled=not getattr(args, "no_hot_topic_selection", False),
        skip_rank_when_topics_gt=getattr(args, "skip_rank_when_topics_gt", 0),
        from_publication_date=getattr(args, "from_publication_date", None),
        to_publication_date=getattr(args, "to_publication_date", None),
        monthly_limit=getattr(args, "monthly_limit", 10),
    )
    payload = result_to_dict(result)
    output_text = json.dumps(payload, indent=2, ensure_ascii=False) if getattr(args, "format", "text") == "json" else _render_text(payload)
    print(output_text)

    output_path = getattr(args, "output", None)
    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(output_text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
