"""CLI entry-point for Agent 2 (Evidence Collection).

New mode (preferred):
    python -m aiproblem_founder agent2 \
        --input-clusters runs/agent1/<run_id>/ranked_clusters.filtered.json \
        [--resume <run_id>] [--cluster-limit N] \
        [--top-n-papers 5] [--max-rounds 10] [--min-year 2018] \
        [--target-per-criterion 3] \
        [--no-deep-search] [--no-fulltext]

The input file MUST be the filtered output of
``scripts/filter_ranked_clusters.py`` — agent2 refuses raw
``ranked_clusters.json`` because it contains many non-AI-tractable clusters
that waste deep_search budget.

Legacy mode (only for the AlphaEvolve test):
    python -m aiproblem_founder agent2 \
        --input-jsonl runs/agent1/<run_id>/clusters.jsonl \
        --provider openalex --provider arxiv \
        --output runs/agent2/dossiers.jsonl
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from .pipeline import EvidenceCollectionOptions, run_pipeline
from ..shared.models import dataclass_to_dict


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent2", description="Agent 2 – Evidence Collection")

    # --- New (preferred) input ---
    parser.add_argument(
        "--input-clusters",
        type=str,
        default=None,
        help="Path to ranked_clusters.filtered.json (produced by "
             "scripts/filter_ranked_clusters.py). Must end in .filtered.json — "
             "agent2 refuses raw ranked_clusters.json.",
    )
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Run directory (default runs/agent2/<run_id>).")
    parser.add_argument("--resume", type=str, default=None,
                        help="Run ID to resume; skips clusters already in state.json.")
    parser.add_argument("--cluster-limit", type=int, default=None,
                        help="Process at most N clusters (debug).")
    parser.add_argument("--top-n-papers", type=int, default=None,
                        help="How many top papers' full text to feed LLM (default settings.agent2_top_n_papers).")
    parser.add_argument("--max-rounds", type=int, default=None,
                        help="Deep-search planner round budget per cluster (default settings.agent2_max_rounds).")
    parser.add_argument("--min-year", type=int, default=2018,
                        help="Minimum publication year for deep search.")
    parser.add_argument("--target-per-criterion", type=int, default=None,
                        help="Per-Hassabis-criterion paper target before planner can finish.")
    parser.add_argument("--no-deep-search", action="store_true",
                        help="Skip deep search; stub buckets only (useful when LLM key absent).")
    parser.add_argument("--no-fulltext", action="store_true",
                        help="Skip PDF fulltext fetching; feed abstracts only to extractor.")
    parser.add_argument("--parallel-clusters", type=int, default=1,
                        help="Run N clusters concurrently. Default 1 (serial). "
                             "On the single laptop SSH-tunnel setup, keep N at "
                             "2-3: N=5 has been observed to deadlock the reverse "
                             "tunnel (OpenAlex/arXiv time out, net_guard trips). "
                             "Each cluster also drives several concurrent model "
                             "LLM calls, so effective relay concurrency is ~N×4.")

    # --- Legacy input (back-compat for AlphaEvolve test + manual debug) ---
    parser.add_argument(
        "--input-jsonl",
        type=str,
        default=None,
        help="Legacy mode: path to old clusters.jsonl (with candidates + source_records).",
    )
    parser.add_argument("--env-file", type=str, default=None)
    parser.add_argument(
        "--provider",
        action="append",
        dest="providers",
        choices=["openalex", "arxiv", "semantic_scholar", "s2", "pubmed", "web_search", "demo"],
        help="(Legacy only) override retrievers used in the legacy pipeline.",
    )
    parser.add_argument("--max-queries-per-criterion", type=int, default=3,
                        help="(Legacy only)")
    parser.add_argument("--limit-per-query", type=int, default=5,
                        help="(Legacy only)")
    parser.add_argument("--output", type=str, default=None,
                        help="(Legacy only) write dossiers JSONL here.")
    parser.add_argument("--format", choices=["text", "json"], default="text")

    return parser


def _render_text_legacy(dossiers: list[dict]) -> str:
    lines = [f"Evidence dossiers collected: {len(dossiers)}", ""]
    for i, d in enumerate(dossiers[:10], start=1):
        lines.append(f"{i}. {d.get('problem_name', '?')} [{d.get('domain', '?')}]")
        lines.append(f"   Search space: {d.get('search_space_evidence', 'MISSING')[:80]}")
        lines.append(f"   Objective:    {d.get('objective_function_evidence', 'MISSING')[:80]}")
        lines.append(f"   Data:         {d.get('data_or_simulator_evidence', 'MISSING')[:80]}")
        missing = d.get("missing_evidence", [])
        if missing:
            lines.append(f"   Missing:      {', '.join(missing)}")
        lines.append("")
    return "\n".join(lines)


def _render_new_summary(result: dict) -> str:
    counts = result.get("counts", {})
    paths = result.get("output_paths", {})
    lines = [
        f"Agent 2 run complete: {result.get('run_id')}",
        f"  clusters processed: {counts.get('total_processed', 0)}",
        f"  extraction ok / partial / failed: "
        f"{counts.get('extraction_ok', 0)} / "
        f"{counts.get('extraction_partial', 0)} / "
        f"{counts.get('extraction_failed', 0)}",
        f"  dossiers: {paths.get('dossiers')}",
        f"  state:    {paths.get('state')}",
        f"  progress: {paths.get('progress')}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
    )

    # --- New (deep-search) pipeline ---
    if args.input_clusters:
        result = run_pipeline(
            input_clusters=args.input_clusters,
            output_dir=Path(args.output_dir) if args.output_dir else None,
            resume_run_id=args.resume,
            cluster_limit=args.cluster_limit,
            top_n_papers=args.top_n_papers,
            max_rounds=args.max_rounds,
            min_year=args.min_year,
            target_per_criterion=args.target_per_criterion,
            use_deep_search=not args.no_deep_search,
            use_fulltext=not args.no_fulltext,
            parallel_clusters=args.parallel_clusters,
        )
        if args.format == "json":
            payload = {
                "run_id": result.get("run_id"),
                "counts": result.get("counts"),
                "output_paths": {k: str(v) for k, v in (result.get("output_paths") or {}).items()},
            }
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(_render_new_summary(result))
        return

    # --- Legacy pipeline (back-compat) ---
    if not args.input_jsonl:
        raise SystemExit(
            "Either --input-clusters (new) or --input-jsonl (legacy) is required."
        )
    opts = EvidenceCollectionOptions(
        env_file=args.env_file,
        providers=args.providers,
        max_queries_per_criterion=args.max_queries_per_criterion,
        limit_per_query=args.limit_per_query,
        output_path=args.output,
    )
    dossiers = run_pipeline(input_jsonl=args.input_jsonl, options=opts)
    payload = [dataclass_to_dict(d) for d in dossiers]
    if args.format == "json":
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(_render_text_legacy(payload))


if __name__ == "__main__":
    main()
