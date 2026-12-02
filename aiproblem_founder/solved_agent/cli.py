"""CLI for the solved_agent.

Usage
-----
  python -m aiproblem_founder solved run \
      --input-clusters runs/agent1/<run_id>/ranked_clusters.json \
      --top-k 3

  python -m aiproblem_founder solved stats \
      --input runs/solved/<run_id>/solved_assessments.jsonl

  python -m aiproblem_founder solved test-ground-truth --top-k 3
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from pathlib import Path


def _cmd_run(args: argparse.Namespace) -> None:
    from ..shared.settings import ApiSettings
    from .pipeline import run_pipeline

    settings = ApiSettings.from_env(
        env_file=args.env_file,
        override_env_file=bool(args.env_file),
    )
    output_dir = Path(args.output_dir) if args.output_dir else None

    result = run_pipeline(
        input_clusters=args.input_clusters,
        output_dir=output_dir,
        top_k=args.top_k,
        min_year=args.min_year,
        use_llm=not args.no_llm,
        use_web_search=not args.no_web_search,
        use_deep_search=not args.no_deep_search,
        max_rounds=args.max_rounds,
        candidate_pool=args.candidate_pool,
        fulltext_max_chars=args.fulltext_max_chars,
        cluster_limit=args.cluster_limit,
        resume_run_id=args.resume,
        parallel_clusters=args.parallel_clusters,
        settings=settings,
        evidence_input=args.evidence_input,
    )
    counts = result["counts"]
    print(f"\nrun_id : {result['run_id']}")
    print(f"total  : {counts.get('total', 0)}")
    for lvl in (5, 4, 3, 2, 1):
        print(f"  level {lvl}: {counts.get(f'level_{lvl}', 0)}")
    print("\nOutputs:")
    for key, path in result["output_paths"].items():
        print(f"  {key:10s} {path}")


def _cmd_stats(args: argparse.Namespace) -> None:
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"File not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    items: list[dict] = []
    with input_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))

    level_counts: dict[int, int] = {}
    domain_counts: dict[str, int] = {}
    tier1_total = 0
    tier2_total = 0
    other_total = 0
    conf_sum = 0.0
    for e in items:
        lvl = int(e.get("solved_level") or 0)
        level_counts[lvl] = level_counts.get(lvl, 0) + 1
        d = (e.get("domain") or "unknown").strip() or "unknown"
        domain_counts[d] = domain_counts.get(d, 0) + 1
        tier1_total += len(e.get("tier1_hits") or [])
        tier2_total += len(e.get("tier2_hits") or [])
        other_total += len(e.get("other_hits") or [])
        conf_sum += float(e.get("confidence") or 0)

    n = len(items) or 1
    print(f"Total assessments : {len(items)}")
    print(f"Average confidence: {conf_sum / n:.2f}")
    print(f"Tier1 paper hits  : {tier1_total}")
    print(f"Tier2 paper hits  : {tier2_total}")
    print(f"Other paper hits  : {other_total}")
    print("\nLevel distribution:")
    for lvl in (5, 4, 3, 2, 1):
        print(f"  Level {lvl}: {level_counts.get(lvl, 0)}")
    print("\nTop domains:")
    for d, count in sorted(domain_counts.items(), key=lambda x: -x[1])[:15]:
        print(f"  {count:4d}  {d}")


def _cmd_prepare_campaign(args: argparse.Namespace) -> None:
    from .campaign import prepare_agent3_success_input, prepare_pilot_inputs

    target = Path(args.output_dir)
    manifest = prepare_agent3_success_input(args.agent3_assessments, target)
    pilot = prepare_pilot_inputs(target / "clusters.json", target / "pilots", seed=args.seed)
    print(json.dumps({"input": manifest, "pilots": pilot}, ensure_ascii=False, indent=2))


def _cmd_campaign_report(args: argparse.Namespace) -> None:
    from .campaign import (
        build_cost_quality_report,
        compute_safe_n,
        evaluate_canary_gate,
        evaluate_pilot_gate,
    )

    report = build_cost_quality_report(args.run_dir, total_target=args.total_target)
    payload: dict[str, object] = {"cost_quality": report}
    if args.canary:
        payload["canary_gate"] = evaluate_canary_gate(args.run_dir, required_model=args.required_model)
    if args.repeat_run_dir or args.human_review:
        if not args.repeat_run_dir or not args.human_review:
            raise SystemExit("--repeat-run-dir and --human-review must be provided together")
        payload["pilot_gate"] = evaluate_pilot_gate(
            args.run_dir, args.repeat_run_dir, args.human_review, required_model=args.required_model,
        )
    if args.available_budget is not None:
        payload["safe_n"] = compute_safe_n(
            available_budget=args.available_budget,
            p95_item_cost=report["openalex_cost_usd"]["p95"],
        )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if args.canary and not payload["canary_gate"]["passed"]:  # type: ignore[index]
        raise SystemExit(2)
    if "pilot_gate" in payload and not payload["pilot_gate"]["passed"]:  # type: ignore[index]
        raise SystemExit(2)


def _cmd_repair_checkpoint(args: argparse.Namespace) -> None:
    from .campaign import repair_duplicate_checkpoint

    result = repair_duplicate_checkpoint(args.input, args.backup)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def _cmd_stop_ground_truth(args: argparse.Namespace) -> None:
    from .campaign import finalize_stopped_ground_truth

    result = finalize_stopped_ground_truth(args.run_dir, reason=args.reason)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def _cmd_test_ground_truth(args: argparse.Namespace) -> None:
    from ..shared.settings import ApiSettings
    from .ground_truth import GROUND_TRUTH, to_cluster_list
    from .pipeline import run_pipeline

    tmp_dir = Path(tempfile.mkdtemp(prefix="gt_clusters_"))
    clusters_path = tmp_dir / "ranked_clusters.json"
    clusters_path.write_text(
        json.dumps(to_cluster_list(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    settings = ApiSettings.from_env(
        env_file=args.env_file,
        override_env_file=bool(args.env_file),
    )
    output_dir = Path(args.output_dir) if args.output_dir else None
    result = run_pipeline(
        input_clusters=str(clusters_path),
        output_dir=output_dir,
        top_k=args.top_k,
        min_year=args.min_year,
        use_llm=not args.no_llm,
        use_web_search=not args.no_web_search,
        use_deep_search=not args.no_deep_search,
        max_rounds=args.max_rounds,
        candidate_pool=args.candidate_pool,
        fulltext_max_chars=args.fulltext_max_chars,
        resume_run_id=args.resume,
        settings=settings,
        evidence_input=args.evidence_input,
    )

    jsonl_path = result["output_paths"]["jsonl"]
    actual: dict[int, dict] = {}
    with Path(jsonl_path).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            actual[rec["cluster_rank"]] = rec

    exact = 0
    within_1 = 0
    total = len(GROUND_TRUTH)
    rows: list[tuple[int, int, int, str, str]] = []
    for i, gt in enumerate(GROUND_TRUTH, 1):
        rec = actual.get(i)
        if not rec:
            rows.append((i, gt.expected_level, -1, "MISSING", gt.canonical_problem[:60]))
            continue
        pred = int(rec.get("solved_level") or 0)
        diff = abs(pred - gt.expected_level)
        if diff == 0:
            exact += 1
            within_1 += 1
            verdict = "OK"
        elif diff == 1:
            within_1 += 1
            verdict = "+-1"
        else:
            verdict = f"OFF{diff:+d}"
        rows.append((i, gt.expected_level, pred, verdict, gt.canonical_problem[:60]))

    print(f"\nGround-truth regression  (run_id: {result['run_id']})")
    print(f"  Exact match  : {exact}/{total}  ({exact/total*100:.0f}%)")
    print(f"  +-1 tolerance: {within_1}/{total}  ({within_1/total*100:.0f}%)")
    print()
    print(f"{'#':>3}  {'exp':>3}  {'pred':>4}  {'verdict':<7}  problem")
    for i, exp, pred, verdict, prob in rows:
        print(f"{i:>3}  {exp:>3}  {pred:>4}  {verdict:<7}  {prob}")
    print(f"\nFull results: {jsonl_path}")
    high_cases_safe = all(
        pred < 0 or exp < 4 or pred >= 3 for _, exp, pred, _, _ in rows
    )
    severe_diffs = sum(
        pred >= 0 and abs(pred - exp) >= 2 for _, exp, pred, _, _ in rows
    )
    gate = {
        "exact_accuracy": exact / total,
        "within_one_accuracy": within_1 / total,
        "high_cases_safe": high_cases_safe,
        "severe_diff_count": severe_diffs,
        "passed": exact / total >= 0.75 and within_1 / total >= 0.95
                  and high_cases_safe and severe_diffs == 0,
    }
    gate_path = Path(jsonl_path).parent / "ground_truth_gate.json"
    gate_path.write_text(json.dumps(gate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Gate report: {gate_path}  passed={gate['passed']}")
    if not gate["passed"]:
        raise SystemExit(2)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    # Ensure stage heartbeats land somewhere even if the user didn't set the env.
    import os
    os.environ.setdefault("AIPROBLEM_HEARTBEAT_DIR", "runs/logs/heartbeats")
    parser = argparse.ArgumentParser(
        prog="aiproblem_founder solved",
        description="Solved-degree assessor: judge how thoroughly AI has solved Agent1 problems via top-venue papers.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Assess clusters from a ranked_clusters.json file.")
    run_p.add_argument("--input-clusters", required=True,
                       help="Path to Agent1 ranked_clusters.json.")
    run_p.add_argument("--output-dir", default=None,
                       help="Override output directory (default: runs/solved/<run_id>/).")
    run_p.add_argument("--top-k", type=int, default=3,
                       help="Per-cluster max top-venue papers retained (default 3).")
    run_p.add_argument("--min-year", type=int, default=2018,
                       help="Earliest publication year for candidate papers (default 2018).")
    run_p.add_argument("--candidate-pool", type=int, default=20,
                       help="Maximum papers in the batched relevance screen (default 20).")
    run_p.add_argument("--fulltext-max-chars", type=int, default=6000,
                       help="Max characters of full-text excerpt per paper (default 6000).")
    run_p.add_argument("--cluster-limit", type=int, default=None,
                       help="Process only the first N clusters (default: all).")
    run_p.add_argument("--resume", default=None, metavar="RUN_ID",
                       help="Resume an existing run by id (skips clusters already in its "
                            "solved_assessments.jsonl).")
    run_p.add_argument("--parallel-clusters", type=int, default=1,
                       help="Number of clusters to process concurrently (default 1).")
    run_p.add_argument(
        "--evidence-input", default=None,
        help=("Replay immutable evidence_packets.jsonl from a prior run (or its run "
              "directory); every target item must be present and OpenAlex/search are skipped."),
    )
    run_p.add_argument("--no-llm", action="store_true",
                       help="Disable LLM (use rule-based assessment + skip AI-relevance filter).")
    run_p.add_argument("--no-web-search", action="store_true",
                       help="Disable citation-enabled web-search augmentation (OpenAlex only).")
    run_p.add_argument("--no-deep-search", action="store_true",
                       help="Disable agentic multi-round search (fall back to one-shot OpenAlex+web).")
    run_p.add_argument("--max-rounds", type=int, default=2,
                       help="Number of fixed planned queries, capped at 2 (default 2).")
    run_p.set_defaults(func=_cmd_run)
    run_p.add_argument("--env-file", default=None,
                       help="Managed env file; values override inherited environment.")

    prepare_p = sub.add_parser("prepare-campaign",
                               help="Freeze Agent3 successes and create canary/pilot/repeat inputs.")
    prepare_p.add_argument("--agent3-assessments", required=True)
    prepare_p.add_argument("--output-dir", required=True)
    prepare_p.add_argument("--seed", default="solved-pilot-v1")
    prepare_p.set_defaults(func=_cmd_prepare_campaign)

    report_p = sub.add_parser("campaign-report",
                              help="Aggregate cost/quality audit and optionally enforce canary gate.")
    report_p.add_argument("--run-dir", required=True)
    report_p.add_argument("--total-target", type=int, default=8940)
    report_p.add_argument("--required-model", help="Exact expected model for the audit (defaults to environment configuration)")
    report_p.add_argument("--canary", action="store_true")
    report_p.add_argument("--repeat-run-dir", default=None)
    report_p.add_argument("--human-review", default=None)
    report_p.add_argument("--available-budget", type=float, default=None,
                          help="Combined currently available OpenAlex budget for safe_n.")
    report_p.set_defaults(func=_cmd_campaign_report)

    repair_p = sub.add_parser("repair-checkpoint",
                              help="Back up and deduplicate a JSONL checkpoint by item_id.")
    repair_p.add_argument("--input", required=True)
    repair_p.add_argument("--backup", required=True)
    repair_p.set_defaults(func=_cmd_repair_checkpoint)

    stop_gt_p = sub.add_parser("stop-ground-truth",
                               help="Finalize an intentionally stopped partial GT run as failed.")
    stop_gt_p.add_argument("--run-dir", required=True)
    stop_gt_p.add_argument("--reason", required=True)
    stop_gt_p.set_defaults(func=_cmd_stop_ground_truth)

    stats_p = sub.add_parser("stats", help="Print summary statistics for a solved_assessments.jsonl file.")
    stats_p.add_argument("--input", required=True,
                         help="Path to solved_assessments.jsonl.")
    stats_p.set_defaults(func=_cmd_stats)

    gt_p = sub.add_parser("test-ground-truth",
                          help="Run the pipeline on the hand-curated ground-truth set and print accuracy.")
    gt_p.add_argument("--top-k", type=int, default=3)
    gt_p.add_argument("--min-year", type=int, default=2015,
                      help="Earlier default since AlphaGo (2016) etc. predate 2018.")
    gt_p.add_argument("--candidate-pool", type=int, default=20)
    gt_p.add_argument("--fulltext-max-chars", type=int, default=6000)
    gt_p.add_argument("--output-dir", default=None)
    gt_p.add_argument("--resume", default=None, metavar="RUN_ID")
    gt_p.add_argument(
        "--evidence-input", default=None,
        help="Replay the exact frozen evidence from the first GT run.",
    )
    gt_p.add_argument("--no-llm", action="store_true")
    gt_p.add_argument("--no-web-search", action="store_true")
    gt_p.add_argument("--no-deep-search", action="store_true")
    gt_p.add_argument("--max-rounds", type=int, default=2)
    gt_p.add_argument("--env-file", default=None)
    gt_p.set_defaults(func=_cmd_test_ground_truth)

    parsed = parser.parse_args(argv)
    parsed.func(parsed)
