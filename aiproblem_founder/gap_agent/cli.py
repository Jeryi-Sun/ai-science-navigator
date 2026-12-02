"""CLI for Research-Mode Routing + AI-Readiness Gap Mapping."""
from __future__ import annotations

import argparse
import json

from .managed import ManagedGapOptions, run_managed_gap
from .preparation import PrepareInputsOptions, prepare_inputs


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aiproblem_founder gap",
        description=(
            "Join frozen Agent3 and Solved artifacts, route every question, and publish "
            "the complete research-routes report plus the enabling-gap projection."
        ),
    )
    parser.add_argument("--agent3", default=None, help="Agent3 ranked.jsonl, complete manifest, or complete run dir")
    parser.add_argument("--solved", default=None, help="Solved assessments JSONL, complete manifest, or complete run dir")
    parser.add_argument(
        "--legacy-scan-all",
        action="store_true",
        help="Explicitly scan all historical runs under --agent3/--solved; deprecated and less reproducible",
    )
    parser.add_argument("--env-file", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--concurrency", type=int, default=1, choices=range(1, 5))
    parser.add_argument(
        "--collect-all-failures",
        action="store_true",
        help=(
            "Attempt every pending item before failing the run; intended for bounded smoke "
            "sets so --resume retries only failed IDs. Full runs remain fail-fast by default."
        ),
    )
    parser.add_argument("--run-dir", default=None, help="Managed run directory override")
    parser.add_argument("--output-dir", default=None, help="Backward-compatible alias for --run-dir")
    parser.add_argument(
        "--routes-app-json",
        default=None,
        help="Also publish the read-only routes payload here (e.g. observatory_app/static/research_routes.json)",
    )
    parser.add_argument("--gap-app-json", default=None, help="Also publish the read-only enabling-gap payload here")
    parser.add_argument("--app-json", default=None, help="Deprecated alias for --gap-app-json")
    parser.add_argument(
        "--extra-artifact-format",
        action="append",
        choices=["csv", "md"],
        default=[],
        help=(
            "Also publish the selected presentation format; repeat for both. "
            "Canonical JSONL and JSON are always produced."
        ),
    )
    parser.add_argument("--format", choices=["text", "json"], default="text")
    return parser


def _prepare_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aiproblem_founder gap prepare-inputs",
        description=(
            "Flatten and reconcile explicit Agent3 assessment sources with one authoritative "
            "Solved merge, then atomically publish frozen full and smoke input manifests."
        ),
    )
    parser.add_argument(
        "--agent3-assessments",
        action="append",
        required=True,
        help="Explicit Agent3 assessments.jsonl; repeat once per source batch in recovery order",
    )
    parser.add_argument(
        "--agent3-sha256",
        action="append",
        required=True,
        help="Expected SHA256 for the corresponding --agent3-assessments source",
    )
    parser.add_argument("--solved-manifest", required=True)
    parser.add_argument("--solved-sha256", default=None)
    parser.add_argument("--agent3-reference-ranked", default=None)
    parser.add_argument("--agent3-reference-sha256", default=None)
    parser.add_argument("--expectations-json", default=None)
    parser.add_argument("--expected-count", type=int, required=True)
    parser.add_argument("--smoke-size", type=int, default=32)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--format", choices=["text", "json"], default="text")
    return parser


def _prepare_main(argv: list[str]) -> None:
    args = _prepare_parser().parse_args(argv)
    result = prepare_inputs(PrepareInputsOptions(
        agent3_assessments=tuple(args.agent3_assessments),
        agent3_sha256=tuple(args.agent3_sha256),
        solved_manifest=args.solved_manifest,
        solved_sha256=args.solved_sha256,
        expectations_json=args.expectations_json,
        agent3_reference_ranked=args.agent3_reference_ranked,
        agent3_reference_sha256=args.agent3_reference_sha256,
        expected_count=args.expected_count,
        smoke_size=args.smoke_size,
        output_dir=args.output_dir,
    ))
    if args.format == "json":
        print(json.dumps(result.__dict__, ensure_ascii=False, indent=2))
        return
    print(
        f"Gap frozen input bundle: {result.status}; records={result.record_count}, "
        f"smoke={result.smoke_count}, output_dir={result.output_dir}"
    )


def main(argv: list[str] | None = None) -> None:
    if argv and argv[0] == "prepare-inputs":
        _prepare_main(argv[1:])
        return
    args = _parser().parse_args(argv)
    if args.output_dir and args.run_dir and args.output_dir != args.run_dir:
        raise SystemExit("--output-dir and --run-dir disagree")
    if args.app_json and args.gap_app_json and args.app_json != args.gap_app_json:
        raise SystemExit("--app-json and --gap-app-json disagree")
    if args.legacy_scan_all:
        agent3_input = args.agent3 or "runs/agent3"
        solved_input = args.solved or "runs/solved"
    else:
        if not args.agent3 or not args.solved:
            raise SystemExit("--agent3 and --solved are required unless --legacy-scan-all is explicit")
        agent3_input = args.agent3
        solved_input = args.solved

    result = run_managed_gap(
        agent3_input=agent3_input,
        solved_input=solved_input,
        options=ManagedGapOptions(
            env_file=args.env_file,
            run_id=args.run_id,
            resume=args.resume,
            concurrency=args.concurrency,
            collect_all_failures=args.collect_all_failures,
            run_dir=args.run_dir or args.output_dir,
            legacy_scan_all=args.legacy_scan_all,
            routes_app_json=args.routes_app_json,
            gap_app_json=args.gap_app_json or args.app_json,
            extra_artifact_formats=tuple(dict.fromkeys(args.extra_artifact_format)),
        ),
    )
    if args.format == "json":
        print(json.dumps(result.__dict__, ensure_ascii=False, indent=2))
        return
    print(
        f"Gap routing run {result.run_id}: {result.status}; routes={result.routes}, "
        f"enabling_gaps={result.enabling_gaps}, llm_calls={result.llm_calls}, "
        f"llm_retries={result.llm_retry_calls}, "
        f"reported_tokens={result.llm_reported_total_tokens} "
        f"(prompt={result.llm_reported_prompt_tokens}, "
        f"completion={result.llm_reported_completion_tokens}), "
        f"usage_complete={str(result.llm_usage_complete).lower()}, run_dir={result.run_dir}"
    )
    for name, path in result.artifacts.items():
        print(f"  {name:18s} -> {path}")


if __name__ == "__main__":
    main()
