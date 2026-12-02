"""CLI for the experimental General Solution fact-check branch."""
from __future__ import annotations

import argparse
import json

from .audit import AuditOptions, run_audit
from .pipeline import RunOptions, run_general_solution


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aiproblem_founder general-solution",
        description=(
            "Independently assess how far any scientific method has solved each named problem."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Run fresh method-agnostic retrieval and assessment.")
    run.add_argument("--input", required=True, help="Four-field JSONL or filtered clusters JSON.")
    run.add_argument("--run-id", required=True)
    run.add_argument("--env-file", default=None)
    run.add_argument("--output-root", default="runs/general_solution")
    run.add_argument("--expected-count", type=int, default=None)
    run.add_argument("--retrieval-cutoff", default=None, help="Inclusive YYYY-MM-DD cutoff.")
    run.add_argument("--concurrency", type=int, choices=range(1, 5), default=1)
    run.add_argument("--resume", action="store_true")
    run.add_argument(
        "--allow-llm-endpoint-change", action="store_true",
        help=(
            "Explicitly permit only an LLM endpoint change on resume; preserve the original "
            "contract and record the actual endpoint in execution history."
        ),
    )
    run.add_argument(
        "--auto-recover", action="store_true",
        help="Hold the run lock and wait for quota or explicitly retry-safe service outages to recover.",
    )
    run.add_argument(
        "--recovery-interval-seconds", type=int, default=3600,
        help="Interval between service checks and extra failed-item rounds (default: 3600).",
    )
    run.add_argument(
        "--failed-item-retry-rounds", type=int, default=0,
        help="Extra rounds after the main queue; budget persists across resume (default: 0).",
    )
    run.add_argument(
        "--continue-on-item-error",
        action="store_true",
        help=(
            "Record exhausted item failures and continue other items; unresolved failures "
            "keep the run incomplete with a nonzero final exit. Run-level errors stop unless "
            "explicitly retry-safe and --auto-recover is enabled."
        ),
    )
    run.add_argument(
        "--allow-abstract-on-fulltext-failure",
        action="store_true",
        help=(
            "Explicitly use an available abstract after all current PDF locations "
            "fail transport retries; preserve the failure in the raw trace."
        ),
    )
    run.add_argument("--format", choices=("text", "json"), default="text")
    run.add_argument(
        "--recover-web-evidence", action="store_true",
        help=("Explicitly recover missing abstracts from identity-matched Crossref, Europe PMC, "
              "and publisher pages. Requires abstract degradation permission and a new run contract."),
    )

    audit = sub.add_parser("audit", help="Read-only item_id join and review flags.")
    audit.add_argument("--general-run", required=True)
    audit.add_argument("--agent3", required=True)
    audit.add_argument("--ai-solved", required=True)
    audit.add_argument("--output-dir", required=True)
    audit.add_argument("--format", choices=("text", "json"), default="text")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    if args.command == "audit":
        result = run_audit(AuditOptions(
            general_run=args.general_run,
            agent3=args.agent3,
            ai_solved=args.ai_solved,
            output_dir=args.output_dir,
        ))
    else:
        result = run_general_solution(RunOptions(
            input_path=args.input,
            run_id=args.run_id,
            output_root=args.output_root,
            env_file=args.env_file,
            expected_count=args.expected_count,
            retrieval_cutoff=args.retrieval_cutoff,
            concurrency=args.concurrency,
            resume=args.resume,
            allow_llm_endpoint_change=args.allow_llm_endpoint_change,
            auto_recover=args.auto_recover,
            recovery_interval_seconds=args.recovery_interval_seconds,
            failed_item_retry_rounds=args.failed_item_retry_rounds,
            continue_on_item_error=args.continue_on_item_error,
            allow_abstract_on_fulltext_failure=(
                args.allow_abstract_on_fulltext_failure
            ),
            recover_web_evidence=args.recover_web_evidence,
        ))
    if args.format == "json":
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(" ".join(f"{key}={value}" for key, value in result.items()))
    if args.command == "run" and result["status"] != "complete":
        raise SystemExit(1)
