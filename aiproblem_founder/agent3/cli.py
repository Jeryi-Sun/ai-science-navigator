"""CLI entry-point for Agent 3 (Scoring & Ranking)."""
from __future__ import annotations

import argparse
import json

from .managed import ManagedScoringOptions, run_managed_pipeline
from .pipeline import ScoringOptions, _total_score, run_pipeline


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent3", description="Agent 3 – Scoring & Ranking")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--input-jsonl",
        help="Path to Agent 2 output JSONL (evidence dossiers)",
    )
    inputs.add_argument(
        "--input-manifest",
        help="Prepared multi-source Agent3 canonical input manifest",
    )
    parser.add_argument("--env-file", type=str, default=None)
    parser.add_argument("--output-csv", type=str, default=None, help="Write ranked review queue as CSV")
    parser.add_argument("--output-jsonl", type=str, default=None, help="Write ranked review queue as JSONL")
    parser.add_argument("--cards-dir", type=str, default=None, help="Directory to write Research Question Card JSON files")
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Explicitly allow failed dossiers to be skipped instead of failing the batch",
    )
    parser.add_argument("--run-id", default=None, help="Stable managed-run identifier")
    parser.add_argument(
        "--resume", action="store_true", help="Resume the managed run with --run-id"
    )
    parser.add_argument(
        "--concurrency", type=int, default=None, help="Managed scoring workers (1-4)"
    )
    parser.add_argument(
        "--no-cards", action="store_true", help="Do not generate Research Question Cards"
    )
    parser.add_argument("--run-dir", default=None, help="Managed run directory override")
    parser.add_argument("--format", choices=["text", "json"], default="text")
    return parser


def _render_text(ranked_triples: list, cards: list) -> str:
    lines: list[str] = []
    lines.append(f"Ranked problems: {len(ranked_triples)}")
    lines.append(f"Research Question Cards generated: {len(cards)}")
    lines.append("")
    lines.append("Top 10 problems:")
    for rank, dossier, judge in ranked_triples[:10]:
        total = _total_score(judge)
        lines.append(
            f"  {rank:2d}. [{judge.overall_class}] {dossier.problem_name} ({dossier.domain}) "
            f"score={total} conf={judge.confidence:.2f}"
        )
        lines.append(f"       {judge.reasoning[:100]}")
    if cards:
        lines.append("")
        lines.append("Research Question Cards (A/B class):")
        for card in cards:
            lines.append(f"  [{card.overall_class}] #{card.rank} {card.scientific_question[:90]}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    managed_mode = bool(
        args.input_manifest
        or args.run_id
        or args.resume
        or args.concurrency is not None
        or args.no_cards
        or args.run_dir
    )
    if managed_mode:
        if args.allow_partial:
            raise SystemExit("--allow-partial is incompatible with fail-closed managed runs")
        if args.cards_dir:
            raise SystemExit("managed runs use <run-dir>/cards; omit --cards-dir")
        result = run_managed_pipeline(
            input_manifest=args.input_manifest,
            input_jsonl=args.input_jsonl,
            options=ManagedScoringOptions(
                env_file=args.env_file,
                run_id=args.run_id,
                resume=args.resume,
                concurrency=args.concurrency or 4,
                no_cards=args.no_cards,
                run_dir=args.run_dir,
                output_csv=args.output_csv,
                output_jsonl=args.output_jsonl,
            ),
        )
        if args.format == "json":
            print(json.dumps(result.__dict__, indent=2, ensure_ascii=False))
        else:
            print(
                f"Agent3 run {result.run_id}: {result.status}; "
                f"completed={result.completed}, failed={result.failed}, "
                f"ranked_jsonl={result.ranked_jsonl}"
            )
        return

    opts = ScoringOptions(
        env_file=args.env_file,
        output_csv=args.output_csv,
        output_jsonl=args.output_jsonl,
        cards_dir=args.cards_dir,
        allow_partial=args.allow_partial,
    )
    ranked_triples, cards = run_pipeline(input_jsonl=args.input_jsonl, options=opts)

    if args.format == "json":
        payload = {
            "ranked_problems": [
                {
                    "rank": rank,
                    "problem_name": d.problem_name,
                    "domain": d.domain,
                    "overall_class": j.overall_class,
                    "total_score": _total_score(j),
                    "confidence": j.confidence,
                    "reasoning": j.reasoning,
                }
                for rank, d, j in ranked_triples
            ],
            "cards": [c.to_dict() for c in cards],
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(_render_text(ranked_triples, cards))


if __name__ == "__main__":
    main()
