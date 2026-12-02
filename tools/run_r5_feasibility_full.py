#!/usr/bin/env python3
"""Run the pooled full RQ5.5 prompt-v2 and feasibility-v3 workflow."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aiproblem_founder.benchmark_agent.r5_evidence_feasibility_v3 import JUDGES  # noqa: E402
from aiproblem_founder.benchmark_agent.r5_feasibility_full import (  # noqa: E402
    ADJUDICATOR,
    FULL_ITEM_COUNT,
    PLANNING_MODELS,
    analyze_adjudicated_feasibility,
    freeze_unified_dataset,
    import_adjudication_outputs,
    import_full_feasibility_outputs,
    import_full_generations,
    prepare_disagreement_adjudication_packets,
    prepare_full_feasibility_packets,
    prepare_full_generation_packets,
)


def _named_paths(values: list[str], expected: tuple[str, ...]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        name, separator, path = value.partition("=")
        if not separator or name not in expected or name in result or not path:
            raise ValueError(f"invalid named path: {value!r}")
        result[name] = Path(path)
    if set(result) != set(expected):
        raise ValueError(f"named paths must cover: {', '.join(expected)}")
    return result


def _models(args: argparse.Namespace) -> tuple[str, ...]:
    return tuple(args.model or PLANNING_MODELS)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    freeze = sub.add_parser("freeze")
    freeze.add_argument("--current-public", type=Path, required=True)
    freeze.add_argument("--current-selection", type=Path, required=True)
    freeze.add_argument("--replication-public", type=Path, required=True)
    freeze.add_argument("--output-dir", type=Path, required=True)

    prepare_generation = sub.add_parser("prepare-generations")
    prepare_generation.add_argument("--dataset", type=Path, required=True)
    prepare_generation.add_argument("--output-dir", type=Path, required=True)
    prepare_generation.add_argument("--model", action="append")
    prepare_generation.add_argument("--expected-item-count", type=int, default=FULL_ITEM_COUNT)

    import_generation = sub.add_parser("import-generations")
    import_generation.add_argument("--packets-dir", type=Path, required=True)
    import_generation.add_argument("--model-output", action="append", required=True)
    import_generation.add_argument("--output-dir", type=Path, required=True)
    import_generation.add_argument("--model", action="append")
    import_generation.add_argument("--expected-item-count", type=int, default=FULL_ITEM_COUNT)

    prepare_scores = sub.add_parser("prepare-scores")
    prepare_scores.add_argument("--public-input", type=Path, required=True)
    prepare_scores.add_argument("--generations", type=Path, required=True)
    prepare_scores.add_argument("--output-dir", type=Path, required=True)
    prepare_scores.add_argument("--model", action="append")
    prepare_scores.add_argument("--expected-item-count", type=int, default=FULL_ITEM_COUNT)

    import_scores = sub.add_parser("import-scores")
    import_scores.add_argument("--packets-dir", type=Path, required=True)
    import_scores.add_argument("--hidden-key", type=Path, required=True)
    import_scores.add_argument("--judge-output", action="append", required=True)
    import_scores.add_argument("--output-dir", type=Path, required=True)

    prepare_adjudication = sub.add_parser("prepare-adjudication")
    prepare_adjudication.add_argument("--public-input", type=Path, required=True)
    prepare_adjudication.add_argument("--generations", type=Path, required=True)
    prepare_adjudication.add_argument("--scores", type=Path, required=True)
    prepare_adjudication.add_argument("--output-dir", type=Path, required=True)
    prepare_adjudication.add_argument("--adjudicator", default=ADJUDICATOR)

    import_adjudication = sub.add_parser("import-adjudication")
    import_adjudication.add_argument("--packets", type=Path, required=True)
    import_adjudication.add_argument("--hidden-key", type=Path, required=True)
    import_adjudication.add_argument("--output", type=Path, required=True)
    import_adjudication.add_argument("--output-dir", type=Path, required=True)
    import_adjudication.add_argument("--adjudicator", default=ADJUDICATOR)

    stats = sub.add_parser("stats")
    stats.add_argument("--scores", type=Path, required=True)
    stats.add_argument("--adjudication-scores", type=Path, required=True)
    stats.add_argument("--output-dir", type=Path, required=True)
    stats.add_argument("--model", action="append")
    stats.add_argument("--expected-item-count", type=int, default=FULL_ITEM_COUNT)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "freeze":
            result = freeze_unified_dataset(
                current_public_path=args.current_public,
                current_selection_path=args.current_selection,
                replication_public_path=args.replication_public,
                output_dir=args.output_dir,
            )
        elif args.command == "prepare-generations":
            result = prepare_full_generation_packets(
                dataset_path=args.dataset,
                output_dir=args.output_dir,
                models=_models(args),
                expected_item_count=args.expected_item_count,
            )
        elif args.command == "import-generations":
            models = _models(args)
            result = import_full_generations(
                packets_dir=args.packets_dir,
                output_paths=_named_paths(args.model_output, models),
                output_dir=args.output_dir,
                models=models,
                expected_item_count=args.expected_item_count,
            )
        elif args.command == "prepare-scores":
            result = prepare_full_feasibility_packets(
                public_input_path=args.public_input,
                generations_path=args.generations,
                output_dir=args.output_dir,
                models=_models(args),
                expected_item_count=args.expected_item_count,
            )
        elif args.command == "import-scores":
            result = import_full_feasibility_outputs(
                packets_dir=args.packets_dir,
                hidden_key_path=args.hidden_key,
                judge_output_paths=_named_paths(args.judge_output, JUDGES),
                output_dir=args.output_dir,
            )
        elif args.command == "prepare-adjudication":
            result = prepare_disagreement_adjudication_packets(
                public_input_path=args.public_input,
                generations_path=args.generations,
                scores_path=args.scores,
                output_dir=args.output_dir,
                adjudicator=args.adjudicator,
            )
        elif args.command == "import-adjudication":
            result = import_adjudication_outputs(
                packets_path=args.packets,
                hidden_key_path=args.hidden_key,
                output_path=args.output,
                output_dir=args.output_dir,
                adjudicator=args.adjudicator,
            )
        else:
            result = analyze_adjudicated_feasibility(
                scores_path=args.scores,
                adjudication_scores_path=args.adjudication_scores,
                output_dir=args.output_dir,
                models=_models(args),
                expected_item_count=args.expected_item_count,
            )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({key: str(value) for key, value in result.items()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
