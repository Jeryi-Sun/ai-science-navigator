#!/usr/bin/env python3
"""Prepare, import, and analyze the RQ5.5 prompt-ablation smoke experiment."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aiproblem_founder.benchmark_agent.r5_prompt_ablation import (  # noqa: E402
    JUDGES,
    PLANNING_MODELS,
    analyze_prompt_smoke,
    import_generation_smoke,
    import_score_smoke,
    prepare_generation_smoke,
    prepare_score_smoke,
)


def _paths(values: list[str], expected: tuple[str, ...]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        key, separator, path = value.partition("=")
        if not separator or key not in expected or key in result or not path:
            raise ValueError(f"invalid named path: {value!r}")
        result[key] = Path(path)
    if set(result) != set(expected):
        raise ValueError(f"named paths must cover: {', '.join(expected)}")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    prepare = sub.add_parser("prepare-generations")
    prepare.add_argument("--dataset", type=Path, required=True)
    prepare.add_argument("--output-dir", type=Path, required=True)

    import_generations = sub.add_parser("import-generations")
    import_generations.add_argument("--packets-dir", type=Path, required=True)
    import_generations.add_argument("--model-output", action="append", default=[])
    import_generations.add_argument("--output-dir", type=Path, required=True)

    prepare_scores = sub.add_parser("prepare-scores")
    prepare_scores.add_argument("--public-input", type=Path, required=True)
    prepare_scores.add_argument("--generations", type=Path, required=True)
    prepare_scores.add_argument("--output-dir", type=Path, required=True)

    import_scores = sub.add_parser("import-scores")
    import_scores.add_argument("--packets-dir", type=Path, required=True)
    import_scores.add_argument("--hidden-key", type=Path, required=True)
    import_scores.add_argument("--judge-output", action="append", default=[])
    import_scores.add_argument("--output-dir", type=Path, required=True)

    stats = sub.add_parser("stats")
    stats.add_argument("--scores", type=Path, required=True)
    stats.add_argument("--generations", type=Path, required=True)
    stats.add_argument("--output-dir", type=Path, required=True)

    args = parser.parse_args(argv)
    try:
        if args.command == "prepare-generations":
            result = prepare_generation_smoke(
                dataset_path=args.dataset, output_dir=args.output_dir
            )
        elif args.command == "import-generations":
            result = import_generation_smoke(
                packets_dir=args.packets_dir,
                output_paths=_paths(args.model_output, PLANNING_MODELS),
                output_dir=args.output_dir,
            )
        elif args.command == "prepare-scores":
            result = prepare_score_smoke(
                public_input_path=args.public_input,
                generations_path=args.generations,
                output_dir=args.output_dir,
            )
        elif args.command == "import-scores":
            result = import_score_smoke(
                packets_dir=args.packets_dir,
                hidden_key_path=args.hidden_key,
                judge_output_paths=_paths(args.judge_output, JUDGES),
                output_dir=args.output_dir,
            )
        else:
            result = analyze_prompt_smoke(
                scores_path=args.scores,
                generations_path=args.generations,
                output_dir=args.output_dir,
            )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({key: str(value) for key, value in result.items()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
