#!/usr/bin/env python3
"""Prepare or finalize strict model-proxy review for retrospective R5 labels."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aiproblem_founder.benchmark_agent.r5_retrospective_model_proxy import (  # noqa: E402
    finalize_retrospective_model_proxy_adjudication,
    prepare_retrospective_model_proxy_adjudication,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "finalize"))
    parser.add_argument("--annotation-dir", type=Path, required=True)
    parser.add_argument("--adjudication-dir", type=Path, required=True)
    parser.add_argument("--adjudicator", type=Path)
    parser.add_argument("--adjudicator-manifest", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        result = prepare_retrospective_model_proxy_adjudication(
            source_path=args.annotation_dir / "source_snapshot.jsonl",
            reviewer_a_path=args.annotation_dir / "reviewer_a.jsonl",
            reviewer_b_path=args.annotation_dir / "reviewer_b.jsonl",
            reviewer_a_manifest_path=args.annotation_dir / "reviewer_a.run_manifest.json",
            reviewer_b_manifest_path=args.annotation_dir / "reviewer_b.run_manifest.json",
            output_dir=args.adjudication_dir,
        )
    else:
        if args.adjudicator is None or args.adjudicator_manifest is None or args.output is None:
            parser.error("finalize requires --adjudicator, --adjudicator-manifest, and --output")
        result = finalize_retrospective_model_proxy_adjudication(
            adjudication_dir=args.adjudication_dir,
            adjudicator_path=args.adjudicator,
            adjudicator_manifest_path=args.adjudicator_manifest,
            key_path=args.annotation_dir / "annotation_key.hidden.jsonl",
            output_path=args.output,
        )
    print(result)


if __name__ == "__main__":
    main()
