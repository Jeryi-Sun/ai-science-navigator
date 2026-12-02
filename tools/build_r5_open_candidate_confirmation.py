#!/usr/bin/env python3
"""Build the independent confirmation set from candidates that passed the initial screen."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aiproblem_founder.benchmark_agent.r5_open_candidate_confirmation import (
    export_open_candidate_confirmation,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--screen-root",
        type=Path,
        default=Path(
            "runs/benchmark/r5_20260716_v1/dataset_rebuild/"
            "dual_solvedness_sufficiency_v3/open_candidate_screen_v1"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(
            "runs/benchmark/r5_20260716_v1/dataset_rebuild/"
            "dual_solvedness_sufficiency_v3/open_candidate_confirmation_v1"
        ),
    )
    args = parser.parse_args()
    manifest = export_open_candidate_confirmation(
        screen_root=args.screen_root,
        output_root=args.output_root,
    )
    print(
        f"screen={manifest['screen_item_count']} "
        f"confirmation={manifest['confirmation_item_count']} "
        f"rate={manifest['screen_positive_rate']:.4f}"
    )


if __name__ == "__main__":
    main()
