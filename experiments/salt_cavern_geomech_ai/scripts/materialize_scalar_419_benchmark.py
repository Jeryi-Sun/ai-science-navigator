#!/usr/bin/env python3
"""Materialize and audit the public 419-case salt-cavern scalar benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "experiments" / "salt_cavern_geomech_ai" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from salt_cavern_geomech_ai.scalar_419_benchmark import materialize_scalar_419_benchmark


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-docx", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    metrics = materialize_scalar_419_benchmark(source_docx=args.source_docx, out_dir=args.out)
    print(json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

