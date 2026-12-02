#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from micropiled_raft_ai.data import build_canonical_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the source-audited micropiled-raft canonical dataset."
    )
    parser.add_argument("--scirep-docx", type=Path, required=True)
    parser.add_argument("--geosciences-pdf", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = build_canonical_dataset(
        scirep_docx=args.scirep_docx,
        geosciences_pdf=args.geosciences_pdf,
        output_root=args.output_root,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

