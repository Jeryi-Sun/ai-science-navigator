"""CLI for lossless multi-source Agent2 input preparation."""
from __future__ import annotations

import argparse
import json

from .multisource import prepare_manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prepare canonical Agent3 multi-source input")
    parser.add_argument("--source-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    result = prepare_manifest(args.source_manifest, args.output_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
