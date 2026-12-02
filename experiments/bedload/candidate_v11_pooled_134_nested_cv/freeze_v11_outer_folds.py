#!/usr/bin/env python3
"""Freeze target-free pooled 134-site outer folds."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from run_v11_pooled_nested_cv import build_pooled_outer_manifest


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-fold-manifest", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if sha256(args.source_fold_manifest) != config["source_fold_manifest_sha256"]:
        raise ValueError("source fold manifest hash mismatch")
    source = pd.read_csv(args.source_fold_manifest)
    pooled, summary = build_pooled_outer_manifest(
        source,
        n_splits=int(config["outer_splits"]),
        seed=int(config["assignment_seed"]),
    )
    if len(pooled) != int(config["expected_rows"]):
        raise ValueError("pooled row count mismatch")
    if pooled["River_Name"].nunique() != int(config["expected_sites"]):
        raise ValueError("pooled site count mismatch")
    if summary["source_partition_sites"] != config["expected_source_partition_sites"]:
        raise ValueError("source partition site count mismatch")
    manifest_path = args.output_dir / "pooled_outer_fold_manifest.csv"
    pooled.to_csv(manifest_path, index=False)
    write_json(
        args.output_dir / "pooled_outer_fold_summary.json",
        {
            **summary,
            "fold_freeze_id": config["fold_freeze_id"],
            "source_fold_manifest_sha256": sha256(args.source_fold_manifest),
            "fold_freeze_config_sha256": sha256(args.config),
            "fold_freeze_code_sha256": sha256(Path(__file__)),
            "pooled_outer_fold_manifest_sha256": sha256(manifest_path),
        },
    )
    print((args.output_dir / "pooled_outer_fold_summary.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

