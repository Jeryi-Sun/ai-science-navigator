#!/usr/bin/env python3
"""Create a hashed development-only table from the shared source workbook."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


INPUT_COLUMNS = ["Width_m", "Slope", "Q_m3_s", "D16_m", "D50_m", "D84_m", "D90_m"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workbook", required=True, type=Path)
    parser.add_argument("--fold-manifest", required=True, type=Path)
    parser.add_argument("--output-csv", required=True, type=Path)
    parser.add_argument("--output-manifest", required=True, type=Path)
    args = parser.parse_args()

    frame = pd.read_excel(args.workbook, sheet_name="Observational Data", usecols="A:K")
    frame = frame.rename(columns={frame.columns[0]: "Sample Number"})
    expected = [
        "Sample Number",
        "ID",
        "River_Name",
        *INPUT_COLUMNS,
        "qb_Measured_g_s_m",
    ]
    if list(frame.columns) != expected:
        raise ValueError(f"unexpected workbook schema: {list(frame.columns)}")
    frame["Sample Number"] = frame["Sample Number"].astype(int)
    manifest = pd.read_csv(args.fold_manifest)
    development_manifest = manifest.loc[manifest["partition"] == "development"].copy()
    final_manifest = manifest.loc[manifest["partition"] == "final"].copy()
    development = frame.merge(
        development_manifest,
        on=["Sample Number", "River_Name"],
        validate="one_to_one",
    ).sort_values("Sample Number")
    if len(development) != 6307 or development["River_Name"].nunique() != 107:
        raise ValueError("development population mismatch")
    if len(final_manifest) != 1810 or final_manifest["River_Name"].nunique() != 27:
        raise ValueError("final manifest metadata mismatch")
    numeric = INPUT_COLUMNS + ["qb_Measured_g_s_m"]
    if not np.isfinite(development[numeric].to_numpy(float)).all():
        raise ValueError("non-finite development data")
    if (development[numeric] <= 0).any().any():
        raise ValueError("nonpositive development data")

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    development.to_csv(args.output_csv, index=False)
    audit = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "workbook_sha256": sha256(args.workbook),
        "fold_manifest_sha256": sha256(args.fold_manifest),
        "development_csv_sha256": sha256(args.output_csv),
        "development_rows": 6307,
        "development_sites": 107,
        "final_manifest_rows": 1810,
        "final_manifest_sites": 27,
        "final_target_rows_serialized": 0,
        "final_target_values_used_for_fit_selection_diagnostics_or_scoring": False,
        "source_sheet_loaded_before_partition_filter": True,
        "strict_byte_level_final_unopened_claim_allowed": False,
        "allowed_provenance_claim": "final targets were never used for fitting, selection, diagnostics, or scoring; future development runs consume only this derived table",
    }
    args.output_manifest.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
