from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from common import load_observations


def assign_balanced_groups(observations: pd.DataFrame, folds: int, seed: int) -> dict[str, int]:
    counts = observations.groupby("River_Name").size().rename("rows").reset_index()
    rng = np.random.default_rng(seed)
    counts["tie_break"] = rng.random(len(counts))
    counts = counts.sort_values(["rows", "tie_break"], ascending=[False, True])
    fold_rows = [0] * folds
    fold_sites = [0] * folds
    assignment: dict[str, int] = {}
    for row in counts.itertuples(index=False):
        fold = min(range(folds), key=lambda index: (fold_rows[index], fold_sites[index], index))
        assignment[str(row.River_Name)] = fold
        fold_rows[fold] += int(row.rows)
        fold_sites[fold] += 1
    return assignment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260716)
    args = parser.parse_args()
    if args.folds < 2:
        raise ValueError("At least two folds are required.")

    observations = load_observations(args.workbook)
    assignment = assign_balanced_groups(observations, args.folds, args.seed)
    manifest_rows = observations[["Sample Number", "River_Name"]].copy()
    manifest_rows["outer_fold"] = manifest_rows["River_Name"].map(assignment)
    if manifest_rows["outer_fold"].isna().any():
        raise RuntimeError("At least one site was not assigned to an outer fold.")
    manifest_rows["outer_fold"] = manifest_rows["outer_fold"].astype(int)

    for fold in range(args.folds):
        train_sites = set(manifest_rows.loc[manifest_rows["outer_fold"] != fold, "River_Name"])
        test_sites = set(manifest_rows.loc[manifest_rows["outer_fold"] == fold, "River_Name"])
        if train_sites & test_sites:
            raise RuntimeError(f"Site leakage in fold {fold}.")

    csv_bytes = manifest_rows.to_csv(index=False).encode("utf-8")
    csv_path = args.output.with_suffix(".csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.write_bytes(csv_bytes)
    summary = (
        manifest_rows.groupby("outer_fold")
        .agg(rows=("Sample Number", "size"), sites=("River_Name", "nunique"))
        .reset_index()
        .to_dict(orient="records")
    )
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "five-fold deterministic greedy row-balanced leave-sites-out cross-validation",
        "seed": args.seed,
        "fold_count": args.folds,
        "group_unit": "River_Name",
        "sample_unit": "unique observational Sample Number",
        "rows": int(len(manifest_rows)),
        "sites": int(manifest_rows["River_Name"].nunique()),
        "fold_summary": summary,
        "csv_path": str(csv_path.resolve()),
        "csv_sha256": hashlib.sha256(csv_bytes).hexdigest(),
        "candidate_method_started": False,
    }
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

