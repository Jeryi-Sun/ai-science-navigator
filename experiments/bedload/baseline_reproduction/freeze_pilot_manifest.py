from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from common import load_observations


def balanced_fold_assignment(site_rows: pd.DataFrame, folds: int, seed: int) -> dict[str, int]:
    frame = site_rows.copy()
    frame["tie_break"] = frame["River_Name"].map(
        lambda site: hashlib.sha256(f"{seed}:fold:{site}".encode()).hexdigest()
    )
    frame = frame.sort_values(["rows", "tie_break"], ascending=[False, True])
    fold_rows = [0] * folds
    fold_sites = [0] * folds
    result: dict[str, int] = {}
    for row in frame.itertuples(index=False):
        fold = min(range(folds), key=lambda index: (fold_rows[index], fold_sites[index], index))
        result[str(row.River_Name)] = fold
        fold_rows[fold] += int(row.rows)
        fold_sites[fold] += 1
    return result


def select_final_sites(site_meta: pd.DataFrame, final_count: int, seed: int) -> tuple[set[str], pd.DataFrame]:
    frame = site_meta.copy()
    frame["sample_count_bin"] = pd.qcut(
        frame["rows"].rank(method="first"), q=4, labels=False
    ).astype(int)
    frame["slope_bin"] = pd.qcut(
        frame["median_slope"].rank(method="first"), q=3, labels=False
    ).astype(int)
    frame["stratum"] = frame["sample_count_bin"].astype(str) + "_" + frame["slope_bin"].astype(str)
    stratum_sizes = frame.groupby("stratum").size().rename("size").reset_index()
    stratum_sizes["ideal"] = stratum_sizes["size"] * final_count / len(frame)
    stratum_sizes["quota"] = np.floor(stratum_sizes["ideal"]).astype(int)
    remaining = final_count - int(stratum_sizes["quota"].sum())
    stratum_sizes["remainder"] = stratum_sizes["ideal"] - stratum_sizes["quota"]
    stratum_sizes["tie_break"] = stratum_sizes["stratum"].map(
        lambda value: hashlib.sha256(f"{seed}:quota:{value}".encode()).hexdigest()
    )
    order = stratum_sizes.sort_values(["remainder", "tie_break"], ascending=[False, True]).index
    for index in order[:remaining]:
        stratum_sizes.loc[index, "quota"] += 1
    quota = dict(zip(stratum_sizes["stratum"], stratum_sizes["quota"]))

    chosen: set[str] = set()
    selection_rows = []
    for stratum, group in frame.groupby("stratum", sort=True):
        count = int(quota[stratum])
        group = group.copy()
        group["tie_break"] = group["River_Name"].map(
            lambda site: hashlib.sha256(f"{seed}:site:{site}".encode()).hexdigest()
        )
        group = group.sort_values(["median_d50", "tie_break"]).reset_index(drop=True)
        if count:
            positions = np.floor((np.arange(count) + 0.5) * len(group) / count).astype(int)
            positions = np.clip(positions, 0, len(group) - 1)
            if len(set(positions)) != count:
                raise RuntimeError(f"Non-unique deterministic positions in stratum {stratum}.")
            selected = group.iloc[positions]
            chosen.update(selected["River_Name"].astype(str))
        for row in group.itertuples(index=False):
            selection_rows.append(
                {
                    "River_Name": row.River_Name,
                    "rows": int(row.rows),
                    "median_slope": float(row.median_slope),
                    "median_d50": float(row.median_d50),
                    "sample_count_bin": int(row.sample_count_bin),
                    "slope_bin": int(row.slope_bin),
                    "stratum": row.stratum,
                    "partition": "final" if row.River_Name in chosen else "development",
                }
            )
    if len(chosen) != final_count:
        raise RuntimeError(f"Expected {final_count} final sites, selected {len(chosen)}.")
    return chosen, pd.DataFrame(selection_rows).sort_values("River_Name")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260716)
    parser.add_argument("--final-sites", type=int, default=27)
    parser.add_argument("--development-folds", type=int, default=5)
    args = parser.parse_args()

    observations = load_observations(args.workbook)
    site_meta = (
        observations.groupby("River_Name", as_index=False)
        .agg(rows=("Sample Number", "size"), median_slope=("Slope", "median"), median_d50=("D50_m", "median"))
    )
    final_sites, selection_audit = select_final_sites(site_meta, args.final_sites, args.seed)
    development_meta = site_meta.loc[~site_meta["River_Name"].isin(final_sites)].copy()
    fold_assignment = balanced_fold_assignment(development_meta, args.development_folds, args.seed)

    rows = observations[["Sample Number", "River_Name"]].copy()
    rows["partition"] = np.where(rows["River_Name"].isin(final_sites), "final", "development")
    rows["development_fold"] = rows["River_Name"].map(fold_assignment).astype("Int64")
    if rows.loc[rows["partition"] == "final", "development_fold"].notna().any():
        raise RuntimeError("Final sites received a development fold.")
    if rows.loc[rows["partition"] == "development", "development_fold"].isna().any():
        raise RuntimeError("Development rows are missing a fold.")
    final_names = set(rows.loc[rows["partition"] == "final", "River_Name"])
    development_names = set(rows.loc[rows["partition"] == "development", "River_Name"])
    if final_names & development_names:
        raise RuntimeError("Site leakage between final and development partitions.")

    csv_path = args.output.with_suffix(".csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_bytes = rows.to_csv(index=False).encode("utf-8")
    csv_path.write_bytes(csv_bytes)
    selection_path = args.output.with_name("final_site_selection_audit.csv")
    selection_audit.to_csv(selection_path, index=False)
    fold_summary = (
        rows.loc[rows["partition"] == "development"]
        .groupby("development_fold")
        .agg(rows=("Sample Number", "size"), sites=("River_Name", "nunique"))
        .reset_index()
        .to_dict(orient="records")
    )
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_version": 2,
        "supersedes": "fold_manifest_v1_invalid.json",
        "seed": args.seed,
        "group_unit": "River_Name (campaign/publication grouping unavailable in the official workbook)",
        "selection_inputs": ["site row count", "site median slope", "site median D50"],
        "target_statistics_used_for_selection": False,
        "selection_method": (
            "Hamilton allocation across 4 sample-count x 3 slope quantile strata, "
            "then deterministic D50-spread selection within each stratum"
        ),
        "rows": int(len(rows)),
        "sites": int(rows["River_Name"].nunique()),
        "final": {
            "rows": int((rows["partition"] == "final").sum()),
            "sites": int(len(final_names)),
            "site_names": sorted(final_names),
            "opened_for_model_selection": False,
        },
        "development": {
            "rows": int((rows["partition"] == "development").sum()),
            "sites": int(len(development_names)),
            "fold_count": args.development_folds,
            "fold_summary": fold_summary,
            "pilot_fold_subset": [0, 1, 2],
        },
        "csv_path": str(csv_path.resolve()),
        "csv_sha256": hashlib.sha256(csv_bytes).hexdigest(),
        "selection_audit_path": str(selection_path.resolve()),
        "candidate_method_started": False,
    }
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

