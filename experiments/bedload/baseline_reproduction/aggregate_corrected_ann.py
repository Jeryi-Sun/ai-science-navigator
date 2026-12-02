from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


FOLDS = [0, 1, 2]
SEEDS = [20260716, 20260717, 20260718]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    records = []
    predictions = []
    per_site_frames = []
    for fold in FOLDS:
        for seed in SEEDS:
            prefix = f"fold_{fold}_seed_{seed}"
            record_path = args.run_dir / f"{prefix}.json"
            prediction_path = args.run_dir / f"{prefix}_predictions.csv"
            per_site_path = args.run_dir / f"{prefix}_per_site.csv"
            for path in [record_path, prediction_path, per_site_path]:
                if not path.is_file() or path.stat().st_size == 0:
                    raise FileNotFoundError(path)
            record = json.loads(record_path.read_text(encoding="utf-8"))
            if record["visible_gpus"] or record["candidate_method_started"]:
                raise RuntimeError(f"Invalid execution state in {record_path}.")
            if record["final_partition_rows_used"] != 0 or record["overlapping_sites"] != 0:
                raise RuntimeError(f"Leakage/final-use violation in {record_path}.")
            records.append(record)
            frame = pd.read_csv(prediction_path)
            frame.insert(0, "seed", seed)
            frame.insert(0, "outer_fold", fold)
            frame.insert(0, "model", "ann_6x600")
            predictions.append(frame)
            per_site = pd.read_csv(per_site_path)
            per_site.insert(0, "seed", seed)
            per_site.insert(0, "outer_fold", fold)
            per_site.insert(0, "model", "ann_6x600")
            per_site_frames.append(per_site)

    scores = np.array([record["metrics"]["mean_site_mae_log10"] for record in records], dtype=float)
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": "version-2 development-only outer folds 0,1,2; train-only scaling",
        "primary_metric": "mean over sites of within-site MAE in log10(q_s)",
        "runs": records,
        "aggregate": {
            "runs": int(len(scores)),
            "mean_site_mae_log10_across_fold_seed_runs": float(scores.mean()),
            "median_site_mae_log10_across_fold_seed_runs": float(np.median(scores)),
            "min": float(scores.min()),
            "max": float(scores.max()),
        },
        "final_partition_rows_scored_or_tuned": 0,
        "candidate_method_started": False,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "corrected_ann_metrics.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    pd.concat(predictions, ignore_index=True).to_csv(
        args.output_dir / "corrected_ann_predictions.csv", index=False
    )
    pd.concat(per_site_frames, ignore_index=True).to_csv(
        args.output_dir / "corrected_ann_per_site_metrics.csv", index=False
    )
    print(json.dumps(payload["aggregate"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

