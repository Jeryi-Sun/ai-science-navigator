from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

from common import (
    INPUT_COLUMNS,
    PREDICTION_COLUMNS,
    STATIC_SITE_COLUMNS,
    load_observations,
    load_test_table,
    md5,
    regression_metrics,
    sha256,
    tuple_set,
)


EXPECTED_FILES = {
    "Hosseiny et al_Supplemental_Data_Tables.xlsx": {
        "size": 673797,
        "md5": "59e29901790598af2d6903003f038974",
        "sha256": "915448f4e8b44de7678d5b663192a757f35f1c6483708e2cf3dfe3db46009c9b",
    },
    "bedload_ann_example.ipynb": {
        "size": 33417,
        "md5": "833dd30397770859003c6c38a59a32d9",
        "sha256": "18857248c20186b02d06008a5b5c558366ec76ac16e9784cdd1891ed84670784",
    },
    "Hosseiny_et_al_Bedload_ANN_readme.txt": {
        "size": 1320,
        "md5": "8d064823275e736ba1318a14fc214e4f",
        "sha256": "c09719dd8cf9adf077181f532c0cbd24296585b0fd48cc69e411da24f0b005db",
    },
    "Hosseiny_et_al_trained_ANN.zip": {
        "size": 19928621,
        "md5": "3d60d258f5feb66669188cbf0dafadf3",
        "sha256": "cdd9139a4716c2cec0e6664c23dc136f80e59b0db8e3ea968272f97febb04d7b",
    },
}


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    raw_dir = args.raw_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    workbook = raw_dir / "Hosseiny et al_Supplemental_Data_Tables.xlsx"

    file_records = []
    for name, expected in EXPECTED_FILES.items():
        path = raw_dir / name
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = {"size": path.stat().st_size, "md5": md5(path), "sha256": sha256(path)}
        if actual != expected:
            raise ValueError(f"Hash/size mismatch for {name}: expected {expected}, found {actual}")
        file_records.append({"name": name, **actual, "verified": True})

    observations = load_observations(workbook)
    test = load_test_table(workbook)
    joined = test.merge(
        observations,
        on="Sample Number",
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    if not (joined["_merge"] == "both").all():
        missing = joined.loc[joined["_merge"] != "both", "Sample Number"].tolist()
        raise ValueError(f"Archived test IDs missing from observations: {missing[:20]!r}")
    joined = joined.drop(columns="_merge")
    max_measured_difference = float(
        np.max(np.abs(joined["Measured Qs"] - joined["qb_Measured_g_s_m"]))
    )
    if max_measured_difference > 1e-10:
        raise ValueError(f"Measured targets disagree after join: max abs diff={max_measured_difference}")

    full_test_columns = ["Sample Number", "Measured Qs", *PREDICTION_COLUMNS]
    duplicate_id_excess = int(len(test) - test["Sample Number"].nunique())
    exact_duplicate_excess = int(len(test) - len(test.drop_duplicates(full_test_columns)))
    conflicts = []
    for sample_id, group in test.groupby("Sample Number", sort=True):
        if len(group.drop_duplicates(full_test_columns)) > 1:
            conflicts.append(
                {
                    "sample_id": int(sample_id),
                    "multiplicity": int(len(group)),
                    "unique_full_rows": int(len(group.drop_duplicates(full_test_columns))),
                    "ann_range": float(group["ANN"].max() - group["ANN"].min()),
                }
            )

    unique_test = (
        test.groupby("Sample Number", as_index=False)
        .agg({"Measured Qs": "first", **{column: "mean" for column in PREDICTION_COLUMNS}})
    )
    exact_deduplicated = test.drop_duplicates(full_test_columns)

    published_frame = pd.read_excel(workbook, sheet_name="Bedload Calculations Stats", header=None)
    published_mae = {
        column: float(published_frame.iloc[1, index + 2])
        for index, column in enumerate(PREDICTION_COLUMNS)
    }
    published_ln_mae = {
        column: float(published_frame.iloc[2, index + 2])
        for index, column in enumerate(PREDICTION_COLUMNS)
    }

    raw_metrics = {
        column: regression_metrics(test["Measured Qs"], test[column])
        for column in PREDICTION_COLUMNS
    }
    exact_deduplicated_metrics = {
        column: regression_metrics(exact_deduplicated["Measured Qs"], exact_deduplicated[column])
        for column in PREDICTION_COLUMNS
    }
    unique_id_metrics = {
        column: regression_metrics(unique_test["Measured Qs"], unique_test[column])
        for column in PREDICTION_COLUMNS
    }

    test_ids = set(unique_test["Sample Number"])
    complement = observations.loc[~observations["Sample Number"].isin(test_ids)].copy()
    unique_joined = unique_test.merge(observations, on="Sample Number", validate="one_to_one")
    train_sites = set(complement["River_Name"])
    test_sites = set(unique_joined["River_Name"])
    static_seen = tuple_set(complement, STATIC_SITE_COLUMNS)
    exact_input_seen = tuple_set(complement, INPUT_COLUMNS)
    unique_joined["static_descriptor_seen_in_complement"] = [
        tuple(row) in static_seen
        for row in unique_joined[STATIC_SITE_COLUMNS].itertuples(index=False, name=None)
    ]
    unique_joined["exact_7_input_seen_in_complement"] = [
        tuple(row) in exact_input_seen
        for row in unique_joined[INPUT_COLUMNS].itertuples(index=False, name=None)
    ]

    multiplicity = test.groupby("Sample Number").size().rename("archived_multiplicity")
    predictions = joined.merge(multiplicity, left_on="Sample Number", right_index=True, validate="many_to_one")
    predictions.to_csv(output_dir / "predictions.csv", index=False)

    group_rows = []
    for site, frame in joined.groupby("River_Name", sort=True):
        unique_frame = (
            frame.groupby("Sample Number", as_index=False)
            .agg({"Measured Qs": "first", "ANN": "mean", "Recking": "mean"})
        )
        row = {
            "site": site,
            "archived_rows": int(len(frame)),
            "unique_observation_ids": int(frame["Sample Number"].nunique()),
        }
        for column in ["ANN", "Recking"]:
            raw = regression_metrics(frame["Measured Qs"], frame[column])
            unique = regression_metrics(unique_frame["Measured Qs"], unique_frame[column])
            row[f"{column}_ln_mae_archived_rows"] = raw["ln_mae_all"]
            row[f"{column}_ln_mae_unique_ids"] = unique["ln_mae_all"]
        group_rows.append(row)
    pd.DataFrame(group_rows).to_csv(output_dir / "per_group_metrics.csv", index=False)

    wb = openpyxl.load_workbook(workbook, read_only=True, data_only=False)
    schema_report = {
        "sheets": [
            {
                "name": name,
                "state": wb[name].sheet_state,
                "max_row": wb[name].max_row,
                "max_column": wb[name].max_column,
            }
            for name in wb.sheetnames
        ],
        "observational_rows": int(len(observations)),
        "observational_sites": int(observations["River_Name"].nunique()),
        "observation_id_min": int(observations["Sample Number"].min()),
        "observation_id_max": int(observations["Sample Number"].max()),
    }
    write_json(output_dir / "schema_report.json", schema_report)

    metrics = {
        "primary_metric": "mean absolute error in natural-log bed-load flux (ln-MAE)",
        "published_protocol": {
            "test_rows_claimed": 1624,
            "test_rows_archived": int(len(test)),
            "unique_observation_ids_archived": int(test["Sample Number"].nunique()),
            "duplicate_id_excess": duplicate_id_excess,
            "exact_duplicate_excess": exact_duplicate_excess,
            "ids_with_numerically_conflicting_full_rows": len(conflicts),
            "maximum_ann_range_within_one_id": max(item["ann_range"] for item in conflicts),
            "conflicts": conflicts,
            "metrics_on_archived_row_multiset": raw_metrics,
            "published_mae": published_mae,
            "published_ln_mae": published_ln_mae,
            "recomputed_minus_published": {
                column: {
                    "mae": raw_metrics[column]["mae_g_s_m"] - published_mae[column],
                    "ln_mae": (
                        raw_metrics[column]["ln_mae_all"] - published_ln_mae[column]
                        if raw_metrics[column]["ln_mae_all"] is not None
                        else None
                    ),
                }
                for column in PREDICTION_COLUMNS
            },
        },
        "sensitivity": {
            "metrics_after_exact_row_deduplication": exact_deduplicated_metrics,
            "metrics_after_unique_id_aggregation": unique_id_metrics,
            "unique_id_aggregation": "first observed target; arithmetic mean of duplicate predictions",
        },
        "independence_audit": {
            "provisional_complement_rows": int(len(complement)),
            "test_unique_observations": int(len(unique_joined)),
            "provisional_complement_sites": int(len(train_sites)),
            "test_sites": int(len(test_sites)),
            "overlapping_sites": int(len(train_sites & test_sites)),
            "test_only_sites": sorted(test_sites - train_sites),
            "complement_only_sites": sorted(train_sites - test_sites),
            "test_static_descriptors_seen_in_complement": int(
                unique_joined["static_descriptor_seen_in_complement"].sum()
            ),
            "test_exact_7_inputs_seen_in_complement": int(
                unique_joined["exact_7_input_seen_in_complement"].sum()
            ),
            "limitation": (
                "The archive does not contain the original 80/20 training index manifest. "
                "The complement of unique archived test IDs is therefore diagnostic only, not a claim "
                "that the original training set has been exactly reconstructed."
            ),
        },
    }
    write_json(output_dir / "metrics.json", metrics)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "Development of a machine learning model for river bedload - Data, Model, and Scripts",
        "record_doi": "10.5281/zenodo.7641313",
        "record_url": "https://zenodo.org/records/7641313",
        "license": "GPL-2.0-or-later",
        "files": file_records,
        "raw_data_location": str(raw_dir),
        "server_only": True,
    }
    write_json(output_dir / "data_manifest.json", manifest)
    write_json(
        output_dir / "run_config.json",
        {
            "phase": "archive_data_and_metric_audit",
            "candidate_model_started": False,
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "workbook": str(workbook),
            "output_dir": str(output_dir),
        },
    )

    pd.DataFrame(
        [
            {
                "decision": "retain_archived_multiset_for_published_reproduction",
                "reason": "The paper reports n=1624, so changing row weights would change the claimed protocol.",
            },
            {
                "decision": "report_unique_id_sensitivity_separately",
                "reason": "The archived test table contains only 1097 unique observation IDs.",
            },
            {
                "decision": "require_site_grouped_corrected_protocol",
                "reason": "All 116 archived test sites also occur in the provisional training complement.",
            },
            {
                "decision": "stop_before_candidate_method",
                "reason": "Current authorization covers baseline reproduction only.",
            },
        ]
    ).to_csv(output_dir / "recommendations.csv", index=False)

    print(json.dumps({
        "status": "ok",
        "test_rows": len(test),
        "unique_test_ids": test["Sample Number"].nunique(),
        "ann_ln_mae_archived": raw_metrics["ANN"]["ln_mae_all"],
        "ann_ln_mae_unique_ids": unique_id_metrics["ANN"]["ln_mae_all"],
        "test_sites": len(test_sites),
        "overlapping_sites": len(train_sites & test_sites),
    }, indent=2))


if __name__ == "__main__":
    main()

