from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd


WORD_NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
APPENDIX_ROW = re.compile(
    r"^\s*([-+]?\d+(?:\.\d+)?)\s+"
    r"([-+]?\d+(?:\.\d+)?)\s+"
    r"(\d+)\s+"
    r"([-+]?\d+(?:\.\d+)?)\s+"
    r"([-+]?\d+(?:\.\d+)?)\s+"
    r"([-+]?\d+(?:\.\d+)?)\s+"
    r"([-+]?\d+(?:\.\d+)?)\s+"
    r"([-+]?\d+(?:\.\d+)?)\s*$"
)
CANONICAL_COLUMNS = [
    "curve_id",
    "source_campaign",
    "source_table",
    "test_type",
    "analysis_role",
    "d_over_b",
    "l_over_b",
    "n_piles",
    "s_over_b",
    "ks",
    "t_over_b",
    "q_over_cu",
    "se_over_b",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_ready(value: Any) -> Any:
    def convert(item: Any) -> Any:
        if isinstance(item, np.integer):
            return int(item)
        if isinstance(item, np.floating):
            return float(item)
        if isinstance(item, np.bool_):
            return bool(item)
        raise TypeError(f"Unsupported JSON value: {type(item).__name__}")

    return json.loads(json.dumps(value, default=convert))


def _docx_cell_text(cell: ET.Element) -> str:
    return "".join(
        node.text or "" for node in cell.findall(".//w:t", WORD_NS)
    ).strip()


def parse_scirep_docx(path: Path) -> pd.DataFrame:
    with ZipFile(path) as archive:
        root = ET.fromstring(archive.read("word/document.xml"))
    tables = root.findall(".//w:tbl", WORD_NS)
    if len(tables) != 1:
        raise ValueError(f"Expected exactly one DOCX table, found {len(tables)}")

    rows: list[list[str]] = []
    for table_row in tables[0].findall("./w:tr", WORD_NS):
        rows.append(
            [
                _docx_cell_text(cell)
                for cell in table_row.findall("./w:tc", WORD_NS)
            ]
        )
    if len(rows) != 481 or any(len(row) != 11 for row in rows):
        raise ValueError(
            f"Unexpected Scientific Reports table shape: {len(rows)} rows, "
            f"widths={sorted({len(row) for row in rows})}"
        )

    header = rows[0]
    expected = ["D", "L", "n", "S", "B", "t", "cu", "q", "Se", "Curve No."]
    if header[:10] != expected or header[10] not in {"Refrence", "Reference"}:
        raise ValueError(f"Unexpected DOCX header: {header}")

    records: list[dict[str, Any]] = []
    curve_no: int | None = None
    reference: str | None = None
    for row_number, row in enumerate(rows[1:], start=1):
        if row[9]:
            curve_no = int(row[9])
        if row[10]:
            reference = row[10]
        if curve_no is None or reference is None:
            raise ValueError(f"Merged curve/reference cell is unresolved at row {row_number}")
        numeric = [float(value) for value in row[:9]]
        records.append(
            dict(zip(expected[:9], numeric))
            | {
                "curve_no": curve_no,
                "reference": reference,
                "source_row": row_number,
            }
        )
    frame = pd.DataFrame.from_records(records)
    if len(frame) != 480 or frame["curve_no"].nunique() != 41:
        raise ValueError(
            f"Expected 480 rows and 41 curves, got {len(frame)} and "
            f"{frame['curve_no'].nunique()}"
        )
    if set(frame["reference"]) != {"[7]", "[59]"}:
        raise ValueError(f"Unexpected references: {sorted(frame['reference'].unique())}")
    return frame


def scirep_to_dimensionless(frame: pd.DataFrame) -> pd.DataFrame:
    source = frame["reference"].map(
        {
            "[7]": "borthakur_dey_2018_test_pit",
            "[59]": "elsawwaf_2022_physical_model",
        }
    )
    ks = frame["reference"].map({"[7]": 0.561, "[59]": 0.85})
    prefix = frame["reference"].map({"[7]": "BD2018", "[59]": "ES2022"})
    test_type = frame["reference"].map(
        {"[7]": "large_test_pit", "[59]": "small_scale_physical_model"}
    )
    result = pd.DataFrame(
        {
            "curve_id": prefix + "-C" + frame["curve_no"].astype(str).str.zfill(2),
            "source_campaign": source,
            "source_table": "scirep_2026_table_a1",
            "test_type": test_type,
            "analysis_role": np.where(
                frame["n"].to_numpy(dtype=float) >= 4,
                "primary_micropiled_raft",
                "single_pile_control",
            ),
            "d_over_b": frame["D"] / frame["B"],
            "l_over_b": frame["L"] / frame["B"],
            "n_piles": frame["n"],
            "s_over_b": frame["S"] / frame["B"],
            "ks": ks,
            "t_over_b": frame["t"] / frame["B"],
            "q_over_cu": frame["q"] / frame["cu"],
            "se_over_b": frame["Se"] / frame["B"],
        }
    )
    return result[CANONICAL_COLUMNS]


def extract_pdf_text(pdf_path: Path, text_path: Path) -> None:
    process = subprocess.run(
        ["pdftotext", "-layout", str(pdf_path), str(text_path)],
        check=False,
        capture_output=True,
        text=True,
    )
    if process.returncode != 0:
        raise RuntimeError(
            f"pdftotext failed ({process.returncode}): {process.stderr.strip()}"
        )
    if not text_path.exists() or text_path.stat().st_size == 0:
        raise RuntimeError("pdftotext produced no output")


def parse_geosciences_appendices(text_path: Path) -> dict[str, pd.DataFrame]:
    lines = text_path.read_text(errors="replace").splitlines()
    starts = {
        name: next(
            index
            for index, line in enumerate(lines)
            if f"Table {name}. Data points" in line
        )
        for name in ("A1", "A2", "A3")
    }
    ends = {
        "A1": starts["A2"],
        "A2": starts["A3"],
        "A3": next(
            index
            for index, line in enumerate(lines[starts["A3"] :], starts["A3"])
            if line.strip() == "References"
        ),
    }
    columns = [
        "d_over_b",
        "l_over_b",
        "n_piles",
        "s_over_b",
        "ks",
        "t_over_b",
        "se_over_b",
        "q_over_cu",
    ]
    expected_rows = {"A1": 48, "A2": 280, "A3": 130}
    result: dict[str, pd.DataFrame] = {}
    for name in ("A1", "A2", "A3"):
        records = []
        for line in lines[starts[name] : ends[name]]:
            match = APPENDIX_ROW.match(line)
            if match:
                records.append([float(value) for value in match.groups()])
        frame = pd.DataFrame(records, columns=columns)
        if len(frame) != expected_rows[name]:
            raise ValueError(
                f"Expected {expected_rows[name]} rows in {name}, found {len(frame)}"
            )
        result[name] = frame
    if sum(len(frame) for frame in result.values()) != 458:
        raise ValueError("Geosciences appendix total is not 458 rows")
    return result


def assign_curve_ids(
    frame: pd.DataFrame,
    *,
    prefix: str,
    source_campaign: str,
    source_table: str,
    test_type: str,
) -> pd.DataFrame:
    descriptor_columns = [
        "d_over_b",
        "l_over_b",
        "n_piles",
        "s_over_b",
        "ks",
        "t_over_b",
    ]
    key_to_id: dict[tuple[float, ...], str] = {}
    curve_ids: list[str] = []
    for row in frame[descriptor_columns].itertuples(index=False, name=None):
        key = tuple(float(value) for value in row)
        if key not in key_to_id:
            key_to_id[key] = f"{prefix}-C{len(key_to_id) + 1:02d}"
        curve_ids.append(key_to_id[key])
    result = frame.copy()
    result["curve_id"] = curve_ids
    result["source_campaign"] = source_campaign
    result["source_table"] = source_table
    result["test_type"] = test_type
    result["analysis_role"] = np.where(
        result["n_piles"].to_numpy(dtype=float) >= 4,
        "primary_micropiled_raft",
        "single_pile_control",
    )
    return result[CANONICAL_COLUMNS]


def _row_overlap_count(left: pd.DataFrame, right: pd.DataFrame, tolerance: float) -> int:
    columns = [
        "d_over_b",
        "l_over_b",
        "n_piles",
        "s_over_b",
        "ks",
        "t_over_b",
        "se_over_b",
        "q_over_cu",
    ]
    right_values = right[columns].to_numpy(dtype=float)
    count = 0
    for values in left[columns].to_numpy(dtype=float):
        if np.max(np.abs(right_values - values), axis=1).min() <= tolerance:
            count += 1
    return count


def _descriptor_overlap_count(
    left: pd.DataFrame, right: pd.DataFrame, *, tolerance: float
) -> int:
    columns = [
        "d_over_b",
        "l_over_b",
        "n_piles",
        "s_over_b",
        "ks",
        "t_over_b",
    ]
    left_values = left[columns].drop_duplicates().to_numpy(dtype=float)
    right_values = right[columns].drop_duplicates().to_numpy(dtype=float)
    return sum(
        np.max(np.abs(right_values - values), axis=1).min() <= tolerance
        for values in left_values
    )


def _validate_curves(frame: pd.DataFrame) -> dict[str, Any]:
    failures: list[str] = []
    quality_issues: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []
    descriptor_columns = [
        "d_over_b",
        "l_over_b",
        "n_piles",
        "s_over_b",
        "ks",
        "t_over_b",
    ]
    for curve_id, curve in frame.groupby("curve_id", sort=True):
        if curve["source_campaign"].nunique() != 1:
            failures.append(f"{curve_id}: multiple source campaigns")
        if len(curve) < 2:
            failures.append(f"{curve_id}: fewer than two points")
        if any(curve[column].nunique() != 1 for column in descriptor_columns):
            failures.append(f"{curve_id}: non-constant physical descriptors")
        ordered = curve.sort_values("se_over_b")
        settlements = ordered["se_over_b"].to_numpy()
        loads = ordered["q_over_cu"].to_numpy()
        if np.any(np.diff(settlements) <= 0):
            failures.append(f"{curve_id}: settlement is not a unique curve coordinate")
        load_steps = np.diff(loads)
        softening_steps = int(np.sum(load_steps < -1e-12))
        duplicate_load_rows = int(curve.duplicated("q_over_cu", keep=False).sum())
        if softening_steps or duplicate_load_rows:
            quality_issues.append(
                {
                    "curve_id": curve_id,
                    "softening_steps": softening_steps,
                    "minimum_load_step": float(load_steps.min()),
                    "duplicate_load_rows": duplicate_load_rows,
                    "decision": (
                        "Retain all points. Use settlement as the primary curve "
                        "coordinate and load as the prediction target."
                    ),
                }
            )
        first = ordered.iloc[0]
        curve_rows.append(
            {
                "curve_id": curve_id,
                "source_campaign": first["source_campaign"],
                "source_table": first["source_table"],
                "test_type": first["test_type"],
                "analysis_role": first["analysis_role"],
                "row_count": len(curve),
                **{column: float(first[column]) for column in descriptor_columns},
                "q_over_cu_min": float(ordered["q_over_cu"].min()),
                "q_over_cu_max": float(ordered["q_over_cu"].max()),
                "se_over_b_min": float(ordered["se_over_b"].min()),
                "se_over_b_max": float(ordered["se_over_b"].max()),
                "softening_steps": softening_steps,
                "duplicate_load_rows": duplicate_load_rows,
            }
        )
    if failures:
        raise ValueError("; ".join(failures))
    return {
        "curve_map": pd.DataFrame(curve_rows),
        "failures": failures,
        "quality_issues": quality_issues,
    }


def make_fold_manifest(curve_map: pd.DataFrame) -> dict[str, Any]:
    source_folds = []
    primary_map = curve_map[
        curve_map["analysis_role"] == "primary_micropiled_raft"
    ].copy()
    control_curves = sorted(
        curve_map.loc[
            curve_map["analysis_role"] == "single_pile_control", "curve_id"
        ].tolist()
    )
    all_curves = sorted(primary_map["curve_id"].tolist())
    for source in sorted(primary_map["source_campaign"].unique()):
        test_curves = sorted(
            primary_map.loc[
                primary_map["source_campaign"] == source, "curve_id"
            ].tolist()
        )
        source_folds.append(
            {
                "fold_id": f"leave_source_out::{source}",
                "test_source": source,
                "train_curves": sorted(set(all_curves) - set(test_curves)),
                "test_curves": test_curves,
            }
        )

    repeated_folds = []
    sources = {
        source: sorted(group["curve_id"].tolist())
        for source, group in primary_map.groupby("source_campaign")
    }
    for seed in (20260716, 20260717, 20260718, 20260719, 20260720):
        rng = np.random.default_rng(seed)
        fold_members = [[] for _ in range(5)]
        for source in sorted(sources):
            shuffled = np.array(sources[source], dtype=object)
            rng.shuffle(shuffled)
            for index, curve_id in enumerate(shuffled.tolist()):
                fold_members[index % 5].append(curve_id)
        for fold_index, test_curves in enumerate(fold_members):
            test_curves = sorted(test_curves)
            repeated_folds.append(
                {
                    "fold_id": f"seed{seed}_fold{fold_index}",
                    "seed": seed,
                    "fold": fold_index,
                    "train_curves": sorted(set(all_curves) - set(test_curves)),
                    "test_curves": test_curves,
                }
            )
    return {
        "version": 1,
        "group_unit": "curve_id",
        "primary_analysis_role": "primary_micropiled_raft",
        "primary_curve_count": len(all_curves),
        "single_pile_control_curves": control_curves,
        "source_holdout_folds": source_folds,
        "repeated_source_stratified_curve_folds": repeated_folds,
    }


def build_canonical_dataset(
    *,
    scirep_docx: Path,
    geosciences_pdf: Path,
    output_root: Path,
) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    failures_path = output_root / "failure_ledger.jsonl"
    failures_path.write_text("")

    pdf_text = output_root / "geosciences_2025_pdftotext.txt"
    extract_pdf_text(geosciences_pdf, pdf_text)
    raw_scirep = parse_scirep_docx(scirep_docx)
    scirep = scirep_to_dimensionless(raw_scirep)
    appendices = parse_geosciences_appendices(pdf_text)

    a1 = assign_curve_ids(
        appendices["A1"],
        prefix="AN2015FE2018",
        source_campaign="alnuaim_2015_2018_centrifuge_fe",
        source_table="geosciences_2025_appendix_a1",
        test_type="centrifuge_and_calibrated_fe",
    )
    a2 = assign_curve_ids(
        appendices["A2"],
        prefix="BD2018A2",
        source_campaign="borthakur_dey_2018_test_pit",
        source_table="geosciences_2025_appendix_a2",
        test_type="large_test_pit",
    )
    a3 = assign_curve_ids(
        appendices["A3"],
        prefix="ES2022A3",
        source_campaign="elsawwaf_2022_physical_model",
        source_table="geosciences_2025_appendix_a3",
        test_type="small_scale_physical_model",
    )

    scirep_bd = scirep[scirep["source_campaign"] == "borthakur_dey_2018_test_pit"]
    scirep_es = scirep[
        scirep["source_campaign"] == "elsawwaf_2022_physical_model"
    ]
    overlap_a2 = _row_overlap_count(a2, scirep_bd, tolerance=8e-4)
    overlap_a3 = _row_overlap_count(a3, scirep_es, tolerance=1.5e-3)
    descriptor_overlap_a2 = _descriptor_overlap_count(
        a2, scirep_bd, tolerance=8e-4
    )
    descriptor_overlap_a3 = _descriptor_overlap_count(
        a3, scirep_es, tolerance=8e-4
    )
    if (
        overlap_a2 != 280
        or overlap_a3 != 122
        or descriptor_overlap_a2 != 28
        or descriptor_overlap_a3 != 9
    ):
        raise ValueError(
            "Unexpected overlap audit: "
            f"A2 rows={overlap_a2}/280 descriptors={descriptor_overlap_a2}/28, "
            f"A3 rows={overlap_a3}/130 descriptors={descriptor_overlap_a3}/9"
        )
    a3_value_discrepancies = len(a3) - overlap_a3
    with failures_path.open("a") as handle:
        handle.write(
            json.dumps(
                {
                    "stage": "lineage_audit",
                    "status": "version_discrepancy_retained",
                    "source": "geosciences_2025_appendix_a3_vs_scirep_2026",
                    "affected_rows": a3_value_discrepancies,
                    "decision": (
                        "Treat as the same nine-curve lineage, exclude duplicate A3, "
                        "and retain the newer 2026 raw-unit values in canonical data."
                    ),
                },
                sort_keys=True,
            )
            + "\n"
        )

    canonical = pd.concat([scirep, a1], ignore_index=True)
    canonical = canonical.sort_values(
        ["source_campaign", "curve_id", "q_over_cu", "se_over_b"]
    ).reset_index(drop=True)
    if len(canonical) != 528:
        raise ValueError(f"Expected 528 canonical rows, got {len(canonical)}")
    if canonical["curve_id"].nunique() != 57:
        raise ValueError(
            f"Expected 57 canonical curves, got {canonical['curve_id'].nunique()}"
        )
    if canonical["source_campaign"].nunique() != 3:
        raise ValueError("Expected exactly three source campaigns")
    validation = _validate_curves(canonical)
    curve_map = validation["curve_map"]
    with failures_path.open("a") as handle:
        for issue in validation["quality_issues"]:
            handle.write(
                json.dumps(
                    {
                        "stage": "curve_integrity_audit",
                        "status": "data_quality_issue_retained",
                        **issue,
                    },
                    sort_keys=True,
                )
                + "\n"
            )

    canonical_path = output_root / "canonical_dimensionless.csv"
    curve_map_path = output_root / "curve_source_map.csv"
    fold_path = output_root / "fold_manifest.json"
    canonical.to_csv(canonical_path, index=False)
    curve_map.to_csv(curve_map_path, index=False)
    fold_path.write_text(json.dumps(make_fold_manifest(curve_map), indent=2) + "\n")

    manifest = {
        "schema_version": 1,
        "sources": [
            {
                "doi": "10.1038/s41598-026-54119-6",
                "path": str(scirep_docx),
                "sha256": sha256_file(scirep_docx),
                "license": "CC BY 4.0 article and included supplement",
            },
            {
                "doi": "10.3390/geosciences15040120",
                "path": str(geosciences_pdf),
                "sha256": sha256_file(geosciences_pdf),
                "license": "CC BY 4.0",
            },
        ],
        "canonical": {
            "rows": len(canonical),
            "curves": canonical["curve_id"].nunique(),
            "source_campaigns": canonical["source_campaign"].nunique(),
            "source_row_counts": {
                str(source): int(count)
                for source, count in Counter(canonical["source_campaign"]).items()
            },
            "source_curve_counts": {
                str(source): int(count)
                for source, count in curve_map.groupby("source_campaign")[
                    "curve_id"
                ].nunique().items()
            },
            "curves_with_softening_or_duplicate_load": len(
                validation["quality_issues"]
            ),
            "primary_micropiled_raft_rows": int(
                (canonical["analysis_role"] == "primary_micropiled_raft").sum()
            ),
            "primary_micropiled_raft_curves": int(
                curve_map.loc[
                    curve_map["analysis_role"] == "primary_micropiled_raft",
                    "curve_id",
                ].nunique()
            ),
            "single_pile_control_rows": int(
                (canonical["analysis_role"] == "single_pile_control").sum()
            ),
            "single_pile_control_curves": int(
                curve_map.loc[
                    curve_map["analysis_role"] == "single_pile_control", "curve_id"
                ].nunique()
            ),
            "primary_input_curve_coordinate": "se_over_b",
            "primary_target": "q_over_cu",
            "sha256": sha256_file(canonical_path),
        },
        "overlap_audit": {
            "geosciences_a2_rows_matched_to_scirep": overlap_a2,
            "geosciences_a3_rows_matched_to_scirep": overlap_a3,
            "geosciences_a2_descriptor_curves_matched": descriptor_overlap_a2,
            "geosciences_a3_descriptor_curves_matched": descriptor_overlap_a3,
            "geosciences_a3_value_discrepancies": a3_value_discrepancies,
            "duplicate_appendix_rows_excluded": len(a2) + len(a3),
            "canonical_version_rule": (
                "Use the newer 2026 raw-unit table for overlapping A2/A3 lineage; "
                "retain 2025 A1 only as non-overlapping data."
            ),
        },
        "artifacts": {
            "canonical_dimensionless.csv": sha256_file(canonical_path),
            "curve_source_map.csv": sha256_file(curve_map_path),
            "fold_manifest.json": sha256_file(fold_path),
        },
    }
    manifest = json_ready(manifest)
    manifest_path = output_root / "data_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest
