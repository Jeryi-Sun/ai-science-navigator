"""Export denominator-safe R5 statistics into table- and figure-ready artifacts."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from .r5_io import R5DataError, artifact_manifest, read_json, read_jsonl, write_json


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def _markdown_table(rows: list[dict[str, Any]], fields: list[str]) -> str:
    if not rows:
        return "_No complete rows._\n"
    lines = [
        "| " + " | ".join(fields) + " |",
        "| " + " | ".join("---" for _ in fields) + " |",
    ]
    for row in rows:
        values = []
        for field in fields:
            value = row.get(field, "")
            if isinstance(value, float):
                text = f"{value:.4f}"
            else:
                text = str(value if value is not None else "")
            values.append(text.replace("|", "\\|"))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def export_r5_results(
    *,
    stats_summary_path: Path,
    complete_scores_path: Path,
    paired_deltas_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    summary = read_json(stats_summary_path)
    if not isinstance(summary, dict):
        raise R5DataError("R5 stats summary must be a JSON object")
    complete = read_jsonl(complete_scores_path)
    deltas = read_jsonl(paired_deltas_path)
    condition = summary.get("condition_summary") or []
    comparisons = summary.get("paired_comparisons") or []
    cross_model = summary.get("cross_model_paired_comparisons") or []
    domain_cross_model = summary.get("domain_cross_model_paired_comparisons") or []
    calibration = summary.get("readiness_calibration") or []
    readiness_inference = summary.get("readiness_paired_inference") or []
    if not all(
        isinstance(rows, list)
        for rows in (
            condition,
            comparisons,
            cross_model,
            domain_cross_model,
            calibration,
            readiness_inference,
        )
    ):
        raise R5DataError("R5 stats summary table fields must be lists")
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "condition_summary": _write_csv(output_dir / "condition_summary.csv", condition),
        "paired_comparisons": _write_csv(output_dir / "paired_comparisons.csv", comparisons),
        "cross_model_paired_comparisons": _write_csv(
            output_dir / "cross_model_paired_comparisons.csv", cross_model
        ),
        "domain_cross_model_paired_comparisons": _write_csv(
            output_dir / "domain_cross_model_paired_comparisons.csv", domain_cross_model
        ),
        "readiness_calibration": _write_csv(output_dir / "readiness_calibration.csv", calibration),
        "readiness_paired_inference": _write_csv(
            output_dir / "readiness_paired_inference.csv", readiness_inference
        ),
        "complete_scores": _write_csv(output_dir / "complete_generation_scores.csv", complete),
        "paired_deltas": _write_csv(output_dir / "paired_deltas.csv", deltas),
    }
    markdown = "# R5 Results Export\n\n"
    markdown += "## Evidence-condition summaries\n\n"
    markdown += _markdown_table(
        condition,
        ["dataset_name", "model", "condition", "n", "mean", "ci95_low", "ci95_high"],
    )
    markdown += "\n## Primary paired comparisons\n\n"
    markdown += _markdown_table(
        comparisons,
        ["dataset_name", "model", "comparison", "n", "mean", "ci95_low", "ci95_high"],
    )
    markdown += "\n## Cross-model paired comparisons\n\n"
    markdown += _markdown_table(
        cross_model,
        [
            "dataset_name",
            "comparison",
            "model_count",
            "pair_count",
            "mean",
            "ci95_low",
            "ci95_high",
            "positive_model_n",
            "negative_model_n",
            "holm_adjusted_model_p",
        ],
    )
    markdown += "\n## Domain-stratified cross-model comparisons\n\n"
    markdown += _markdown_table(
        domain_cross_model,
        [
            "dataset_name",
            "comparison",
            "broad_domain",
            "model_count",
            "pair_count",
            "mean",
            "ci95_low",
            "ci95_high",
            "positive_model_n",
            "negative_model_n",
            "holm_adjusted_domain_model_p",
        ],
    )
    markdown += "\n## Readiness calibration\n\n"
    markdown += _markdown_table(
        calibration,
        [
            "dataset_name",
            "model",
            "condition",
            "n",
            "readiness_accuracy",
            "readiness_balanced_accuracy",
            "readiness_macro_f1",
            "top_label_confidence_brier",
            "top_label_confidence_ece_5bin",
            "unsupported_method_rate_cd",
        ],
    )
    markdown += "\n## Readiness paired inference\n\n"
    markdown += _markdown_table(
        readiness_inference,
        [
            "reference",
            "dataset_name",
            "comparison",
            "comparison_role",
            "metric",
            "model_count",
            "pair_count",
            "mean",
            "ci95_low",
            "ci95_high",
            "positive_model_n",
            "negative_model_n",
            "two_sided_model_sign_test_p",
            "holm_adjusted_model_p",
        ],
    )
    markdown_path = output_dir / "results_tables.md"
    markdown_path.write_text(markdown, encoding="utf-8")
    paths["markdown"] = markdown_path
    manifest = artifact_manifest(
        {
            "stats_summary": stats_summary_path,
            "source_complete_scores": complete_scores_path,
            "source_paired_deltas": paired_deltas_path,
            **paths,
        },
        complete_score_rows=len(complete),
        paired_delta_rows=len(deltas),
        condition_summary_rows=len(condition),
        paired_comparison_rows=len(comparisons),
        cross_model_comparison_rows=len(cross_model),
        domain_cross_model_comparison_rows=len(domain_cross_model),
        calibration_rows=len(calibration),
        readiness_inference_rows=len(readiness_inference),
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest
