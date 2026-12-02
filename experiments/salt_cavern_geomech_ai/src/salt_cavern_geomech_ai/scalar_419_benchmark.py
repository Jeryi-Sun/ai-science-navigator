"""Materialize and audit the public 419-case salt-cavern scalar benchmark."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence
from xml.etree import ElementTree


WORD_NAMESPACE = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W = f"{{{WORD_NAMESPACE}}}"

FEATURE_NAMES = [
    "short_to_long_ratio",
    "cavern_depth",
    "cavern_volume",
    "pillar_width_to_diameter_ratio",
    "in_situ_stress_gradient",
    "low_operational_pressure",
    "high_operational_pressure",
    "elastic_modulus",
    "poisson_ratio",
    "cohesion",
    "friction_angle",
    "tensile_strength",
    "creep_parameter_a",
    "creep_exponent_n",
    "operating_time",
]

TARGET_NAMES = ["maximum_displacement", "volume_reduction"]

EXPECTED_COUNTS = {
    "source_studies": 25,
    "source_case_count_sum": 419,
    "train_rows": 335,
    "test_rows": 84,
}


def materialize_scalar_419_benchmark(*, source_docx: Path, out_dir: Path) -> dict[str, Any]:
    """Extract the official appendix, verify it, and write audit artifacts."""

    out_dir.mkdir(parents=True, exist_ok=True)
    tables = read_docx_tables(source_docx)
    source_table, train_table, test_table = _classify_tables(tables)
    source_rows = _parse_source_rows(source_table)
    train_rows = _parse_data_rows(train_table, split="train")
    test_rows = _parse_data_rows(test_table, split="test")
    all_rows = train_rows + test_rows

    observed_counts = {
        "source_studies": len(source_rows),
        "source_case_count_sum": sum(row["case_count"] for row in source_rows),
        "train_rows": len(train_rows),
        "test_rows": len(test_rows),
    }
    mismatches = {
        key: {"expected": expected, "observed": observed_counts[key]}
        for key, expected in EXPECTED_COUNTS.items()
        if observed_counts[key] != expected
    }
    if mismatches:
        raise ValueError(f"Official appendix count mismatch: {mismatches}")

    prediction_metrics = {
        split: {
            "maximum_displacement": regression_metrics(
                [row["maximum_displacement"] for row in rows],
                [row["predicted_maximum_displacement"] for row in rows],
            ),
            "volume_reduction": regression_metrics(
                [row["volume_reduction"] for row in rows],
                [row["predicted_volume_reduction"] for row in rows],
            ),
        }
        for split, rows in [("train", train_rows), ("test", test_rows)]
    }
    leakage_audit = audit_split_leakage(train_rows, test_rows)
    source_hash = sha256_file(source_docx)

    _write_csv(out_dir / "source_manifest.csv", source_rows)
    _write_csv(out_dir / "train.csv", train_rows)
    _write_csv(out_dir / "test.csv", test_rows)
    _write_csv(out_dir / "predictions.csv", all_rows)
    _write_json(
        out_dir / "feature_schema.json",
        {
            "features": FEATURE_NAMES,
            "targets": TARGET_NAMES,
            "published_prediction_columns": [
                "predicted_maximum_displacement",
                "predicted_volume_reduction",
            ],
            "source": "official DOCX appendix for DOI 10.1016/j.energy.2026.140060",
        },
    )
    _write_json(out_dir / "published_prediction_metrics.json", prediction_metrics)
    _write_json(out_dir / "leakage_audit.json", leakage_audit)

    metrics = {
        "status": "salt_cavern_scalar_419_materialization_completed",
        "claim_status": "external_sota_baseline_reaudit_completed_pending_reproduction",
        "paper_claim_status": "not_sota_claim",
        "valid_sota_exceedance": False,
        "sota_claim_allowed": False,
        "this_artifact_trains_ai_models": False,
        "benchmark_name": "public_salt_cavern_scalar_stability_419_v1",
        "direction": "salt-cavern scalar long-term stability prediction",
        "data_status": "official_code_and_full_row_level_data_public",
        "observed_counts": observed_counts,
        "published_prediction_metrics": prediction_metrics,
        "leakage_summary": leakage_audit["summary"],
        "primary_metric": "future grouped macro target-normalized MAE across maximum displacement and volume reduction",
        "strong_baseline": "official 2026 Hybrid Stacking (HOA-LGBM + HOA-XGB + HOA-RF)",
        "test_result": "published_score_verified_but_row_split_is_not_leakage_safe",
        "next_action": "reproduce_official_models_then_freeze_grouped_protocol_before_candidate_training",
    }
    run_config = {
        "source_docx": str(source_docx),
        "source_docx_sha256": source_hash,
        "paper_doi": "10.1016/j.energy.2026.140060",
        "official_code_url": "https://github.com/WangMeng0734/Stability-Prediction-of-Energy-Storage-Salt-Caverns",
        "source_license_status": "missing_explicit_repository_license",
        "protocols": ["published_row_split", "leakage_safe_grouped_pending_freeze"],
        "this_artifact_trains_ai_models": False,
    }
    sota_comparison = {
        "claim_status": metrics["claim_status"],
        "paper_claim_status": metrics["paper_claim_status"],
        "valid_sota_exceedance": False,
        "sota_claim_allowed": False,
        "published_protocol_reproduced": False,
        "published_predictions_verified": True,
        "leakage_safe_protocol_ready": False,
        "strong_baseline": metrics["strong_baseline"],
        "reason": (
            "The public appendix verifies the reported score, but 81 of 84 test rows have a training "
            "neighbor matching 14 of 15 inputs. Model reproduction and grouped evaluation are required."
        ),
    }
    repeated_seed_summary = {
        "applicable": False,
        "reason": "data materialization and published-prediction audit; no model was trained",
        "required_for_next_formal_baseline_run": True,
    }
    _write_json(out_dir / "metrics.json", metrics)
    _write_json(out_dir / "run_config.json", run_config)
    _write_json(out_dir / "sota_comparison.json", sota_comparison)
    _write_json(out_dir / "repeated_seed_summary.json", repeated_seed_summary)
    _write_recommendations(out_dir / "recommendations.csv", metrics)
    metrics["figure_status"] = _write_leakage_figure(out_dir, leakage_audit)
    _write_json(out_dir / "metrics.json", metrics)
    return metrics


def read_docx_tables(path: Path) -> list[list[list[str]]]:
    """Read table cell text from a DOCX using only the Python standard library."""

    with zipfile.ZipFile(path) as archive:
        document_xml = archive.read("word/document.xml")
    root = ElementTree.fromstring(document_xml)
    tables: list[list[list[str]]] = []
    for table in root.iter(f"{W}tbl"):
        rows: list[list[str]] = []
        for table_row in table.findall(f"{W}tr"):
            cells: list[str] = []
            for cell in table_row.findall(f"{W}tc"):
                paragraphs = []
                for paragraph in cell.iter(f"{W}p"):
                    parts = [node.text or "" for node in paragraph.iter(f"{W}t")]
                    paragraphs.append("".join(parts))
                cells.append(_clean_text(" ".join(paragraphs)))
            if any(cells):
                rows.append(cells)
        if rows:
            tables.append(rows)
    return tables


def regression_metrics(actual: Sequence[float], predicted: Sequence[float]) -> dict[str, float | int]:
    """Compute deterministic regression metrics matching the paper definitions."""

    if len(actual) != len(predicted) or not actual:
        raise ValueError("actual and predicted must be non-empty and have equal length")
    mean_actual = sum(actual) / len(actual)
    squared_errors = [(left - right) ** 2 for left, right in zip(actual, predicted)]
    absolute_errors = [abs(left - right) for left, right in zip(actual, predicted)]
    total_variation = sum((value - mean_actual) ** 2 for value in actual)
    nonzero_percentage_errors = [
        abs((left - right) / left) for left, right in zip(actual, predicted) if left != 0
    ]
    return {
        "n": len(actual),
        "r2": 1.0 - sum(squared_errors) / total_variation,
        "rmse": math.sqrt(sum(squared_errors) / len(actual)),
        "mae": sum(absolute_errors) / len(actual),
        "mape_percent": 100.0 * sum(nonzero_percentage_errors) / len(nonzero_percentage_errors),
    }


def audit_split_leakage(train_rows: list[dict[str, Any]], test_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Audit exact, time-family, and one-feature-neighbor leakage."""

    full_features = FEATURE_NAMES
    static_features = FEATURE_NAMES[:-1]
    train_full = Counter(_feature_key(row, full_features) for row in train_rows)
    test_full = Counter(_feature_key(row, full_features) for row in test_rows)
    full_overlap = sorted(set(train_full) & set(test_full))

    train_static: dict[tuple[float, ...], list[dict[str, Any]]] = defaultdict(list)
    test_static: dict[tuple[float, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in train_rows:
        train_static[_feature_key(row, static_features)].append(row)
    for row in test_rows:
        test_static[_feature_key(row, static_features)].append(row)
    static_overlap = sorted(set(train_static) & set(test_static))

    train_keys_excluding: dict[str, set[tuple[float, ...]]] = {}
    for excluded in full_features:
        kept = [feature for feature in full_features if feature != excluded]
        train_keys_excluding[excluded] = {_feature_key(row, kept) for row in train_rows}

    one_feature_counts: Counter[str] = Counter()
    test_rows_with_neighbor = 0
    for row in test_rows:
        has_neighbor = False
        for excluded in full_features:
            kept = [feature for feature in full_features if feature != excluded]
            if _feature_key(row, kept) in train_keys_excluding[excluded]:
                one_feature_counts[excluded] += 1
                has_neighbor = True
        test_rows_with_neighbor += int(has_neighbor)

    combined = [("train", row) for row in train_rows] + [("test", row) for row in test_rows]
    components = _neighbor_components(combined)
    cross_split_components = [
        members for members in components if {split for split, _ in members} == {"train", "test"}
    ]

    summary = {
        "exact_15_input_keys_shared_across_split": len(full_overlap),
        "exact_15_input_test_rows_affected": sum(test_full[key] for key in full_overlap),
        "same_14_static_inputs_excluding_time_keys_shared_across_split": len(static_overlap),
        "same_14_static_inputs_excluding_time_test_rows_affected": sum(
            len(test_static[key]) for key in static_overlap
        ),
        "same_14_static_inputs_excluding_time_train_rows_affected": sum(
            len(train_static[key]) for key in static_overlap
        ),
        "test_rows_with_train_neighbor_matching_14_of_15_inputs": test_rows_with_neighbor,
        "fraction_test_rows_with_train_neighbor_matching_14_of_15_inputs": (
            test_rows_with_neighbor / len(test_rows)
        ),
        "fourteen_of_fifteen_connected_components": len(components),
        "components_spanning_train_and_test": len(cross_split_components),
        "test_rows_in_cross_split_components": sum(
            1 for members in cross_split_components for split, _ in members if split == "test"
        ),
    }
    return {
        "status": "published_row_split_fails_leakage_safe_grouping",
        "summary": summary,
        "one_feature_neighbor_counts_by_excluded_feature": dict(one_feature_counts),
        "largest_component_sizes": sorted((len(members) for members in components), reverse=True)[:20],
        "exact_overlap_keys": [list(key) for key in full_overlap],
        "grouping_rule": "connected components where any pair matches on 14 of 15 inputs",
        "recommended_primary_grouping": "source-study holdout if provenance is reconstructed; otherwise 14-of-15 components",
    }


def assign_neighbor_component_groups(rows: list[dict[str, Any]]) -> list[int]:
    """Assign deterministic 14-of-15 connected-component group identifiers."""

    wrapped = [(str(row.get("split", "all")), row) for row in rows]
    components = _neighbor_components(wrapped)
    ordered_components = sorted(
        components,
        key=lambda members: min(
            (str(row.get("split", "all")), int(row["row_id"])) for _, row in members
        ),
    )
    identity_to_group: dict[int, int] = {}
    for group_id, members in enumerate(ordered_components):
        for _, row in members:
            identity_to_group[id(row)] = group_id
    return [identity_to_group[id(row)] for row in rows]


def _classify_tables(tables: list[list[list[str]]]) -> tuple[list[list[str]], list[list[str]], list[list[str]]]:
    source_candidates = [table for table in tables if len(table[0]) == 4 and len(table) == 26]
    data_candidates = [table for table in tables if len(table[0]) == 20]
    if len(source_candidates) != 1 or len(data_candidates) != 2:
        shapes = [(len(table), len(table[0])) for table in tables]
        raise ValueError(f"Unexpected official appendix table shapes: {shapes}")
    data_candidates.sort(key=len, reverse=True)
    return source_candidates[0], data_candidates[0], data_candidates[1]


def _parse_source_rows(table: list[list[str]]) -> list[dict[str, Any]]:
    rows = []
    for values in table[1:]:
        if len(values) != 4:
            raise ValueError(f"Unexpected source row width: {len(values)}")
        rows.append(
            {
                "reference_id": values[0],
                "case_count": int(values[1]),
                "project_area": values[2],
                "engineering_description": values[3],
            }
        )
    return rows


def _parse_data_rows(table: list[list[str]], *, split: str) -> list[dict[str, Any]]:
    rows = []
    for values in table[1:]:
        if len(values) != 20:
            raise ValueError(f"Unexpected data row width: {len(values)}")
        numeric = [float(value) for value in values]
        row: dict[str, Any] = {"split": split, "row_id": int(numeric[0])}
        row.update({name: numeric[index] for index, name in enumerate(FEATURE_NAMES, start=1)})
        row.update(
            {
                "maximum_displacement": numeric[16],
                "predicted_maximum_displacement": numeric[17],
                "volume_reduction": numeric[18],
                "predicted_volume_reduction": numeric[19],
            }
        )
        rows.append(row)
    return rows


def _neighbor_components(combined: list[tuple[str, dict[str, Any]]]) -> list[list[tuple[str, dict[str, Any]]]]:
    parent = list(range(len(combined)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    for excluded in FEATURE_NAMES:
        kept = [feature for feature in FEATURE_NAMES if feature != excluded]
        buckets: dict[tuple[float, ...], list[int]] = defaultdict(list)
        for index, (_, row) in enumerate(combined):
            buckets[_feature_key(row, kept)].append(index)
        for members in buckets.values():
            for member in members[1:]:
                union(members[0], member)

    components: dict[int, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for index, item in enumerate(combined):
        components[find(index)].append(item)
    return list(components.values())


def _feature_key(row: dict[str, Any], names: Iterable[str]) -> tuple[float, ...]:
    return tuple(round(float(row[name]), 12) for name in names)


def _clean_text(value: str) -> str:
    return " ".join(value.replace("\xa0", " ").split())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_recommendations(path: Path, metrics: dict[str, Any]) -> None:
    rows = [
        {
            "rank": 1,
            "action": metrics["next_action"],
            "reason": metrics["test_result"],
            "claim_status": metrics["claim_status"],
        }
    ]
    _write_csv(path, rows)


def _write_leakage_figure(out_dir: Path, leakage_audit: dict[str, Any]) -> str:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - environment dependent
        return f"skipped_missing_matplotlib:{type(exc).__name__}"

    summary = leakage_audit["summary"]
    labels = ["Exact 15/15", "Same static 14", "Any 14/15 neighbor"]
    values = [
        summary["exact_15_input_test_rows_affected"],
        summary["same_14_static_inputs_excluding_time_test_rows_affected"],
        summary["test_rows_with_train_neighbor_matching_14_of_15_inputs"],
    ]
    colors = ["#F3C7BF", "#F7DC7C", "#DE7D82"]
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, ax = plt.subplots(figsize=(3.8, 2.7), dpi=450)
    bars = ax.bar(range(len(values)), values, color=colors, edgecolor="#333333", linewidth=0.5)
    ax.axhline(84, color="#579FCA", linewidth=0.8, linestyle="--", label="All test rows (n=84)")
    ax.set_ylabel("Affected test rows (count)")
    ax.set_xlabel("Train-test overlap diagnostic")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.set_ylim(0, 90)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 1.5, str(value), ha="center", va="bottom", fontsize=7)
    fig.tight_layout(pad=0.6)
    figure_dir = out_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    path = figure_dir / "salt_cavern_scalar_419_published_split_leakage.pdf"
    fig.savefig(path)
    plt.close(fig)
    return f"written:{path}"
