"""Auditable source-study reconstruction for the public 419-case benchmark."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .scalar_419_benchmark import FEATURE_NAMES, assign_neighbor_component_groups


SOURCE_CASE_COUNTS = {
    1: 25, 2: 8, 3: 15, 4: 6, 5: 6, 6: 7, 7: 6, 8: 15, 9: 2,
    10: 5, 11: 1, 12: 30, 13: 52, 14: 6, 15: 6, 16: 8, 17: 25,
    18: 35, 19: 12, 20: 30, 21: 15, 22: 30, 23: 12, 24: 37, 25: 25,
}

# Components are deterministic under the checksum-locked train.csv + test.csv
# ordering. Each assignment is supported jointly by the manifest case count and
# the source description's geometry/depth/volume signature.
SOURCE_COMPONENTS = {
    1: (4,),
    2: (42, 64),
    3: (1, 52, 73, 79, 81),
    4: (15, 24, 31, 66),
    5: (36, 51, 71, 74, 80, 82),
    6: (46, 50, 54, 62, 68, 76, 84),
    7: (25,),
    8: (18, 27, 58),
    9: (77,),
    10: (39,),
    11: (63,),
    12: (7, 9, 21, 28, 37, 47),
    13: (2, 3, 5, 11, 12, 22, 30, 55, 69, 72, 75),
    14: (57,),
    15: (32,),
    16: (34, 65),
    17: (20, 43, 59, 67),
    18: (29, 35, 44, 45, 49),
    19: (17,),
    20: (0,),
    21: (23, 56, 61, 70, 78, 83),
    22: (6, 19, 33, 41, 53),
    23: (8, 13, 38, 60),
    24: (10, 16, 26, 40, 48),
    25: (14,),
}

SOURCE_EVIDENCE = {
    1: "Jintan 700-780 m semi-ellipsoid/hemisphere; component depth 740 m, volume 10.4e4 m3, 25 cases",
    2: "Yunying K3/K4 two-layer caverns; paired component depths 555/701 m, 8 cases",
    3: "Pingdingshan horizontal elliptical design family; depth 1000 m geometry sweep, 15 cases",
    4: "Jintan multi-step horizontal cavern geometry/volume sweep at 1050 m, 6 cases",
    5: "Pingdingshan SSTW at 1800 m; aspect/pillar family, 6 cases",
    6: "Ningjin ultra-deep cavern at about 2841 m and volume 37e4 m3, 7 pressure cases",
    7: "Huasu shallow cavern at 350 m and volume 13.5e4 m3, 6 pillar cases",
    8: "Pingdingshan 1600 m cavern, volume 72.35e4 m3, 15 pressure cases",
    9: "Jintan long-axis cavern family at 1130 m, 2 cases",
    10: "Jintan cavern top 1018 m and volume 25.63e4 m3, 5 time cases",
    11: "singleton Sanshui project; sole remaining one-case source signature",
    12: "Jintan SSTW family near 1055 m, volume 6.58e4 m3, 30 pressure-time cases",
    13: "Qianjiang high-count family at depth 1888 m, volume 68e4 m3, exactly 52 cases",
    14: "Jintan micro-leak project at 860 m, volume 21e4 m3, 6 pressure cases",
    15: "Huaian UHSC at 1251 m, volume 264e4 m3, 6 cases",
    16: "Jintan West-1/West-2 paired cavern signatures, 4 cases each",
    17: "horizontal ellipsoid aspect/pillar geometry family at 830 m, exactly 25 cases",
    18: "Huaian depth-operation family spanning 900-2500 m, exactly 35 cases",
    19: "Jintan adjacent SPR caverns at 930 m, 12 cases",
    20: "Qianjiang cavern top 1962.5 m and volume about 20.5e4 m3, exactly 30 cases",
    21: "horizontal cavern centered at 650 m with adjustable volume, 15 cases",
    22: "Anhui shallow-burial depth sweep 100-500 m, exactly 30 cases",
    23: "Jintan large-spacing two-well volumes 22/36/54/80e4 m3, exactly 12 cases",
    24: "saddle cavern bottom 1000 m and volume 30.2e4 m3, exactly 37 cases",
    25: "injection-production study at 730 m and volume 33.6e4 m3, exactly 25 cases",
}


def reconstruct_source_studies(rows: list[dict[str, Any]]) -> list[int]:
    """Return source IDs only when every manifest/component constraint closes."""

    components = assign_neighbor_component_groups(rows)
    inverse: dict[int, int] = {}
    for source_id, source_components in SOURCE_COMPONENTS.items():
        for component in source_components:
            if component in inverse:
                raise RuntimeError(f"Component {component} assigned twice")
            inverse[component] = source_id
    observed_components = set(components)
    if set(inverse) != observed_components or observed_components != set(range(85)):
        raise RuntimeError(
            f"Source map/component mismatch: missing={sorted(observed_components-set(inverse))} "
            f"extra={sorted(set(inverse)-observed_components)}"
        )
    source_ids = [inverse[component] for component in components]
    observed_counts = Counter(source_ids)
    if dict(sorted(observed_counts.items())) != SOURCE_CASE_COUNTS:
        raise RuntimeError(
            f"Source case counts do not match manifest: {dict(sorted(observed_counts.items()))}"
        )
    return source_ids


def audit_source_studies(*, train_csv: Path, test_csv: Path, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = _read_rows(train_csv) + _read_rows(test_csv)
    components = assign_neighbor_component_groups(rows)
    source_ids = reconstruct_source_studies(rows)
    assignments = []
    for row, component, source_id in zip(rows, components, source_ids):
        assignments.append(
            {
                "source_split": row["split"],
                "row_id": row["row_id"],
                "component_id": component,
                "source_study_id": source_id,
                "assignment_status": "reconstructed_from_manifest_count_and_engineering_signature",
            }
        )
    profiles = []
    for source_id in sorted(SOURCE_CASE_COUNTS):
        indices = [index for index, value in enumerate(source_ids) if value == source_id]
        profile: dict[str, Any] = {
            "source_study_id": source_id,
            "case_count": len(indices),
            "component_ids": ";".join(map(str, SOURCE_COMPONENTS[source_id])),
            "evidence": SOURCE_EVIDENCE[source_id],
        }
        for feature in FEATURE_NAMES:
            values = np.asarray([float(rows[index][feature]) for index in indices])
            profile[f"{feature}_min"] = float(values.min())
            profile[f"{feature}_max"] = float(values.max())
        profiles.append(profile)
    data_hashes = {"train_csv_sha256": _sha256(train_csv), "test_csv_sha256": _sha256(test_csv)}
    metrics = {
        "status": "source_study_reconstruction_completed",
        "direction": "salt-cavern scalar long-term stability prediction",
        "claim_status": "source_study_holdout_data_gate_passed_pending_model_evaluation",
        "paper_claim_status": "not_field_sota_claim",
        "valid_field_sota_exceedance": False,
        "sota_claim_allowed": False,
        "rows_assigned": len(assignments),
        "source_studies": len(SOURCE_CASE_COUNTS),
        "components_covered": len(set(components)),
        "manifest_counts_exact": True,
        "component_partition_exact": True,
        "data_hashes": data_hashes,
        "next_action": "run preregistered source-study-grouped baselines and frozen candidate; retain component protocol as secondary",
    }
    _write_csv(out_dir / "source_study_assignments.csv", assignments)
    _write_csv(out_dir / "source_study_profiles.csv", profiles)
    _write_json(out_dir / "metrics.json", metrics)
    _write_json(
        out_dir / "sota_comparison.json",
        {
            "claim_status": metrics["claim_status"],
            "valid_field_sota_exceedance": False,
            "sota_claim_allowed": False,
            "reason": "This artifact reconstructs the stronger split unit but trains no model.",
        },
    )
    _write_json(
        out_dir / "run_config.json",
        {
            "source_case_counts": SOURCE_CASE_COUNTS,
            "source_components": SOURCE_COMPONENTS,
            "source_evidence": SOURCE_EVIDENCE,
            "data_hashes": data_hashes,
            "this_artifact_trains_ai_models": False,
        },
    )
    _write_csv(
        out_dir / "recommendations.csv",
        [{"rank": 1, "action": metrics["next_action"], "claim_status": metrics["claim_status"]}],
    )
    metrics["figure_status"] = _write_figure(out_dir)
    _write_json(out_dir / "metrics.json", metrics)
    return metrics


def _read_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["row_id"] = int(row["row_id"])
        for feature in FEATURE_NAMES:
            row[feature] = float(row[feature])
    return rows


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Refusing to write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_figure(out_dir: Path) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [str(source) for source in SOURCE_CASE_COUNTS]
    values = [SOURCE_CASE_COUNTS[source] for source in SOURCE_CASE_COUNTS]
    colors = ["#579FCA" if value >= 25 else "#B4DDF4" for value in values]
    plt.rcParams.update({"font.family": "Arial", "font.size": 7, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6.0, 2.8), dpi=450)
    ax.bar(range(len(values)), values, color=colors, edgecolor="#333333", linewidth=0.4)
    ax.set_xlabel("Reconstructed source study ID")
    ax.set_ylabel("Cases (count)")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout(pad=0.6)
    figure_dir = out_dir / "figures"
    figure_dir.mkdir(exist_ok=True)
    path = figure_dir / "salt_cavern_scalar_419_source_study_counts.pdf"
    fig.savefig(path)
    plt.close(fig)
    return f"written:{path}"
