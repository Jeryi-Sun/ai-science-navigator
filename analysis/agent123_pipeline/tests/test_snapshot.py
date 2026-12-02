from __future__ import annotations

import pytest

from analysis.agent123_pipeline.common import AnalysisError
from analysis.agent123_pipeline.snapshot import (
    snapshot_artifact_groups,
    snapshot_artifact_inventory,
    snapshot_artifact_role,
)


def test_snapshot_artifact_inventory_uses_relative_published_paths(tmp_path) -> None:
    root = tmp_path / ".semantic-v6.building-example"
    paths = [
        root / "figures" / "field_details" / "field_01.png",
        root / "figures" / "field_details" / "source_data" / "field_01.csv",
        root / "figures" / "hierarchy.html",
        root / "reports" / "index.html",
        root / "tables" / "question_type.csv",
    ]
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(path.name, encoding="utf-8")

    inventory = snapshot_artifact_inventory(paths, root)
    assert [row["path"] for row in inventory] == sorted(
        path.relative_to(root).as_posix() for path in paths
    )
    assert all(row["path"] == row["source_id"] for row in inventory)
    assert all(".building-" not in row["path"] for row in inventory)
    roles = {row["path"]: row["role"] for row in inventory}
    assert roles["figures/field_details/source_data/field_01.csv"] == "figure_source_data"
    assert roles["figures/hierarchy.html"] == "figure_html"
    assert roles["reports/index.html"] == "report_html"
    assert roles["tables/question_type.csv"] == "table"

    groups = snapshot_artifact_groups(inventory)
    assert groups["figure_html"] == ["figures/hierarchy.html"]
    assert groups["report_html"] == ["reports/index.html"]


def test_snapshot_artifact_inventory_rejects_files_outside_snapshot(tmp_path) -> None:
    root = tmp_path / "snapshot"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    with pytest.raises(AnalysisError, match="outside snapshot root"):
        snapshot_artifact_inventory([outside], root)


@pytest.mark.parametrize(
    ("path", "role"),
    [
        ("figures/source_data/a.csv", "figure_source_data"),
        ("figures/field_details/source_data/a.csv", "figure_source_data"),
        ("figures/a.pdf", "figure"),
        ("audits/artifact_index.csv", "audit"),
        ("reports/readme.md", "report_markdown"),
        ("other/file.bin", "snapshot_artifact"),
    ],
)
def test_snapshot_artifact_role(path: str, role: str) -> None:
    assert snapshot_artifact_role(path) == role
