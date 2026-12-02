"""Snapshot source inventory and immutability checks."""

from __future__ import annotations

import csv
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from .common import (
    AnalysisError,
    SourceFingerprint,
    assert_source_unchanged,
    fingerprint_source,
    resolve_path,
)


@dataclass(frozen=True)
class Agent1RunSpec:
    subfield: str
    run_id: str
    total: int
    kept: int
    pct: float
    run_dir: Path
    ranked_path: Path
    open_path: Path
    sqlite_path: Path


def load_agent1_run_specs(
    project_root: Path, agent1_config: Mapping[str, Any]
) -> list[Agent1RunSpec]:
    summary_path = resolve_path(project_root, agent1_config["filter_summary"])
    runs_root = resolve_path(project_root, agent1_config["runs_root"])
    specs: list[Agent1RunSpec] = []
    try:
        with summary_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            required = {"subfield", "run_id", "total", "kept", "pct"}
            if not required.issubset(reader.fieldnames or []):
                raise AnalysisError(
                    f"filter summary missing columns {sorted(required)}: {summary_path}"
                )
            for row in reader:
                run_dir = runs_root / row["run_id"]
                specs.append(
                    Agent1RunSpec(
                        subfield=row["subfield"],
                        run_id=row["run_id"],
                        total=int(row["total"]),
                        kept=int(row["kept"]),
                        pct=float(row["pct"]),
                        run_dir=run_dir,
                        ranked_path=run_dir / agent1_config["ranked_filename"],
                        open_path=run_dir / agent1_config["open_filename"],
                        sqlite_path=run_dir / agent1_config["sqlite_filename"],
                    )
                )
    except OSError as exc:
        raise AnalysisError(f"cannot read Agent1 filter summary {summary_path}: {exc}") from exc
    if not specs:
        raise AnalysisError(f"Agent1 filter summary is empty: {summary_path}")
    run_ids = [spec.run_id for spec in specs]
    subfields = [spec.subfield for spec in specs]
    if len(set(run_ids)) != len(run_ids):
        raise AnalysisError("duplicate Agent1 run_id in filter summary")
    if len(set(subfields)) != len(subfields):
        raise AnalysisError("duplicate Agent1 subfield in filter summary")
    return specs


def source_inventory(
    project_root: Path,
    config: Mapping[str, Any],
    agent1_specs: Iterable[Agent1RunSpec],
) -> list[tuple[str, str, Path]]:
    sources: list[tuple[str, str, Path]] = [
        (
            "topic_catalog",
            "taxonomy",
            resolve_path(project_root, config["topic_catalog"]),
        ),
        (
            "agent1_filter_summary",
            "agent1_manifest",
            resolve_path(project_root, config["agent1"]["filter_summary"]),
        ),
        (
            "agent2_input",
            "agent2_universe",
            resolve_path(project_root, config["agent2"]["input"]),
        ),
    ]
    for spec in agent1_specs:
        sources.extend(
            [
                (f"agent1:{spec.run_id}:ranked", "agent1_full", spec.ranked_path),
                (f"agent1:{spec.run_id}:open", "agent1_open", spec.open_path),
                (f"agent1:{spec.run_id}:sqlite", "agent1_types", spec.sqlite_path),
            ]
        )
    for source in config.get("agent2", {}).get("sources", []):
        sources.append(
            (
                f"agent2:{source['source_id']}",
                "agent2_output",
                resolve_path(project_root, source["path"]),
            )
        )
    for source in config.get("agent3", {}).get("managed_runs", []):
        base = resolve_path(project_root, source["path"])
        if base.is_dir():
            for name, role in (
                ("run_manifest.json", "agent3_manifest"),
                ("assessments.jsonl", "agent3_assessments"),
                ("ranked.jsonl", "agent3_ranked"),
            ):
                candidate = base / name
                if candidate.is_file():
                    sources.append((f"agent3:{source['source_id']}:{name}", role, candidate))
        else:
            sources.append((f"agent3:{source['source_id']}", "agent3_source", base))
    legacy_root_value = config.get("agent3", {}).get("legacy_inventory_root")
    if legacy_root_value:
        legacy_root = resolve_path(project_root, legacy_root_value)
        if not legacy_root.is_dir():
            raise AnalysisError(
                f"Agent3 legacy inventory root is missing: {legacy_root}"
            )
        for run_dir in sorted(path for path in legacy_root.iterdir() if path.is_dir()):
            for name in (
                "run_manifest.json",
                "ranked.jsonl",
                "assessments.jsonl",
                "failures.jsonl",
            ):
                candidate = run_dir / name
                if candidate.is_file():
                    sources.append(
                        (
                            f"agent3_inventory:{run_dir.name}:{name}",
                            "agent3_excluded_inventory",
                            candidate,
                        )
                    )
    return sources


def fingerprint_inventory(
    sources: Iterable[tuple[str, str, Path]], max_workers: int = 4
) -> list[SourceFingerprint]:
    source_list = list(sources)

    def run(item: tuple[str, str, Path]) -> SourceFingerprint:
        source_id, role, path = item
        return fingerprint_source(source_id, role, path)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        fingerprints = list(pool.map(run, source_list))
    return sorted(fingerprints, key=lambda item: item.source_id)


def verify_inventory_unchanged(
    fingerprints: Iterable[SourceFingerprint], max_workers: int = 4
) -> None:
    values = list(fingerprints)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        list(pool.map(assert_source_unchanged, values))


def snapshot_artifact_role(relative_path: str | Path) -> str:
    """Classify a published snapshot file from its snapshot-relative path."""

    value = Path(relative_path).as_posix().lstrip("./")
    suffix = Path(value).suffix.casefold()
    if value.startswith("figures/") and (
        value.startswith("figures/source_data/") or "/source_data/" in value
    ):
        return "figure_source_data"
    if value.startswith("figures/"):
        return "figure_html" if suffix == ".html" else "figure"
    if value.startswith("reports/"):
        if suffix == ".html":
            return "report_html"
        if suffix == ".md":
            return "report_markdown"
        return "report"
    if value.startswith("tables/"):
        return "table"
    if value.startswith("audits/"):
        return "audit"
    return "snapshot_artifact"


def snapshot_artifact_inventory(
    paths: Iterable[str | Path], root: str | Path
) -> list[dict[str, Any]]:
    """Fingerprint output files with stable snapshot-relative identifiers.

    Output snapshots are first assembled in a ``.building-*`` directory and
    then atomically renamed.  Absolute build-directory paths therefore become
    invalid after publication.  Both ``path`` and ``source_id`` in this
    inventory intentionally use the same snapshot-relative POSIX path.
    """

    snapshot_root = Path(root).resolve()
    unique: dict[str, Path] = {}
    for supplied in paths:
        candidate = Path(supplied)
        if not candidate.is_absolute():
            candidate = snapshot_root / candidate
        resolved = candidate.resolve()
        try:
            relative = resolved.relative_to(snapshot_root).as_posix()
        except ValueError as exc:
            raise AnalysisError(
                f"snapshot artifact is outside snapshot root: {resolved}"
            ) from exc
        if not resolved.is_file():
            raise AnalysisError(f"snapshot artifact is missing: {resolved}")
        unique[relative] = resolved

    inventory: list[dict[str, Any]] = []
    for relative, resolved in sorted(unique.items()):
        fingerprint = fingerprint_source(
            relative, snapshot_artifact_role(relative), resolved
        ).to_dict()
        fingerprint["source_id"] = relative
        fingerprint["path"] = relative
        inventory.append(fingerprint)
    return inventory


def snapshot_artifact_groups(
    inventory: Iterable[Mapping[str, Any]],
) -> dict[str, list[str]]:
    """Return deterministic role-to-path navigation for a manifest."""

    grouped: dict[str, list[str]] = defaultdict(list)
    for row in inventory:
        role = str(row.get("role") or "snapshot_artifact")
        path = str(row.get("path") or row.get("source_id") or "")
        if path:
            grouped[role].append(path)
    return {
        role: sorted(set(paths))
        for role, paths in sorted(grouped.items())
    }


__all__ = [
    "Agent1RunSpec",
    "fingerprint_inventory",
    "load_agent1_run_specs",
    "snapshot_artifact_groups",
    "snapshot_artifact_inventory",
    "snapshot_artifact_role",
    "source_inventory",
    "verify_inventory_unchanged",
]
