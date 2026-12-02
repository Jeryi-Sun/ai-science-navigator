"""Build broad discovery and joined maturity candidates for R5."""
from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .r5_io import (
    R5DataError,
    artifact_manifest,
    read_json,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from .r5_schema import (
    canonical_problem,
    normalize_space,
    normalize_text,
    record_domain,
    record_topic_id,
    stable_problem_id,
)


_QUESTION_RE = re.compile(
    r"^\s*[\"'`*_]*(what|how|why|can|could|do|does|did|is|are|was|were|will|would|"
    r"should|when|where|which|who)\b",
    re.IGNORECASE,
)
_SURVEY_RE = re.compile(
    r"\b(a review of|literature review|systematic review|narrative review|recent advance|"
    r"recent progress|state[- ]of[- ]the[- ]art|current status of|what is known about)\b",
    re.IGNORECASE,
)
_MACHINE_MATURITY_CATEGORIES = (
    "ai_ready_open",
    "already_ai_mature_and_solved",
    "near_mature",
    "currently_immature",
)
_MACHINE_BOTTLENECK_SCORE_FIELDS = (
    ("data_or_simulator", "data_or_simulator_score"),
    ("objective_function", "objective_clarity_score"),
    ("search_space", "search_space_score"),
    ("incumbent_bottleneck", "incumbent_bottleneck_score"),
    ("evidence_quality", "evidence_quality_score"),
)
_MACHINE_BOTTLENECKS = tuple(name for name, _ in _MACHINE_BOTTLENECK_SCORE_FIELDS)


def discover_reusable_agent1_runs(
    *, agent1_root: Path, output_path: Path, topics_index_path: Path | None = None
) -> dict[str, Any]:
    from ..shared.config import load_science_topics_index

    topics = load_science_topics_index(topics_index_path)
    topics_by_subfield: dict[str, set[str]] = defaultdict(set)
    field_by_subfield: dict[str, str] = {}
    for topic in topics:
        subfield = normalize_space(topic.get("subfield"))
        topic_id = normalize_space(topic.get("topic_id")).upper()
        if subfield and topic_id:
            topics_by_subfield[subfield].add(topic_id)
            field_by_subfield[subfield] = normalize_space(topic.get("field"))

    metadata_by_subfield: dict[str, list[dict[str, Any]]] = defaultdict(list)
    scan_errors: list[dict[str, Any]] = []
    for run_dir in sorted(agent1_root.iterdir() if agent1_root.exists() else []):
        if not run_dir.is_dir():
            continue
        db_path = run_dir / "problem_observatory.sqlite3"
        ranked_path = run_dir / "ranked_clusters.json"
        if not db_path.exists() or not ranked_path.exists():
            continue
        try:
            connection = sqlite3.connect(str(db_path))
            connection.row_factory = sqlite3.Row
            run_row = connection.execute("SELECT * FROM runs LIMIT 1").fetchone()
            connection.close()
            if run_row is None:
                raise R5DataError("missing runs row")
            domains = json.loads(run_row["domains_json"])
            queries = json.loads(run_row["queries_json"])
            filters = json.loads(run_row["filter_options_json"])
            if not isinstance(domains, list) or len(domains) != 1:
                raise R5DataError("expected one subfield per Agent-1 run")
            subfield = normalize_space(domains[0])
            selected_topics = {
                normalize_space(value).upper() for value in (queries.get(subfield) or []) if value
            }
            metadata_by_subfield[subfield].append({
                "run_id": str(run_row["run_id"]),
                "created_at": str(run_row["created_at"]),
                "subfield": subfield,
                "field": field_by_subfield.get(subfield, ""),
                "path": str(ranked_path.resolve()),
                "selected_topics": selected_topics,
                "all_topics": topics_by_subfield.get(subfield, set()),
                "filter_options": filters,
            })
        except Exception as exc:
            scan_errors.append({"run_dir": str(run_dir), "error": str(exc)})

    reusable: list[dict[str, Any]] = []
    excluded_subfields: list[dict[str, Any]] = []
    for subfield, run_rows in sorted(metadata_by_subfield.items()):
        selected_entry: dict[str, Any] | None = None
        attempts: list[dict[str, Any]] = []
        for entry in sorted(run_rows, key=lambda row: (row["created_at"], row["run_id"]), reverse=True):
            reasons: list[str] = []
            all_topics = entry["all_topics"]
            selected_topics = entry["selected_topics"]
            filters = entry["filter_options"]
            if not all_topics:
                reasons.append("subfield_missing_from_topics_index")
            elif selected_topics != all_topics:
                reasons.append(
                    f"partial_topic_coverage:{len(selected_topics)}/{len(all_topics)}"
                )
            if filters.get("require_signal_keyword") is not False:
                reasons.append("signal_keyword_filter_enabled_or_unknown")
            try:
                clusters = _load_cluster_file(Path(entry["path"]))
                backends = {str((cluster.get("score") or {}).get("backend") or "") for cluster in clusters}
                if not clusters:
                    reasons.append("empty_ranked_clusters")
                if backends != {"openrouter"}:
                    reasons.append(f"not_fully_llm_scored:{sorted(backends)}")
            except Exception as exc:
                reasons.append(f"ranked_clusters_error:{exc}")
                clusters = []
            attempts.append({
                "run_id": entry["run_id"],
                "created_at": entry["created_at"],
                "reasons": reasons,
            })
            if not reasons:
                selected_entry = {
                    "run_id": entry["run_id"],
                    "subfield": subfield,
                    "field": entry["field"],
                    "path": entry["path"],
                    "cluster_count": len(clusters),
                    "topic_count": len(all_topics),
                    "config": {
                        "no_hot_topic_selection": True,
                        "no_signal_keyword_filter": True,
                        "top_n": 0,
                        "tractability_threshold": 0,
                        "full_topic_coverage_verified": True,
                    },
                }
                break
        if selected_entry is not None:
            reusable.append(selected_entry)
        else:
            excluded_subfields.append({"subfield": subfield, "attempts": attempts})

    manifest = {
        "manifest_version": "r5-agent1-broad-v1",
        "agent1_root": str(agent1_root.resolve()),
        "topics_index": str((topics_index_path or Path("configs/science_topics_index.json")).resolve()),
        "runs": reusable,
        "excluded_subfields": excluded_subfields,
        "scan_errors": scan_errors,
    }
    write_json(output_path, manifest)
    summary = {
        "subfields_seen": len(metadata_by_subfield),
        "subfields_reusable": len(reusable),
        "subfields_require_recollection": len(excluded_subfields),
        "reusable_cluster_total": sum(int(row["cluster_count"]) for row in reusable),
        "scan_errors": len(scan_errors),
        "output": str(output_path),
    }
    write_json(output_path.with_name("agent1_runs_summary.json"), summary)
    return summary


def _load_cluster_file(path: Path) -> list[dict[str, Any]]:
    data = read_jsonl(path) if path.suffix == ".jsonl" else read_json(path)
    if isinstance(data, dict) and "clusters" in data:
        data = data["clusters"]
    if not isinstance(data, list) or any(not isinstance(row, dict) for row in data):
        raise R5DataError(f"expected cluster list at {path}")
    return data


def _manifest_entries(manifest_path: Path) -> list[dict[str, Any]]:
    data = read_json(manifest_path)
    if isinstance(data, list):
        data = {"runs": data}
    if not isinstance(data, dict) or not isinstance(data.get("runs"), list):
        raise R5DataError("Agent-1 runs manifest must contain a 'runs' list")
    entries: list[dict[str, Any]] = []
    for raw in data["runs"]:
        entry = {"path": raw} if isinstance(raw, str) else dict(raw)
        if not entry.get("path"):
            raise R5DataError("Agent-1 manifest entry is missing path")
        path = Path(entry["path"])
        if not path.is_absolute():
            path = (manifest_path.parent / path).resolve()
        entry["path"] = str(path)
        entries.append(entry)
    if not entries:
        raise R5DataError("Agent-1 runs manifest is empty")
    return entries


def audit_discovery_manifest(manifest_path: Path, output_dir: Path) -> dict[str, Any]:
    entries = _manifest_entries(manifest_path)
    rows: list[dict[str, Any]] = []
    reusable = 0
    for entry in entries:
        path = Path(entry["path"])
        config = entry.get("config") or {}
        reasons: list[str] = []
        if not path.exists():
            reasons.append("missing_ranked_clusters")
            cluster_count = None
        else:
            cluster_count = len(_load_cluster_file(path))
        if config.get("no_hot_topic_selection") is not True:
            reasons.append("hot_topic_selection_not_proven_disabled")
        if config.get("no_signal_keyword_filter") is not True:
            reasons.append("signal_keyword_filter_not_proven_disabled")
        if config.get("top_n") not in (None, 0):
            reasons.append("top_n_truncation_present")
        if config.get("tractability_threshold") not in (None, 0):
            reasons.append("tractability_threshold_present")
        is_reusable = not reasons
        reusable += int(is_reusable)
        rows.append({
            "path": str(path),
            "cluster_count": cluster_count,
            "reusable": is_reusable,
            "reasons": reasons,
            "config": config,
        })
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "manifest": artifact_manifest({"agent1_runs_manifest": manifest_path}),
        "runs_total": len(rows),
        "runs_reusable": reusable,
        "runs_require_recollection": len(rows) - reusable,
        "runs": rows,
    }
    write_json(output_dir / "discovery_audit.json", report)
    return report


def sample_discovery_stability_runs(
    *,
    manifest_path: Path,
    output_path: Path,
    per_field: int = 1,
    seed: int = 20260716,
) -> dict[str, Any]:
    if per_field <= 0:
        raise R5DataError("per_field must be positive")
    import random

    entries = _manifest_entries(manifest_path)
    by_field: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in entries:
        field = normalize_space(entry.get("field"))
        subfield = normalize_space(entry.get("subfield"))
        path = Path(entry["path"])
        if not field or not subfield:
            raise R5DataError("stability sampling requires field and subfield metadata")
        if not path.exists():
            raise R5DataError(f"stability source is missing: {path}")
        by_field[field].append(entry)
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for field in sorted(by_field):
        candidates = sorted(by_field[field], key=lambda row: (row["subfield"], row["path"]))
        rng.shuffle(candidates)
        for entry in candidates[:per_field]:
            path = Path(entry["path"])
            selected.append({
                "audit_id": stable_problem_id(
                    normalize_space(entry.get("subfield")), field, "legacy_stability"
                ),
                "field": field,
                "subfield": normalize_space(entry.get("subfield")),
                "legacy_run_id": normalize_space(entry.get("run_id")) or path.parent.name,
                "legacy_ranked_clusters_path": str(path),
                "legacy_ranked_clusters_sha256": sha256_file(path),
                "legacy_cluster_count": len(_load_cluster_file(path)),
                "legacy_topic_count": int(entry.get("topic_count") or 0),
                "fresh_run_id": "",
                "fresh_ranked_clusters_path": "",
                "audit_status": "pending_fresh_recollection",
            })
    selected.sort(key=lambda row: (row["field"], row["subfield"]))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_path, selected)
    summary = artifact_manifest(
        {"source_manifest": manifest_path, "audit_sample": output_path},
        sample_version="r5-agent1-stability-v1",
        seed=seed,
        per_field=per_field,
        broad_field_count=len(by_field),
        sampled_run_count=len(selected),
        status_counts={"pending_fresh_recollection": len(selected)},
    )
    write_json(output_path.with_name("discovery_stability_sample_manifest.json"), summary)
    return summary


def _discovery_stability_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise R5DataError("discovery stability metrics require non-empty clusters")
    tractability = Counter(_score_value(row, "tractability") for row in rows)
    problems = {normalize_text(canonical_problem(row)) for row in rows if canonical_problem(row)}
    open_count = sum(
        bool(canonical_problem(row))
        and bool(_QUESTION_RE.match(canonical_problem(row)))
        and not bool(_SURVEY_RE.search(canonical_problem(row)))
        and _score_value(row, "evidence_gap") >= 2
        and str((row.get("score") or {}).get("backend") or "") == "openrouter"
        for row in rows
    )
    total = len(rows)
    return {
        "cluster_count": total,
        "low_tractability_count": sum(tractability[level] for level in (0, 1)),
        "low_tractability_share": sum(tractability[level] for level in (0, 1)) / total,
        "open_problem_retention_count": open_count,
        "open_problem_retention_share": open_count / total,
        "tractability_counts": {str(level): tractability[level] for level in range(4)},
        "normalized_problems": problems,
    }


def _jensen_shannon_divergence(
    left_counts: dict[str, int], right_counts: dict[str, int]
) -> float:
    labels = sorted(set(left_counts) | set(right_counts))
    left_total = sum(left_counts.values())
    right_total = sum(right_counts.values())
    if left_total <= 0 or right_total <= 0:
        raise R5DataError("Jensen-Shannon divergence requires positive totals")
    left = [left_counts.get(label, 0) / left_total for label in labels]
    right = [right_counts.get(label, 0) / right_total for label in labels]
    midpoint = [(a + b) / 2 for a, b in zip(left, right)]

    def kl(values: list[float], reference: list[float]) -> float:
        return sum(
            value * math.log2(value / target)
            for value, target in zip(values, reference)
            if value > 0
        )

    return (kl(left, midpoint) + kl(right, midpoint)) / 2


def evaluate_discovery_stability(
    *,
    sample_path: Path,
    fresh_manifest_path: Path,
    output_dir: Path,
    low_tractability_difference_max: float = 0.05,
    open_retention_difference_max: float = 0.10,
    tractability_jsd_max: float = 0.10,
) -> dict[str, Any]:
    for name, threshold in (
        ("low_tractability_difference_max", low_tractability_difference_max),
        ("open_retention_difference_max", open_retention_difference_max),
        ("tractability_jsd_max", tractability_jsd_max),
    ):
        if not 0 <= threshold <= 1:
            raise R5DataError(f"{name} must be in [0, 1]")
    sample = read_jsonl(sample_path)
    if not sample:
        raise R5DataError("discovery stability sample is empty")
    fresh_entries = _manifest_entries(fresh_manifest_path)
    fresh_by_subfield: dict[str, dict[str, Any]] = {}
    for entry in fresh_entries:
        subfield = normalize_space(entry.get("subfield"))
        if not subfield or subfield in fresh_by_subfield:
            raise R5DataError(f"fresh manifest has missing or duplicate subfield: {subfield!r}")
        fresh_by_subfield[subfield] = entry
    expected_subfields = {normalize_space(row.get("subfield")) for row in sample}
    if "" in expected_subfields or not expected_subfields.issubset(fresh_by_subfield):
        missing = sorted(expected_subfields - set(fresh_by_subfield))
        raise R5DataError(f"fresh stability manifest is missing subfields: {missing}")

    per_run: list[dict[str, Any]] = []
    all_legacy: list[dict[str, Any]] = []
    all_fresh: list[dict[str, Any]] = []
    for row in sorted(sample, key=lambda value: (value.get("field", ""), value.get("subfield", ""))):
        subfield = normalize_space(row.get("subfield"))
        fresh = fresh_by_subfield[subfield]
        config = fresh.get("config") or {}
        invariant_failures: list[str] = []
        for key in ("no_hot_topic_selection", "no_signal_keyword_filter"):
            if config.get(key) is not True:
                invariant_failures.append(key)
        if config.get("top_n") not in (None, 0):
            invariant_failures.append("top_n")
        if config.get("tractability_threshold") not in (None, 0):
            invariant_failures.append("tractability_threshold")
        if config.get("full_topic_coverage_verified") is not True:
            invariant_failures.append("full_topic_coverage_verified")
        legacy_rows = _load_cluster_file(Path(row["legacy_ranked_clusters_path"]))
        fresh_rows = _load_cluster_file(Path(fresh["path"]))
        all_legacy.extend(legacy_rows)
        all_fresh.extend(fresh_rows)
        legacy_metrics = _discovery_stability_metrics(legacy_rows)
        fresh_metrics = _discovery_stability_metrics(fresh_rows)
        intersection = legacy_metrics["normalized_problems"] & fresh_metrics["normalized_problems"]
        union = legacy_metrics["normalized_problems"] | fresh_metrics["normalized_problems"]
        per_run.append({
            "audit_id": row.get("audit_id"),
            "field": row.get("field"),
            "subfield": subfield,
            "legacy_run_id": row.get("legacy_run_id"),
            "fresh_run_id": fresh.get("run_id") or Path(fresh["path"]).parent.name,
            "invariant_failures": invariant_failures,
            "legacy_cluster_count": legacy_metrics["cluster_count"],
            "fresh_cluster_count": fresh_metrics["cluster_count"],
            "low_tractability_share_difference": abs(
                legacy_metrics["low_tractability_share"]
                - fresh_metrics["low_tractability_share"]
            ),
            "open_problem_retention_share_difference": abs(
                legacy_metrics["open_problem_retention_share"]
                - fresh_metrics["open_problem_retention_share"]
            ),
            "tractability_jensen_shannon_divergence": _jensen_shannon_divergence(
                legacy_metrics["tractability_counts"], fresh_metrics["tractability_counts"]
            ),
            "normalized_question_exact_jaccard": len(intersection) / len(union) if union else 1.0,
        })

    legacy = _discovery_stability_metrics(all_legacy)
    fresh = _discovery_stability_metrics(all_fresh)
    low_difference = abs(legacy["low_tractability_share"] - fresh["low_tractability_share"])
    open_difference = abs(
        legacy["open_problem_retention_share"] - fresh["open_problem_retention_share"]
    )
    jsd = _jensen_shannon_divergence(
        legacy["tractability_counts"], fresh["tractability_counts"]
    )
    gates = {
        "mandatory_invariants": all(not row["invariant_failures"] for row in per_run),
        "low_tractability_share": low_difference <= low_tractability_difference_max,
        "open_problem_retention_share": open_difference <= open_retention_difference_max,
        "tractability_distribution": jsd <= tractability_jsd_max,
    }
    report = {
        "sample_version": "r5-agent1-stability-v1",
        "sampled_run_count": len(per_run),
        "thresholds": {
            "low_tractability_difference_max": low_tractability_difference_max,
            "open_retention_difference_max": open_retention_difference_max,
            "tractability_jsd_max": tractability_jsd_max,
        },
        "aggregate": {
            "legacy_cluster_count": legacy["cluster_count"],
            "fresh_cluster_count": fresh["cluster_count"],
            "legacy_low_tractability_share": legacy["low_tractability_share"],
            "fresh_low_tractability_share": fresh["low_tractability_share"],
            "low_tractability_share_difference": low_difference,
            "legacy_open_problem_retention_share": legacy["open_problem_retention_share"],
            "fresh_open_problem_retention_share": fresh["open_problem_retention_share"],
            "open_problem_retention_share_difference": open_difference,
            "tractability_jensen_shannon_divergence": jsd,
        },
        "gates": gates,
        "passes": all(gates.values()),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    per_run_path = write_jsonl(output_dir / "per_run.jsonl", per_run)
    report_path = write_json(output_dir / "report.json", report)
    manifest = artifact_manifest(
        {
            "sample": sample_path,
            "fresh_manifest": fresh_manifest_path,
            "per_run": per_run_path,
            "report": report_path,
        },
        sample_version="r5-agent1-stability-v1",
        passes=report["passes"],
        sampled_run_count=len(per_run),
    )
    write_json(output_dir / "manifest.json", manifest)
    return report


def _score_value(row: dict[str, Any], name: str) -> int:
    score = row.get("score") or {}
    try:
        return int(score.get(name) or 0)
    except (TypeError, ValueError):
        return 0


def build_discovery_pool(
    *,
    manifest_path: Path,
    output_path: Path,
    min_evidence_gap: int = 2,
    min_tractability: int = 0,
    require_question_form: bool = True,
    drop_survey: bool = True,
    require_reusable_manifest: bool = True,
) -> dict[str, Any]:
    entries = _manifest_entries(manifest_path)
    selected: dict[str, dict[str, Any]] = {}
    exclusions: list[dict[str, Any]] = []
    input_count = 0

    for entry in entries:
        config = entry.get("config") or {}
        if require_reusable_manifest:
            violations = []
            if config.get("no_hot_topic_selection") is not True:
                violations.append("no_hot_topic_selection")
            if config.get("no_signal_keyword_filter") is not True:
                violations.append("no_signal_keyword_filter")
            if config.get("top_n") not in (None, 0):
                violations.append("top_n")
            if config.get("tractability_threshold") not in (None, 0):
                violations.append("tractability_threshold")
            if violations:
                raise R5DataError(
                    f"manifest entry is not broad-discovery reusable ({', '.join(violations)}): "
                    f"{entry['path']}"
                )
        source_path = Path(entry["path"])
        for source_index, cluster in enumerate(_load_cluster_file(source_path), start=1):
            input_count += 1
            problem = canonical_problem(cluster)
            domain = record_domain(cluster)
            topic_id = record_topic_id(cluster)
            reasons: list[str] = []
            backend = str((cluster.get("score") or {}).get("backend") or "")
            if backend != "openrouter":
                reasons.append("missing_llm_rank_score")
            if not problem:
                reasons.append("missing_problem")
            if _score_value(cluster, "evidence_gap") < min_evidence_gap:
                reasons.append("insufficient_open_problem_evidence")
            if _score_value(cluster, "tractability") < min_tractability:
                reasons.append("below_explicit_tractability_floor")
            if require_question_form and not _QUESTION_RE.match(problem):
                reasons.append("not_question_form")
            if drop_survey and _SURVEY_RE.search(problem):
                reasons.append("survey_or_consensus_phrasing")
            if reasons:
                exclusions.append({
                    "source_path": str(source_path),
                    "source_index": source_index,
                    "problem": problem,
                    "reasons": reasons,
                })
                continue

            item_id = stable_problem_id(problem, domain, topic_id)
            family_id = stable_problem_id(problem, domain, "")
            prior = selected.get(family_id)
            source_record = {
                "source_path": str(source_path),
                "source_index": source_index,
                "topic_id": topic_id,
                "source_run_id": entry.get("run_id") or source_path.parent.name,
                "subfield": entry.get("subfield") or domain,
                "field": entry.get("field") or "",
            }
            if prior is not None:
                prior["_r5"]["source_records"].append(source_record)
                if topic_id and topic_id not in prior["_r5"]["topic_ids"]:
                    prior["_r5"]["topic_ids"].append(topic_id)
                exclusions.append({
                    "source_path": str(source_path),
                    "source_index": source_index,
                    "problem": problem,
                    "reasons": ["duplicate_problem_family"],
                    "kept_item_id": prior["_r5"]["stable_problem_id"],
                })
                continue

            preserved = dict(cluster)
            preserved["canonical_problem"] = problem
            preserved["domain"] = domain
            preserved["topic_id"] = topic_id
            preserved["_r5"] = {
                "stable_problem_id": item_id,
                "problem_family_id": family_id,
                "source_records": [source_record],
                "topic_ids": [topic_id] if topic_id else [],
                "candidate_policy": "open_problem_no_tractability_gate",
                "broad_field": entry.get("field") or "",
                "subfield": entry.get("subfield") or domain,
                "agent1_tractability": _score_value(cluster, "tractability"),
                "agent1_evidence_gap": _score_value(cluster, "evidence_gap"),
            }
            selected[family_id] = preserved

    pool = list(selected.values())
    pool.sort(
        key=lambda row: (
            -_score_value(row, "evidence_gap"),
            _score_value(row, "tractability"),
            normalize_text(canonical_problem(row)),
        )
    )
    for rank, row in enumerate(pool, start=1):
        row["rank"] = rank

    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_path, pool)
    write_jsonl(output_path.with_name("discovery_pool.jsonl"), pool)
    write_jsonl(output_path.with_name("discovery_exclusions.jsonl"), exclusions)
    tractability_counts = Counter(_score_value(row, "tractability") for row in pool)
    summary = {
        "input_clusters": input_count,
        "selected_problem_families": len(pool),
        "excluded_records": len(exclusions),
        "agent1_tractability_distribution": dict(sorted(tractability_counts.items())),
        "min_tractability": min_tractability,
        "min_evidence_gap": min_evidence_gap,
        "top_n_applied": False,
        "output": str(output_path),
    }
    write_json(output_path.with_name("discovery_pool_summary.json"), summary)
    return summary


def _round_robin_by_field(rows: list[dict[str, Any]], n: int, rng: Any) -> list[dict[str, Any]]:
    by_field: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        field = normalize_space((row.get("_r5") or {}).get("broad_field")) or "unknown"
        by_field[field].append(row)
    for values in by_field.values():
        rng.shuffle(values)
    fields = sorted(by_field)
    rng.shuffle(fields)
    selected: list[dict[str, Any]] = []
    while len(selected) < n and fields:
        next_fields: list[str] = []
        for field in fields:
            values = by_field[field]
            if values and len(selected) < n:
                selected.append(values.pop())
            if values:
                next_fields.append(field)
        fields = next_fields
    return selected


def sample_discovery_pool(
    *, input_path: Path, output_path: Path, target_n: int, seed: int = 20260716
) -> dict[str, Any]:
    if target_n <= 0:
        raise R5DataError("target_n must be positive")
    pool = _load_cluster_file(input_path)
    if target_n > len(pool):
        raise R5DataError(f"target_n={target_n} exceeds pool size {len(pool)}")
    import random

    rng = random.Random(seed)
    by_tractability: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in pool:
        value = int((row.get("_r5") or {}).get("agent1_tractability", _score_value(row, "tractability")))
        by_tractability[value].append(row)
    levels = [0, 1, 2, 3]
    base = target_n // len(levels)
    quotas = {level: min(base, len(by_tractability[level])) for level in levels}
    remaining = target_n - sum(quotas.values())
    while remaining > 0:
        progressed = False
        for level in levels:
            capacity = len(by_tractability[level]) - quotas[level]
            if capacity > 0 and remaining > 0:
                quotas[level] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            raise R5DataError("could not allocate discovery sampling quotas")

    selected: list[dict[str, Any]] = []
    for level in levels:
        selected.extend(_round_robin_by_field(by_tractability[level], quotas[level], rng))
    rng.shuffle(selected)
    for rank, row in enumerate(selected, start=1):
        row["rank"] = rank
        row.setdefault("_r5", {})["sampling"] = {
            "seed": seed,
            "stratum": f"agent1_tractability_{int((row.get('_r5') or {}).get('agent1_tractability', 0))}",
            "stratum_population": len(by_tractability[int((row.get("_r5") or {}).get("agent1_tractability", 0))]),
            "stratum_sample": quotas[int((row.get("_r5") or {}).get("agent1_tractability", 0))],
        }
    write_json(output_path, selected)
    write_jsonl(output_path.with_name("discovery_sample.jsonl"), selected)
    fields = Counter(normalize_space((row.get("_r5") or {}).get("broad_field")) or "unknown" for row in selected)
    summary = {
        "pool_rows": len(pool),
        "target_n": target_n,
        "seed": seed,
        "tractability_population": {level: len(by_tractability[level]) for level in levels},
        "tractability_sample": quotas,
        "broad_field_sample": dict(sorted(fields.items())),
        "output": str(output_path),
    }
    write_json(output_path.with_name("discovery_sample_summary.json"), summary)
    return summary


def sample_pre_evidence_queues(
    *,
    input_path: Path,
    output_dir: Path,
    prevalence_sample_size: int = 383,
    enrichment_per_tractability: int = 200,
    pipeline_pilot_per_tractability: int = 5,
    seed: int = 20260716,
) -> dict[str, Any]:
    """Freeze the inexpensive sampling layer before Agent-2/3/Solved calls."""
    for name, value in (
        ("prevalence_sample_size", prevalence_sample_size),
        ("enrichment_per_tractability", enrichment_per_tractability),
        ("pipeline_pilot_per_tractability", pipeline_pilot_per_tractability),
    ):
        if value <= 0:
            raise R5DataError(f"{name} must be positive")
    import random

    pool = _load_cluster_file(input_path)
    by_family: dict[str, dict[str, Any]] = {}
    for row in pool:
        r5_meta = row.get("_r5") or {}
        family_id = normalize_space(r5_meta.get("problem_family_id"))
        item_id = normalize_space(r5_meta.get("stable_problem_id"))
        level = int(r5_meta.get("agent1_tractability", _score_value(row, "tractability")))
        if not family_id or not item_id:
            raise R5DataError("pre-evidence sampling requires stable problem and family IDs")
        if family_id in by_family:
            raise R5DataError(f"duplicate problem family in discovery pool: {family_id}")
        if level not in {0, 1, 2, 3}:
            raise R5DataError(f"invalid Agent-1 tractability for {item_id}: {level}")
        by_family[family_id] = row
    if not by_family:
        raise R5DataError("pre-evidence sampling requires a non-empty discovery pool")

    rng = random.Random(seed)
    by_level: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in by_family.values():
        level = int((row.get("_r5") or {}).get("agent1_tractability"))
        by_level[level].append(row)

    pipeline_pilot: list[dict[str, Any]] = []
    for level in range(4):
        if len(by_level[level]) < pipeline_pilot_per_tractability:
            raise R5DataError(
                f"Agent-1 tractability {level} has only {len(by_level[level])} rows; "
                f"need {pipeline_pilot_per_tractability} for the pipeline pilot"
            )
        pipeline_pilot.extend(
            _round_robin_by_field(
                list(by_level[level]), pipeline_pilot_per_tractability, rng
            )
        )
    pilot_families = {
        normalize_space((row.get("_r5") or {}).get("problem_family_id"))
        for row in pipeline_pilot
    }
    final_population = [
        row for family_id, row in by_family.items() if family_id not in pilot_families
    ]
    if prevalence_sample_size > len(final_population):
        raise R5DataError(
            f"prevalence_sample_size={prevalence_sample_size} exceeds post-pilot "
            f"population {len(final_population)}"
        )
    prevalence = rng.sample(
        sorted(final_population, key=lambda row: (row.get("_r5") or {})["stable_problem_id"]),
        prevalence_sample_size,
    )
    prevalence_families = {
        normalize_space((row.get("_r5") or {}).get("problem_family_id"))
        for row in prevalence
    }
    enrichment_frame = [
        row
        for row in final_population
        if normalize_space((row.get("_r5") or {}).get("problem_family_id"))
        not in prevalence_families
    ]
    enrichment_by_level: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in enrichment_frame:
        enrichment_by_level[int((row.get("_r5") or {}).get("agent1_tractability"))].append(row)
    enrichment: list[dict[str, Any]] = []
    enrichment_counts: dict[int, int] = {}
    enrichment_frame_counts: dict[int, int] = {}
    for level in range(4):
        frame = enrichment_by_level[level]
        if not frame:
            raise R5DataError(f"no enrichment candidates for Agent-1 tractability {level}")
        selected_n = min(enrichment_per_tractability, len(frame))
        enrichment.extend(_round_robin_by_field(list(frame), selected_n, rng))
        enrichment_counts[level] = selected_n
        enrichment_frame_counts[level] = len(frame)

    prevalence_probability = prevalence_sample_size / len(final_population)

    def with_pre_evidence(row: dict[str, Any], role: str) -> dict[str, Any]:
        copied = dict(row)
        copied["_r5"] = dict(row.get("_r5") or {})
        level = int(copied["_r5"]["agent1_tractability"])
        copied["_r5_pre_evidence"] = {
            "sampling_version": "r5-pre-evidence-v1",
            "seed": seed,
            "role": role,
            "agent1_tractability_stratum": level,
            "target_population_n_after_pipeline_pilot": len(final_population),
            "prevalence_inclusion_probability": (
                prevalence_probability if role == "prevalence" else 0.0
            ),
            "enrichment_frame_n_within_stratum": (
                enrichment_frame_counts[level] if role == "enrichment" else 0
            ),
            "enrichment_sample_n_within_stratum": (
                enrichment_counts[level] if role == "enrichment" else 0
            ),
            "enrichment_conditional_probability": (
                enrichment_counts[level] / enrichment_frame_counts[level]
                if role == "enrichment"
                else 0.0
            ),
        }
        return copied

    pilot_rows = [with_pre_evidence(row, "pipeline_pilot") for row in pipeline_pilot]
    prevalence_rows = [with_pre_evidence(row, "prevalence") for row in prevalence]
    enrichment_rows = [with_pre_evidence(row, "enrichment") for row in enrichment]
    final_queue = sorted(
        prevalence_rows + enrichment_rows,
        key=lambda row: (row.get("_r5") or {})["stable_problem_id"],
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "pipeline_pilot": write_jsonl(output_dir / "pipeline_pilot.jsonl", pilot_rows),
        "pipeline_pilot_agent_input": write_json(
            output_dir / "pipeline_pilot.filtered.json", pilot_rows
        ),
        "prevalence_source_sample": write_jsonl(
            output_dir / "prevalence_source_sample.jsonl", prevalence_rows
        ),
        "enrichment_source_sample": write_jsonl(
            output_dir / "enrichment_source_sample.jsonl", enrichment_rows
        ),
        "final_evidence_queue": write_jsonl(
            output_dir / "final_evidence_queue.jsonl", final_queue
        ),
        "final_evidence_agent_input": write_json(
            output_dir / "final_evidence_queue.filtered.json", final_queue
        ),
    }
    manifest = artifact_manifest(
        {"discovery_pool": input_path, **paths},
        sampling_version="r5-pre-evidence-v1",
        seed=seed,
        discovery_pool_n=len(pool),
        pipeline_pilot_n=len(pilot_rows),
        pipeline_pilot_per_tractability=pipeline_pilot_per_tractability,
        target_population_n_after_pipeline_pilot=len(final_population),
        prevalence_sample_n=len(prevalence_rows),
        prevalence_inclusion_probability=prevalence_probability,
        enrichment_requested_per_tractability=enrichment_per_tractability,
        enrichment_frame_counts=enrichment_frame_counts,
        enrichment_sample_counts=enrichment_counts,
        enrichment_n=len(enrichment_rows),
        final_evidence_queue_n=len(final_queue),
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def _join_key(row: dict[str, Any]) -> str:
    return "\x1f".join((normalize_text(canonical_problem(row)), normalize_text(record_domain(row))))


def _stable_join_id(row: dict[str, Any]) -> str:
    return normalize_space(
        row.get("item_id")
        or (row.get("_r5_web_evidence") or {}).get("item_id")
        or (row.get("_r5") or {}).get("stable_problem_id")
    )


def _unique_index(rows: list[dict[str, Any]], source_name: str) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[_join_key(row)].append(row)
    index: dict[str, dict[str, Any]] = {}
    errors: list[dict[str, Any]] = []
    for key, values in grouped.items():
        if not key.strip("\x1f"):
            errors.append({"source": source_name, "error": "empty_join_key", "count": len(values)})
        elif len(values) != 1:
            errors.append({
                "source": source_name,
                "error": "duplicate_join_key",
                "join_key": key,
                "count": len(values),
            })
        else:
            index[key] = values[0]
    return index, errors


def _unique_stable_index(
    rows: list[dict[str, Any]], source_name: str
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    errors: list[dict[str, Any]] = []
    for row in rows:
        item_id = _stable_join_id(row)
        if not item_id:
            errors.append({"source": source_name, "error": "missing_stable_item_id"})
            continue
        grouped[item_id].append(row)
    index: dict[str, dict[str, Any]] = {}
    for item_id, values in grouped.items():
        if len(values) != 1:
            errors.append({
                "source": source_name,
                "error": "duplicate_stable_item_id",
                "item_id": item_id,
                "count": len(values),
            })
        else:
            index[item_id] = values[0]
    return index, errors


def _agent3_scores(row: dict[str, Any]) -> dict[str, Any]:
    fields = (
        "search_space_score",
        "objective_clarity_score",
        "data_or_simulator_score",
        "incumbent_bottleneck_score",
        "evidence_quality_score",
    )
    return {field: row.get(field) for field in fields}


def build_maturity_candidates(
    *,
    discovery_pool_path: Path,
    dossiers_path: Path,
    ranked_path: Path,
    solved_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    discovery = _load_cluster_file(discovery_pool_path)
    dossiers = read_jsonl(dossiers_path)
    ranked = read_jsonl(ranked_path)
    solved = read_jsonl(solved_path)
    stable_join = any(_stable_join_id(row) for row in dossiers + ranked + solved)
    index_fn = _unique_stable_index if stable_join else _unique_index
    dossier_index, errors = index_fn(dossiers, "agent2")
    ranked_index, ranked_errors = index_fn(ranked, "agent3")
    solved_index, solved_errors = index_fn(solved, "solved")
    errors.extend(ranked_errors)
    errors.extend(solved_errors)

    screening_candidates: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    already_solved: list[dict[str, Any]] = []
    for cluster in discovery:
        problem = canonical_problem(cluster)
        domain = record_domain(cluster)
        topic_id = record_topic_id(cluster)
        r5_meta = cluster.get("_r5") or {}
        item_id = str(r5_meta.get("stable_problem_id") or stable_problem_id(problem, domain, topic_id))
        key = item_id if stable_join else _join_key(cluster)
        missing_sources = [
            name
            for name, index in (("agent2", dossier_index), ("agent3", ranked_index), ("solved", solved_index))
            if key not in index
        ]
        if missing_sources:
            errors.append({
                "item_id": item_id,
                "problem": problem,
                "error": "missing_join_source",
                "sources": missing_sources,
            })
            continue
        dossier = dossier_index[key]
        judge = ranked_index[key]
        solved_row = solved_index[key]
        evidence_values = [
            normalize_space(dossier.get("search_space_evidence")),
            normalize_space(dossier.get("objective_function_evidence")),
            normalize_space(dossier.get("data_or_simulator_evidence")),
            normalize_space(dossier.get("current_bottlenecks")),
        ]
        if not any(evidence_values):
            errors.append({
                "item_id": item_id,
                "problem": problem,
                "error": "empty_agent2_dossier_not_a_D_label",
            })
            continue
        try:
            solved_level = int(solved_row.get("solved_level"))
        except (TypeError, ValueError):
            errors.append({"item_id": item_id, "problem": problem, "error": "invalid_solved_level"})
            continue

        row = {
            "item_id": item_id,
            "dataset_name": "prospective_maturity_calibration",
            "broad_domain": domain,
            "broad_field": normalize_space(r5_meta.get("broad_field")) or domain,
            "topic_id": topic_id,
            "problem_family_id": str(r5_meta.get("problem_family_id") or stable_problem_id(problem, domain, "")),
            "problem_description": normalize_space(dossier.get("problem_description")) or problem,
            "research_question": problem,
            "search_space_evidence": evidence_values[0],
            "objective_function_evidence": evidence_values[1],
            "data_or_simulator_evidence": evidence_values[2],
            "incumbent_bottleneck_evidence": evidence_values[3],
            "evidence_provenance_and_limitations": normalize_space(dossier.get("validation_path")),
            "references": dossier.get("references") or [],
            "search_trace": dossier.get("search_trace") or [],
            "agent3_overall_class": normalize_space(judge.get("overall_class")).upper(),
            "agent3_scores": _agent3_scores(judge),
            "agent3_missing_evidence": judge.get("missing_evidence") or [],
            "agent3_recommended_next_step": normalize_space(judge.get("recommended_next_step")),
            "solved_level": solved_level,
            "solved_confidence": float(solved_row.get("confidence") or 0.0),
            "solved_assessed_at": normalize_space(solved_row.get("assessed_at")),
            "requires_solved_review": float(solved_row.get("confidence") or 0.0) < 0.6,
            "source_run_ids": {
                "agent1": [record.get("source_run_id") for record in r5_meta.get("source_records", [])],
                "agent2": str(dossiers_path.parent.name),
                "agent3": str(ranked_path.parent.name),
                "solved": str(solved_path.parent.name),
            },
            "source_cluster_ids": r5_meta.get("source_records") or [],
            "_r5_pre_evidence": dict(cluster.get("_r5_pre_evidence") or {}),
        }
        screening_candidates.append(row)
        if solved_level >= 4:
            row["exclusion_reason"] = "already_solved_level_4_or_5"
            already_solved.append(row)
        else:
            candidates.append(row)

    output_dir.mkdir(parents=True, exist_ok=True)
    candidate_path = output_dir / "candidates.jsonl"
    screening_path = output_dir / "screening_candidates.jsonl"
    error_path = output_dir / "errors.jsonl"
    solved_out = output_dir / "already_solved_external_control.jsonl"
    write_jsonl(candidate_path, candidates)
    write_jsonl(screening_path, screening_candidates)
    write_jsonl(error_path, errors)
    write_jsonl(solved_out, already_solved)
    class_counts = Counter(row["agent3_overall_class"] for row in candidates)
    summary = {
        "join_mode": "stable_item_id" if stable_join else "canonical_problem_domain_legacy",
        "discovery_rows": len(discovery),
        "screening_candidate_rows": len(screening_candidates),
        "candidate_rows": len(candidates),
        "already_solved_rows": len(already_solved),
        "error_rows": len(errors),
        "agent3_preliminary_class_counts": dict(sorted(class_counts.items())),
        "source_manifest": artifact_manifest({
            "discovery_pool": discovery_pool_path,
            "dossiers": dossiers_path,
            "ranked": ranked_path,
            "solved": solved_path,
            "screening_candidates": screening_path,
        }),
    }
    write_json(output_dir / "summary.json", summary)
    return summary


def _machine_maturity_category(row: dict[str, Any]) -> str:
    machine_class = normalize_space(row.get("agent3_overall_class")).upper()
    if machine_class not in {"A", "B", "C", "D"}:
        raise R5DataError(
            f"{normalize_space(row.get('item_id')) or '<empty>'}: "
            f"invalid Agent3 class {machine_class!r}"
        )
    try:
        solved_level = int(row.get("solved_level"))
    except (TypeError, ValueError) as exc:
        raise R5DataError(
            f"{normalize_space(row.get('item_id')) or '<empty>'}: invalid solved_level"
        ) from exc
    if solved_level not in range(1, 6):
        raise R5DataError(
            f"{normalize_space(row.get('item_id')) or '<empty>'}: "
            f"solved_level must be in 1..5"
        )
    if machine_class in {"A", "B"} and solved_level < 4:
        return "ai_ready_open"
    if machine_class in {"A", "B"}:
        return "already_ai_mature_and_solved"
    if machine_class == "C":
        return "near_mature"
    return "currently_immature"


def _machine_bottlenecks(row: dict[str, Any]) -> list[str]:
    item_id = normalize_space(row.get("item_id")) or "<empty>"
    scores = row.get("agent3_scores")
    if not isinstance(scores, dict):
        raise R5DataError(f"{item_id}: agent3_scores must be an object")
    bottlenecks: list[str] = []
    for bottleneck, field in _MACHINE_BOTTLENECK_SCORE_FIELDS:
        try:
            score = int(scores.get(field))
        except (TypeError, ValueError) as exc:
            raise R5DataError(f"{item_id}: invalid {field}") from exc
        if score not in range(1, 6):
            raise R5DataError(f"{item_id}: {field} must be in 1..5")
        if score < 4:
            bottlenecks.append(bottleneck)
    return bottlenecks


def aggregate_maturity_screening(
    *,
    discovery_pool_path: Path,
    part_paths: list[Path],
    output_dir: Path,
    expected_prevalence_n: int | None = None,
    expected_enrichment_n: int | None = None,
) -> dict[str, Any]:
    """Merge formal maturity-screening tranches without mixing sample estimands."""
    if not part_paths:
        raise R5DataError("maturity-screening part list must be non-empty")
    discovery = _load_cluster_file(discovery_pool_path)
    queue_ids: list[str] = []
    queue_role_by_id: dict[str, str] = {}
    for row in discovery:
        item_id = _stable_join_id(row)
        if not item_id:
            raise R5DataError("formal discovery row is missing a stable item ID")
        if item_id in queue_role_by_id:
            raise R5DataError(f"duplicate discovery item_id: {item_id}")
        role = normalize_space((row.get("_r5_pre_evidence") or {}).get("role"))
        if role not in {"prevalence", "enrichment"}:
            raise R5DataError(f"{item_id}: invalid pre-evidence role {role!r}")
        queue_ids.append(item_id)
        queue_role_by_id[item_id] = role

    candidate_by_id: dict[str, dict[str, Any]] = {}
    part_item_counts: dict[str, int] = {}
    for path in part_paths:
        rows = read_jsonl(path)
        part_item_counts[str(path)] = len(rows)
        for row in rows:
            item_id = _stable_join_id(row)
            if not item_id:
                raise R5DataError(f"{path}: screening row is missing item_id")
            if item_id in candidate_by_id:
                raise R5DataError(f"duplicate maturity-screening item_id: {item_id}")
            if item_id not in queue_role_by_id:
                raise R5DataError(f"unexpected maturity-screening item_id: {item_id}")
            role = normalize_space((row.get("_r5_pre_evidence") or {}).get("role"))
            if role != queue_role_by_id[item_id]:
                raise R5DataError(
                    f"{item_id}: pre-evidence role mismatch; "
                    f"queue={queue_role_by_id[item_id]!r}, candidate={role!r}"
                )
            _machine_maturity_category(row)
            _machine_bottlenecks(row)
            missing = row.get("agent3_missing_evidence") or []
            if not isinstance(missing, list):
                raise R5DataError(f"{item_id}: agent3_missing_evidence must be a list")
            candidate_by_id[item_id] = row

    missing_ids = [item_id for item_id in queue_ids if item_id not in candidate_by_id]
    if missing_ids:
        raise R5DataError(
            f"maturity-screening coverage mismatch: missing_count={len(missing_ids)}, "
            f"first_missing={missing_ids[:10]}"
        )
    ordered_rows = [candidate_by_id[item_id] for item_id in queue_ids]

    role_rows: list[dict[str, Any]] = []
    bottleneck_rows: list[dict[str, Any]] = []
    unmapped_missing_rows: list[dict[str, Any]] = []
    for row in ordered_rows:
        for value in row.get("agent3_missing_evidence") or []:
            tag = normalize_space(value)
            if tag and tag not in _MACHINE_BOTTLENECKS:
                unmapped_missing_rows.append({"item_id": row["item_id"], "raw_missing_tag": tag})
    role_summaries: dict[str, dict[str, Any]] = {}
    for role in ("prevalence", "enrichment"):
        rows = [
            row for row in ordered_rows
            if normalize_space((row.get("_r5_pre_evidence") or {}).get("role")) == role
        ]
        class_counts = Counter(normalize_space(row.get("agent3_overall_class")).upper() for row in rows)
        solved_counts = Counter(int(row["solved_level"]) for row in rows)
        category_counts = Counter(_machine_maturity_category(row) for row in rows)
        bottleneck_counts: Counter[str] = Counter()
        cd_count = 0
        for row in rows:
            if normalize_space(row.get("agent3_overall_class")).upper() not in {"C", "D"}:
                continue
            cd_count += 1
            bottleneck_counts.update(_machine_bottlenecks(row))
        role_summaries[role] = {
            "item_count": len(rows),
            "agent3_class_counts": {name: class_counts.get(name, 0) for name in "ABCD"},
            "solved_level_counts": {
                str(level): solved_counts.get(level, 0) for level in range(1, 6)
            },
            "machine_maturity_category_counts": {
                name: category_counts.get(name, 0) for name in _MACHINE_MATURITY_CATEGORIES
            },
            "cd_item_count": cd_count,
            "cd_machine_bottleneck_counts": {
                name: bottleneck_counts.get(name, 0) for name in _MACHINE_BOTTLENECKS
            },
        }
        for category in _MACHINE_MATURITY_CATEGORIES:
            count = category_counts.get(category, 0)
            role_rows.append({
                "sample_role": role,
                "machine_maturity_category": category,
                "count": count,
                "fraction": count / len(rows) if rows else 0.0,
            })
        for bottleneck in _MACHINE_BOTTLENECKS:
            count = bottleneck_counts.get(bottleneck, 0)
            bottleneck_rows.append({
                "sample_role": role,
                "population": "agent3_C_or_D",
                "bottleneck": bottleneck,
                "count": count,
                "fraction_of_cd_items": count / cd_count if cd_count else 0.0,
            })

    expected_role_counts = {
        "prevalence": expected_prevalence_n,
        "enrichment": expected_enrichment_n,
    }
    for role, expected in expected_role_counts.items():
        if expected is None:
            continue
        if expected < 0:
            raise R5DataError(f"expected {role} count must be non-negative")
        actual = int(role_summaries[role]["item_count"])
        if actual != expected:
            raise R5DataError(
                f"formal role coverage mismatch for {role}: expected={expected}, actual={actual}"
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    screening_path = output_dir / "screening_candidates.jsonl"
    maturity_path = output_dir / "machine_maturity_by_role.jsonl"
    bottlenecks_path = output_dir / "machine_bottlenecks_by_role.jsonl"
    unmapped_path = output_dir / "unmapped_agent3_missing_tags.jsonl"
    write_jsonl(screening_path, ordered_rows)
    write_jsonl(maturity_path, role_rows)
    write_jsonl(bottlenecks_path, bottleneck_rows)
    write_jsonl(unmapped_path, unmapped_missing_rows)
    source_files = {"discovery_pool": discovery_pool_path}
    source_files.update({f"part_{index:03d}": path for index, path in enumerate(part_paths, start=1)})
    summary = {
        "join_mode": "stable_item_id",
        "item_count": len(ordered_rows),
        "part_item_counts": part_item_counts,
        "sample_roles": role_summaries,
        "expected_role_counts": expected_role_counts,
        "formal_role_coverage_gate_enforced": any(
            value is not None for value in expected_role_counts.values()
        ),
        "overall_queue_prevalence_estimand_valid": False,
        "publication_prevalence_valid": False,
        "machine_bottleneck_definition": "Agent3 fixed-dimension score below 4",
        "unmapped_agent3_missing_tag_rows": len(unmapped_missing_rows),
        "warning": (
            "The full queue mixes prevalence and enrichment roles. Only the prevalence role "
            "has a population sampling interpretation, and current values are machine-screening "
            "labels rather than adjudicated human truth."
        ),
        "source_manifest": artifact_manifest({
            **source_files,
            "screening_candidates": screening_path,
            "machine_maturity_by_role": maturity_path,
            "machine_bottlenecks_by_role": bottlenecks_path,
            "unmapped_agent3_missing_tags": unmapped_path,
        }),
    }
    write_json(output_dir / "summary.json", summary)
    return summary


def _round_robin_maturity_fields(
    rows: list[dict[str, Any]], target_n: int, rng: Any
) -> list[dict[str, Any]]:
    by_field: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        field = normalize_space(row.get("broad_field") or row.get("broad_domain")) or "unknown"
        by_field[field].append(row)
    for values in by_field.values():
        values.sort(key=lambda row: row["item_id"])
        rng.shuffle(values)
    fields = sorted(by_field)
    rng.shuffle(fields)
    selected: list[dict[str, Any]] = []
    while len(selected) < target_n and fields:
        remaining_fields: list[str] = []
        for field in fields:
            if by_field[field] and len(selected) < target_n:
                selected.append(by_field[field].pop())
            if by_field[field]:
                remaining_fields.append(field)
        fields = remaining_fields
    if len(selected) != target_n:
        raise R5DataError(f"could only sample {len(selected)} of {target_n} maturity items")
    return selected


def _sample_maturity_from_pre_evidence(
    *,
    by_id: dict[str, dict[str, Any]],
    candidates_path: Path,
    output_dir: Path,
    prevalence_sample_size: int,
    balanced_candidate_per_machine_class: int,
    pilot_per_machine_class: int,
    seed: int,
) -> dict[str, Any]:
    import random

    rng = random.Random(seed)
    prevalence = []
    enrichment_open: list[dict[str, Any]] = []
    target_population_ns: set[int] = set()
    prevalence_probabilities: set[float] = set()
    for row in by_id.values():
        pre = row.get("_r5_pre_evidence") or {}
        role = normalize_space(pre.get("role"))
        if role not in {"prevalence", "enrichment"}:
            raise R5DataError(
                f"formal maturity candidates require prevalence/enrichment role; "
                f"item {row['item_id']} has {role!r}"
            )
        target_population_n = int(pre.get("target_population_n_after_pipeline_pilot") or 0)
        if target_population_n <= 0:
            raise R5DataError(f"item {row['item_id']} has no pre-evidence target population")
        target_population_ns.add(target_population_n)
        if role == "prevalence":
            probability = float(pre.get("prevalence_inclusion_probability") or 0.0)
            if probability <= 0:
                raise R5DataError(f"prevalence item {row['item_id']} has no inclusion probability")
            prevalence_probabilities.add(probability)
            prevalence.append(row)
        elif int(row.get("solved_level") or 0) < 4:
            enrichment_open.append(row)
    if len(target_population_ns) != 1 or len(prevalence_probabilities) != 1:
        raise R5DataError("inconsistent pre-evidence population or prevalence probabilities")
    if len(prevalence) != prevalence_sample_size:
        raise R5DataError(
            "prevalence_sample_size must match the frozen pre-evidence sample: "
            f"expected {prevalence_sample_size}, found {len(prevalence)}"
        )

    enrichment_by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in enrichment_open:
        enrichment_by_class[normalize_space(row.get("agent3_overall_class")).upper()].append(row)
    pilot: list[dict[str, Any]] = []
    for machine_class in "ABCD":
        if len(enrichment_by_class[machine_class]) < pilot_per_machine_class:
            raise R5DataError(
                f"enrichment class {machine_class} has only "
                f"{len(enrichment_by_class[machine_class])} open items; "
                f"need {pilot_per_machine_class} for the annotation pilot"
            )
        pilot.extend(
            _round_robin_maturity_fields(
                list(enrichment_by_class[machine_class]), pilot_per_machine_class, rng
            )
        )
    pilot_family_ids = {normalize_space(row.get("problem_family_id")) for row in pilot}
    prevalence_ids = {row["item_id"] for row in prevalence}
    open_final = [
        row
        for row in by_id.values()
        if int(row.get("solved_level") or 0) < 4
        and normalize_space(row.get("problem_family_id")) not in pilot_family_ids
    ]
    final_by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in open_final:
        final_by_class[normalize_space(row.get("agent3_overall_class")).upper()].append(row)

    balanced_ids: set[str] = set()
    balanced_conditional_probability: dict[str, float] = {}
    for machine_class in "ABCD":
        stratum = final_by_class[machine_class]
        prevalence_open = [row for row in stratum if row["item_id"] in prevalence_ids]
        enrichment_available = [row for row in stratum if row["item_id"] not in prevalence_ids]
        target = max(balanced_candidate_per_machine_class, len(prevalence_open))
        additional_n = target - len(prevalence_open)
        if additional_n > len(enrichment_available):
            raise R5DataError(
                f"preliminary class {machine_class} cannot supply {target} open balanced "
                "candidates after the annotation pilot; expand the pre-evidence enrichment"
            )
        additional = (
            _round_robin_maturity_fields(enrichment_available, additional_n, rng)
            if additional_n
            else []
        )
        balanced_ids.update(row["item_id"] for row in prevalence_open + additional)
        for row in prevalence_open:
            balanced_conditional_probability[row["item_id"]] = 1.0
        probability = additional_n / len(enrichment_available) if enrichment_available else 0.0
        for row in additional:
            balanced_conditional_probability[row["item_id"]] = probability

    final_queue_ids = prevalence_ids | balanced_ids
    target_population_n = next(iter(target_population_ns))
    prevalence_probability = next(iter(prevalence_probabilities))

    def with_sampling(row: dict[str, Any], roles: list[str]) -> dict[str, Any]:
        pre = row.get("_r5_pre_evidence") or {}
        return {
            **row,
            "_r5_sampling": {
                "sampling_version": "r5-maturity-annotation-v2",
                "seed": seed,
                "roles": roles,
                "machine_stratum": normalize_space(row.get("agent3_overall_class")).upper(),
                "pre_evidence_role": normalize_space(pre.get("role")),
                "prevalence_population_n": target_population_n,
                "prevalence_inclusion_probability": (
                    float(pre.get("prevalence_inclusion_probability") or 0.0)
                    if "prevalence" in roles
                    else 0.0
                ),
                "pre_evidence_enrichment_conditional_probability": float(
                    pre.get("enrichment_conditional_probability") or 0.0
                ),
                "balanced_candidate_conditional_probability": (
                    balanced_conditional_probability.get(row["item_id"], 0.0)
                ),
            },
        }

    pilot_rows = [with_sampling(row, ["pilot"]) for row in pilot]
    final_rows = [
        with_sampling(
            by_id[item_id],
            [
                role
                for role, included in (
                    ("prevalence", item_id in prevalence_ids),
                    ("balanced_candidate", item_id in balanced_ids),
                )
                if included
            ],
        )
        for item_id in sorted(final_queue_ids)
    ]
    prevalence_rows = [
        row for row in final_rows if "prevalence" in row["_r5_sampling"]["roles"]
    ]
    screening_rows = [with_sampling(row, ["screening_pool"]) for row in by_id.values()]
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "screening_pool": write_jsonl(output_dir / "screening_pool.jsonl", screening_rows),
        "pilot_annotation_queue": write_jsonl(
            output_dir / "pilot_annotation_queue.jsonl", pilot_rows
        ),
        "final_annotation_queue": write_jsonl(
            output_dir / "final_annotation_queue.jsonl", final_rows
        ),
        "prevalence_sample": write_jsonl(
            output_dir / "prevalence_sample.pre_annotation.jsonl", prevalence_rows
        ),
    }
    manifest = artifact_manifest(
        {"candidates": candidates_path, **paths},
        sampling_version="r5-maturity-annotation-v2",
        source_sampling_version="r5-pre-evidence-v1",
        seed=seed,
        evidence_screening_queue_n=len(by_id),
        target_population_n_after_pipeline_pilot=target_population_n,
        pilot_n=len(pilot_rows),
        annotation_pilot_n=len(pilot_rows),
        annotation_pilot_source="enrichment_only",
        pilot_per_machine_class=pilot_per_machine_class,
        prevalence_sample_n=len(prevalence_rows),
        prevalence_inclusion_probability=prevalence_probability,
        prevalence_includes_solved_controls=True,
        balanced_candidate_per_machine_class=balanced_candidate_per_machine_class,
        final_annotation_queue_n=len(final_rows),
        final_queue_machine_class_counts=dict(
            Counter(row["agent3_overall_class"] for row in final_rows)
        ),
        already_solved_prevalence_n=sum(
            int(row.get("solved_level") or 0) >= 4 for row in prevalence_rows
        ),
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def sample_maturity_annotation_queues(
    *,
    candidates_path: Path,
    output_dir: Path,
    prevalence_sample_size: int = 383,
    balanced_candidate_per_machine_class: int = 80,
    pilot_per_machine_class: int = 5,
    seed: int = 20260716,
    require_pre_evidence_roles: bool = True,
) -> dict[str, Any]:
    for name, value in (
        ("prevalence_sample_size", prevalence_sample_size),
        ("balanced_candidate_per_machine_class", balanced_candidate_per_machine_class),
        ("pilot_per_machine_class", pilot_per_machine_class),
    ):
        if value <= 0:
            raise R5DataError(f"{name} must be positive")
    import random

    candidates = read_jsonl(candidates_path)
    by_id: dict[str, dict[str, Any]] = {}
    for row in candidates:
        item_id = normalize_space(row.get("item_id"))
        machine_class = normalize_space(row.get("agent3_overall_class")).upper()
        family_id = normalize_space(row.get("problem_family_id"))
        if not item_id or item_id in by_id:
            raise R5DataError(f"missing or duplicate maturity item_id: {item_id!r}")
        if machine_class not in {"A", "B", "C", "D"}:
            raise R5DataError(f"invalid preliminary maturity class for {item_id}: {machine_class!r}")
        if not family_id:
            raise R5DataError(f"maturity item {item_id} has no problem_family_id")
        by_id[item_id] = row
    if not by_id:
        raise R5DataError("maturity annotation sampling requires non-empty candidates")

    has_pre_evidence = all(bool(row.get("_r5_pre_evidence")) for row in by_id.values())
    if has_pre_evidence:
        return _sample_maturity_from_pre_evidence(
            by_id=by_id,
            candidates_path=candidates_path,
            output_dir=output_dir,
            prevalence_sample_size=prevalence_sample_size,
            balanced_candidate_per_machine_class=balanced_candidate_per_machine_class,
            pilot_per_machine_class=pilot_per_machine_class,
            seed=seed,
        )
    if require_pre_evidence_roles:
        raise R5DataError(
            "formal maturity sampling requires frozen _r5_pre_evidence roles; run "
            "r5-sample-pre-evidence before Agent-2/3/Solved"
        )
    for row in by_id.values():
        if int(row.get("solved_level") or 0) >= 4:
            raise R5DataError(
                f"legacy post-evidence sampling cannot retain solved item {row['item_id']}"
            )

    rng = random.Random(seed)
    by_machine_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in by_id.values():
        by_machine_class[normalize_space(row.get("agent3_overall_class")).upper()].append(row)
    pilot: list[dict[str, Any]] = []
    for machine_class in "ABCD":
        if len(by_machine_class[machine_class]) < pilot_per_machine_class:
            raise R5DataError(
                f"preliminary class {machine_class} has only {len(by_machine_class[machine_class])} "
                f"items; need {pilot_per_machine_class} for pilot"
            )
        pilot.extend(
            _round_robin_maturity_fields(
                by_machine_class[machine_class], pilot_per_machine_class, rng
            )
        )
    pilot_family_ids = {normalize_space(row.get("problem_family_id")) for row in pilot}
    final_population = [
        row for row in by_id.values()
        if normalize_space(row.get("problem_family_id")) not in pilot_family_ids
    ]
    if prevalence_sample_size > len(final_population):
        raise R5DataError(
            f"prevalence_sample_size={prevalence_sample_size} exceeds non-pilot population "
            f"{len(final_population)}"
        )
    prevalence = rng.sample(sorted(final_population, key=lambda row: row["item_id"]), prevalence_sample_size)
    prevalence_ids = {row["item_id"] for row in prevalence}
    prevalence_probability = prevalence_sample_size / len(final_population)

    final_by_machine_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in final_population:
        final_by_machine_class[normalize_space(row.get("agent3_overall_class")).upper()].append(row)
    balanced_candidates: list[dict[str, Any]] = []
    balanced_conditional_probability: dict[str, float] = {}
    for machine_class in "ABCD":
        stratum = final_by_machine_class[machine_class]
        prevalence_in_stratum = [row for row in stratum if row["item_id"] in prevalence_ids]
        non_prevalence = [row for row in stratum if row["item_id"] not in prevalence_ids]
        target = max(balanced_candidate_per_machine_class, len(prevalence_in_stratum))
        additional_n = target - len(prevalence_in_stratum)
        if additional_n > len(non_prevalence):
            raise R5DataError(
                f"preliminary class {machine_class} cannot supply {target} balanced candidates"
            )
        additional = _round_robin_maturity_fields(non_prevalence, additional_n, rng) if additional_n else []
        selected = prevalence_in_stratum + additional
        balanced_candidates.extend(selected)
        for row in prevalence_in_stratum:
            balanced_conditional_probability[row["item_id"]] = 1.0
        conditional_probability = additional_n / len(non_prevalence) if non_prevalence else 0.0
        for row in additional:
            balanced_conditional_probability[row["item_id"]] = conditional_probability
    balanced_ids = {row["item_id"] for row in balanced_candidates}
    final_queue_ids = prevalence_ids | balanced_ids

    def with_sampling(row: dict[str, Any], roles: list[str]) -> dict[str, Any]:
        return {
            **row,
            "_r5_sampling": {
                "seed": seed,
                "roles": roles,
                "machine_stratum": normalize_space(row.get("agent3_overall_class")).upper(),
                "prevalence_population_n": len(final_population),
                "prevalence_inclusion_probability": (
                    prevalence_probability if "prevalence" in roles else 0.0
                ),
                "balanced_candidate_conditional_probability": (
                    balanced_conditional_probability.get(row["item_id"], 0.0)
                ),
            },
        }

    pilot_rows = [with_sampling(row, ["pilot"]) for row in pilot]
    final_rows = [
        with_sampling(
            by_id[item_id],
            [
                role for role, included in (
                    ("prevalence", item_id in prevalence_ids),
                    ("balanced_candidate", item_id in balanced_ids),
                ) if included
            ],
        )
        for item_id in sorted(final_queue_ids)
    ]
    prevalence_rows = [row for row in final_rows if "prevalence" in row["_r5_sampling"]["roles"]]
    screening_rows = [with_sampling(row, ["screening_pool"]) for row in by_id.values()]
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "screening_pool": write_jsonl(output_dir / "screening_pool.jsonl", screening_rows),
        "pilot_annotation_queue": write_jsonl(
            output_dir / "pilot_annotation_queue.jsonl", pilot_rows
        ),
        "final_annotation_queue": write_jsonl(
            output_dir / "final_annotation_queue.jsonl", final_rows
        ),
        "prevalence_sample": write_jsonl(
            output_dir / "prevalence_sample.pre_annotation.jsonl", prevalence_rows
        ),
    }
    manifest = artifact_manifest(
        {"candidates": candidates_path, **paths},
        sampling_version="r5-maturity-annotation-v1",
        seed=seed,
        screening_population_n=len(candidates),
        pilot_n=len(pilot_rows),
        pilot_per_machine_class=pilot_per_machine_class,
        pilot_family_count=len(pilot_family_ids),
        final_population_after_pilot_family_exclusion_n=len(final_population),
        prevalence_sample_n=len(prevalence_rows),
        prevalence_inclusion_probability=prevalence_probability,
        balanced_candidate_per_machine_class=balanced_candidate_per_machine_class,
        final_annotation_queue_n=len(final_rows),
        final_queue_machine_class_counts=dict(Counter(
            row["agent3_overall_class"] for row in final_rows
        )),
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest
