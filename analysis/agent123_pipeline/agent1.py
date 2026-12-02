"""Fail-closed normalization and profiling for the frozen Agent1 baseline.

The scientific grain is one ranked Agent1 cluster inside one source run.
``ranked_clusters.json`` is the cluster truth.  Semantic question type is
joined from the same run's SQLite database by *raw exact* equality between
``canonical_problem`` and ``candidate_problems.candidate_problem``.  A missing
or non-unique match is a source-integrity error; this module never guesses from
surface question words or from a cross-run text match.

All public builders are read-only and return ordinary dictionaries/lists so a
CLI can decide how and where to persist the snapshot.
"""

from __future__ import annotations

import csv
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .common import (
    ALL_QUESTION_TYPES,
    AnalysisError,
    classify_question_type,
    entity_key,
    load_json,
    normalize_identity,
    resolve_path,
    safe_div,
)


EXPECTED_RUN_COUNT = 181

SCORE_DIMENSIONS: tuple[str, ...] = (
    "novelty",
    "importance",
    "tractability",
    "evidence_gap",
    "cross_paper_support",
)

_SURVEY_CONTAINS_RE = re.compile(
    r"\b("
    r"a review of|literature review|systematic review|narrative review|"
    r"recent advance|recent progress|recent development|recent trend|"
    r"state of the art|state-of-the-art|"
    r"current state of|current status of|current understanding of|"
    r"what is known about|what do we (currently )?know about|"
    r"unresolved knowledge gap|major (unresolved )?knowledge gap|"
    r"overview of the (literature|field|current)"
    r")\b",
    re.IGNORECASE,
)
_SURVEY_APPLIED_RE = re.compile(
    r"^\s*[\"'`*_]*(how are|how is|how have) "
    r".{0,70}?\b(applied|used|being used|employed|utiliz)",
    re.IGNORECASE,
)


def _required_text(value: Any, *, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AnalysisError(f"{context}: expected non-empty string")
    return value


def _required_int(value: Any, *, context: str) -> int:
    if isinstance(value, bool):
        raise AnalysisError(f"{context}: expected integer, got boolean")
    if isinstance(value, float) and not value.is_integer():
        raise AnalysisError(f"{context}: expected integer, got {value!r}")
    if isinstance(value, str) and not re.fullmatch(r"[+-]?\d+", value.strip()):
        raise AnalysisError(f"{context}: expected integer, got {value!r}")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise AnalysisError(f"{context}: expected integer, got {value!r}") from exc


def _clusters_from_payload(payload: Any, *, context: str) -> list[dict[str, Any]]:
    if isinstance(payload, dict):
        payload = payload.get("clusters")
    if not isinstance(payload, list):
        raise AnalysisError(f"{context}: expected a cluster list")
    rows: list[dict[str, Any]] = []
    for index, value in enumerate(payload):
        if not isinstance(value, dict):
            raise AnalysisError(
                f"{context}: cluster {index} is {type(value).__name__}, not object"
            )
        rows.append(value)
    return rows


def load_filter_summary(
    path: str | Path,
    *,
    expected_run_count: int | None = EXPECTED_RUN_COUNT,
) -> list[dict[str, Any]]:
    """Load the frozen Agent1 run allowlist from ``filter_summary.tsv``.

    The file is the denominator contract, not merely a convenient status log.
    Duplicate run IDs or subfields therefore fail closed.
    """

    source = Path(path)
    required = {"subfield", "run_id", "total", "kept", "pct"}
    try:
        with source.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            fields = set(reader.fieldnames or ())
            if not required.issubset(fields):
                missing = sorted(required - fields)
                raise AnalysisError(
                    f"{source}: filter summary missing columns {missing}"
                )
            result: list[dict[str, Any]] = []
            for line_number, row in enumerate(reader, start=2):
                subfield = _required_text(
                    row.get("subfield"), context=f"{source}:{line_number}.subfield"
                )
                run_id = _required_text(
                    row.get("run_id"), context=f"{source}:{line_number}.run_id"
                )
                total = _required_int(
                    row.get("total"), context=f"{source}:{line_number}.total"
                )
                kept = _required_int(
                    row.get("kept"), context=f"{source}:{line_number}.kept"
                )
                pct_value = _required_int(
                    row.get("pct"), context=f"{source}:{line_number}.pct"
                )
                if total < 0 or kept < 0 or kept > total:
                    raise AnalysisError(
                        f"{source}:{line_number}: invalid total/kept {total}/{kept}"
                    )
                result.append(
                    {
                        "run_subfield": subfield,
                        "run_id": run_id,
                        "expected_full_count": total,
                        "expected_open_count": kept,
                        "reported_open_pct": pct_value,
                    }
                )
    except OSError as exc:
        raise AnalysisError(f"cannot read filter summary {source}: {exc}") from exc

    duplicate_runs = [
        key for key, count in Counter(row["run_id"] for row in result).items()
        if count > 1
    ]
    duplicate_subfields = [
        key
        for key, count in Counter(row["run_subfield"] for row in result).items()
        if count > 1
    ]
    if duplicate_runs or duplicate_subfields:
        raise AnalysisError(
            f"{source}: non-unique frozen runs; duplicate_run_ids={duplicate_runs}, "
            f"duplicate_subfields={duplicate_subfields}"
        )
    if expected_run_count is not None and len(result) != expected_run_count:
        raise AnalysisError(
            f"{source}: expected exactly {expected_run_count} frozen Agent1 runs, "
            f"found {len(result)}"
        )
    return result


def load_topic_catalog(path: str | Path) -> dict[str, dict[str, Any]]:
    """Load the complete OpenAlex topic catalogue keyed by raw topic ID."""

    source = Path(path)
    payload = load_json(source)
    if isinstance(payload, dict):
        payload = payload.get("topics")
    if not isinstance(payload, list):
        raise AnalysisError(f"{source}: topic catalogue must be a list")

    catalog: dict[str, dict[str, Any]] = {}
    for index, value in enumerate(payload):
        if not isinstance(value, dict):
            raise AnalysisError(f"{source}: topic {index} is not an object")
        topic_id = _required_text(
            value.get("topic_id"), context=f"{source}:topic[{index}].topic_id"
        )
        normalized = {
            "topic_id": topic_id,
            "display_name": value.get("display_name") or None,
            "field": value.get("field") or None,
            "subfield": value.get("subfield") or None,
            "openalex_domain": (
                value.get("domain_label") or value.get("domain") or None
            ),
        }
        previous = catalog.get(topic_id)
        if previous is not None and previous != normalized:
            raise AnalysisError(
                f"{source}: conflicting duplicate topic metadata for {topic_id}"
            )
        catalog[topic_id] = normalized
    return catalog


def _read_run_sqlite(
    path: str | Path,
) -> tuple[dict[str, list[str]], dict[str, int]]:
    """Return exact candidate labels and run-level funnel counts read-only."""

    source = Path(path)
    if not source.is_file():
        raise AnalysisError(f"required Agent1 SQLite is missing: {source}")
    connection: sqlite3.Connection | None = None
    try:
        connection = sqlite3.connect(f"file:{source.resolve()}?mode=ro", uri=True)
        candidate_rows = connection.execute(
            "SELECT candidate_problem, question_type FROM candidate_problems"
        ).fetchall()
        run_rows = connection.execute(
            "SELECT raw_record_count, source_record_count, candidate_count "
            "FROM runs"
        ).fetchall()
    except sqlite3.Error as exc:
        raise AnalysisError(f"cannot read Agent1 SQLite {source}: {exc}") from exc
    finally:
        if connection is not None:
            connection.close()

    if len(run_rows) != 1:
        raise AnalysisError(
            f"{source}: expected exactly one runs row, found {len(run_rows)}"
        )
    candidate_index: dict[str, list[str]] = defaultdict(list)
    for row_number, (candidate_problem, question_type) in enumerate(candidate_rows):
        if not isinstance(candidate_problem, str) or not candidate_problem.strip():
            raise AnalysisError(
                f"{source}: candidate row {row_number} has empty candidate_problem"
            )
        raw_type = "" if question_type is None else str(question_type).strip()
        candidate_index[candidate_problem].append(raw_type)

    raw_count, source_count, candidate_count = run_rows[0]
    counts = {
        "raw_record_count": _required_int(
            raw_count, context=f"{source}:runs.raw_record_count"
        ),
        "source_record_count": _required_int(
            source_count, context=f"{source}:runs.source_record_count"
        ),
        "candidate_count": _required_int(
            candidate_count, context=f"{source}:runs.candidate_count"
        ),
        "candidate_table_count": len(candidate_rows),
    }
    return dict(candidate_index), counts


def _score_fields(cluster: Mapping[str, Any], *, context: str) -> dict[str, Any]:
    score = cluster.get("score")
    if not isinstance(score, dict):
        raise AnalysisError(f"{context}.score: expected object")
    result: dict[str, Any] = {}
    for dimension in SCORE_DIMENSIONS:
        result[f"score_{dimension}"] = _required_int(
            score.get(dimension), context=f"{context}.score.{dimension}"
        )
    result["score_total"] = _required_int(
        score.get("total"), context=f"{context}.score.total"
    )
    result["score_backend"] = _required_text(
        score.get("backend"), context=f"{context}.score.backend"
    )
    reasoning = str(score.get("reasoning") or "")
    result["score_reasoning_nonempty"] = bool(reasoning.strip())
    result["score_reasoning_char_count"] = len(reasoning)
    result["score_total_consistent"] = result["score_total"] == sum(
        result[f"score_{dimension}"] for dimension in SCORE_DIMENSIONS
    )
    result["score_dimensions_valid"] = all(
        0 <= result[f"score_{dimension}"] <= 3
        for dimension in SCORE_DIMENSIONS
    )
    return result


def normalize_ranked_cluster(
    cluster: Mapping[str, Any],
    *,
    run_id: str,
    run_subfield: str,
    candidate_index: Mapping[str, Sequence[str]],
    topic_catalog: Mapping[str, Mapping[str, Any]],
    source_index: int,
) -> dict[str, Any]:
    """Normalize one ranked cluster at the frozen within-run observation grain."""

    context = f"run={run_id}, cluster_index={source_index}"
    canonical = _required_text(
        cluster.get("canonical_problem"), context=f"{context}.canonical_problem"
    )
    matches = list(candidate_index.get(canonical, ()))
    if len(matches) != 1:
        raise AnalysisError(
            f"{context}: exact candidate join for canonical_problem returned "
            f"{len(matches)} rows; raw exact equality is required"
        )
    question_type, question_type_raw = classify_question_type(matches[0])

    rank = _required_int(cluster.get("rank"), context=f"{context}.rank")
    cluster_domain = _required_text(
        cluster.get("domain"), context=f"{context}.domain"
    )
    topic_id_value = cluster.get("topic_id")
    topic_id = str(topic_id_value or "").strip()
    topic = topic_catalog.get(topic_id)
    openalex_field = topic.get("field") if topic else None
    openalex_subfield = topic.get("subfield") if topic else None
    openalex_domain = topic.get("openalex_domain") if topic else None

    aliases = cluster.get("aliases") or []
    supporting_source_ids = cluster.get("supporting_source_ids") or []
    if not isinstance(aliases, list) or not isinstance(supporting_source_ids, list):
        raise AnalysisError(f"{context}: aliases/supporting_source_ids must be lists")

    row: dict[str, Any] = {
        "scope": "full",
        "cluster_observation_id": f"{run_id}:{rank}",
        "entity_key": entity_key(cluster_domain, canonical),
        "source_run_id": run_id,
        "source_rank": rank,
        "source_index": source_index,
        "canonical_problem": canonical,
        "run_subfield": run_subfield,
        "cluster_domain": cluster_domain,
        "cluster_domain_run_subfield_mismatch": cluster_domain != run_subfield,
        "topic_id": topic_id or None,
        "topic_catalog_match": topic is not None,
        "topic_display_name": topic.get("display_name") if topic else None,
        "openalex_field": openalex_field,
        "openalex_subfield": openalex_subfield,
        "openalex_domain": openalex_domain,
        "run_subfield_topic_mismatch": (
            None
            if openalex_subfield is None
            else run_subfield != openalex_subfield
        ),
        "question_type": question_type,
        "question_type_raw": question_type_raw,
        "candidate_count": _required_int(
            cluster.get("candidate_count"), context=f"{context}.candidate_count"
        ),
        "source_count": _required_int(
            cluster.get("source_count"), context=f"{context}.source_count"
        ),
        # Raw lists and score reasoning stay in the fingerprinted source JSON;
        # normalized analytical rows retain compact, reproducible metrics.
        "alias_count": len(aliases),
        "supporting_source_id_count": len(supporting_source_ids),
        "open_selected": False,
        "queue_selected": False,
    }
    row.update(_score_fields(cluster, context=context))
    return row


def _assert_open_snapshot_matches(
    selected: Mapping[str, Any],
    full_row: Mapping[str, Any],
    *,
    context: str,
) -> None:
    expected = {
        "rank": full_row["source_rank"],
        "domain": full_row["cluster_domain"],
        "topic_id": full_row["topic_id"] or "",
        "candidate_count": full_row["candidate_count"],
        "source_count": full_row["source_count"],
    }
    actual = {
        "rank": selected.get("rank"),
        "domain": selected.get("domain"),
        "topic_id": selected.get("topic_id") or "",
        "candidate_count": selected.get("candidate_count"),
        "source_count": selected.get("source_count"),
    }
    if actual != expected:
        raise AnalysisError(
            f"{context}: OPEN snapshot disagrees with ranked cluster truth; "
            f"expected={expected!r}, actual={actual!r}"
        )


def load_agent1_run(
    run_spec: Mapping[str, Any],
    *,
    runs_root: str | Path,
    topic_catalog: Mapping[str, Mapping[str, Any]],
    ranked_filename: str = "ranked_clusters.json",
    open_filename: str = "ranked_clusters.open.filtered.json",
    sqlite_filename: str = "problem_observatory.sqlite3",
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Load and reconcile one frozen run, returning manifest/full/open rows."""

    run_id = str(run_spec["run_id"])
    run_subfield = str(run_spec["run_subfield"])
    run_dir = Path(runs_root) / run_id
    ranked_path = run_dir / ranked_filename
    open_path = run_dir / open_filename
    sqlite_path = run_dir / sqlite_filename

    full_payload = load_json(ranked_path)
    full_clusters = _clusters_from_payload(full_payload, context=str(ranked_path))
    open_payload = load_json(open_path)
    open_clusters = _clusters_from_payload(open_payload, context=str(open_path))
    expected_full = int(run_spec["expected_full_count"])
    expected_open = int(run_spec["expected_open_count"])
    if len(full_clusters) != expected_full or len(open_clusters) != expected_open:
        raise AnalysisError(
            f"run={run_id}: filter_summary reconciliation failed; "
            f"full {len(full_clusters)}!={expected_full} or "
            f"open {len(open_clusters)}!={expected_open}"
        )

    candidate_index, sqlite_counts = _read_run_sqlite(sqlite_path)
    full_rows = [
        normalize_ranked_cluster(
            cluster,
            run_id=run_id,
            run_subfield=run_subfield,
            candidate_index=candidate_index,
            topic_catalog=topic_catalog,
            source_index=index,
        )
        for index, cluster in enumerate(full_clusters)
    ]

    full_by_rank: dict[int, dict[str, Any]] = {}
    for row in full_rows:
        rank = int(row["source_rank"])
        if rank in full_by_rank:
            raise AnalysisError(f"run={run_id}: duplicate ranked cluster rank {rank}")
        full_by_rank[rank] = row
        row["open_rule_eligible"] = not _open_rule_failures(row)

    open_rows: list[dict[str, Any]] = []
    open_ids: set[str] = set()
    for index, selected in enumerate(open_clusters):
        selected_rank = _required_int(
            selected.get("rank"), context=f"run={run_id}, open_index={index}.rank"
        )
        canonical = _required_text(
            selected.get("canonical_problem"),
            context=f"run={run_id}, open_index={index}.canonical_problem",
        )
        full_row = full_by_rank.get(selected_rank)
        if full_row is None:
            raise AnalysisError(
                f"run={run_id}, open_index={index}: OPEN rank {selected_rank} "
                "has no ranked-cluster truth row"
            )
        if canonical != full_row["canonical_problem"]:
            raise AnalysisError(
                f"run={run_id}, open_index={index}: OPEN canonical_problem "
                f"does not raw-exact match ranked rank {selected_rank}"
            )
        _assert_open_snapshot_matches(
            selected, full_row, context=f"run={run_id}, open_index={index}"
        )
        observation_id = str(full_row["cluster_observation_id"])
        if observation_id in open_ids:
            raise AnalysisError(
                f"run={run_id}, open_index={index}: duplicate OPEN ranked row "
                f"{observation_id}"
            )
        selected_row = dict(full_row)
        selected_row["scope"] = "open"
        selected_row["open_selected"] = True
        open_rows.append(selected_row)
        open_ids.add(observation_id)

    for row in full_rows:
        row["open_selected"] = row["cluster_observation_id"] in open_ids

    eligible_ids = {
        str(row["cluster_observation_id"])
        for row in full_rows
        if row["open_rule_eligible"]
    }
    if open_ids != eligible_ids:
        false_positive = sorted(open_ids - eligible_ids)
        false_negative = sorted(eligible_ids - open_ids)
        raise AnalysisError(
            f"run={run_id}: OPEN snapshot does not reproduce the frozen rule; "
            f"false_positive={len(false_positive)} sample={false_positive[:3]}, "
            f"false_negative={len(false_negative)} sample={false_negative[:3]}"
        )

    manifest = {
        **dict(run_spec),
        **sqlite_counts,
        "run_dir": str(run_dir),
        "ranked_path": str(ranked_path),
        "open_path": str(open_path),
        "sqlite_path": str(sqlite_path),
        "full_cluster_count": len(full_rows),
        "open_cluster_count": len(open_rows),
    }
    return manifest, full_rows, open_rows


def _queue_source_order(row: Mapping[str, Any]) -> tuple[Any, ...]:
    # Mirrors sample_subfields_for_agent2.py: files sorted by run path, then
    # each subfield sorted by descending total before exact canonical dedup.
    return (
        str(row["source_run_id"]),
        -int(row["score_total"]),
        int(row["source_index"]),
    )


def normalize_queue_rows(
    queue_path: str | Path,
    open_rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Reconstruct source-run provenance for the combined Agent2 queue."""

    source = Path(queue_path)
    queue_clusters = _clusters_from_payload(load_json(source), context=str(source))
    candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in sorted(open_rows, key=_queue_source_order):
        key = str(row["canonical_problem"]).strip()
        candidates[key].append(row)
    first_source = {key: values[0] for key, values in candidates.items()}

    queue_rows: list[dict[str, Any]] = []
    seen_queue_keys: set[str] = set()
    for position, cluster in enumerate(queue_clusters, start=1):
        canonical = _required_text(
            cluster.get("canonical_problem"),
            context=f"{source}:queue_position={position}.canonical_problem",
        )
        key = canonical.strip()
        if key in seen_queue_keys:
            raise AnalysisError(
                f"{source}: duplicate exact queue canonical at position {position}: {key!r}"
            )
        seen_queue_keys.add(key)
        source_row = first_source.get(key)
        if source_row is None:
            raise AnalysisError(
                f"{source}: queue item has no frozen OPEN source: {canonical!r}"
            )
        if canonical != source_row["canonical_problem"]:
            raise AnalysisError(
                f"{source}: queue canonical is not the raw-exact first-source "
                f"value for dedup key {key!r}"
            )
        expected_topic = source_row.get("topic_id") or ""
        expected_domain = source_row.get("cluster_domain")
        if (
            (cluster.get("topic_id") or "") != expected_topic
            or cluster.get("domain") != expected_domain
        ):
            raise AnalysisError(
                f"{source}: queue source reconstruction disagrees for {canonical!r}; "
                f"expected domain/topic={expected_domain!r}/{expected_topic!r}"
            )
        row = dict(source_row)
        row.update(
            {
                "scope": "queue",
                "open_selected": True,
                "queue_selected": True,
                "queue_position": position,
                "queue_source_candidate_count": len(candidates[key]),
                "queue_source_ambiguous": len(candidates[key]) > 1,
                "queue_source_question_types": sorted(
                    {str(value["question_type"]) for value in candidates[key]}
                ),
                "queue_source_type_conflict": len(
                    {str(value["question_type"]) for value in candidates[key]}
                )
                > 1,
            }
        )
        queue_rows.append(row)
    missing_queue_keys = sorted(set(first_source) - seen_queue_keys)
    if missing_queue_keys:
        raise AnalysisError(
            f"{source}: queue omits {len(missing_queue_keys)} unique frozen OPEN "
            f"canonicals; sample={missing_queue_keys[:3]}"
        )
    return queue_rows


def _mark_queue_selection(
    full_rows: Sequence[dict[str, Any]],
    open_rows: Sequence[dict[str, Any]],
    queue_rows: Sequence[Mapping[str, Any]],
) -> None:
    selected_ids = {row["cluster_observation_id"] for row in queue_rows}
    for row in full_rows:
        row["queue_selected"] = row["cluster_observation_id"] in selected_ids
    for row in open_rows:
        row["queue_selected"] = row["cluster_observation_id"] in selected_ids


def _retention_row(
    dimension: str,
    value: Any,
    full_count: int,
    open_count: int,
    queue_count: int,
) -> dict[str, Any]:
    return {
        "dimension": dimension,
        "value": value,
        "full_count": full_count,
        "open_count": open_count,
        "queue_count": queue_count,
        "open_retention_rate": safe_div(open_count, full_count),
        "queue_from_open_retention_rate": safe_div(queue_count, open_count),
        "queue_from_full_retention_rate": safe_div(queue_count, full_count),
    }


def build_retention_table(
    full_rows: Sequence[Mapping[str, Any]],
    open_rows: Sequence[Mapping[str, Any]],
    queue_rows: Sequence[Mapping[str, Any]],
    *,
    dimension: str,
) -> list[dict[str, Any]]:
    """Build comparable full → OPEN → queue counts for one dimension."""

    missing_label = "(missing)"

    def counts(rows: Iterable[Mapping[str, Any]]) -> Counter[Any]:
        return Counter(
            row.get(dimension)
            if row.get(dimension) not in (None, "")
            else missing_label
            for row in rows
        )

    full_counts = counts(full_rows)
    open_counts = counts(open_rows)
    queue_counts = counts(queue_rows)
    values = set(full_counts) | set(open_counts) | set(queue_counts)
    if dimension == "question_type":
        values.update(ALL_QUESTION_TYPES)
        order = {value: index for index, value in enumerate(ALL_QUESTION_TYPES)}
        ordered_values = sorted(values, key=lambda value: (order.get(value, 999), str(value)))
    else:
        ordered_values = sorted(values, key=str)
    return [
        _retention_row(
            dimension,
            value,
            full_counts[value],
            open_counts[value],
            queue_counts[value],
        )
        for value in ordered_values
    ]


def build_agent1_tables(
    full_rows: Sequence[Mapping[str, Any]],
    open_rows: Sequence[Mapping[str, Any]],
    queue_rows: Sequence[Mapping[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    overall = [
        _retention_row(
            "overall", "all", len(full_rows), len(open_rows), len(queue_rows)
        )
    ]
    return {
        # Row-level table is intentionally exposed for multi-dimensional
        # figures (field × semantic type, hierarchy plots).  OPEN/queue
        # membership stays on the full-grain row as boolean flags.
        "agent1_rows": list(full_rows),
        "agent1_overall": overall,
        "agent1_field": build_retention_table(
            full_rows, open_rows, queue_rows, dimension="openalex_field"
        ),
        "agent1_subfield": build_retention_table(
            full_rows, open_rows, queue_rows, dimension="openalex_subfield"
        ),
        "agent1_run_subfield": build_retention_table(
            full_rows, open_rows, queue_rows, dimension="run_subfield"
        ),
        # Explicit alias retained for callers that want the taxonomy source
        # named in the table key rather than implied by ``agent1_subfield``.
        "agent1_topic_subfield": build_retention_table(
            full_rows, open_rows, queue_rows, dimension="openalex_subfield"
        ),
        "agent1_question_type": build_retention_table(
            full_rows, open_rows, queue_rows, dimension="question_type"
        ),
    }


def build_agent1_funnel(
    run_manifest: Sequence[Mapping[str, Any]],
    full_rows: Sequence[Mapping[str, Any]],
    open_rows: Sequence[Mapping[str, Any]],
    queue_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    counts = {
        "raw_records": sum(int(row["raw_record_count"]) for row in run_manifest),
        "source_records": sum(
            int(row["source_record_count"]) for row in run_manifest
        ),
        "candidate_problems": sum(
            int(row["candidate_count"]) for row in run_manifest
        ),
        "clusters": len(full_rows),
        "open_clusters": len(open_rows),
        "agent2_queue": len(queue_rows),
    }
    stages: list[dict[str, Any]] = []
    previous: int | None = None
    for stage, count in counts.items():
        stages.append(
            {
                "stage": stage,
                "count": count,
                "retention_from_previous": (
                    None if previous is None else safe_div(count, previous)
                ),
            }
        )
        previous = count
    return {"counts": counts, "stages": stages}


def _is_survey_question(problem: str) -> bool:
    return bool(_SURVEY_CONTAINS_RE.search(problem)) or bool(
        _SURVEY_APPLIED_RE.match(problem)
    )


def _open_rule_failures(row: Mapping[str, Any]) -> list[str]:
    failures: list[str] = []
    if row.get("score_backend") != "openrouter":
        failures.append("backend_not_openrouter")
    if int(row.get("score_tractability") or 0) < 2:
        failures.append("tractability_lt_2")
    if int(row.get("score_evidence_gap") or 0) != 3:
        failures.append("evidence_gap_ne_3")
    if int(row.get("score_total") or 0) < 12:
        failures.append("total_lt_12")
    if _is_survey_question(str(row.get("canonical_problem") or "")):
        failures.append("survey_phrase")
    return failures


def _duplicate_profile(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    exact = Counter(str(row.get("canonical_problem") or "") for row in rows)
    normalized = Counter(
        normalize_identity(row.get("canonical_problem") or "") for row in rows
    )
    return {
        "row_count": len(rows),
        "exact_duplicate_rows": sum(count - 1 for count in exact.values() if count > 1),
        "exact_duplicate_keys": sum(count > 1 for count in exact.values()),
        "normalized_duplicate_rows": sum(
            count - 1 for count in normalized.values() if count > 1
        ),
        "normalized_duplicate_keys": sum(
            count > 1 for count in normalized.values()
        ),
    }


def build_agent1_qa(
    run_manifest: Sequence[Mapping[str, Any]],
    full_rows: Sequence[Mapping[str, Any]],
    open_rows: Sequence[Mapping[str, Any]],
    queue_rows: Sequence[Mapping[str, Any]],
    funnel: Mapping[str, Any],
) -> dict[str, Any]:
    type_counts = Counter(str(row["question_type"]) for row in full_rows)
    invalid_raw = Counter(
        str(row["question_type_raw"])
        for row in full_rows
        if row["question_type"] == "invalid"
    )
    backend_counts = Counter(str(row["score_backend"]) for row in full_rows)
    full_rule_failures = Counter(
        reason for row in full_rows for reason in _open_rule_failures(row)
    )
    open_failures = Counter(
        reason for row in open_rows for reason in _open_rule_failures(row)
    )
    topic_unmapped = sum(not bool(row["topic_catalog_match"]) for row in full_rows)
    topic_mismatch = sum(
        row["run_subfield_topic_mismatch"] is True for row in full_rows
    )
    cluster_run_mismatch = sum(
        bool(row["cluster_domain_run_subfield_mismatch"]) for row in full_rows
    )
    single_source = sum(int(row["source_count"]) == 1 for row in full_rows)
    single_source_cross_ge2 = sum(
        int(row["source_count"]) == 1
        and int(row["score_cross_paper_support"]) >= 2
        for row in full_rows
    )
    candidate_sum = sum(int(row["candidate_count"]) for row in full_rows)
    expected_candidates = int(funnel["counts"]["candidate_problems"])
    candidate_table_sum = sum(
        int(row["candidate_table_count"]) for row in run_manifest
    )
    queue_type_conflicts = sum(
        bool(row.get("queue_source_type_conflict")) for row in queue_rows
    )
    warnings = {
        "invalid_question_type_rows": type_counts.get("invalid", 0),
        "missing_question_type_rows": type_counts.get("missing", 0),
        "topic_unmapped_rows": topic_unmapped,
        "run_subfield_topic_mismatch_rows": topic_mismatch,
        "cluster_domain_run_subfield_mismatch_rows": cluster_run_mismatch,
        "score_total_mismatch_rows": sum(
            not bool(row["score_total_consistent"]) for row in full_rows
        ),
        "score_dimension_invalid_rows": sum(
            not bool(row["score_dimensions_valid"]) for row in full_rows
        ),
        "source_count_zero_rows": sum(
            int(row["source_count"]) == 0 for row in full_rows
        ),
        "single_source_cross_support_ge2_rows": single_source_cross_ge2,
        "open_rule_violation_rows": sum(
            bool(_open_rule_failures(row)) for row in open_rows
        ),
        "candidate_count_reconciliation_delta": candidate_sum - expected_candidates,
        "candidate_table_reconciliation_delta": (
            candidate_table_sum - expected_candidates
        ),
        "queue_semantic_type_conflict_rows": queue_type_conflicts,
    }
    return {
        "status": "pass" if not any(warnings.values()) else "warn",
        "run_count": len(run_manifest),
        "exact_candidate_join": {
            "joined_rows": len(full_rows),
            "zero_match_rows": 0,
            "multiple_match_rows": 0,
        },
        "candidate_reconciliation": {
            "runs_candidate_count": expected_candidates,
            "sqlite_candidate_table_count": candidate_table_sum,
            "ranked_cluster_candidate_count_sum": candidate_sum,
            "sqlite_minus_runs_delta": candidate_table_sum - expected_candidates,
            "ranked_minus_runs_delta": candidate_sum - expected_candidates,
        },
        "question_type_counts": dict(type_counts),
        "invalid_question_type_raw_counts": dict(invalid_raw),
        "score_backend_counts": dict(backend_counts),
        "topic_mapping": {
            "mapped_rows": len(full_rows) - topic_unmapped,
            "unmapped_rows": topic_unmapped,
            "run_subfield_topic_mismatch_rows": topic_mismatch,
            "run_subfield_topic_mismatch_rate": safe_div(
                topic_mismatch, len(full_rows)
            ),
            "cluster_domain_run_subfield_mismatch_rows": cluster_run_mismatch,
            "cluster_domain_run_subfield_mismatch_rate": safe_div(
                cluster_run_mismatch, len(full_rows)
            ),
        },
        "source_support": {
            "single_source_rows": single_source,
            "single_source_rate": safe_div(single_source, len(full_rows)),
            "single_source_cross_support_ge2_rows": single_source_cross_ge2,
            "single_source_cross_support_ge2_rate": safe_div(
                single_source_cross_ge2, single_source
            ),
        },
        "open_filter": {
            "rule": {
                "backend": "openrouter",
                "minimum_tractability": 2,
                "evidence_gap": 3,
                "minimum_total": 12,
                "drop_survey": True,
            },
            "eligible_full_rows": sum(
                bool(row.get("open_rule_eligible")) for row in full_rows
            ),
            "selected_open_rows": len(open_rows),
            "full_exclusion_reason_counts": dict(full_rule_failures),
            "selected_failure_reason_counts": dict(open_failures),
            "false_positive_rows": 0,
            "false_negative_rows": 0,
        },
        "duplicates": {
            "full": _duplicate_profile(full_rows),
            "open": _duplicate_profile(open_rows),
            "queue": _duplicate_profile(queue_rows),
        },
        "queue_provenance": {
            "open_rows_before_exact_canonical_dedup": len(open_rows),
            "queue_rows_after_exact_canonical_dedup": len(queue_rows),
            "deduplicated_open_rows": len(open_rows) - len(queue_rows),
            "ambiguous_source_rows": sum(
                bool(row.get("queue_source_ambiguous")) for row in queue_rows
            ),
            "semantic_type_conflict_rows": queue_type_conflicts,
            "max_source_candidate_count": max(
                (int(row.get("queue_source_candidate_count") or 0) for row in queue_rows),
                default=0,
            ),
        },
        "warnings": warnings,
    }


def build_agent1_analysis(
    *,
    runs_root: str | Path,
    filter_summary_path: str | Path,
    topic_catalog_path: str | Path,
    queue_path: str | Path,
    expected_run_count: int | None = EXPECTED_RUN_COUNT,
    ranked_filename: str = "ranked_clusters.json",
    open_filename: str = "ranked_clusters.open.filtered.json",
    sqlite_filename: str = "problem_observatory.sqlite3",
) -> dict[str, Any]:
    """Build the complete in-memory Agent1 normalized analysis package."""

    run_specs = load_filter_summary(
        filter_summary_path, expected_run_count=expected_run_count
    )
    topic_catalog = load_topic_catalog(topic_catalog_path)
    manifests: list[dict[str, Any]] = []
    full_rows: list[dict[str, Any]] = []
    open_rows: list[dict[str, Any]] = []
    for run_spec in run_specs:
        manifest, run_full, run_open = load_agent1_run(
            run_spec,
            runs_root=runs_root,
            topic_catalog=topic_catalog,
            ranked_filename=ranked_filename,
            open_filename=open_filename,
            sqlite_filename=sqlite_filename,
        )
        manifests.append(manifest)
        full_rows.extend(run_full)
        open_rows.extend(run_open)

    queue_rows = normalize_queue_rows(queue_path, open_rows)
    _mark_queue_selection(full_rows, open_rows, queue_rows)
    funnel = build_agent1_funnel(
        manifests, full_rows, open_rows, queue_rows
    )
    tables = build_agent1_tables(full_rows, open_rows, queue_rows)
    qa = build_agent1_qa(
        manifests, full_rows, open_rows, queue_rows, funnel
    )
    return {
        "run_manifest": manifests,
        "rows": {"full": full_rows, "open": open_rows, "queue": queue_rows},
        "tables": tables,
        "funnel": funnel,
        "qa": qa,
    }


def build_agent1_from_config(
    config: Mapping[str, Any],
    *,
    project_root: str | Path,
    expected_run_count: int | None = EXPECTED_RUN_COUNT,
) -> dict[str, Any]:
    """Resolve ``config/mainline.json`` paths and build the Agent1 package."""

    agent1 = config.get("agent1")
    if not isinstance(agent1, Mapping):
        raise AnalysisError("config.agent1 must be an object")
    topic_catalog = config.get("topic_catalog")
    if not topic_catalog:
        raise AnalysisError("config.topic_catalog is required")
    required = ("runs_root", "filter_summary", "agent2_queue")
    missing = [key for key in required if not agent1.get(key)]
    if missing:
        raise AnalysisError(f"config.agent1 missing required keys: {missing}")
    return build_agent1_analysis(
        runs_root=resolve_path(project_root, agent1["runs_root"]),
        filter_summary_path=resolve_path(project_root, agent1["filter_summary"]),
        topic_catalog_path=resolve_path(project_root, topic_catalog),
        queue_path=resolve_path(project_root, agent1["agent2_queue"]),
        expected_run_count=expected_run_count,
        ranked_filename=str(agent1.get("ranked_filename") or "ranked_clusters.json"),
        open_filename=str(
            agent1.get("open_filename") or "ranked_clusters.open.filtered.json"
        ),
        sqlite_filename=str(
            agent1.get("sqlite_filename") or "problem_observatory.sqlite3"
        ),
    )
