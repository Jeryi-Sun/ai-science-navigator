from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path
from typing import Any

from .models import CandidateProblem, EvidenceDossier, JudgeResult, ProblemCluster, dataclass_to_dict

ClusterEntry = tuple[int, ProblemCluster, EvidenceDossier, JudgeResult]


def _json_text(value: Any) -> str:
    return json.dumps(dataclass_to_dict(value), ensure_ascii=False, default=str)


def write_jsonl(path: str | Path, records: list[Any]) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(_json_text(record) + "\n")
    return output_path


def _csv_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return _json_text(value)
    return value


def write_csv(path: str | Path, records: list[dict[str, Any]], fieldnames: list[str] | None = None) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [dataclass_to_dict(record) for record in records]
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_cell(row.get(key)) for key in fieldnames})
    return output_path


def _create_tables(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS runs (
            run_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            domains_json TEXT NOT NULL,
            providers_json TEXT NOT NULL,
            queries_json TEXT NOT NULL,
            filter_options_json TEXT NOT NULL,
            raw_records_path TEXT,
            sqlite_db_path TEXT,
            review_export_path TEXT,
            judge_provider TEXT NOT NULL DEFAULT 'rules',
            judge_model TEXT,
            judge_temperature REAL NOT NULL DEFAULT 0,
            judge_max_tokens INTEGER NOT NULL DEFAULT 1200,
            offline_sample INTEGER NOT NULL,
            max_queries_per_domain INTEGER NOT NULL,
            max_sources_per_query INTEGER NOT NULL,
            raw_record_count INTEGER NOT NULL,
            source_record_count INTEGER NOT NULL,
            candidate_count INTEGER NOT NULL,
            cluster_count INTEGER NOT NULL,
            ranked_count INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS raw_records (
            run_id TEXT NOT NULL,
            record_index INTEGER NOT NULL,
            domain TEXT,
            domain_index INTEGER,
            query_index INTEGER,
            query TEXT,
            rank_in_query INTEGER,
            provider TEXT,
            record_key TEXT,
            source_id TEXT,
            title TEXT,
            abstract TEXT,
            introduction TEXT,
            url TEXT,
            published_year INTEGER,
            score REAL,
            raw_json TEXT NOT NULL,
            PRIMARY KEY (run_id, record_index)
        );

        CREATE TABLE IF NOT EXISTS candidate_problems (
            run_id TEXT NOT NULL,
            candidate_index INTEGER NOT NULL,
            candidate_problem TEXT NOT NULL,
            domain TEXT NOT NULL,
            topic_id TEXT,
            problem_description TEXT,
            why_it_matters TEXT,
            current_bottleneck TEXT,
            search_space_hint TEXT,
            objective_hint TEXT,
            data_or_simulator_hint TEXT,
            source_ids_json TEXT NOT NULL,
            llm_extracted INTEGER NOT NULL DEFAULT 0,
            scientific_question TEXT,
            question_type TEXT,
            motivation TEXT,
            unresolved_question TEXT,
            future_directions_json TEXT,
            PRIMARY KEY (run_id, candidate_index)
        );

        CREATE TABLE IF NOT EXISTS clusters (
            run_id TEXT NOT NULL,
            cluster_index INTEGER NOT NULL,
            canonical_problem TEXT NOT NULL,
            domain TEXT NOT NULL,
            aliases_json TEXT NOT NULL,
            supporting_source_ids_json TEXT NOT NULL,
            candidate_problems_json TEXT NOT NULL,
            candidate_count INTEGER NOT NULL,
            source_record_count INTEGER NOT NULL,
            PRIMARY KEY (run_id, cluster_index)
        );

        CREATE TABLE IF NOT EXISTS dossiers (
            run_id TEXT NOT NULL,
            cluster_index INTEGER NOT NULL,
            problem_name TEXT NOT NULL,
            domain TEXT NOT NULL,
            problem_description TEXT,
            search_space_evidence TEXT,
            objective_function_evidence TEXT,
            data_or_simulator_evidence TEXT,
            existing_ai_attempts TEXT,
            current_bottlenecks TEXT,
            validation_path TEXT,
            missing_evidence_json TEXT NOT NULL,
            references_json TEXT NOT NULL,
            PRIMARY KEY (run_id, cluster_index)
        );

        CREATE TABLE IF NOT EXISTS judges (
            run_id TEXT NOT NULL,
            cluster_index INTEGER NOT NULL,
            overall_class TEXT NOT NULL,
            search_space_score INTEGER NOT NULL,
            objective_clarity_score INTEGER NOT NULL,
            data_or_simulator_score INTEGER NOT NULL,
            evidence_quality_score INTEGER NOT NULL,
            reasoning TEXT,
            missing_evidence_json TEXT NOT NULL,
            recommended_next_step TEXT,
            confidence REAL NOT NULL,
            incumbent_bottleneck_score INTEGER NOT NULL DEFAULT 0,
            ai_advance_mode TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (run_id, cluster_index)
        );

        CREATE TABLE IF NOT EXISTS ranked_problems (
            run_id TEXT NOT NULL,
            rank_index INTEGER NOT NULL,
            cluster_index INTEGER NOT NULL,
            canonical_problem TEXT NOT NULL,
            domain TEXT NOT NULL,
            overall_class TEXT NOT NULL,
            total_score INTEGER NOT NULL,
            confidence REAL NOT NULL,
            candidate_count INTEGER NOT NULL,
            source_record_count INTEGER NOT NULL,
            PRIMARY KEY (run_id, rank_index)
        );

        CREATE INDEX IF NOT EXISTS idx_raw_records_run_provider ON raw_records(run_id, provider);
        CREATE INDEX IF NOT EXISTS idx_ranked_problems_run_class ON ranked_problems(run_id, overall_class);
        """
    )


def _ensure_runs_columns(connection: sqlite3.Connection) -> None:
    existing_columns = {row[1] for row in connection.execute("PRAGMA table_info(runs)")}
    add_columns = [
        ("judge_provider", "TEXT NOT NULL DEFAULT 'rules'"),
        ("judge_model", "TEXT"),
        ("judge_temperature", "REAL NOT NULL DEFAULT 0"),
        ("judge_max_tokens", "INTEGER NOT NULL DEFAULT 1200"),
    ]
    for column_name, column_definition in add_columns:
        if column_name not in existing_columns:
            connection.execute(f"ALTER TABLE runs ADD COLUMN {column_name} {column_definition}")


def _ensure_candidate_problems_columns(connection: sqlite3.Connection) -> None:
    existing_columns = {row[1] for row in connection.execute("PRAGMA table_info(candidate_problems)")}
    add_columns = [
        ("llm_extracted", "INTEGER NOT NULL DEFAULT 0"),
        ("scientific_question", "TEXT"),
        ("question_type", "TEXT"),
        ("motivation", "TEXT"),
        ("unresolved_question", "TEXT"),
        ("future_directions_json", "TEXT"),
        ("topic_id", "TEXT"),
    ]
    for column_name, column_definition in add_columns:
        if column_name not in existing_columns:
            connection.execute(f"ALTER TABLE candidate_problems ADD COLUMN {column_name} {column_definition}")


def _ensure_raw_records_columns(connection: sqlite3.Connection) -> None:
    existing_columns = {row[1] for row in connection.execute("PRAGMA table_info(raw_records)")}
    if "introduction" not in existing_columns:
        connection.execute("ALTER TABLE raw_records ADD COLUMN introduction TEXT")


def _ensure_judges_columns(connection: sqlite3.Connection) -> None:
    existing_columns = {row[1] for row in connection.execute("PRAGMA table_info(judges)")}
    add_columns = [
        ("incumbent_bottleneck_score", "INTEGER NOT NULL DEFAULT 0"),
        ("ai_advance_mode", "TEXT NOT NULL DEFAULT ''"),
    ]
    for column_name, column_definition in add_columns:
        if column_name not in existing_columns:
            connection.execute(f"ALTER TABLE judges ADD COLUMN {column_name} {column_definition}")


def _delete_existing_run(connection: sqlite3.Connection, run_id: str) -> None:
    for table in (
        "ranked_problems",
        "judges",
        "dossiers",
        "clusters",
        "candidate_problems",
        "raw_records",
        "runs",
    ):
        connection.execute(f"DELETE FROM {table} WHERE run_id = ?", (run_id,))


def _candidate_rows(run_id: str, candidates: list[CandidateProblem]) -> list[tuple[Any, ...]]:
    return [
        (
            run_id,
            candidate_index,
            candidate.candidate_problem,
            candidate.domain,
            candidate.topic_id or None,
            candidate.problem_description,
            candidate.why_it_matters,
            candidate.current_bottleneck,
            candidate.search_space_hint,
            candidate.objective_hint,
            candidate.data_or_simulator_hint,
            _json_text(candidate.source_ids),
            int(candidate.llm_extracted),
            candidate.scientific_question or None,
            candidate.question_type or None,
            candidate.motivation or None,
            candidate.unresolved_question or None,
            _json_text(candidate.future_directions) if candidate.future_directions else None,
        )
        for candidate_index, candidate in enumerate(candidates)
    ]


def write_pipeline_sqlite(
    path: str | Path,
    *,
    run_id: str,
    created_at: str,
    domains: list[str],
    providers: list[str],
    queries_by_domain: dict[str, list[str]],
    filter_options: dict[str, Any],
    raw_records: list[dict[str, Any]],
    source_record_count: int,
    candidate_problems: list[CandidateProblem],
    cluster_entries: list[ClusterEntry],
    ranked_entries: list[ClusterEntry],
    raw_records_path: str | None,
    review_export_path: str | None,
    offline_sample: bool,
    max_queries_per_domain: int,
    max_sources_per_query: int,
    judge_provider: str,
    judge_model: str | None,
    judge_temperature: float,
    judge_max_tokens: int,
) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(output_path) as connection:
        _create_tables(connection)
        _ensure_runs_columns(connection)
        _ensure_candidate_problems_columns(connection)
        _ensure_raw_records_columns(connection)
        _ensure_judges_columns(connection)
        _delete_existing_run(connection, run_id)

        connection.execute(
            """
            INSERT INTO runs (
                run_id, created_at, domains_json, providers_json, queries_json,
                filter_options_json, raw_records_path, sqlite_db_path, review_export_path,
                judge_provider, judge_model, judge_temperature, judge_max_tokens,
                offline_sample, max_queries_per_domain, max_sources_per_query,
                raw_record_count, source_record_count, candidate_count, cluster_count, ranked_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                created_at,
                _json_text(domains),
                _json_text(providers),
                _json_text(queries_by_domain),
                _json_text(filter_options),
                raw_records_path,
                str(output_path),
                review_export_path,
                judge_provider,
                judge_model,
                judge_temperature,
                judge_max_tokens,
                int(offline_sample),
                max_queries_per_domain,
                max_sources_per_query,
                len(raw_records),
                source_record_count,
                len(candidate_problems),
                len(cluster_entries),
                len(ranked_entries),
            ),
        )

        connection.executemany(
            """
            INSERT INTO raw_records (
                run_id, record_index, domain, domain_index, query_index, query,
                rank_in_query, provider, record_key, source_id, title, abstract,
                introduction, url, published_year, score, raw_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    run_id,
                    record_index,
                    record.get("domain"),
                    record.get("domain_index"),
                    record.get("query_index"),
                    record.get("query"),
                    record.get("rank_in_query"),
                    record.get("provider"),
                    record.get("record_key"),
                    record.get("source_id"),
                    record.get("title"),
                    record.get("abstract"),
                    record.get("introduction") or None,
                    record.get("url"),
                    record.get("published_year"),
                    record.get("score"),
                    _json_text(record.get("raw", {})),
                )
                for record_index, record in enumerate(raw_records)
            ],
        )

        connection.executemany(
            """
            INSERT OR IGNORE INTO candidate_problems (
                run_id, candidate_index, candidate_problem, domain, topic_id,
                problem_description, why_it_matters, current_bottleneck, search_space_hint, objective_hint,
                data_or_simulator_hint, source_ids_json,
                llm_extracted, scientific_question, question_type, motivation,
                unresolved_question, future_directions_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            _candidate_rows(run_id, candidate_problems),
        )

        connection.executemany(
            """
            INSERT INTO clusters (
                run_id, cluster_index, canonical_problem, domain, aliases_json,
                supporting_source_ids_json, candidate_problems_json, candidate_count,
                source_record_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    run_id,
                    cluster_index,
                    cluster.canonical.canonical_problem,
                    cluster.canonical.domain,
                    _json_text(cluster.canonical.aliases),
                    _json_text(cluster.canonical.supporting_source_ids),
                    _json_text([candidate.candidate_problem for candidate in cluster.candidates]),
                    len(cluster.candidates),
                    len(cluster.source_records),
                )
                for cluster_index, cluster, _, _ in cluster_entries
            ],
        )

        connection.executemany(
            """
            INSERT INTO dossiers (
                run_id, cluster_index, problem_name, domain, problem_description,
                search_space_evidence, objective_function_evidence, data_or_simulator_evidence,
                existing_ai_attempts, current_bottlenecks, validation_path,
                missing_evidence_json, references_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    run_id,
                    cluster_index,
                    dossier.problem_name,
                    dossier.domain,
                    dossier.problem_description,
                    dossier.search_space_evidence,
                    dossier.objective_function_evidence,
                    dossier.data_or_simulator_evidence,
                    dossier.existing_ai_attempts,
                    dossier.current_bottlenecks,
                    dossier.validation_path,
                    _json_text(dossier.missing_evidence),
                    _json_text(dossier.references),
                )
                for cluster_index, _, dossier, _ in cluster_entries
            ],
        )

        connection.executemany(
            """
            INSERT INTO judges (
                run_id, cluster_index, overall_class, search_space_score,
                objective_clarity_score, data_or_simulator_score, evidence_quality_score,
                reasoning, missing_evidence_json, recommended_next_step, confidence,
                incumbent_bottleneck_score, ai_advance_mode
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    run_id,
                    cluster_index,
                    judge.overall_class,
                    judge.search_space_score,
                    judge.objective_clarity_score,
                    judge.data_or_simulator_score,
                    judge.evidence_quality_score,
                    judge.reasoning,
                    _json_text(judge.missing_evidence),
                    judge.recommended_next_step,
                    judge.confidence,
                    judge.incumbent_bottleneck_score,
                    judge.ai_advance_mode,
                )
                for cluster_index, _, _, judge in cluster_entries
            ],
        )

        connection.executemany(
            """
            INSERT INTO ranked_problems (
                run_id, rank_index, cluster_index, canonical_problem, domain,
                overall_class, total_score, confidence, candidate_count, source_record_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    run_id,
                    rank_index,
                    cluster_index,
                    cluster.canonical.canonical_problem,
                    cluster.canonical.domain,
                    judge.overall_class,
                    judge.search_space_score
                    + judge.objective_clarity_score
                    + judge.data_or_simulator_score
                    + judge.evidence_quality_score,
                    judge.confidence,
                    len(cluster.candidates),
                    len(cluster.source_records),
                )
                for rank_index, (cluster_index, cluster, _, judge) in enumerate(ranked_entries, start=1)
            ],
        )

    return output_path
