"""Fail-closed, resumable General Solution managed run."""
from __future__ import annotations

import fcntl
import json
import logging
import math
import os
import re
import socket
import threading
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from ..gap_agent.retry_policy import validate_gap_api_settings
from ..shared.http_utils import safe_url_identity, sanitize_diagnostic
from ..shared.models import GeneralSolutionAssessment, GeneralSolutionKeyPaper
from ..shared.settings import ApiSettings
from ..solved_agent.openalex_client import OpenAlexClient, OpenAlexHttpError, OpenAlexQuotaExhausted
from .assessor import assess_from_evidence, validate_recovered_evidence
from .exporter import write_csv, write_json, write_summary
from .fulltext import MIN_FULLTEXT_CHARS, FulltextResourceError, fetch_current_fulltext
from .inputs import LoadedInput, load_input_records
from .llm import (
    PROMPT_VERSION,
    QUERY_ANCHOR_POLICY,
    RETRIEVAL_INTENTS,
    SCHEMA_VERSION,
    ExactModelMismatchError,
    GeneralSolutionLLM,
    LLMAuthenticationError,
    LLMServiceError,
    llm_retry_backoff,
)
from .retrieval import RetrievalPacket, retrieve_candidates
from .recovery import interruptible_waits, is_recoverable_service_error, probe_services
from .web_evidence import WEB_EVIDENCE_POLICY, recover_abstract


RUBRIC_VERSION = "general-solution-rubric-v5"
MANIFEST_VERSION = "general-solution-manifest-v7"
RAW_VERSION = "general-solution-raw-v7"
ASSESSMENT_VERSION = "general-solution-assessment-v1"
ASSESSMENT_CANDIDATES_PER_INTENT = 5
ASSESSMENT_CANDIDATES_MAX = 10
ASSESSMENT_QUERY_LIMITS = {
    "exact_task_solution:primary": 5,
    "core_subproblem_solution:primary": 5,
}
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunOptions:
    input_path: str | Path
    run_id: str
    output_root: str | Path = "runs/general_solution"
    env_file: str | Path | None = None
    expected_count: int | None = None
    retrieval_cutoff: str | None = None
    concurrency: int = 1
    resume: bool = False
    allow_llm_endpoint_change: bool = False
    allow_abstract_on_fulltext_failure: bool = False
    recover_web_evidence: bool = False
    continue_on_item_error: bool = False
    auto_recover: bool = False
    recovery_interval_seconds: int = 3600
    failed_item_retry_rounds: int = 0


Retrieve = Callable[[dict[str, str], list[dict[str, str]], str], RetrievalPacket]


def _assessment_shortlist(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep a bounded, query-balanced shortlist without collapsing exact variants."""

    selected_indices: set[int] = set()
    has_query_ranks = any(
        isinstance(candidate.get("retrieval_query_ranks"), dict)
        and candidate["retrieval_query_ranks"]
        for candidate in candidates
    )
    rank_sources = (
        ASSESSMENT_QUERY_LIMITS
        if has_query_ranks
        else {intent: ASSESSMENT_CANDIDATES_PER_INTENT for intent in RETRIEVAL_INTENTS}
    )
    rank_field = "retrieval_query_ranks" if has_query_ranks else "retrieval_ranks"
    for source, limit in rank_sources.items():
        ranked: list[tuple[int, int]] = []
        for index, candidate in enumerate(candidates):
            ranks = candidate.get(rank_field)
            rank = ranks.get(source) if isinstance(ranks, dict) else None
            if rank is None:
                continue
            if isinstance(rank, bool) or not isinstance(rank, int):
                rank = index + 1
            ranked.append((rank, index))
        ranked.sort()
        selected_indices.update(
            index for _, index in ranked[:limit]
        )
    if not selected_indices:
        return candidates[:ASSESSMENT_CANDIDATES_MAX]
    ordered = [
        candidate for index, candidate in enumerate(candidates)
        if index in selected_indices
    ]
    return ordered[:ASSESSMENT_CANDIDATES_MAX]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_number}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"JSONL row must be an object at {path}:{line_number}")
            rows.append(value)
    return rows


class _JournalWriteError(RuntimeError):
    """A failed durable write must stop the run, not skip an item."""


class _Journal:
    def __init__(self, raw_path: Path, assessment_path: Path) -> None:
        self.raw_path = raw_path
        self.assessment_path = assessment_path
        self.lock = threading.Lock()

    @staticmethod
    def _append(path: Path, value: dict[str, Any]) -> None:
        try:
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        except OSError as exc:
            raise _JournalWriteError(f"cannot persist {path.name}: {exc}") from exc

    def append_raw(self, value: dict[str, Any]) -> None:
        with self.lock:
            self._append(self.raw_path, value)

    def append_assessment(self, value: dict[str, Any]) -> None:
        with self.lock:
            self._append(self.assessment_path, value)


@contextmanager
def _run_lock(run_dir: Path, run_id: str):
    path = run_dir / ".run.lock"
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"general-solution run already active: {run_id}") from exc
        os.ftruncate(descriptor, 0)
        os.write(descriptor, f"pid={os.getpid()} run_id={run_id}\n".encode())
        os.fsync(descriptor)
        yield
    finally:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)


def _preflight(settings: ApiSettings) -> None:
    parsed = urlparse(settings.openrouter_endpoint)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Configure an HTTP(S) chat-completions endpoint")
    if not settings.openrouter_api_key or not settings.openrouter_model:
        raise ValueError("A model and API key are required for General review")


def _assessment_from_row(row: dict[str, Any]) -> GeneralSolutionAssessment:
    papers = row.get("key_papers") or []
    value = dict(row)
    value.pop("assessment_version", None)
    value.pop("run_id", None)
    value["key_papers"] = [GeneralSolutionKeyPaper(**paper) for paper in papers]
    return GeneralSolutionAssessment(**value)


def _load_completed(
    path: Path,
    records: dict[str, dict[str, str]],
) -> dict[str, GeneralSolutionAssessment]:
    completed: dict[str, GeneralSolutionAssessment] = {}
    for line_number, row in enumerate(_read_jsonl(path), start=1):
        if row.get("assessment_version") != ASSESSMENT_VERSION:
            raise ValueError(f"assessment row {line_number} version mismatch")
        item_id = str(row.get("item_id") or "")
        if item_id not in records:
            raise ValueError(f"assessment row {line_number} is not in frozen input")
        if item_id in completed:
            raise ValueError(f"duplicate completed assessment for {item_id}")
        for field in ("canonical_problem", "domain", "topic_id"):
            if row.get(field) != records[item_id][field]:
                raise ValueError(f"assessment identity mismatch for {item_id}")
        completed[item_id] = _assessment_from_row(row)
    return completed


def _load_latest_raw(path: Path, records: set[str]) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for line_number, row in enumerate(_read_jsonl(path), start=1):
        if row.get("raw_version") != RAW_VERSION:
            raise ValueError(f"raw row {line_number} version mismatch")
        item_id = str(row.get("item_id") or "")
        if item_id not in records:
            raise ValueError(f"raw row {line_number} is not in frozen input")
        if row.get("stage") not in {"retrieved", "screened"}:
            raise ValueError(f"raw row {line_number} has invalid stage")
        latest[item_id] = row
    return latest


def _contract(
    opts: RunOptions,
    loaded: LoadedInput,
    *,
    cutoff: str,
    requested_model: str,
    settings: ApiSettings | None,
) -> dict[str, Any]:
    return {
        "input_path": loaded.source_path,
        "input_sha256": loaded.source_sha256,
        "input_format": loaded.source_format,
        "input_count": len(loaded.records),
        "prompt_version": PROMPT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "query_anchor_policy": QUERY_ANCHOR_POLICY,
        "rubric_version": RUBRIC_VERSION,
        "raw_version": RAW_VERSION,
        "requested_model": requested_model,
        "retrieval_backend": "openalex",
        "web_evidence_policy": WEB_EVIDENCE_POLICY if opts.recover_web_evidence else None,
        "retrieval_cutoff": cutoff,
        "assessment_query_limits": ASSESSMENT_QUERY_LIMITS,
        "assessment_fallback_candidates_per_intent": ASSESSMENT_CANDIDATES_PER_INTENT,
        "assessment_candidates_max": ASSESSMENT_CANDIDATES_MAX,
        "llm_endpoint": (
            safe_url_identity(settings.openrouter_endpoint) if settings is not None else "injected"
        ),
        "llm_retries": settings.retries if settings is not None else None,
        "llm_timeout_seconds": settings.llm_timeout_seconds if settings is not None else None,
        "llm_max_tokens": settings.judge_max_tokens if settings is not None else None,
        "temperature_sent": settings.judge_send_temperature if settings is not None else None,
        "temperature": (
            settings.judge_temperature
            if settings is not None and settings.judge_send_temperature else None
        ),
        "thinking": settings.judge_thinking if settings is not None else None,
        "openalex_endpoint": (
            safe_url_identity(settings.openalex_endpoint) if settings is not None else "injected"
        ),
        "http_retries": settings.retries if settings is not None else None,
        "fulltext_timeout_seconds": (
            settings.agent2_fulltext_timeout_seconds if settings is not None else None
        ),
        "min_fulltext_chars": MIN_FULLTEXT_CHARS,
        "allow_abstract_on_fulltext_failure": opts.allow_abstract_on_fulltext_failure,
    }


def _ordered_rows(
    input_rows: list[dict[str, str]],
    completed: dict[str, GeneralSolutionAssessment],
) -> list[dict[str, Any]]:
    return [asdict(completed[row["item_id"]]) for row in input_rows if row["item_id"] in completed]


def _write_state(
    *,
    run_dir: Path,
    manifest: dict[str, Any],
    input_rows: list[dict[str, str]],
    completed: dict[str, GeneralSolutionAssessment],
    failed: dict[str, dict[str, Any]],
    status: str,
    execution_finished: bool = False,
    export_results: bool = True,
) -> None:
    pending = [row["item_id"] for row in input_rows if row["item_id"] not in completed]
    progress = {
        "run_id": manifest["run_id"],
        "status": status,
        "execution_status": "finished" if execution_finished else "running",
        "total": len(input_rows),
        "completed": len(completed),
        "failed": len(failed),
        "pending": len(pending),
        "failed_items": failed,
        "pending_item_ids": pending,
        "updated_at": _now(),
    }
    progress["execution_phase"] = "finished" if execution_finished else manifest.get("execution_phase", "working")
    if "recovery_state" in manifest:
        if execution_finished:
            manifest["recovery_state"]["next_check_at"] = None
        progress["recovery_state"] = manifest["recovery_state"]
    if "retry_state" in manifest:
        progress["retry_state"] = manifest["retry_state"]
    manifest["status"] = status
    manifest["execution_status"] = progress["execution_status"]
    manifest["completed_count"] = len(completed)
    manifest["execution_phase"] = progress["execution_phase"]
    manifest["failed_count"] = len(failed)
    manifest["actual_model"] = (
        manifest["actual_models"][0] if len(manifest.get("actual_models") or []) == 1 else None
    )
    manifest["updated_at"] = progress["updated_at"]
    if execution_finished and manifest.get("execution_history"):
        manifest["execution_history"][-1]["finished_at"] = progress["updated_at"]
        manifest["execution_history"][-1]["status"] = status
    write_json(run_dir / "progress.json", progress)
    write_json(run_dir / "run_manifest.json", manifest)
    if export_results:
        rows = _ordered_rows(input_rows, completed)
        write_csv(run_dir / "general_solution_assessments.csv", rows)
        write_summary(
            run_dir / "summary.txt", rows, status=status,
            total=len(input_rows), failed=len(failed),
            failed_items=failed if execution_finished else None,
            retry_attempts=(manifest.get("retry_state") or {}).get("extra_attempts"),
        )


def run_general_solution(
    opts: RunOptions,
    *,
    llm: Any | None = None,
    retrieve: Retrieve | None = None,
    recovery_clock: Callable[[], float] | None = None,
    recovery_sleep: Callable[[float], None] | None = None,
) -> dict[str, Any]:
    if not re.fullmatch(r"[A-Za-z0-9._-]+", opts.run_id):
        raise ValueError("run_id may contain only letters, digits, dot, underscore, and hyphen")
    if not 1 <= opts.concurrency <= 4:
        raise ValueError("concurrency must be between 1 and 4")
    if opts.allow_llm_endpoint_change and not opts.resume:
        raise ValueError("--allow-llm-endpoint-change requires --resume")
    if opts.recover_web_evidence and not opts.allow_abstract_on_fulltext_failure:
        raise ValueError("--recover-web-evidence requires --allow-abstract-on-fulltext-failure")
    if not isinstance(opts.recovery_interval_seconds, int) or opts.recovery_interval_seconds <= 0:
        raise ValueError("recovery_interval_seconds must be a positive integer")
    if not isinstance(opts.failed_item_retry_rounds, int) or opts.failed_item_retry_rounds < 0:
        raise ValueError("failed_item_retry_rounds must be a nonnegative integer")
    clock = recovery_clock or time.time
    sleep = recovery_sleep or time.sleep
    loaded = load_input_records(opts.input_path, expected_count=opts.expected_count)
    run_dir = Path(opts.output_root) / opts.run_id
    manifest_path = run_dir / "run_manifest.json"
    existing_manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
    if existing_manifest and not opts.resume:
        raise RuntimeError(f"run already exists; use --resume: {opts.run_id}")
    if opts.resume and not existing_manifest:
        raise RuntimeError(f"cannot resume missing run: {opts.run_id}")

    cutoff = opts.retrieval_cutoff
    if cutoff is None and existing_manifest:
        cutoff = str(existing_manifest.get("contract", {}).get("retrieval_cutoff") or "")
    cutoff = cutoff or date.today().isoformat()
    try:
        cutoff = date.fromisoformat(cutoff).isoformat()
    except ValueError as exc:
        raise ValueError("retrieval_cutoff must be YYYY-MM-DD") from exc

    settings: ApiSettings | None = None
    if llm is None or retrieve is None:
        settings = validate_gap_api_settings(ApiSettings.from_env(
            opts.env_file,
            override_env_file=True,
            include_demo_fallback=False,
        ))
        if not opts.auto_recover:
            _preflight(settings)
    if llm is None:
        assert settings is not None
        llm = GeneralSolutionLLM(settings)
    requested_model = str(getattr(llm, "requested_model", "")).strip()
    if not requested_model:
        raise ValueError("LLM dependency must expose requested_model")
    openalex_client = None
    if retrieve is None:
        assert settings is not None
        openalex_client = OpenAlexClient(
            settings, rotate_keys=True, include_default_key=True,
            retry_service_errors=opts.auto_recover,
        )
        retrieve = lambda identity, queries, item_cutoff: retrieve_candidates(
            identity=identity,
            queries=queries,
            retrieval_cutoff=item_cutoff,
            openalex_client=openalex_client,
            fulltext_fetcher=lambda candidate: fetch_current_fulltext(
                candidate,
                settings,
                allow_abstract_on_fulltext_failure=(
                    opts.allow_abstract_on_fulltext_failure
                ),
                recover_web_evidence=opts.recover_web_evidence,
            ),
            abstract_recovery=(
                (lambda candidate: recover_abstract(candidate, settings))
                if opts.recover_web_evidence else None
            ),
        )

    llm_settings = getattr(llm, "settings", None)
    contract_settings = llm_settings if isinstance(llm_settings, ApiSettings) else settings
    contract = _contract(
        opts, loaded, cutoff=cutoff, requested_model=requested_model,
        settings=contract_settings,
    )
    if existing_manifest:
        if existing_manifest.get("manifest_version") != MANIFEST_VERSION:
            raise ValueError("resume manifest version mismatch")
        frozen_contract = existing_manifest.get("contract")
        endpoint_only_change = (
            opts.allow_llm_endpoint_change
            and isinstance(frozen_contract, dict)
            and frozen_contract.keys() == contract.keys()
            and all(
                frozen_contract[key] == value
                for key, value in contract.items() if key != "llm_endpoint"
            )
        )
        if frozen_contract != contract and not endpoint_only_change:
            raise ValueError("resume contract mismatch")

    run_dir.mkdir(parents=True, exist_ok=True)
    raw_path = run_dir / "raw_candidates.jsonl"
    assessments_path = run_dir / "general_solution_assessments.jsonl"
    raw_path.touch(exist_ok=True)
    assessments_path.touch(exist_ok=True)
    records_by_id = {row["item_id"]: row for row in loaded.records}
    manifest: dict[str, Any] = existing_manifest or {
        "manifest_version": MANIFEST_VERSION,
        "run_id": opts.run_id,
        "experimental_branch": True,
        "created_at": _now(),
        "contract": contract,
        "actual_models": [],
        "execution_history": [],
    }
    completed = _load_completed(assessments_path, records_by_id)
    latest_raw = _load_latest_raw(raw_path, set(records_by_id))
    failed: dict[str, dict[str, Any]] = {}
    if existing_manifest:
        progress = json.loads((run_dir / "progress.json").read_text(encoding="utf-8"))
        prior_failures = progress.get("failed_items", {})
        if not isinstance(prior_failures, dict) or any(
            item_id not in records_by_id or not isinstance(failure, dict)
            for item_id, failure in prior_failures.items()
        ):
            raise ValueError("invalid failed_items in resume progress")
        failed = {
            item_id: failure for item_id, failure in prior_failures.items()
            if item_id not in completed
        }
    retry_state = manifest.get("retry_state")
    if retry_state is not None:
        # This is an execution budget, not a new scientific resume contract.
        # An omitted CLI value retains the run's already-authorized budget.
        if not isinstance(retry_state, dict):
            raise ValueError("invalid persisted retry_state")
        limit = retry_state.get("max_rounds")
        round_number = retry_state.get("round")
        remaining_ids = retry_state.get("remaining_item_ids")
        attempts = retry_state.get("extra_attempts")
        if (
            not isinstance(limit, int) or isinstance(limit, bool) or limit < 1
            or not isinstance(round_number, int) or not 0 <= round_number <= limit
            or not isinstance(remaining_ids, list) or len(set(remaining_ids)) != len(remaining_ids)
            or any(item_id not in records_by_id for item_id in remaining_ids)
            or not isinstance(attempts, dict)
            or any(item_id not in records_by_id or not isinstance(count, int) or not 0 <= count <= limit
                   for item_id, count in attempts.items())
        ):
            raise ValueError("invalid persisted retry budget or queue")
        if opts.failed_item_retry_rounds not in (0, limit):
            raise ValueError("resume cannot change the persisted failed-item retry budget")
        next_round = retry_state.get("next_round_at")
        if next_round is not None and (not isinstance(next_round, (int, float)) or not math.isfinite(next_round)):
            raise ValueError("invalid persisted retry deadline")
    elif opts.failed_item_retry_rounds:
        retry_state = {
            "max_rounds": opts.failed_item_retry_rounds, "round": 0,
            "extra_attempts": {}, "next_round_at": None,
            "remaining_item_ids": [row["item_id"] for row in loaded.records if row["item_id"] not in completed],
        }
        manifest["retry_state"] = retry_state
    execution = {
        "started_at": _now(), "concurrency": opts.concurrency, "resume": opts.resume,
        # Keep the original contract immutable; route changes require explicit
        # authorization on every resume and are recorded for this execution only.
        "llm_endpoint": contract["llm_endpoint"],
        "llm_endpoint_change_authorized": opts.allow_llm_endpoint_change,
        "env_file": str(Path(opts.env_file).resolve()) if opts.env_file is not None else None,
        "scheduler": "rolling",
        "openalex_key_policy": "round-robin-reset-aware-v1",
        "openalex_default_key_enabled": bool(settings and settings.openalex_api_key),
        "fulltext_transport_policy": "isolated-wall-deadline-v1",
        "fulltext_url_policy": "prefer-listed-https-v1",
        "fulltext_download_wall_timeout_seconds": (
            max(0.1, float(contract_settings.agent2_fulltext_timeout_seconds))
            * max(1, contract_settings.retries + 1)
            if contract_settings is not None else None
        ),
        "continue_on_item_error": opts.continue_on_item_error,
        "llm_retry_backoffs_seconds": (
            [llm_retry_backoff(attempt) for attempt in range(max(0, contract_settings.retries))]
            if contract_settings is not None else None
        ),
        "llm_service_error_policy": "stop_run",
        "unresolved_failures_at_start": dict(failed),
        "item_failures": [],
    }
    execution.update(
        auto_recover=opts.auto_recover,
        recovery_interval_seconds=opts.recovery_interval_seconds,
        failed_item_retry_rounds=retry_state["max_rounds"] if retry_state is not None else 0,
        llm_service_error_policy="hourly_recovery" if opts.auto_recover else "stop_run",
        recovery_events=[],
    )
    manifest["execution_history"].append(execution)
    journal = _Journal(raw_path, assessments_path)
    state_lock = threading.Lock()

    def recover_services(error: Exception | None = None) -> None:
        if settings is None or openalex_client is None or not hasattr(llm, "probe"):
            raise ValueError("auto recovery requires configured OpenAlex and model clients")
        state = {
            "reason": type(error).__name__ if error is not None else "startup_preflight",
            "wait_started_at": datetime.fromtimestamp(clock(), timezone.utc).isoformat(),
            "last_probe": None,
        }
        manifest["recovery_state"] = state
        next_check = clock() + (opts.recovery_interval_seconds if error is not None else 0)
        while True:
            manifest["execution_phase"] = "waiting_for_services"
            state["next_check_at"] = datetime.fromtimestamp(next_check, timezone.utc).isoformat()
            _write_state(
                run_dir=run_dir, manifest=manifest, input_rows=loaded.records,
                completed=completed, failed=failed, status="incomplete", export_results=False,
            )
            remaining = next_check - clock()
            if remaining > 0:
                sleep(min(30.0, remaining))
                continue
            snapshot = probe_services(settings, openalex_client, llm)
            execution["openalex_usage"] = openalex_client.audit_snapshot()
            state["last_probe"] = snapshot
            state["last_checked_at"] = datetime.fromtimestamp(clock(), timezone.utc).isoformat()
            execution["recovery_events"].append({
                "checked_at": state["last_checked_at"], **snapshot,
            })
            if snapshot["ready"]:
                state["reason"] = None
                state["next_check_at"] = None
                manifest["execution_phase"] = "working"
                _write_state(
                    run_dir=run_dir, manifest=manifest, input_rows=loaded.records,
                    completed=completed, failed=failed,
                    status="incomplete" if failed else "running", export_results=False,
                )
                return
            state["reason"] = snapshot["reason"]
            next_check = clock() + opts.recovery_interval_seconds
            logger.warning("Services unavailable (%s); next check in %ds", state["reason"], opts.recovery_interval_seconds)

    def remember_model(metadata: dict[str, Any]) -> None:
        returned = str(metadata.get("returned_model") or "").strip()
        if returned and returned not in manifest["actual_models"]:
            with state_lock:
                if returned not in manifest["actual_models"]:
                    manifest["actual_models"].append(returned)

    def process_one(identity: dict[str, str]) -> GeneralSolutionAssessment:
        item_id = identity["item_id"]
        prior = latest_raw.get(item_id)
        if prior and prior["stage"] == "screened":
            screened = prior["candidates"]
            proposal = prior["proposal"]
            retrieved_at = prior["retrieved_at"]
        else:
            if prior and prior["stage"] == "retrieved":
                queries = prior["queries"]
                candidates = prior["candidates"]
                retrieved_at = prior["retrieved_at"]
            else:
                queries, planner_metadata = llm.plan_queries(identity, cutoff)
                remember_model(planner_metadata)
                packet = retrieve(identity, queries, cutoff)
                if not isinstance(packet, RetrievalPacket) or not packet.retrieval_success:
                    raise RuntimeError(f"retrieval did not complete for {item_id}")
                candidates = packet.candidates
                retrieved_at = packet.retrieved_at
                retrieved_event = {
                    "raw_version": RAW_VERSION,
                    "run_id": opts.run_id,
                    "item_id": item_id,
                    "stage": "retrieved",
                    "identity": identity,
                    "retrieval_cutoff": cutoff,
                    "retrieved_at": packet.retrieved_at,
                    "retrieval_backend": packet.retrieval_backend,
                    "retrieval_success": packet.retrieval_success,
                    "queries": queries,
                    "search_trace": packet.search_trace,
                    "candidates": candidates,
                    "planner": planner_metadata,
                }
                journal.append_raw(retrieved_event)
                latest_raw[item_id] = retrieved_event
            if candidates:
                assessment_candidates = _assessment_shortlist(candidates)
                screened, proposal, assessor_metadata = llm.assess_candidates(
                    identity, assessment_candidates, cutoff
                )
                remember_model(assessor_metadata)
                screened_event = {
                    **latest_raw[item_id],
                    "stage": "screened",
                    "candidates": screened,
                    "candidate_screening": {
                        "retrieved_pool_count": len(candidates),
                        "assessment_candidate_count": len(assessment_candidates),
                        "query_limits": ASSESSMENT_QUERY_LIMITS,
                        "fallback_per_intent_limit": ASSESSMENT_CANDIDATES_PER_INTENT,
                        "total_limit": ASSESSMENT_CANDIDATES_MAX,
                    },
                    "proposal": proposal,
                    "assessor": assessor_metadata,
                    "screened_at": _now(),
                }
                journal.append_raw(screened_event)
                latest_raw[item_id] = screened_event
            else:
                screened = []
                proposal = None
        if opts.recover_web_evidence and screened:
            validate_recovered_evidence(screened, proposal or {})
        assessment = assess_from_evidence(
            identity=identity,
            candidates=screened,
            proposal=proposal,
            retrieval_success=True,
            retrieval_cutoff=cutoff,
            retrieved_at=retrieved_at,
        )
        row = {
            "assessment_version": ASSESSMENT_VERSION,
            "run_id": opts.run_id,
            **asdict(assessment),
        }
        journal.append_assessment(row)
        return assessment

    with _run_lock(run_dir, opts.run_id), interruptible_waits(opts.auto_recover or retry_state is not None):
        manifest["execution_phase"] = "working"
        _write_state(
            run_dir=run_dir, manifest=manifest, input_rows=loaded.records,
            completed=completed, failed=failed, status="incomplete" if failed else "running",
        )
        pending = deque(
            records_by_id[item_id] for item_id in (
                retry_state["remaining_item_ids"] if retry_state is not None else records_by_id
            ) if item_id not in completed
        )

        def sync_retry_queue(active_ids=()) -> None:
            if retry_state is not None:
                retry_state["remaining_item_ids"] = [
                    *active_ids, *(identity["item_id"] for identity in pending),
                ]

        def count_extra_attempt(item_id: str) -> None:
            if retry_state is not None and retry_state["round"] > 0:
                attempts = retry_state["extra_attempts"]
                attempts[item_id] = attempts.get(item_id, 0) + 1

        def enqueue_retry_round() -> bool:
            if retry_state is None or retry_state["round"] >= retry_state["max_rounds"]:
                return False
            eligible = [
                row for row in loaded.records if row["item_id"] in failed
                and row["item_id"] not in completed
                and retry_state["extra_attempts"].get(row["item_id"], 0) < retry_state["max_rounds"]
            ]
            if not eligible:
                return False
            if retry_state["next_round_at"] is None:
                retry_state["next_round_at"] = clock() + opts.recovery_interval_seconds
            deadline = retry_state["next_round_at"]
            while clock() < deadline:
                manifest["execution_phase"] = "waiting_for_retry"
                manifest["recovery_state"] = {
                    "reason": "failed_item_retry_cooldown",
                    "next_check_at": datetime.fromtimestamp(deadline, timezone.utc).isoformat(),
                }
                _write_state(
                    run_dir=run_dir, manifest=manifest, input_rows=loaded.records,
                    completed=completed, failed=failed, status="incomplete", export_results=False,
                )
                sleep(min(30.0, deadline - clock()))
            retry_state["round"] += 1
            retry_state["next_round_at"] = None
            pending.extend(eligible)
            sync_retry_queue()
            manifest["execution_phase"] = "working"
            manifest["recovery_state"] = {"reason": None, "next_check_at": None}
            _write_state(
                run_dir=run_dir, manifest=manifest, input_rows=loaded.records,
                completed=completed, failed=failed, status="incomplete", export_results=False,
            )
            if opts.auto_recover:
                recover_services()
            return True

        try:
            if pending and opts.auto_recover:
                recover_services()
            while True:
                if not pending and not enqueue_retry_round():
                    break
                fatal_error: Exception | None = None
                with ThreadPoolExecutor(max_workers=opts.concurrency) as pool:
                    active = {}
                    while True:
                        # Drain completed results before replenishing. A service
                        # outage suspends dispatch, never the durable writer.
                        while fatal_error is None and pending and len(active) < opts.concurrency:
                            if any(future.done() for future in active):
                                break
                            identity = pending[0]
                            try:
                                if contract_settings is not None:
                                    _preflight(contract_settings)
                            except Exception as exc:
                                fatal_error = exc
                                break
                            active[pool.submit(process_one, identity)] = identity["item_id"]
                            pending.popleft()
                        if not active:
                            break
                        done, _ = wait(active, return_when=FIRST_COMPLETED)
                        for future in done:
                            item_id = active.pop(future)
                            try:
                                completed[item_id] = future.result()
                                failed.pop(item_id, None)
                                count_extra_attempt(item_id)
                            except BaseException as exc:
                                failed[item_id] = {
                                    "error_type": type(exc).__name__,
                                    "error": sanitize_diagnostic(exc),
                                    "failed_at": _now(),
                                }
                                execution["item_failures"].append({"item_id": item_id, **failed[item_id]})
                                if not isinstance(exc, Exception):
                                    raise
                                recoverable = opts.auto_recover and is_recoverable_service_error(exc)
                                if (
                                    recoverable or not opts.continue_on_item_error
                                    or isinstance(exc, (
                                        ExactModelMismatchError, LLMAuthenticationError, LLMServiceError,
                                        _JournalWriteError, FulltextResourceError, MemoryError, OpenAlexQuotaExhausted,
                                    ))
                                    or (isinstance(exc, OpenAlexHttpError) and (
                                        opts.auto_recover or exc.status_code in {401, 403}
                                    ))
                                ):
                                    # Keep stopped items in the persisted queue;
                                    # service pauses never spend an item retry.
                                    pending.appendleft(records_by_id[item_id])
                                    # A hard failure must not be hidden behind
                                    # another worker's earlier recoverable error.
                                    if fatal_error is None or is_recoverable_service_error(fatal_error):
                                        fatal_error = exc
                                else:
                                    count_extra_attempt(item_id)
                                    logger.warning(
                                        "Item %s failed; continuing with run incomplete: %s",
                                        item_id, failed[item_id]["error"],
                                    )
                            sync_retry_queue(active.values())
                            if openalex_client is not None:
                                execution["openalex_usage"] = openalex_client.audit_snapshot()
                            _write_state(
                                run_dir=run_dir, manifest=manifest, input_rows=loaded.records,
                                completed=completed, failed=failed,
                                status="incomplete" if failed else "running",
                            )
                if fatal_error is not None:
                    if opts.auto_recover and is_recoverable_service_error(fatal_error):
                        recover_services(fatal_error)
                        continue
                    raise fatal_error
                sync_retry_queue()
        except BaseException as exc:
            execution["run_error"] = {
                "error_type": type(exc).__name__, "error": sanitize_diagnostic(exc),
                "failed_at": _now(),
            }
            completed = _load_completed(assessments_path, records_by_id)
            failed = {item_id: failure for item_id, failure in failed.items() if item_id not in completed}
            _write_state(
                run_dir=run_dir, manifest=manifest, input_rows=loaded.records,
                completed=completed, failed=failed, status="incomplete",
                execution_finished=True,
            )
            raise
        final_status = "complete" if not failed and len(completed) == len(loaded.records) else "incomplete"
        _write_state(
            run_dir=run_dir, manifest=manifest, input_rows=loaded.records,
            completed=completed, failed=failed, status=final_status,
            execution_finished=True,
        )
    return {
        "status": final_status,
        "run_id": opts.run_id,
        "run_dir": str(run_dir),
        "completed": len(completed),
        "failed": len(failed),
        "total": len(loaded.records),
    }
