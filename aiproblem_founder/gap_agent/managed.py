"""Lean managed runtime for preliminary Gap Agent advisories.

The durable boundary is one append-only ``item_results.jsonl`` file. Each
finished planning attempt records either ``completed`` (with the route and
token usage) or ``failed`` (with a safe diagnostic and token usage).
Completed items are skipped on resume. No phase journal, plan checkpoint,
watermark, accepted-phase commit, or artifact-seal protocol is involved.
"""
from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import os
import re
import shutil
import socket
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from ..shared.settings import ApiSettings
from . import compatibility, exporter
from .inputs import (
    FrozenRows,
    GapInputContractError,
    JoinedRow,
    freeze_input,
    join_inputs,
    preflight_gap_inputs,
    verify_frozen_input,
)
from .planner import (
    PROMPT_VERSION,
    SCHEMA_VERSION,
    PlanningOutcome,
    accept_preliminary_plan,
    plan_route,
)
from .retry_policy import classify_gap_failure, validate_gap_api_settings
from .usage import (
    USAGE_SCHEMA_VERSION,
    compact_usage,
    empty_usage,
    safe_endpoint_identity,
    sanitize_error_text,
    summarize_calls,
)


_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
ITEM_RESULTS_VERSION = "gap-item-results-v2"
ROUTE_SCHEMA_VERSION = "research-route-v3"

_TARGET_EXECUTOR_BY_MODE = {
    "direct_ai_model": "Direct AI model",
    "agentic_ai_scientist": "Agent-driven AI scientist workflow",
    "human_ai_hybrid": "AI-assisted workflow with a designated human scientific reviewer",
    "human_led": "Human-led scientific team with optional AI assistance",
    "no_execution": "No executor; retain for monitoring or later review",
}
_FORMAL_ARTIFACT_FILENAMES = (
    "research_routes.jsonl",
    "research_routes.csv",
    "research_routes.json",
    "research_routes.md",
    "gap_report.jsonl",
    "gap_report.csv",
    "gap_report.json",
    "gap_report.md",
    "join_audit.json",
)
_RECOVERY_ACTION_BY_FAILURE_SCOPE = {
    "run_fatal": "fix_root_cause_before_resume",
    "run_paused": "resume_after_transient_recovery",
    "item_local": "retry_failed_item_on_resume",
    "indeterminate": "operator_reconciliation_required",
}


@dataclass(frozen=True)
class ManagedGapOptions:
    env_file: str | None = None
    run_id: str | None = None
    resume: bool = False
    concurrency: int = 1
    collect_all_failures: bool = False
    run_dir: str | None = None
    legacy_scan_all: bool = False
    routes_app_json: str | None = None
    gap_app_json: str | None = None
    extra_artifact_formats: tuple[str, ...] = ()


@dataclass(frozen=True)
class ManagedGapResult:
    run_id: str
    status: str
    run_dir: str
    completed: int
    failed: int
    routes: int
    enabling_gaps: int
    llm_calls: int
    llm_retry_calls: int
    llm_reported_prompt_tokens: int
    llm_reported_completion_tokens: int
    llm_reported_total_tokens: int
    llm_usage_complete: bool
    artifacts: dict[str, str]


Planner = Callable[
    [dict[str, Any], dict[str, Any] | None, ApiSettings],
    PlanningOutcome,
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + os.urandom(4).hex()


def _safe_exception(exc: BaseException, settings: ApiSettings | None = None) -> str:
    secrets = (settings.openrouter_api_key,) if settings is not None else ()
    return sanitize_error_text(exc, secrets=secrets, max_chars=1000)


def _fsync_directory(path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    fd = os.open(str(path), flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{os.urandom(8).hex()}.tmp")
    try:
        with tmp.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        _fsync_directory(path.parent)
    finally:
        tmp.unlink(missing_ok=True)


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    """Append one complete JSON line and make it durable before returning."""
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
    ).encode("utf-8")
    fd = os.open(str(path), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        offset = 0
        while offset < len(encoded):
            written = os.write(fd, encoded[offset:])
            if written <= 0:
                raise OSError("item result append made no progress")
            offset += written
        os.fsync(fd)
    finally:
        os.close(fd)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid item result JSON at {path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"item result row is not an object at {path}:{line_number}")
            rows.append(row)
    return rows


@contextmanager
def _exclusive_run_lock(run_dir: Path, run_id: str):
    lock_path = run_dir / ".run.lock"
    descriptor = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"gap run is already active: {run_id}") from exc
        os.ftruncate(descriptor, 0)
        os.write(descriptor, f"pid={os.getpid()} run_id={run_id}\n".encode())
        os.fsync(descriptor)
        yield
    finally:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
        finally:
            os.close(descriptor)


def _model_preflight(settings: ApiSettings) -> None:
    parsed = urlparse(settings.openrouter_endpoint)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Configure an HTTP(S) chat-completions endpoint")
    if not settings.openrouter_api_key or not settings.openrouter_model:
        raise ValueError("A model and API key are required for research planning")


def _load_topics() -> dict[str, dict[str, Any]]:
    path = Path("configs/science_topics_index.json")
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("science_topics_index.json must contain an array")
    return {
        str(row["topic_id"]): row
        for row in raw
        if isinstance(row, dict) and row.get("topic_id")
    }


def _problem_id(agent3: dict[str, Any]) -> str:
    item_id = str(agent3.get("item_id") or "").strip()
    if item_id:
        return item_id
    text = str(agent3.get("problem_name") or "").strip()
    domain = str(agent3.get("domain") or "").strip()
    return hashlib.sha1(f"{text}||{domain}".encode()).hexdigest()[:16]


def _contract(settings: ApiSettings, agent3: FrozenRows, solved: FrozenRows) -> dict[str, Any]:
    value = {
        "agent3_input": agent3.identity,
        "solved_input": solved.identity,
        "prompt_version": PROMPT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "route_schema_version": ROUTE_SCHEMA_VERSION,
        "usage_schema_version": USAGE_SCHEMA_VERSION,
        "item_results_version": ITEM_RESULTS_VERSION,
        "requested_model": settings.openrouter_model,
        **safe_endpoint_identity(settings.openrouter_endpoint),
        "temperature_sent": settings.judge_send_temperature,
        "temperature": settings.judge_temperature if settings.judge_send_temperature else None,
        "thinking": settings.judge_thinking,
        "thinking_budget": settings.judge_thinking_budget,
        "max_tokens": settings.judge_max_tokens,
        "timeout_seconds": settings.llm_timeout_seconds,
        "retries": settings.retries,
    }
    return value


def _validate_app_output_targets(
    *,
    routes_app_json: str | None,
    gap_app_json: str | None,
    run_dir: Path,
    frozen_inputs: tuple[FrozenRows, ...],
) -> None:
    targets = [Path(raw).resolve() for raw in (routes_app_json, gap_app_json) if raw]
    if len(targets) != len(set(targets)):
        raise ValueError("app output target paths collide with each other")
    protected: set[Path] = set()
    for frozen in frozen_inputs:
        for item in frozen.identity.get("files", []):
            if not isinstance(item, dict):
                continue
            for field in ("path", "manifest_path"):
                if item.get(field):
                    protected.add(Path(str(item[field])).resolve())
    run_root = run_dir.resolve()
    for target in targets:
        if target in protected:
            raise ValueError("app output target collides with a frozen input")
        try:
            target.relative_to(run_root)
        except ValueError:
            continue
        raise ValueError("app output target collides with managed run artifacts")


def _route_base(
    joined: JoinedRow,
    topics: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    a3 = joined.agent3
    solved = joined.solved
    topic_id = str(a3.get("topic_id") or "").strip()
    topic = topics.get(topic_id, {})
    return {
        "route_schema_version": ROUTE_SCHEMA_VERSION,
        "advisory_status": "advisory_recommendation_pending_stratified_human_review",
        "problem": {
            "problem_id": _problem_id(a3),
            "item_id": str(a3.get("item_id") or "").strip() or None,
            "canonical_problem": str(a3["problem_name"]).strip(),
            "problem_description": a3.get("problem_description"),
            "domain": str(a3.get("domain") or "").strip() or None,
            "topic_id": topic_id or None,
            "topic_display_name": topic.get("display_name"),
            "field": topic.get("field"),
            "subfield": topic.get("subfield") or str(a3.get("domain") or "").strip() or None,
        },
        "readiness": {
            "overall_class": a3["overall_class"],
            "search_space_score": int(a3["search_space_score"]),
            "objective_clarity_score": int(a3["objective_clarity_score"]),
            "data_or_simulator_score": int(a3["data_or_simulator_score"]),
            "incumbent_bottleneck_score": int(a3["incumbent_bottleneck_score"]),
            "evidence_quality_score": int(a3["evidence_quality_score"]),
            "ai_advance_mode": a3.get("ai_advance_mode"),
            "confidence": a3.get("confidence"),
            "reasoning": a3.get("reasoning"),
            "search_space_evidence": a3.get("search_space_evidence"),
            "objective_function_evidence": a3.get("objective_function_evidence"),
            "data_or_simulator_evidence": a3.get("data_or_simulator_evidence"),
            "current_bottlenecks": a3.get("current_bottlenecks"),
            "validation_path": a3.get("validation_path"),
            "missing_evidence": a3.get("missing_evidence") or [],
            "recommended_next_step": a3.get("recommended_next_step"),
            "agent3_run_id": a3.get("run_id"),
        },
        "solution_status": {
            "level": int(solved["solved_level"]) if solved else None,
            "label": solved.get("solved_label") if solved else None,
            "confidence": solved.get("confidence") if solved else None,
            "reasoning": solved.get("reasoning") if solved else None,
            "key_paper": solved.get("key_paper_url") if solved else None,
            "source_run_id": solved.get("source_run_id") if solved else None,
        },
        "provenance": {
            "match_method": joined.match_method,
        },
    }


def _lean_advisory_from_plan(plan: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    value = accept_preliminary_plan(plan)
    controls = value.pop("activity_controls", None)
    fields = (
        "model_solution_disposition",
        "intervention_stage",
        "intervention_type",
        "intervention_rationale",
        "execution_mode",
        "execution_fit",
        "blockers",
        "milestone",
        "planning_confidence",
    )
    advisory = {key: copy.deepcopy(value[key]) for key in fields}
    activity_controls = copy.deepcopy(controls) if isinstance(controls, dict) else {}
    activity_controls["target_executor"] = _TARGET_EXECUTOR_BY_MODE.get(
        str(advisory.get("execution_mode") or ""),
        "Human reviewer of the preliminary advisory",
    )
    return advisory, activity_controls


def _plan_one(
    joined: JoinedRow,
    settings: ApiSettings,
    planner: Planner,
    topics: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    outcome = planner(joined.agent3, joined.solved, settings)
    if not isinstance(outcome, PlanningOutcome):
        raise TypeError("planner must return PlanningOutcome")

    planner_metadata = copy.deepcopy(outcome.metadata)
    usage = planner_metadata.get("usage")
    usage = copy.deepcopy(usage) if isinstance(usage, dict) else empty_usage()
    if planner is plan_route:
        if planner_metadata.get("requested_model") != settings.openrouter_model:
            raise ValueError("planner requested-model metadata mismatch")
        if planner_metadata.get("returned_model") != settings.openrouter_model:
            error = ValueError("planner returned-model metadata mismatch")
            error.failure_metadata = {"error_code": "exact_model_mismatch"}
            raise error

    advisory, activity_controls = _lean_advisory_from_plan(dict(outcome.plan))
    route = _route_base(joined, topics)
    completed_at = _now()
    route["run_completed_at"] = completed_at
    route["provenance"].update({
        "run_completed_at": completed_at,
    })
    route["advisory"] = advisory
    route["activity_controls"] = activity_controls
    planner_metadata["usage"] = compact_usage(usage)
    route["planner"] = {
        "prompt_version": PROMPT_VERSION,
        "schema_version": SCHEMA_VERSION,
        **planner_metadata,
    }
    return route, usage


def _plan_fields_from_route(route: dict[str, Any]) -> dict[str, Any]:
    advisory = route.get("advisory")
    if not isinstance(advisory, dict):
        raise ValueError("completed route lacks advisory object")
    return accept_preliminary_plan(advisory)


@dataclass
class _LoadedItemResults:
    rows: list[dict[str, Any]]
    latest: dict[str, dict[str, Any]]
    successes: dict[str, dict[str, Any]]
    attempts: dict[str, int]


def _load_item_results(
    path: Path,
    *,
    run_id: str,
    requested_model: str,
    expected_problem_ids: set[str],
) -> _LoadedItemResults:
    rows = _read_jsonl(path)
    latest: dict[str, dict[str, Any]] = {}
    successes: dict[str, dict[str, Any]] = {}
    attempts: dict[str, int] = {}
    for index, row in enumerate(rows, start=1):
        if row.get("item_results_version") != ITEM_RESULTS_VERSION:
            raise ValueError(f"item result {index} schema version mismatch")
        if row.get("run_id") != run_id:
            raise ValueError(f"item result {index} run mismatch")
        if row.get("requested_model") != requested_model:
            raise ValueError(f"item result {index} model mismatch")
        problem_id = str(row.get("problem_id") or "")
        if problem_id not in expected_problem_ids:
            raise ValueError(f"item result {index} problem_id is not frozen")
        attempt = row.get("item_attempt")
        if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 1:
            raise ValueError(f"item result {index} has invalid item_attempt")
        if attempt <= attempts.get(problem_id, 0):
            raise ValueError(f"item result {index} attempt order did not advance")
        attempts[problem_id] = attempt
        if problem_id in successes:
            raise ValueError(f"completed item has later journal rows: {problem_id}")
        status = row.get("status")
        if status not in {"completed", "failed"}:
            raise ValueError(f"item result {index} has invalid status")
        if status == "completed":
            route = row.get("route")
            usage = row.get("usage")
            if not isinstance(route, dict) or not isinstance(usage, dict):
                raise ValueError(f"completed item result {index} lacks route or usage")
            view = compatibility.core_route_view(route)
            if str(view.get("problem_id") or "") != problem_id:
                raise ValueError(f"completed item result {index} route identity mismatch")
            _plan_fields_from_route(route)
            returned_model = row.get("returned_model")
            if returned_model != requested_model:
                raise ValueError(f"completed item result {index} exact model mismatch")
            successes[problem_id] = copy.deepcopy(route)
        elif status == "failed" and not isinstance(row.get("failure"), dict):
            raise ValueError(f"failed item result {index} lacks failure object")
        latest[problem_id] = copy.deepcopy(row)
    return _LoadedItemResults(rows, latest, successes, attempts)


class _ItemResultJournal:
    def __init__(
        self,
        path: Path,
        *,
        run_id: str,
        requested_model: str,
        loaded: _LoadedItemResults,
    ) -> None:
        self.path = path
        self.run_id = run_id
        self.requested_model = requested_model
        self.rows = loaded.rows
        self.latest = loaded.latest
        self.attempts = loaded.attempts
        self._lock = threading.Lock()

    def _base(self, problem_id: str, status: str, attempt: int) -> dict[str, Any]:
        return {
            "item_results_version": ITEM_RESULTS_VERSION,
            "run_id": self.run_id,
            "problem_id": problem_id,
            "requested_model": self.requested_model,
            "item_attempt": attempt,
            "status": status,
            "recorded_at": _now(),
        }

    def next_attempt(self, problem_id: str) -> int:
        with self._lock:
            attempt = self.attempts.get(problem_id, 0) + 1
            self.attempts[problem_id] = attempt
            return attempt

    def completed(
        self,
        problem_id: str,
        attempt: int,
        route: dict[str, Any],
        usage: dict[str, Any],
    ) -> None:
        planner = route.get("planner")
        planner = planner if isinstance(planner, dict) else {}
        row = {
            **self._base(problem_id, "completed", attempt),
            "returned_model": planner.get("returned_model"),
            "usage": copy.deepcopy(usage),
            "route": copy.deepcopy(route),
        }
        with self._lock:
            _append_jsonl(self.path, row)
            self.rows.append(row)
            self.latest[problem_id] = row

    def failed(
        self,
        problem_id: str,
        attempt: int,
        failure: dict[str, Any],
        usage: dict[str, Any],
    ) -> None:
        calls = usage.get("calls") if isinstance(usage, dict) else None
        last_call = calls[-1] if isinstance(calls, list) and calls else {}
        last_call = last_call if isinstance(last_call, dict) else {}
        row = {
            **self._base(problem_id, "failed", attempt),
            "returned_model": last_call.get("returned_model"),
            "usage": copy.deepcopy(usage),
            "failure": copy.deepcopy(failure),
        }
        with self._lock:
            _append_jsonl(self.path, row)
            self.rows.append(row)
            self.latest[problem_id] = row

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self.rows)


def _usage_report(
    *,
    run_id: str,
    status: str,
    requested_model: str,
    rows: list[dict[str, Any]],
    problem_ids: list[str],
    successes: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    calls: list[dict[str, Any]] = []
    failed_events = 0
    for row in rows:
        if row.get("status") not in {"completed", "failed"}:
            continue
        if row.get("status") == "failed":
            failed_events += 1
        usage = row.get("usage")
        if not isinstance(usage, dict):
            continue
        problem_id = str(row.get("problem_id") or "")
        for call in usage.get("calls") or []:
            if isinstance(call, dict):
                calls.append({
                    **copy.deepcopy(call),
                    "problem_id": problem_id,
                    "requested_model": requested_model,
                })
    summary = summarize_calls(calls)
    per_problem: dict[str, dict[str, Any]] = {}
    for problem_id in problem_ids:
        per_problem[problem_id] = compact_usage(summarize_calls(
            call for call in calls if call.get("problem_id") == problem_id
        ))
    untracked = 0
    for route in successes.values():
        planner = route.get("planner")
        planner = planner if isinstance(planner, dict) else {}
        problem_id = str(compatibility.core_route_view(route).get("problem_id") or "")
        if not any(call.get("problem_id") == problem_id for call in calls):
            untracked += 1
    summary.update({
        "completed_routes": len(successes),
        "failed_planning_events": failed_events,
        "untracked_planner_routes": untracked,
        "accounting_complete": bool(summary["usage_complete"] and untracked == 0),
    })
    return {
        "kind": "gap_llm_usage",
        "schema_version": USAGE_SCHEMA_VERSION,
        "run_id": run_id,
        "status": status,
        "updated_at": _now(),
        "requested_model": requested_model,
        "summary": compact_usage(summary),
        "per_problem": per_problem,
        "source": "item_results.jsonl",
    }


def _remove_uncommitted_formal_artifacts(run_dir: Path) -> None:
    for name in _FORMAL_ARTIFACT_FILENAMES:
        (run_dir / name).unlink(missing_ok=True)


def _run_managed_gap_locked(
    *,
    agent3_input: str,
    solved_input: str,
    options: ManagedGapOptions,
    planner: Planner,
) -> ManagedGapResult:
    opts = options
    assert opts.run_id is not None and opts.run_dir is not None
    run_id = opts.run_id
    run_dir = Path(opts.run_dir)
    manifest_path = run_dir / "run_manifest.json"
    item_results_path = run_dir / "item_results.jsonl"
    usage_path = run_dir / "llm_usage.json"

    try:
        preflight_gap_inputs(
            agent3_input,
            solved_input,
            legacy_scan_all=opts.legacy_scan_all,
        )
    except GapInputContractError as exc:
        report_path = run_dir / "preflight_issues.json"
        _atomic_json(report_path, {
            "kind": "gap_input_contract_preflight",
            "run_id": run_id,
            "status": "input_invalid",
            "checked_at": _now(),
            "issue_count": len(exc.issues),
            "issues": list(exc.issues),
            "llm_calls": 0,
        })
        if not opts.resume:
            _atomic_json(manifest_path, {
                "kind": "gap_research_routes_run",
                "run_id": run_id,
                "status": "input_invalid",
                "updated_at": _now(),
                "preflight_issues": {"path": str(report_path), "count": len(exc.issues)},
                "artifacts": {},
            })
        raise

    settings = validate_gap_api_settings(ApiSettings.from_env(
        env_file=opts.env_file,
        override_env_file=bool(opts.env_file),
    ))
    frozen_a3 = freeze_input(agent3_input, "agent3", legacy_scan_all=opts.legacy_scan_all)
    frozen_solved = freeze_input(solved_input, "solved", legacy_scan_all=opts.legacy_scan_all)
    _validate_app_output_targets(
        routes_app_json=opts.routes_app_json,
        gap_app_json=opts.gap_app_json,
        run_dir=run_dir,
        frozen_inputs=(frozen_a3, frozen_solved),
    )
    joined, join_audit = join_inputs(frozen_a3.rows, frozen_solved.rows)
    contract = _contract(settings, frozen_a3, frozen_solved)
    failure_policy = "collect_all" if opts.collect_all_failures else "fail_fast"

    if opts.resume:
        if not manifest_path.is_file():
            raise FileNotFoundError(f"resume manifest not found: {manifest_path}")
        prior = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(prior, dict) or prior.get("kind") != "gap_research_routes_run":
            raise ValueError("resume manifest kind mismatch")
        if prior.get("run_id") != run_id or prior.get("status") == "complete":
            raise ValueError("run identity is invalid or already complete")
        if prior.get("contract") != contract:
            raise ValueError("resume contract mismatch (input/model/prompt/schema/settings changed)")
        if prior.get("failure_policy", "fail_fast") != failure_policy:
            raise ValueError("resume failure policy mismatch")
        if not item_results_path.is_file():
            raise ValueError("resume item_results.jsonl is missing")
        _remove_uncommitted_formal_artifacts(run_dir)
    else:
        item_results_path.touch(exist_ok=False)

    topics = _load_topics()
    by_id: dict[str, JoinedRow] = {}
    for item in joined:
        problem_id = _problem_id(item.agent3)
        if problem_id in by_id:
            raise ValueError(f"duplicate route problem_id: {problem_id}")
        by_id[problem_id] = item

    loaded = _load_item_results(
        item_results_path,
        run_id=run_id,
        requested_model=settings.openrouter_model,
        expected_problem_ids=set(by_id),
    )
    if opts.resume:
        unresolved_indeterminate = sorted(
            problem_id
            for problem_id, row in loaded.latest.items()
            if row.get("status") == "failed"
            and isinstance(row.get("failure"), dict)
            and row["failure"].get("failure_disposition") == "indeterminate"
        )
        if unresolved_indeterminate:
            raise ValueError(
                "resume refused for indeterminate LLM POST failure(s) requiring operator "
                "reconciliation: " + ", ".join(unresolved_indeterminate)
            )

    successes = loaded.successes
    journal = _ItemResultJournal(
        item_results_path,
        run_id=run_id,
        requested_model=settings.openrouter_model,
        loaded=loaded,
    )
    problem_ids = list(by_id)
    latest_report: dict[str, Any] | None = None
    last_state_completed = -1
    state_refresh_every = max(1, (len(joined) + 99) // 100)

    def write_state(
        status: str,
        *,
        failed: int = 0,
        artifacts: dict[str, str] | None = None,
        terminal_error: str | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        nonlocal latest_report, last_state_completed
        if (
            latest_report is None
            or force
            or status != "running"
            or len(successes) - last_state_completed >= state_refresh_every
        ):
            latest_report = _usage_report(
                run_id=run_id,
                status=status,
                requested_model=settings.openrouter_model,
                rows=journal.snapshot(),
                problem_ids=problem_ids,
                successes=successes,
            )
            _atomic_json(usage_path, latest_report)
            last_state_completed = len(successes)
        assert latest_report is not None
        manifest = {
            "kind": "gap_research_routes_run",
            "run_id": run_id,
            "status": status,
            "updated_at": _now(),
            "contract": contract,
            "requested_concurrency": opts.concurrency,
            "failure_policy": failure_policy,
            "total": len(joined),
            "completed": len(successes),
            "failed": failed,
            "join_audit_summary": {
                "match_counts": join_audit["match_counts"],
                "unmatched_solved_count": len(join_audit["unmatched_solved"]),
            },
            "llm_usage": latest_report["summary"],
            "item_results": str(item_results_path),
            "artifacts": artifacts or {},
        }
        if terminal_error:
            manifest["terminal_error"] = terminal_error
        _atomic_json(manifest_path, manifest)
        return latest_report

    write_state("running", force=True)
    try:
        _model_preflight(settings)
    except Exception as exc:
        write_state(
            "incomplete",
            failed=1,
            terminal_error=f"{type(exc).__name__}: {_safe_exception(exc, settings)}",
            force=True,
        )
        raise RuntimeError(
            f"Model endpoint preflight failed: {_safe_exception(exc, settings)}"
        ) from None

    pending = [(problem_id, item) for problem_id, item in by_id.items() if problem_id not in successes]
    failures_this_attempt: list[dict[str, Any]] = []
    offset = 0
    while offset < len(pending):
        chunk = pending[offset: offset + opts.concurrency]
        offset += len(chunk)
        attempts = {problem_id: journal.next_attempt(problem_id) for problem_id, _ in chunk}
        stop_after_chunk = False
        with ThreadPoolExecutor(max_workers=opts.concurrency) as pool:
            futures = {
                pool.submit(
                    _plan_one,
                    item,
                    settings,
                    planner,
                    topics,
                ): problem_id
                for problem_id, item in chunk
            }
            for future in as_completed(futures):
                problem_id = futures[future]
                attempt = attempts[problem_id]
                try:
                    route, usage = future.result()
                except Exception as exc:
                    disposition = classify_gap_failure(exc)
                    if disposition.scope != "item_local":
                        stop_after_chunk = True
                    metadata = getattr(exc, "failure_metadata", None)
                    if not isinstance(metadata, dict):
                        metadata = getattr(exc, "gap_failure_metadata", None)
                    metadata = metadata if isinstance(metadata, dict) else {}
                    failure = {
                        "failed_at": _now(),
                        "error": f"{type(exc).__name__}: {_safe_exception(exc, settings)}",
                        "failure_disposition": disposition.scope,
                        "retry_class": disposition.retry_class,
                        "automatic_retry_safe": disposition.automatic_retry_safe,
                        "recovery_action": _RECOVERY_ACTION_BY_FAILURE_SCOPE[disposition.scope],
                        "error_code": disposition.error_code,
                        "http_status": disposition.http_status,
                        "indeterminate": disposition.scope == "indeterminate",
                    }
                    if isinstance(metadata.get("phase"), str):
                        failure["phase"] = metadata["phase"]
                    if isinstance(metadata.get("retry_disposition"), str):
                        failure["planner_retry_disposition"] = metadata["retry_disposition"]
                    usage = getattr(exc, "llm_usage", None)
                    usage = copy.deepcopy(usage) if isinstance(usage, dict) else empty_usage()
                    journal.failed(problem_id, attempt, failure, usage)
                    failures_this_attempt.append({"problem_id": problem_id, **failure})
                else:
                    journal.completed(problem_id, attempt, route, usage)
                    successes[problem_id] = route
        write_state("running", failed=len(failures_this_attempt), force=bool(failures_this_attempt))
        if failures_this_attempt and (not opts.collect_all_failures or stop_after_chunk):
            break

    unresolved = len(joined) - len(successes)
    if unresolved:
        write_state("incomplete", failed=unresolved, force=True)
        raise RuntimeError(
            f"gap run {run_id} incomplete: {unresolved} unresolved failures; "
            "no formal artifacts published"
        )

    try:
        verify_frozen_input(frozen_a3)
        verify_frozen_input(frozen_solved)
    except Exception as exc:
        write_state(
            "incomplete",
            failed=1,
            terminal_error=f"{type(exc).__name__}: {_safe_exception(exc, settings)}",
            force=True,
        )
        raise RuntimeError(
            f"gap run {run_id} input contract changed; no formal artifacts published"
        ) from None

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    ordered_routes = [successes[problem_id] for problem_id in problem_ids]
    staging_dir = run_dir / ".artifact_staging"
    shutil.rmtree(staging_dir, ignore_errors=True)
    staging_dir.mkdir()
    try:
        staged_paths, counts = exporter.write_research_route_artifacts(
            staging_dir,
            ordered_routes,
            generated_at=generated_at,
            join_audit={
                **join_audit,
                "agent3_input": frozen_a3.identity,
                "solved_input": frozen_solved.identity,
            },
            extra_formats=opts.extra_artifact_formats,
        )
        paths: dict[str, Path] = {}
        for name, staged_path in staged_paths.items():
            final_path = run_dir / staged_path.name
            os.replace(staged_path, final_path)
            paths[name] = final_path
        exporter.fsync_published_artifacts(paths)

        if opts.routes_app_json:
            target = Path(opts.routes_app_json).resolve()
            payload = json.loads(paths["routes_json"].read_text(encoding="utf-8"))
            payload["schema_version"] = "research-routes-app-v1"
            payload["routes"] = [
                compatibility.route_card_from_core_route(route)
                for route in payload.get("routes", [])
            ]
            _atomic_json(target, payload)
            paths["routes_app_json"] = target
        if opts.gap_app_json:
            target = Path(opts.gap_app_json).resolve()
            _atomic_json(target, json.loads(paths["gap_json"].read_text(encoding="utf-8")))
            paths["gap_app_json"] = target

        artifact_strings = {name: str(path) for name, path in paths.items()}
        artifact_strings.update({
            "item_results": str(item_results_path),
            "llm_usage": str(usage_path),
        })
        final_usage_report = write_state(
            "complete",
            artifacts=artifact_strings,
            force=True,
        )
    except BaseException as exc:
        _remove_uncommitted_formal_artifacts(run_dir)
        if isinstance(exc, Exception):
            write_state(
                "incomplete",
                failed=1,
                terminal_error=f"{type(exc).__name__}: {_safe_exception(exc, settings)}",
                force=True,
            )
            raise RuntimeError(
                f"gap run {run_id} artifact publication failed "
                f"({_safe_exception(exc, settings)}); no formal run artifacts retained"
            ) from None
        raise
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)

    usage_summary = final_usage_report["summary"]
    return ManagedGapResult(
        run_id=run_id,
        status="complete",
        run_dir=str(run_dir),
        completed=len(successes),
        failed=0,
        routes=counts["route_counts"]["total"],
        enabling_gaps=counts["gap_counts"]["total"],
        llm_calls=int(usage_summary["call_count"]),
        llm_retry_calls=int(usage_summary["retry_calls"]),
        llm_reported_prompt_tokens=int(usage_summary["prompt_tokens"]),
        llm_reported_completion_tokens=int(usage_summary["completion_tokens"]),
        llm_reported_total_tokens=int(usage_summary["total_tokens"]),
        llm_usage_complete=bool(usage_summary["accounting_complete"]),
        artifacts=artifact_strings,
    )


def run_managed_gap(
    *,
    agent3_input: str,
    solved_input: str,
    options: ManagedGapOptions | None = None,
    planner: Planner = plan_route,
) -> ManagedGapResult:
    """Run one exclusively locked Gap job, or resume only its incomplete items."""
    opts = options or ManagedGapOptions()
    if not 1 <= opts.concurrency <= 4:
        raise ValueError("concurrency must be between 1 and 4")
    unsupported_formats = set(opts.extra_artifact_formats) - {"csv", "md"}
    if unsupported_formats:
        raise ValueError(
            "unsupported extra artifact format(s): " + ", ".join(sorted(unsupported_formats))
        )
    if opts.resume and not opts.run_id:
        raise ValueError("resume requires an explicit --run-id")
    run_id = opts.run_id or _run_id()
    if not _RUN_ID_RE.fullmatch(run_id):
        raise ValueError("run_id must contain only letters, digits, dot, underscore, and hyphen")
    run_dir = Path(opts.run_dir) if opts.run_dir else Path("runs") / "gap" / run_id
    if opts.resume:
        if not run_dir.is_dir():
            raise FileNotFoundError(f"resume run directory not found: {run_dir}")
    else:
        if run_dir.exists():
            raise FileExistsError(f"refusing to overwrite existing gap run: {run_dir}")
        run_dir.mkdir(parents=True)
    prepared = replace(opts, run_id=run_id, run_dir=str(run_dir))
    with _exclusive_run_lock(run_dir, run_id):
        return _run_managed_gap_locked(
            agent3_input=agent3_input,
            solved_input=solved_input,
            options=prepared,
            planner=planner,
        )


__all__ = [
    "ITEM_RESULTS_VERSION",
    "ManagedGapOptions",
    "ManagedGapResult",
    "run_managed_gap",
]
