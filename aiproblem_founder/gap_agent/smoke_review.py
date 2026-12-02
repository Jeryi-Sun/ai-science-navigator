"""Build a standalone, secret-safe human review page for a completed Gap smoke run.

The page is deliberately independent from Observatory: it reads immutable run artifacts,
validates their cross-file contracts, and writes one self-contained HTML file.
"""
from __future__ import annotations

import hashlib
import html
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from . import compatibility
from .inputs import (
    file_sha256,
    join_inputs,
    validate_agent3_record,
    validate_solved_record,
)
from .planner import SYSTEM_PROMPT, _planning_packet
from .usage import summarize_calls


_SECRET_KEY_RE = re.compile(
    r"(?:^|_)(?:api_?key|authorization|password|passwd|secret|access_?token|"
    r"refresh_?token|private_?key|client_?secret|cookie)(?:$|_)",
    re.IGNORECASE,
)
_SECRET_VALUE_PATTERNS = (
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAKIA[A-Z0-9]{16}\b"),
    re.compile(r"\bAIza[A-Za-z0-9_-]{30,}\b"),
    re.compile(
        r"(?i)\b((?:AIPROBLEM|OPENAI|OPENROUTER)_[A-Z0-9_]*"
        r"(?:KEY|TOKEN|SECRET|PASSWORD)\s*=\s*)[^\s,;]+"
    ),
    re.compile(
        r"(?i)\b((?:api[_-]?key|access[_-]?token|refresh[_-]?token|"
        r"client[_-]?secret|password)=)[^\s&,;]+"
    ),
    re.compile(r"(?i)(https?://[^:/\s]+:)[^@\s]+@"),
)
_REDACTED = "[redacted]"

_STAGE_LABELS = {
    "solution_status_pending": "Solution status pending",
    "monitor_only": "Monitor only",
    "existing_ai_validation": "Existing AI validation",
    "existing_ai_extension": "Existing AI extension",
    "evidence_insufficient": "Evidence insufficient",
    "method_ready": "Method ready",
    "infrastructure_first": "Infrastructure first",
    "not_ai_prioritized": "Not AI prioritized",
    "reformulate_or_human": "Reformulate or human",
}
_MODE_LABELS = {
    "direct_ai_model": "Direct AI model",
    "agentic_ai_scientist": "Agentic AI scientist",
    "human_ai_hybrid": "Human AI hybrid",
    "human_led": "Human led",
    "no_execution": "No execution",
}
_DISPOSITION_LABELS = {
    "direct_model_solution_path": "Direct model solution path",
    "model_path_requires_enabling_conditions": "Model path requires enabling conditions",
    "research_process_ai_assistance_only": "Research process AI assistance only",
    "insufficient_evidence_to_classify": "Insufficient evidence to classify",
    "no_material_ai_role": "No material AI role",
}
_INTERVENTION_LABELS = {
    "solution_status_audit": "Solution status audit",
    "ai_method": "AI method",
    "data_building": "Data building",
    "simulator_building": "Simulator building",
    "verifier_building": "Verifier building",
    "objective_formalization": "Objective formalization",
    "benchmark_design": "Benchmark design",
    "problem_reformulation": "Problem reformulation",
    "evidence_audit": "Evidence audit",
    "replication_and_extension": "Replication and extension",
    "robustness_and_scope_validation": "Robustness and scope validation",
    "human_inquiry": "Human inquiry",
    "monitor": "Monitor",
}
_PHASE_LABELS = {
    "advisory": "Advisory",
}
_WARNING_LABELS = {
    "execution_mode_conflicts_with_declared_activity": "Execution mode conflicts with declared activity",
    "direct_ai_model_conflicts_with_intervention_stage": "Direct AI model conflicts with intervention stage",
    "direct_ai_model_conflicts_with_execution_fit": "Direct AI model conflicts with execution fit",
    "agentic_mode_conflicts_with_execution_fit": "Agentic mode conflicts with execution fit",
    "high_human_judgment_dependency_without_human_led_mode": "High human judgment dependency without human led mode",
    "human_led_without_high_human_judgment_dependency": "Human led without high human judgment dependency",
    "human_ai_hybrid_without_declared_control_need": "Human AI hybrid without declared control need",
    "more_than_three_blockers_requires_scope_review": "More than three blockers requires scope review",
    "acceptance_criteria_are_empty": "Acceptance criteria are empty",
    "stop_conditions_are_empty": "Stop conditions are empty",
}


@dataclass(frozen=True)
class SmokeReviewCase:
    problem_id: str
    agent3: dict[str, Any]
    solved: dict[str, Any] | None
    route: dict[str, Any]
    usage: dict[str, Any]
    calls: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class SmokeReviewData:
    run_id: str
    requested_model: str
    prompt_version: str
    schema_version: str
    usage_schema_version: str
    generated_at: str
    agent3_identity: dict[str, Any]
    solved_identity: dict[str, Any]
    usage_summary: dict[str, Any]
    cases: tuple[SmokeReviewCase, ...]


def _load_json_object(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} is not valid JSON: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain a JSON object: {path}")
    return value


def _load_jsonl_objects(path: Path, label: str) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{label} has invalid JSON at {path}:{line_number}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{label} row is not an object at {path}:{line_number}")
            rows.append(value)
    return rows


def _required_text(mapping: dict[str, Any], key: str, label: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} lacks {key}")
    return value.strip()


def _load_frozen_rows(identity: Any, role: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not isinstance(identity, dict) or identity.get("role") != role:
        raise ValueError(f"Gap manifest has an invalid frozen {role} identity")
    files = identity.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError(f"Gap manifest has no frozen {role} files")
    rows: list[dict[str, Any]] = []
    for index, file_record in enumerate(files, start=1):
        if not isinstance(file_record, dict):
            raise ValueError(f"frozen {role} file record {index} is invalid")
        path = Path(_required_text(file_record, "path", f"frozen {role} file {index}"))
        expected_sha = _required_text(file_record, "sha256", f"frozen {role} file {index}")
        if not path.is_file():
            raise FileNotFoundError(path)
        if file_sha256(path) != expected_sha:
            raise ValueError(f"frozen {role} input hash changed: {path}")
        expected_size = file_record.get("size_bytes")
        if expected_size is not None and expected_size != path.stat().st_size:
            raise ValueError(f"frozen {role} input size changed: {path}")
        rows.extend(_load_jsonl_objects(path, f"frozen {role} input"))
    if identity.get("record_count") != len(rows):
        raise ValueError(f"frozen {role} record count does not match the Gap manifest")
    validator = validate_agent3_record if role == "agent3" else validate_solved_record
    for index, row in enumerate(rows, start=1):
        try:
            validator(row)
        except ValueError as exc:
            raise ValueError(f"frozen {role} row {index} is invalid: {exc}") from exc
    return rows, identity


def _problem_id(agent3: dict[str, Any]) -> str:
    item_id = str(agent3.get("item_id") or "").strip()
    if item_id:
        return item_id
    text = str(agent3.get("problem_name") or "").strip()
    domain = str(agent3.get("domain") or "").strip()
    return hashlib.sha1(f"{text}||{domain}".encode()).hexdigest()[:16]


def _unique_routes_by_problem_id(
    rows: Iterable[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(rows, start=1):
        view = compatibility.core_route_view(row)
        problem_id = view.get("problem_id")
        if not isinstance(problem_id, str) or not problem_id.strip():
            raise ValueError(f"research route row {index} lacks problem_id")
        problem_id = problem_id.strip()
        if problem_id in result:
            raise ValueError(f"duplicate research route problem_id: {problem_id}")
        result[problem_id] = row
    return result


def _assert_usage_totals(snapshot: dict[str, Any], calculated: dict[str, Any], label: str) -> None:
    for field in (
        "call_count", "retry_calls", "prompt_tokens", "completion_tokens", "total_tokens",
    ):
        if snapshot.get(field) != calculated.get(field):
            raise ValueError(f"{label} usage {field} does not match item_results.jsonl")


def load_smoke_review(run_dir: str | Path) -> SmokeReviewData:
    """Load and cross-validate all artifacts needed for one completed smoke review."""
    directory = Path(run_dir)
    manifest = _load_json_object(directory / "run_manifest.json", "Gap run manifest")
    if manifest.get("kind") != "gap_research_routes_run":
        raise ValueError("Gap run manifest kind mismatch")
    if manifest.get("status") != "complete":
        raise ValueError("Gap smoke review requires a complete run")
    run_id = _required_text(manifest, "run_id", "Gap run manifest")
    contract = manifest.get("contract")
    if not isinstance(contract, dict):
        raise ValueError("Gap run manifest lacks its frozen contract")
    requested_model = _required_text(contract, "requested_model", "Gap run contract")
    prompt_version = _required_text(contract, "prompt_version", "Gap run contract")
    schema_version = _required_text(contract, "schema_version", "Gap run contract")
    usage_schema_version = _required_text(
        contract, "usage_schema_version", "Gap run contract",
    )

    agent3_rows, agent3_identity = _load_frozen_rows(contract.get("agent3_input"), "agent3")
    solved_rows, solved_identity = _load_frozen_rows(contract.get("solved_input"), "solved")
    joined, _ = join_inputs(tuple(agent3_rows), tuple(solved_rows))

    routes_payload = _load_json_object(
        directory / "research_routes.json", "research route artifact",
    )
    routes = routes_payload.get("routes")
    if not isinstance(routes, list) or any(not isinstance(row, dict) for row in routes):
        raise ValueError("research route artifact must contain an object array")
    routes_by_id = _unique_routes_by_problem_id(routes)
    expected_ids = {_problem_id(row.agent3) for row in joined}
    if set(routes_by_id) != expected_ids:
        raise ValueError("research route coverage does not match frozen Agent3 inputs")
    if manifest.get("total") != len(expected_ids) or manifest.get("completed") != len(expected_ids):
        raise ValueError("complete Gap manifest coverage does not match frozen inputs")

    usage_report = _load_json_object(directory / "llm_usage.json", "LLM usage snapshot")
    if usage_report.get("kind") != "gap_llm_usage" or usage_report.get("status") != "complete":
        raise ValueError("Gap smoke review requires a complete LLM usage snapshot")
    if usage_report.get("run_id") != run_id:
        raise ValueError("LLM usage snapshot run_id mismatch")
    if usage_report.get("requested_model") != requested_model:
        raise ValueError("LLM usage snapshot model mismatch")
    if usage_report.get("schema_version") != usage_schema_version:
        raise ValueError("LLM usage snapshot schema mismatch")
    usage_summary = usage_report.get("summary")
    if not isinstance(usage_summary, dict):
        raise ValueError("LLM usage snapshot lacks a summary")
    usage_by_id = usage_report.get("per_problem")
    if (
        not isinstance(usage_by_id, dict)
        or any(
            not isinstance(key, str) or not isinstance(value, dict)
            for key, value in usage_by_id.items()
        )
    ):
        raise ValueError("LLM usage snapshot lacks per-problem totals")
    if set(usage_by_id) != expected_ids:
        raise ValueError("LLM usage coverage does not match frozen Agent3 inputs")

    item_rows = _load_jsonl_objects(
        directory / "item_results.jsonl", "Gap item result journal",
    )
    calls: list[dict[str, Any]] = []
    completed_item_ids: set[str] = set()
    for row in item_rows:
        problem_id = str(row.get("problem_id") or "").strip()
        if problem_id not in expected_ids:
            raise ValueError("item result contains an unknown problem_id")
        if row.get("run_id") != run_id or row.get("requested_model") != requested_model:
            raise ValueError("item result run/model contract mismatch")
        if row.get("status") == "completed":
            completed_item_ids.add(problem_id)
        if row.get("status") not in {"completed", "failed"}:
            continue
        item_usage = row.get("usage")
        if not isinstance(item_usage, dict):
            raise ValueError("terminal item result lacks usage")
        for call in item_usage.get("calls") or []:
            if not isinstance(call, dict):
                raise ValueError("item usage call is not an object")
            calls.append({
                **call,
                "problem_id": problem_id,
                "requested_model": requested_model,
            })
    if completed_item_ids != expected_ids:
        raise ValueError("completed item result coverage does not match frozen inputs")
    calculated_summary = summarize_calls(calls)
    _assert_usage_totals(usage_summary, calculated_summary, "run")
    calls_by_id: dict[str, list[dict[str, Any]]] = {problem_id: [] for problem_id in expected_ids}
    for call in calls:
        calls_by_id[str(call["problem_id"])].append(call)

    cases: list[SmokeReviewCase] = []
    for joined_row in joined:
        problem_id = _problem_id(joined_row.agent3)
        route = routes_by_id[problem_id]
        route_view = compatibility.core_route_view(route)
        if str(route_view.get("canonical_problem") or "").strip() != str(
            joined_row.agent3.get("problem_name") or ""
        ).strip():
            raise ValueError(f"route question does not match frozen Agent3 input: {problem_id}")
        planner = route_view.get("planner")
        if not isinstance(planner, dict):
            raise ValueError(f"route lacks planner provenance: {problem_id}")
        if planner.get("prompt_version") != prompt_version:
            raise ValueError(f"route prompt version mismatch: {problem_id}")
        if planner.get("schema_version") != schema_version:
            raise ValueError(f"route schema version mismatch: {problem_id}")
        route_model = planner.get("requested_model")
        if route_model != requested_model:
            raise ValueError(f"route requested model mismatch: {problem_id}")
        if planner.get("returned_model") != requested_model:
            raise ValueError(f"route returned model mismatch: {problem_id}")

        problem_usage = usage_by_id[problem_id]
        calculated_problem_usage = summarize_calls(calls_by_id[problem_id])
        _assert_usage_totals(problem_usage, calculated_problem_usage, f"problem {problem_id}")
        cases.append(SmokeReviewCase(
            problem_id=problem_id,
            agent3=joined_row.agent3,
            solved=joined_row.solved,
            route=route,
            usage=problem_usage,
            calls=tuple(calls_by_id[problem_id]),
        ))

    return SmokeReviewData(
        run_id=run_id,
        requested_model=requested_model,
        prompt_version=prompt_version,
        schema_version=schema_version,
        usage_schema_version=usage_schema_version,
        generated_at=datetime.now(timezone.utc).isoformat(),
        agent3_identity=agent3_identity,
        solved_identity=solved_identity,
        usage_summary=usage_summary,
        cases=tuple(cases),
    )


def _redact_string(value: str) -> str:
    result = value
    for pattern in _SECRET_VALUE_PATTERNS:
        if pattern.groups:
            result = pattern.sub(lambda match: f"{match.group(1)}{_REDACTED}", result)
        else:
            result = pattern.sub(_REDACTED, result)
    return result


def _redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(key): _REDACTED if _SECRET_KEY_RE.search(str(key)) else _redact(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact(item) for item in value]
    if isinstance(value, tuple):
        return [_redact(item) for item in value]
    if isinstance(value, str):
        return _redact_string(value)
    return value


def _text(value: Any, fallback: str = "—") -> str:
    rendered = str(value).strip() if value is not None else ""
    return html.escape(_redact_string(rendered) if rendered else fallback, quote=True)


def _json_block(value: Any) -> str:
    serialized = json.dumps(_redact(value), ensure_ascii=False, indent=2, sort_keys=True)
    return html.escape(serialized, quote=False)


def _int(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _number(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "—"
    return f"{value:,.0f}" if isinstance(value, int) else f"{value:,.2f}"


def _identity_summary(identity: dict[str, Any]) -> str:
    files = identity.get("files") or []
    hashes = [str(item.get("sha256") or "")[:12] for item in files if isinstance(item, dict)]
    return f"{_int(identity.get('record_count'))} records · SHA256 {', '.join(hashes) or '—'}"


def _case_html(case: SmokeReviewCase, index: int) -> str:
    route = case.route
    view = compatibility.core_route_view(route)
    planner = view["planner"]
    stage = str(view.get("intervention_stage") or "")
    mode = str(view.get("execution_mode") or "")
    intervention = str(view.get("intervention_type") or "")
    disposition = view.get("model_solution_disposition") or {}
    disposition_category = str(disposition.get("category") or "")
    milestone = view["milestone"]
    risk_flags = view["risk_flags"]
    review_warnings = view.get("review_warnings") or []
    blockers = view["blockers"]
    score_fields = (
        ("Search", "search_space_score"),
        ("Objective", "objective_clarity_score"),
        ("Feedback", "data_or_simulator_score"),
        ("Bottleneck", "incumbent_bottleneck_score"),
        ("Evidence", "evidence_quality_score"),
    )
    score_html = "".join(
        f'<span class="score"><b>{label}</b> {_text(case.agent3.get(field))}/5</span>'
        for label, field in score_fields
    )
    calls_html = "".join(
        "<tr>"
        f"<td>{_text(_PHASE_LABELS.get(str(call.get('phase')), call.get('phase')))}</td>"
        f"<td>{_text(call.get('attempt'))}</td>"
        f"<td>{_text(call.get('outcome'))}</td>"
        f"<td>{_text(call.get('returned_model'))}</td>"
        f"<td>{_text(call.get('prompt_tokens'))}</td>"
        f"<td>{_text(call.get('completion_tokens'))}</td>"
        f"<td>{_text(call.get('total_tokens'))}</td>"
        f"<td>{_number(call.get('latency_seconds'))} s</td>"
        "</tr>"
        for call in case.calls
    )
    if not calls_html:
        calls_html = '<tr><td colspan="8">No model calls recorded. Check token accounting.</td></tr>'
    total_latency = sum(
        float(call["latency_seconds"])
        for call in case.calls
        if isinstance(call.get("latency_seconds"), (int, float))
        and not isinstance(call.get("latency_seconds"), bool)
    )
    accepted = _int(case.usage.get("accepted_calls"))
    rejected = _int(case.usage.get("rejected_calls"))
    errors = _int(case.usage.get("error_calls"))
    attempts = planner.get("attempts")
    if not isinstance(attempts, int):
        attempts = _int(case.usage.get("call_count"))
    acceptance = milestone.get("acceptance_criteria")
    if isinstance(acceptance, list) and acceptance:
        acceptance_html = "".join(f"<li>{_text(item)}</li>" for item in acceptance)
    else:
        acceptance_html = "<li>Not supplied</li>"
    risk_html = ", ".join(_text(item) for item in risk_flags) if risk_flags else "No risk flags"
    warning_html = (
        "<ul>"
        + "".join(
            "<li>"
            f"{_text(_WARNING_LABELS.get(str(item), item))} "
            f"<code>{_text(item)}</code>"
            "</li>"
            for item in review_warnings
        )
        + "</ul>"
        if review_warnings
        else "No automated review flags"
    )
    blocker_html = "".join(
        "<li>"
        f"<b>{_text(item.get('name'))}：</b>{_text(item.get('why_needed'))}"
        "</li>"
        for item in blockers
        if isinstance(item, dict)
    ) or "<li>No additional blockers</li>"
    stop_html = "".join(
        f"<li>{_text(item)}</li>" for item in view["stop_conditions"]
    ) or "<li>Not supplied</li>"
    solved_level = f"Lv{view['solved_level']}" if view.get("solved_level") is not None else "Awaiting review"
    solved_label = (
        case.solved.get("solved_label")
        if case.solved is not None
        else "No corresponding AI progress record"
    )
    prompt_snapshot: Any = {
        "system_prompt": SYSTEM_PROMPT,
        "user_prompt": {
            "instruction": (
                "Return one preliminary advisory JSON object matching the schema."
            ),
            "packet": _planning_packet(case.agent3, case.solved),
        },
    }
    return f"""
    <article class="case" id="case-{index}">
      <div class="case-heading">
        <div class="case-number">CASE {index:02d}</div>
        <div>
          <h2>{_text(view.get('canonical_problem'))}</h2>
          <p class="muted">{_text(view.get('domain'))} · ID {_text(case.problem_id)}</p>
        </div>
      </div>
      <div class="decision-grid">
        <div class="decision"><span>Research stage</span><strong>{_text(_STAGE_LABELS.get(stage, stage))}</strong><code>{_text(stage)}</code></div>
        <div class="decision"><span>Recommended action</span><strong>{_text(_INTERVENTION_LABELS.get(intervention, intervention))}</strong><code>{_text(intervention)}</code></div>
        <div class="decision"><span>Execution mode</span><strong>{_text(_MODE_LABELS.get(mode, mode))}</strong><code>{_text(mode)}</code></div>
        <div class="decision"><span>AI progress level</span><strong>{_text(solved_level)}</strong><code>{_text(solved_label)}</code></div>
      </div>
      <section class="disposition">
        <p class="eyebrow">Proposed model role</p>
        <h3>{_text(_DISPOSITION_LABELS.get(disposition_category, disposition_category))}</h3>
        <p><code>{_text(disposition_category)}</code></p>
        <p><b>Rationale: </b>{_text(disposition.get('rationale'))}</p>
        <p><b>Role of the trained model: </b>{_text(disposition.get('direct_model_role'))}</p>
        <p><b>Support for the research process: </b>{_text(disposition.get('research_process_ai_role'))}</p>
        <p><b>Reassessment trigger: </b>{_text(disposition.get('reassessment_trigger'))}</p>
      </section>
      <div class="scores">{score_html}</div>
      <section class="milestone">
        <p class="eyebrow">First decision point · {_text(milestone.get('duration_days'))} days</p>
        <h3>{_text(milestone.get('title'))}</h3>
        <p><b>Task: </b>{_text(milestone.get('action'))}</p>
        <p><b>Acceptance criteria</b></p><ul>{acceptance_html}</ul>
        <p><b>If successful: </b>{_text(milestone.get('decision_if_pass'))}</p>
        <p><b>If unsuccessful: </b>{_text(milestone.get('decision_if_fail'))}</p>
        <p><b>Responsible party: </b>{_text(view.get('target_executor'))}</p>
        <p><b>Key blockers</b></p><ul>{blocker_html}</ul>
        <p><b>Stopping criteria</b></p><ul>{stop_html}</ul>
        <p><b>Risks: </b>{risk_html}</p>
        <div><b>Review notes: </b>{warning_html}</div>
      </section>
      <section>
        <h3>Prompt and schema</h3>
        <div class="contract-grid">
          <p><span>Prompt version</span><code>{_text(planner.get('prompt_version'))}</code></p>
          <p><span>Schema version</span><code>{_text(planner.get('schema_version'))}</code></p>
          <p><span>Requested and returned model</span><code>{_text(planner.get('requested_model'))} / {_text(planner.get('returned_model'))}</code></p>
          <p><span>Planning attempts and elapsed time</span><code>{_text(attempts)} / {_number(planner.get('latency_seconds'))} s</code></p>
        </div>
        <p class="note">The reconstructed system and user messages show the inputs for this case.</p>
        <details><summary>Prompt for this case</summary><pre>{_json_block(prompt_snapshot)}</pre></details>
      </section>
      <section>
        <h3>Model call statistics</h3>
        <div class="usage-strip">
          <span>Calls <b>{_text(case.usage.get('call_count'))}</b></span>
          <span>Retries <b>{_text(case.usage.get('retry_calls'))}</b></span>
          <span>Accepted / rejected / errors <b>{accepted}/{rejected}/{errors}</b></span>
          <span>Prompt <b>{_text(case.usage.get('prompt_tokens'))}</b></span>
          <span>Completion <b>{_text(case.usage.get('completion_tokens'))}</b></span>
          <span>Total <b>{_text(case.usage.get('total_tokens'))}</b></span>
          <span>Total latency <b>{total_latency:,.2f} s</b></span>
        </div>
        <div class="table-wrap"><table>
          <thead><tr><th>Stage</th><th>Attempt</th><th>Outcome</th><th>Returned model</th><th>Prompt</th><th>Completion</th><th>Total</th><th>Latency</th></tr></thead>
          <tbody>{calls_html}</tbody>
        </table></div>
      </section>
      <div class="raw-grid">
        <details><summary>Original readiness dossier</summary><pre>{_json_block(case.agent3)}</pre></details>
        <details><summary>Original AI progress record</summary><pre>{_json_block(case.solved)}</pre></details>
      </div>
      <details><summary>Proposed research plan</summary><pre>{_json_block(case.route)}</pre></details>
    </article>
    """


def render_smoke_review(data: SmokeReviewData) -> str:
    """Render validated review data as self-contained HTML without JavaScript."""
    summary = data.usage_summary
    cases_html = "".join(_case_html(case, index) for index, case in enumerate(data.cases, 1))
    navigation = "".join(
        f'<a href="#case-{index}">{index:02d}</a>' for index in range(1, len(data.cases) + 1)
    )
    accounting = "Complete" if summary.get("accounting_complete") is True else "Partial (recorded tokens are a lower bound)"
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Research plan review</title>
  <style>
    :root {{ --ink:#18212b; --muted:#617080; --line:#d8dee6; --paper:#f7f8fa; --blue:#579FCA; --pale:#B4DDF4; --yellow:#F7DC7C; --rose:#DE7D82; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; color:var(--ink); background:var(--paper); font:15px/1.65 Arial, sans-serif; }}
    main {{ width:min(1180px, calc(100% - 32px)); margin:32px auto 80px; }}
    h1,h2,h3,p {{ margin-top:0; }} h1 {{ font-size:30px; margin-bottom:6px; }} h2 {{ font-size:20px; line-height:1.45; margin-bottom:4px; }} h3 {{ font-size:16px; margin-bottom:10px; }}
    .hero,.case {{ background:#fff; border:1px solid var(--line); border-radius:14px; box-shadow:0 4px 18px rgba(24,33,43,.05); }}
    .hero {{ padding:28px; margin-bottom:20px; border-top:5px solid var(--blue); }}
    .muted,.note {{ color:var(--muted); }} .note {{ font-size:13px; }} .eyebrow {{ color:#385d75; font-size:12px; font-weight:700; letter-spacing:.08em; text-transform:uppercase; }}
    .run-grid,.decision-grid,.contract-grid {{ display:grid; gap:10px; }}
    .run-grid {{ grid-template-columns:repeat(4,1fr); margin:20px 0 12px; }}
    .run-grid div,.decision,.contract-grid p {{ border:1px solid var(--line); border-radius:9px; padding:12px; margin:0; background:#fff; }}
    .run-grid span,.decision span,.contract-grid span {{ display:block; color:var(--muted); font-size:12px; }}
    nav {{ display:flex; flex-wrap:wrap; gap:6px; margin-top:18px; }} nav a {{ color:#234f6b; text-decoration:none; border:1px solid var(--pale); border-radius:6px; padding:3px 8px; }}
    .case {{ margin-top:20px; padding:24px; }} .case-heading {{ display:grid; grid-template-columns:86px 1fr; gap:14px; align-items:start; }}
    .case-number {{ background:var(--ink); color:#fff; border-radius:7px; padding:6px 8px; text-align:center; font-size:12px; font-weight:700; letter-spacing:.05em; }}
    .decision-grid {{ grid-template-columns:repeat(4,1fr); margin:18px 0 10px; }} .decision strong,.decision code {{ display:block; }} .decision code {{ color:var(--muted); font-size:11px; overflow-wrap:anywhere; }}
    .scores,.usage-strip {{ display:flex; flex-wrap:wrap; gap:8px; }} .score,.usage-strip span {{ border-radius:999px; padding:5px 10px; background:#edf5fa; font-size:12px; }}
    section,.raw-grid,details {{ margin-top:18px; }} .disposition {{ border-left:5px solid var(--blue); background:#f1f8fc; padding:18px; border-radius:0 9px 9px 0; }} .milestone {{ border-left:5px solid var(--yellow); background:#fffbee; padding:18px; border-radius:0 9px 9px 0; }}
    .contract-grid {{ grid-template-columns:repeat(2,1fr); }} code {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; }}
    .table-wrap {{ overflow:auto; margin-top:10px; }} table {{ width:100%; border-collapse:collapse; font-size:12px; }} th,td {{ border:1px solid var(--line); padding:7px; text-align:left; }} th {{ background:#eef1f4; }}
    .raw-grid {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; }} details {{ border:1px solid var(--line); border-radius:9px; background:#fafbfc; }} summary {{ cursor:pointer; font-weight:700; padding:12px; }}
    pre {{ margin:0; padding:14px; border-top:1px solid var(--line); overflow:auto; white-space:pre-wrap; overflow-wrap:anywhere; color:#273746; background:#f4f6f8; font:12px/1.55 ui-monospace,SFMono-Regular,Menlo,monospace; }}
    @media (max-width:850px) {{ .run-grid,.decision-grid,.contract-grid,.raw-grid {{ grid-template-columns:1fr 1fr; }} }}
    @media (max-width:560px) {{ main {{ width:min(100% - 20px,1180px); }} .run-grid,.decision-grid,.contract-grid,.raw-grid {{ grid-template-columns:1fr; }} .case-heading {{ grid-template-columns:1fr; }} }}
  </style>
</head>
<body><main>
  <section class="hero">
    <p class="eyebrow">Research planning</p>
    <h1>Research plan review</h1>
    <p class="muted">Compare the readiness dossier and prior progress with the proposed model role and next research task. The plans are recommendations for further assessment.</p>
    <div class="run-grid">
      <div><span>Run ID</span><b>{_text(data.run_id)}</b></div>
      <div><span>Model</span><b>{_text(data.requested_model)}</b></div>
      <div><span>Cases / Calls</span><b>{len(data.cases)} / {_text(summary.get('call_count'))}</b></div>
      <div><span>Total tokens</span><b>{_text(summary.get('total_tokens'))}</b></div>
      <div><span>AI readiness dossiers</span><b>{_text(_identity_summary(data.agent3_identity))}</b></div>
      <div><span>AI progress records</span><b>{_text(_identity_summary(data.solved_identity))}</b></div>
      <div><span>Prompt / Schema</span><b>{_text(data.prompt_version)} / {_text(data.schema_version)}</b></div>
      <div><span>Accounting coverage</span><b>{accounting}</b></div>
    </div>
    <p class="note">Generated: {_text(data.generated_at)}. Sensitive connection fields are redacted.</p>
    <nav aria-label="Case navigation">{navigation}</nav>
  </section>
  {cases_html}
</main></body></html>
"""


def build_smoke_review(
    run_dir: str | Path,
    output_path: str | Path | None = None,
) -> Path:
    """Validate a completed smoke run and atomically write its standalone review page."""
    directory = Path(run_dir)
    data = load_smoke_review(directory)
    output = Path(output_path) if output_path is not None else directory / "review.html"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(render_smoke_review(data), encoding="utf-8")
    os.replace(temporary, output)
    return output
