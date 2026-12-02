"""Checkpointed, fail-closed Agent3-L1 batch runner."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..shared.models import EvidenceDossier, JudgeResult
from ..shared.settings import ApiSettings
from ..shared.storage import write_csv, write_jsonl
from .card_generator import ResearchQuestionCard, generate_card
from .multisource import file_sha256
from .pipeline import _dossier_from_dict, _make_run_id, _total_score
from .ranker import rank_problems
from .scorer import (
    SCORING_PROMPT_VERSION,
    SCORING_RUBRIC_VERSION,
    ScoringOutcome,
    score_dossier_with_metadata,
)


_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


@dataclass(frozen=True)
class ManagedScoringOptions:
    env_file: str | None = None
    run_id: str | None = None
    resume: bool = False
    concurrency: int = 4
    no_cards: bool = False
    run_dir: str | None = None
    output_csv: str | None = None
    output_jsonl: str | None = None
    p95_slow_seconds: float = 240.0


@dataclass(frozen=True)
class ManagedRunResult:
    run_id: str
    status: str
    run_dir: str
    completed: int
    failed: int
    ranked_jsonl: str | None
    ranked_csv: str | None
    cards: int


@dataclass(frozen=True)
class _InputItem:
    dossier: EvidenceDossier
    provenance: dict[str, Any]
    content_sha256: str


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_hash(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid checkpoint JSON at {path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"checkpoint row is not an object at {path}:{line_number}")
            rows.append(row)
    return rows


def _load_items_from_jsonl(path: Path) -> list[_InputItem]:
    items: list[_InputItem] = []
    seen: set[str] = set()
    input_sha256 = file_sha256(path)
    for line_number, row in enumerate(_read_jsonl(path), start=1):
        dossier = _dossier_from_dict(row)
        if not dossier.item_id:
            raise ValueError(f"Agent3 managed input has empty item_id at {path}:{line_number}")
        if dossier.item_id in seen:
            raise ValueError(f"duplicate item_id in Agent3 input: {dossier.item_id}")
        seen.add(dossier.item_id)
        provenance = row.get("_agent2_provenance") or {
            "source_id": "legacy_jsonl",
            "source_type": "legacy_jsonl",
            "agent2_model": "unknown",
            "run_id": "",
            "path": str(path),
            "line_number": line_number,
            "file_sha256": input_sha256,
            "audit_status": "not_required",
            "artifact_status": "completed",
        }
        items.append(_InputItem(
            dossier=dossier,
            provenance=provenance,
            content_sha256=str(row.get("_agent2_content_sha256") or ""),
        ))
    return items


def _load_input(
    *, input_manifest: str | None, input_jsonl: str | None
) -> tuple[list[_InputItem], dict[str, Any]]:
    if bool(input_manifest) == bool(input_jsonl):
        raise ValueError("provide exactly one of input_manifest or input_jsonl")
    if input_manifest:
        manifest_path = Path(input_manifest)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("kind") != "agent3_canonical_input":
            raise ValueError("input manifest kind must be agent3_canonical_input")
        canonical_path = Path(str(manifest.get("canonical_dossiers") or ""))
        if not canonical_path.is_file():
            raise FileNotFoundError(canonical_path)
        expected_sha = str(manifest.get("canonical_dossiers_sha256") or "")
        actual_sha = file_sha256(canonical_path)
        if expected_sha != actual_sha:
            raise ValueError("canonical dossier SHA-256 does not match input manifest")
        items = _load_items_from_jsonl(canonical_path)
        if int(manifest.get("canonical_count", -1)) != len(items):
            raise ValueError("canonical dossier count does not match input manifest")
        identity = {
            "mode": "manifest",
            "path": str(manifest_path.resolve()),
            "sha256": file_sha256(manifest_path),
            "canonical_path": str(canonical_path.resolve()),
            "canonical_sha256": actual_sha,
            "count": len(items),
        }
        return items, identity
    path = Path(str(input_jsonl))
    if not path.is_file():
        raise FileNotFoundError(path)
    items = _load_items_from_jsonl(path)
    return items, {
        "mode": "jsonl",
        "path": str(path.resolve()),
        "sha256": file_sha256(path),
        "count": len(items),
    }


def _contract(settings: ApiSettings, input_identity: dict[str, Any]) -> dict[str, Any]:
    contract = {
        "input": input_identity,
        "judge_provider": settings.judge_provider,
        "requested_model": (
            settings.openrouter_model if settings.judge_provider == "openrouter" else "rules"
        ),
        "prompt_version": SCORING_PROMPT_VERSION,
        "rubric_version": SCORING_RUBRIC_VERSION,
        "temperature_sent": settings.judge_send_temperature,
        "temperature": settings.judge_temperature if settings.judge_send_temperature else None,
        "max_tokens": settings.judge_max_tokens,
        "timeout_seconds": settings.llm_timeout_seconds,
        "retries": settings.retries,
    }
    return {**contract, "contract_sha256": _json_hash(contract)}


def _assessment_record(
    item: _InputItem, outcome: ScoringOutcome, run_id: str
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "item_id": item.dossier.item_id,
        "completed_at": _now(),
        "prompt_version": SCORING_PROMPT_VERSION,
        "rubric_version": SCORING_RUBRIC_VERSION,
        "provenance": item.provenance,
        "input_content_sha256": item.content_sha256,
        "dossier": asdict(item.dossier),
        "judge": asdict(outcome.judge),
        "request": asdict(outcome.metadata),
    }


def _load_successes(path: Path, expected: dict[str, _InputItem]) -> dict[str, dict[str, Any]]:
    successes: dict[str, dict[str, Any]] = {}
    for row in _read_jsonl(path):
        item_id = str(row.get("item_id") or "")
        if item_id not in expected:
            raise ValueError(f"checkpoint item_id is not in current input: {item_id}")
        if item_id in successes:
            raise ValueError(f"duplicate successful checkpoint item_id: {item_id}")
        successes[item_id] = row
    return successes


def _percentile95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * 0.95) - 1)]


def _ranked_row(
    *, rank: int, assessment: dict[str, Any], dossier: EvidenceDossier, judge: JudgeResult
) -> dict[str, Any]:
    provenance = assessment.get("provenance") or {}
    request = assessment.get("request") or {}
    row = {
        "run_id": assessment["run_id"],
        "rank": rank,
        "item_id": dossier.item_id,
        "judge_provider": "openrouter" if request.get("requested_model") != "rules" else "rules",
        "judge_model": request.get("returned_model"),
        "requested_model": request.get("requested_model"),
        "prompt_version": assessment.get("prompt_version"),
        "rubric_version": assessment.get("rubric_version"),
        "request_attempts": request.get("attempts"),
        "latency_seconds": request.get("latency_seconds"),
        "source_id": provenance.get("source_id"),
        "source_type": provenance.get("source_type"),
        "agent2_model": provenance.get("agent2_model"),
        "agent2_run_id": provenance.get("run_id"),
        "agent2_path": provenance.get("path"),
        "agent2_line_number": provenance.get("line_number"),
        "agent2_file_sha256": provenance.get("file_sha256"),
        "agent2_audit_status": provenance.get("audit_status"),
        "domain": dossier.domain,
        "topic_id": dossier.topic_id,
        "problem_name": dossier.problem_name,
        "overall_class": judge.overall_class,
        "total_score": _total_score(judge),
        "confidence": judge.confidence,
        "search_space_score": judge.search_space_score,
        "objective_clarity_score": judge.objective_clarity_score,
        "data_or_simulator_score": judge.data_or_simulator_score,
        "incumbent_bottleneck_score": judge.incumbent_bottleneck_score,
        "evidence_quality_score": judge.evidence_quality_score,
        "ai_advance_mode": judge.ai_advance_mode,
        "reasoning": judge.reasoning,
        "missing_evidence": judge.missing_evidence,
        "recommended_next_step": judge.recommended_next_step,
        "problem_description": dossier.problem_description,
        "search_space_evidence": dossier.search_space_evidence,
        "objective_function_evidence": dossier.objective_function_evidence,
        "data_or_simulator_evidence": dossier.data_or_simulator_evidence,
        "existing_ai_attempts": dossier.existing_ai_attempts,
        "current_bottlenecks": dossier.current_bottlenecks,
        "validation_path": dossier.validation_path,
        "references": dossier.references,
        "human_label": "",
        "agreement": "",
        "corrections": "",
        "evidence_errors": "",
        "final_notes": "",
    }
    return row


def _publish(
    *,
    run_id: str,
    run_dir: Path,
    successes: dict[str, dict[str, Any]],
    no_cards: bool,
    output_jsonl: str | None,
    output_csv: str | None,
) -> tuple[Path, Path, list[ResearchQuestionCard]]:
    assessments: dict[str, dict[str, Any]] = successes
    pairs: list[tuple[EvidenceDossier, JudgeResult]] = []
    for item_id, assessment in assessments.items():
        dossier = EvidenceDossier(**assessment["dossier"])
        judge = JudgeResult(**assessment["judge"])
        pairs.append((dossier, judge))
    ranked = rank_problems(pairs)
    ranked_rows = [
        _ranked_row(
            rank=rank,
            assessment=assessments[dossier.item_id],
            dossier=dossier,
            judge=judge,
        )
        for rank, dossier, judge in ranked
    ]
    jsonl_path = Path(output_jsonl) if output_jsonl else run_dir / "ranked.jsonl"
    csv_path = Path(output_csv) if output_csv else run_dir / "ranked.csv"
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_tmp = jsonl_path.with_suffix(jsonl_path.suffix + ".tmp")
    csv_tmp = csv_path.with_suffix(csv_path.suffix + ".tmp")
    write_jsonl(jsonl_tmp, ranked_rows)
    write_csv(csv_tmp, ranked_rows)
    os.replace(jsonl_tmp, jsonl_path)
    os.replace(csv_tmp, csv_path)

    cards: list[ResearchQuestionCard] = []
    if not no_cards:
        cards_dir = run_dir / "cards"
        cards_dir.mkdir(parents=True, exist_ok=True)
        for rank, dossier, judge in ranked:
            card = generate_card(rank, dossier, judge)
            if card is None:
                continue
            cards.append(card)
            card_path = cards_dir / f"rank{card.rank:03d}_{card.card_id}.json"
            card_path.write_text(
                json.dumps(card.to_dict(), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
    return jsonl_path, csv_path, cards


def run_managed_pipeline(
    *,
    input_manifest: str | None = None,
    input_jsonl: str | None = None,
    options: ManagedScoringOptions | None = None,
) -> ManagedRunResult:
    opts = options or ManagedScoringOptions()
    if not 1 <= opts.concurrency <= 4:
        raise ValueError("concurrency must be between 1 and 4")
    if opts.resume and not opts.run_id:
        raise ValueError("resume requires an explicit stable run_id")
    run_id = opts.run_id or _make_run_id()
    if not _RUN_ID_RE.fullmatch(run_id):
        raise ValueError("run_id must contain only letters, digits, dot, underscore, and hyphen")
    run_dir = Path(opts.run_dir) if opts.run_dir else Path("runs") / "agent3" / run_id
    state_path = run_dir / "run_manifest.json"
    checkpoint_path = run_dir / "assessments.jsonl"
    failures_path = run_dir / "failures.jsonl"

    if opts.resume:
        if not run_dir.is_dir() or not state_path.is_file():
            raise FileNotFoundError(f"resume run directory is incomplete: {run_dir}")
    else:
        if state_path.exists() or checkpoint_path.exists():
            raise FileExistsError(f"refusing to overwrite existing Agent3 run: {run_dir}")
        run_dir.mkdir(parents=True, exist_ok=True)

    items, input_identity = _load_input(
        input_manifest=input_manifest, input_jsonl=input_jsonl
    )
    by_id = {item.dossier.item_id: item for item in items}
    settings = ApiSettings.from_env(
        env_file=opts.env_file,
        override_env_file=bool(opts.env_file),
    )
    contract = _contract(settings, input_identity)
    if opts.resume:
        prior_state = json.loads(state_path.read_text(encoding="utf-8"))
        if prior_state.get("contract", {}).get("contract_sha256") != contract["contract_sha256"]:
            raise ValueError("resume contract mismatch (input/model/prompt/rubric/settings changed)")

    successes = _load_successes(checkpoint_path, by_id)
    pending = [item for item in items if item.dossier.item_id not in successes]
    current_concurrency = opts.concurrency
    failures: list[dict[str, Any]] = []
    latencies: list[float] = [
        float(row.get("request", {}).get("latency_seconds") or 0.0)
        for row in successes.values()
    ]

    def write_state(status: str) -> None:
        _atomic_json(state_path, {
            "run_id": run_id,
            "status": status,
            "updated_at": _now(),
            "contract": contract,
            "settings": settings.masked_dict(),
            "requested_concurrency": opts.concurrency,
            "current_concurrency": current_concurrency,
            "no_cards": opts.no_cards,
            "total": len(items),
            "completed": len(successes),
            "unresolved_failures": len(failures),
            "p95_latency_seconds": round(_percentile95(latencies), 6),
        })

    write_state("running")
    offset = 0
    while offset < len(pending):
        chunk = pending[offset: offset + current_concurrency]
        offset += len(chunk)
        saw_429 = False
        chunk_latencies: list[float] = []
        with ThreadPoolExecutor(max_workers=current_concurrency) as pool:
            futures = {
                pool.submit(score_dossier_with_metadata, item.dossier, settings): item
                for item in chunk
            }
            for future in as_completed(futures):
                item = futures[future]
                try:
                    outcome = future.result()
                except Exception as exc:
                    error_text = f"{type(exc).__name__}: {exc}"
                    saw_429 = saw_429 or "429" in error_text
                    failure = {
                        "run_id": run_id,
                        "item_id": item.dossier.item_id,
                        "failed_at": _now(),
                        "error": error_text[:1000],
                        "provenance": item.provenance,
                    }
                    failures.append(failure)
                    _append_jsonl(failures_path, failure)
                else:
                    record = _assessment_record(item, outcome, run_id)
                    _append_jsonl(checkpoint_path, record)
                    successes[item.dossier.item_id] = record
                    latency = outcome.metadata.latency_seconds
                    latencies.append(latency)
                    chunk_latencies.append(latency)
                write_state("running")
        if current_concurrency > 1 and (
            saw_429 or _percentile95(chunk_latencies) > opts.p95_slow_seconds
        ):
            current_concurrency = 2 if current_concurrency > 2 else 1
            write_state("running")

    if failures:
        write_state("incomplete")
        raise RuntimeError(
            f"Agent3 run {run_id} incomplete: {len(failures)} unresolved failures; "
            "no ranked artifacts were published. Resume with the same run_id."
        )

    if len(successes) != len(items):
        write_state("incomplete")
        raise RuntimeError("Agent3 checkpoint coverage is incomplete; no ranked artifacts published")

    ranked_jsonl, ranked_csv, cards = _publish(
        run_id=run_id,
        run_dir=run_dir,
        successes=successes,
        no_cards=opts.no_cards,
        output_jsonl=opts.output_jsonl,
        output_csv=opts.output_csv,
    )
    write_state("complete")
    return ManagedRunResult(
        run_id=run_id,
        status="complete",
        run_dir=str(run_dir),
        completed=len(successes),
        failed=0,
        ranked_jsonl=str(ranked_jsonl),
        ranked_csv=str(ranked_csv),
        cards=len(cards),
    )
