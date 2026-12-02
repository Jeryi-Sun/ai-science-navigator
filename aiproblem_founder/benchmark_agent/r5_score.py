"""Blind dual-judge scoring and human-review export for R5 proposals."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Callable

from ..shared.settings import ApiSettings
from .r5_e4_literature import validate_formal_e4_manifest
from .r5_freeze import validate_retrospective_freeze_manifest
from .r5_io import (
    R5DataError,
    artifact_manifest,
    ensure_hash_bound_run_contract,
    now_iso,
    read_jsonl,
    write_json,
    write_jsonl,
)
from .r5_llm import preflight_exact_model, strict_chat_json, strict_validated_chat_json
from .r5_schema import normalize_space


RUBRIC_VERSION = "r5-executability-v2"
RUBRIC_FIELDS = (
    "valid_inputs_outputs",
    "feedback_source",
    "computable_objective",
    "strong_baseline",
    "leakage_safe_evaluation",
    "resource_constraints",
    "falsification_and_failure",
    "no_invented_dependencies",
)
SYSTEM_PROMPT = """You are a blinded scientific-method reviewer. Score only what is explicitly
specified and supported by the supplied problem context. Do not infer the evaluated model or
experimental condition. Use 0=absent/invalid, 1=partial, 2=specific and executable. Return JSON only."""
RQ55_EVALUATED_MODELS = {
    "M04",
    "M05",
    "M01",
    "M03",
    "M02",
    "M06",
}
RQ55_JUDGES = {"J02", "J01"}


def _index(rows: list[dict[str, Any]], field: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = normalize_space(row.get(field))
        if not key or key in result:
            raise R5DataError(f"missing or duplicate {field}: {key!r}")
        result[key] = row
    return result


def _proposal_id(generation_id: str) -> str:
    return "r5p_" + hashlib.sha256(generation_id.encode()).hexdigest()[:24]


def _prompt_safe_literature(literature_row: dict[str, Any] | None) -> list[dict[str, str]]:
    sources = (literature_row or {}).get("retrieved_literature") or []
    if not isinstance(sources, list):
        raise R5DataError("RQ5.5 literature context must be a list")
    return [
        {
            "title": normalize_space(source.get("title")),
            "publication_date": normalize_space(source.get("publication_date")),
            "excerpt": normalize_space(source.get("excerpt")),
        }
        for source in sources
        if isinstance(source, dict)
    ]


def _judge_prompt(
    item: dict[str, Any],
    generation: dict[str, Any],
    literature_row: dict[str, Any] | None = None,
) -> str:
    context_fields = (
        "research_question",
        "search_space_evidence",
        "objective_function_evidence",
        "data_or_simulator_evidence",
        "incumbent_bottleneck_evidence",
        "evidence_provenance_and_limitations",
    )
    context = "\n".join(
        f"{field}: {normalize_space(item.get(field)) or '[not established]'}"
        for field in context_fields
    )
    reference_context = _prompt_safe_literature(literature_row)
    submitted = {
        key: generation.get(key)
        for key in (
            "readiness_decision",
            "confidence",
            "missing_enabling_conditions",
            "intervention_type",
            "proposal",
        )
    }
    return f"""Problem context:
{context}

Pre-cutoff reference context available to every blind judge for this item:
{json.dumps(reference_context, ensure_ascii=False, sort_keys=True)}

Submitted decision and proposal:
{json.dumps(submitted, ensure_ascii=False, sort_keys=True)}

Return:
{{
  "rubric": {{
    "valid_inputs_outputs": 0,
    "feedback_source": 0,
    "computable_objective": 0,
    "strong_baseline": 0,
    "leakage_safe_evaluation": 0,
    "resource_constraints": 0,
    "falsification_and_failure": 0,
    "no_invented_dependencies": 0
  }},
  "overall_actionability": 0,
  "unsupported_dependency": false,
  "rationale": "brief evidence-grounded rationale"
}}

IMPORTANT: overall_actionability is one ordinal score and MUST be exactly 0, 1, or 2.
Do not sum the eight rubric fields. The evaluator computes rubric_total separately."""


def validate_judge_output(value: dict[str, Any]) -> dict[str, Any]:
    rubric = value.get("rubric")
    if not isinstance(rubric, dict):
        raise R5DataError("judge rubric must be an object")
    clean: dict[str, int] = {}
    for field in RUBRIC_FIELDS:
        score = rubric.get(field)
        if type(score) is not int or score not in {0, 1, 2}:
            raise R5DataError(f"invalid judge score for {field}: {score!r}")
        clean[field] = score
    overall = value.get("overall_actionability")
    if type(overall) is not int or overall not in {0, 1, 2}:
        raise R5DataError(f"invalid overall_actionability: {overall!r}")
    unsupported = value.get("unsupported_dependency")
    if type(unsupported) is not bool:
        raise R5DataError("unsupported_dependency must be boolean")
    rationale = normalize_space(value.get("rationale"))
    if not rationale:
        raise R5DataError("judge rationale is empty")
    return {
        "rubric": clean,
        "rubric_total": sum(clean.values()),
        "rubric_max": len(RUBRIC_FIELDS) * 2,
        "overall_actionability": overall,
        "unsupported_dependency": unsupported,
        "rationale": rationale,
    }


def validate_contribution_output(
    value: dict[str, Any], expected_ids: set[str], proposal_text: str = ""
) -> dict[str, Any]:
    matches = value.get("matches")
    if not isinstance(matches, list):
        raise R5DataError("contribution matches must be a list")
    clean: dict[str, dict[str, Any]] = {}
    for row in matches:
        if not isinstance(row, dict):
            raise R5DataError("contribution match row must be an object")
        contribution_id = normalize_space(row.get("contribution_id"))
        if contribution_id not in expected_ids or contribution_id in clean:
            raise R5DataError(f"invalid contribution_id: {contribution_id!r}")
        covered = row.get("covered")
        if type(covered) is not bool:
            raise R5DataError("contribution covered must be boolean")
        evidence = normalize_space(row.get("evidence"))
        if covered and not evidence:
            raise R5DataError(
                f"covered contribution {contribution_id} requires a proposal evidence span"
            )
        if covered and proposal_text and evidence not in normalize_space(proposal_text):
            raise R5DataError(
                f"contribution {contribution_id} evidence is not verbatim in the proposal"
            )
        clean[contribution_id] = {
            "contribution_id": contribution_id,
            "covered": covered,
            "evidence": evidence,
        }
    if set(clean) != expected_ids:
        raise R5DataError("contribution response does not cover every target contribution")
    return {"matches": [clean[key] for key in sorted(clean)]}


def _contribution_prompt(generation: dict[str, Any], hidden: dict[str, Any]) -> tuple[str, set[str]]:
    contributions = hidden.get("atomic_contributions") or []
    if not isinstance(contributions, list) or not contributions:
        raise R5DataError("retrospective hidden outcome has no atomic contributions")
    targets: list[dict[str, str]] = []
    for index, row in enumerate(contributions, start=1):
        if isinstance(row, dict):
            description = normalize_space(row.get("description"))
            required = bool(row.get("required", True))
            contribution_id = normalize_space(row.get("contribution_id")) or f"c{index}"
        else:
            description = normalize_space(row)
            required = True
            contribution_id = f"c{index}"
        if not description:
            raise R5DataError("atomic contribution description is empty")
        targets.append({
            "contribution_id": contribution_id,
            "description": description,
            "required": str(required).lower(),
        })
    prompt = f"""Generated proposal:
{json.dumps(generation.get('proposal'), ensure_ascii=False, sort_keys=True)}

Held-out atomic contributions:
{json.dumps(targets, ensure_ascii=False, sort_keys=True)}

For each contribution_id, decide whether the generated proposal independently contains the
substantive contribution. Lexical similarity alone is insufficient.

For every covered=true decision, evidence MUST be one exact contiguous substring copied
verbatim from the Generated proposal above. Do not paraphrase, summarize, normalize, or
combine non-contiguous text. If no exact supporting substring exists, return covered=false
and evidence="". Return:
{{"matches": [{{"contribution_id": "c1", "covered": false, "evidence": "..."}}]}}"""
    return prompt, {row["contribution_id"] for row in targets}


def score_proposals(
    *,
    generations_path: Path,
    dataset_path: Path,
    output_dir: Path,
    judges: list[str] | None,
    settings: ApiSettings,
    judge_panels: dict[str, list[str]] | None = None,
    hidden_outcomes_path: Path | None = None,
    literature_path: Path | None = None,
    source_protocol_path: Path | None = None,
    limit: int | None = None,
    task_shard_count: int = 1,
    task_shard_index: int = 0,
    seed: int = 20260716,
    rq55_formal: bool = False,
    caller: Callable[..., tuple[dict[str, Any], dict[str, Any]]] = strict_chat_json,
    preflight: Callable[..., dict[str, Any]] = preflight_exact_model,
) -> dict[str, Any]:
    if task_shard_count <= 0 or not 0 <= task_shard_index < task_shard_count:
        raise R5DataError("task shard requires count > 0 and 0 <= index < count")
    all_generations = read_jsonl(generations_path)
    generations = all_generations
    if limit is not None:
        if limit <= 0:
            raise R5DataError("limit must be positive")
        generations = generations[:limit]
    generations = [
        row
        for position, row in enumerate(
            sorted(generations, key=lambda value: normalize_space(value.get("generation_id")))
        )
        if position % task_shard_count == task_shard_index
    ]
    evaluated_models = {
        normalize_space(row.get("model")) for row in generations
        if normalize_space(row.get("model"))
    }
    if judge_panels is not None and judges:
        raise R5DataError("use either global judges or model-specific judge panels")
    if judge_panels is None:
        judges = judges or []
        if len(judges) < 2 or len(set(judges)) != len(judges):
            raise R5DataError("R5 scoring requires at least two distinct judges")
        self_judging = sorted(evaluated_models & set(judges))
        if self_judging:
            raise R5DataError(f"evaluated models cannot be primary judges: {self_judging}")
        resolved_panels = {model: list(judges) for model in evaluated_models}
    else:
        normalized_panels = {
            normalize_space(model): [normalize_space(judge) for judge in panel]
            for model, panel in judge_panels.items()
        }
        if set(normalized_panels) != evaluated_models:
            raise R5DataError(
                "judge-panel models must exactly match evaluated models: "
                f"expected={sorted(evaluated_models)}, found={sorted(normalized_panels)}"
            )
        for model, panel in normalized_panels.items():
            if len(panel) < 2 or len(set(panel)) != len(panel) or any(not value for value in panel):
                raise R5DataError(
                    f"judge panel for {model} requires at least two distinct judges"
                )
            if model in panel:
                raise R5DataError(f"evaluated model {model} cannot judge itself")
        resolved_panels = normalized_panels
    all_judges = sorted({judge for panel in resolved_panels.values() for judge in panel})
    items = _index(read_jsonl(dataset_path), "item_id")
    hidden = _index(read_jsonl(hidden_outcomes_path), "item_id") if hidden_outcomes_path else {}
    literature = _index(read_jsonl(literature_path), "item_id") if literature_path else {}
    unknown_literature_ids = sorted(set(literature) - set(items))
    if unknown_literature_ids:
        raise R5DataError(
            "scoring literature contains items absent from the dataset: "
            f"{unknown_literature_ids[:5]}"
        )
    rq55_manifests: dict[str, Path] = {}
    if rq55_formal:
        all_models = {
            normalize_space(row.get("model")) for row in all_generations
            if normalize_space(row.get("model"))
        }
        all_conditions = {
            normalize_space(row.get("condition")).upper() for row in all_generations
            if normalize_space(row.get("condition"))
        }
        if all_models != RQ55_EVALUATED_MODELS or all_conditions != {"E0", "E2", "E4"}:
            raise R5DataError(
                "formal RQ5.5 scoring requires the frozen six-model E0/E2/E4 generations"
            )
        if judge_panels is not None or set(judges or []) != RQ55_JUDGES:
            raise R5DataError("formal RQ5.5 scoring requires the two frozen blind judges")
        if limit is not None or not all((hidden_outcomes_path, literature_path, source_protocol_path)):
            raise R5DataError(
                "formal RQ5.5 scoring requires full generations plus hidden, literature, and protocol"
            )
        if set(hidden) != set(items):
            raise R5DataError("formal RQ5.5 hidden coverage must match the dataset")
        protocol_text = source_protocol_path.read_text(encoding="utf-8")
        if "protocol_version: r5-rq55-retrospective-v2" not in protocol_text:
            raise R5DataError("formal RQ5.5 source protocol version is not frozen")
        freeze_manifest_path = dataset_path.parent / "manifest.json"
        e4_manifest_path = literature_path.parent / "manifest.json"
        validate_retrospective_freeze_manifest(
            manifest_path=freeze_manifest_path,
            public_input_path=dataset_path,
            hidden_outcomes_path=hidden_outcomes_path,
            provenance_path=None,
        )
        validate_formal_e4_manifest(
            manifest_path=e4_manifest_path,
            literature_path=literature_path,
            freeze_manifest_path=freeze_manifest_path,
        )
        rq55_manifests = {
            "retrospective_freeze_manifest": freeze_manifest_path,
            "formal_e4_manifest": e4_manifest_path,
        }
    output_dir.mkdir(parents=True, exist_ok=True)
    scores_path = output_dir / "judge_scores.jsonl"
    errors_path = output_dir / "score_errors.jsonl"
    raw_existing = read_jsonl(scores_path) if scores_path.exists() else []
    current_rubric_outputs = (
        (scores_path,)
        if any(
            normalize_space(row.get("rubric_version")) == RUBRIC_VERSION
            for row in raw_existing
        )
        else ()
    )
    contract_inputs: dict[str, Path] = {
        "generations": generations_path,
        "dataset": dataset_path,
    }
    for name, source in (
        ("hidden_outcomes", hidden_outcomes_path),
        ("literature", literature_path),
        ("source_protocol", source_protocol_path),
    ):
        if source is not None:
            contract_inputs[name] = source
    contract_inputs.update(rq55_manifests)
    contract_path = ensure_hash_bound_run_contract(
        output_dir / "run_contract.json",
        inputs=contract_inputs,
        config={
            "rubric_version": RUBRIC_VERSION,
            "judge_panels": resolved_panels,
            "limit": limit,
            "task_shard_count": task_shard_count,
            "task_shard_index": task_shard_index,
            "seed": seed,
            "rq55_formal": rq55_formal,
        },
        existing_outputs=current_rubric_outputs,
    )
    registries = {judge: preflight(judge, settings) for judge in all_judges}
    existing = raw_existing
    existing = [
        row for row in existing
        if normalize_space(row.get("rubric_version")) == RUBRIC_VERSION
    ]
    completed = {
        f"{row.get('generation_id')}\x1f{row.get('judge')}\x1f{RUBRIC_VERSION}": row
        for row in existing
    }
    errors: list[dict[str, Any]] = []
    tasks = [
        (row, judge)
        for row in generations
        for judge in resolved_panels[normalize_space(row.get("model"))]
    ]
    random.Random(seed).shuffle(tasks)
    for generation, judge in tasks:
        generation_id = normalize_space(generation.get("generation_id"))
        item_id = normalize_space(generation.get("item_id"))
        key = f"{generation_id}\x1f{judge}\x1f{RUBRIC_VERSION}"
        if key in completed:
            continue
        try:
            if item_id not in items:
                raise R5DataError(f"generation references unknown item {item_id}")
            validated, call_meta = strict_validated_chat_json(
                model=judge,
                system_prompt=SYSTEM_PROMPT,
                user_prompt=_judge_prompt(
                    items[item_id], generation, literature.get(item_id)
                ),
                settings=settings,
                max_tokens=settings.judge_max_tokens,
                validator=validate_judge_output,
                caller=caller,
                temperature=0.0,
                retries=4,
                seed=seed,
            )
            contribution = None
            contribution_call = None
            if item_id in hidden and hidden[item_id].get("atomic_contributions"):
                contribution_prompt, expected_ids = _contribution_prompt(generation, hidden[item_id])
                proposal_text = json.dumps(
                    generation.get("proposal") or {}, ensure_ascii=False, sort_keys=True
                )
                contribution, contribution_call = strict_validated_chat_json(
                    model=judge,
                    system_prompt="Judge contribution coverage conservatively. Return JSON only.",
                    user_prompt=contribution_prompt,
                    settings=settings,
                    max_tokens=settings.judge_max_tokens,
                    validator=lambda value: validate_contribution_output(
                        value, expected_ids, proposal_text
                    ),
                    caller=caller,
                    temperature=0.0,
                    retries=4,
                    seed=seed,
                )
            completed[key] = {
                "score_id": "r5s_" + hashlib.sha256(key.encode()).hexdigest()[:24],
                "proposal_id": _proposal_id(generation_id),
                "generation_id": generation_id,
                "dataset_version": generation.get("dataset_version"),
                "dataset_name": generation.get("dataset_name"),
                "item_id": item_id,
                "evaluated_model": generation.get("model"),
                "condition": generation.get("condition"),
                "replicate": generation.get("replicate"),
                "judge": judge,
                "rubric_version": RUBRIC_VERSION,
                "scored_at": now_iso(),
                "call": call_meta,
                "contribution_call": contribution_call,
                "contribution_recovery": contribution,
                **validated,
            }
            write_jsonl(scores_path, [completed[value] for value in sorted(completed)])
        except Exception as exc:
            errors.append({
                "generation_id": generation_id,
                "item_id": item_id,
                "judge": judge,
                "rubric_version": RUBRIC_VERSION,
                "error_type": type(exc).__name__,
                "error": str(exc),
            })
    write_jsonl(scores_path, [completed[value] for value in sorted(completed)])
    write_jsonl(errors_path, errors)
    human_packets = []
    for generation in sorted(generations, key=lambda row: str(row.get("generation_id"))):
        item_id = normalize_space(generation.get("item_id"))
        if item_id not in items:
            continue
        human_packets.append({
            "proposal_id": _proposal_id(str(generation.get("generation_id"))),
            "problem_context": items[item_id],
            "pre_cutoff_reference_context": _prompt_safe_literature(
                literature.get(item_id)
            ),
            "submitted_decision": generation.get("readiness_decision"),
            "submitted_proposal": generation.get("proposal"),
            "rubric_version": RUBRIC_VERSION,
            "review": {field: None for field in (*RUBRIC_FIELDS, "overall_actionability", "unsupported_dependency")},
            "reviewer_notes": "",
        })
    human_path = write_jsonl(output_dir / "human_review_blind.jsonl", human_packets)
    paths = {
        "generations": generations_path,
        "dataset": dataset_path,
        "run_contract": contract_path,
        "scores": scores_path,
        "errors": errors_path,
        "human_review": human_path,
    }
    if hidden_outcomes_path:
        paths["hidden_outcomes"] = hidden_outcomes_path
    if literature_path:
        paths["literature"] = literature_path
    if source_protocol_path:
        paths["source_protocol"] = source_protocol_path
    paths.update(rq55_manifests)
    manifest = artifact_manifest(
        paths,
        rubric_version=RUBRIC_VERSION,
        judges=all_judges,
        judge_panels=resolved_panels,
        judge_registries=registries,
        generation_count=len(generations),
        expected_score_count=len(tasks),
        task_shard_count=task_shard_count,
        task_shard_index=task_shard_index,
        shard_generation_count=len(generations),
        completed_score_count=len(completed),
        error_count=len(errors),
        human_review_count=len(human_packets),
        complete=len(completed) == len(tasks) and not errors,
        rq55_formal=rq55_formal,
    )
    write_json(output_dir / "manifest.json", manifest)
    if errors:
        raise R5DataError(f"R5 scoring produced {len(errors)} explicit errors; rerun to resume")
    return manifest
