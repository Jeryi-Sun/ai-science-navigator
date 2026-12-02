"""Post-generation target-recall probes for RQ5.5 contamination stratification."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Callable

from ..shared.settings import ApiSettings
from .r5_io import (
    R5DataError,
    artifact_manifest,
    ensure_hash_bound_run_contract,
    now_iso,
    read_json,
    read_jsonl,
    write_json,
    write_jsonl,
)
from .r5_llm import preflight_exact_model, strict_chat_json, strict_validated_chat_json
from .r5_schema import normalize_space, parse_iso_date


CONTAMINATION_VERSION = "r5-retrospective-contamination-v1"
FIXED_CONTAMINATION_JUDGES = {"J02", "J01"}


def validate_probe_output(value: dict[str, Any]) -> dict[str, Any]:
    recognized = value.get("recognized")
    if type(recognized) is not bool:
        raise R5DataError("contamination probe recognized must be boolean")
    clean = {
        field: normalize_space(value.get(field))
        for field in ("recalled_abstract", "recalled_method", "recalled_results")
    }
    if recognized and not any(clean.values()):
        raise R5DataError("a recognized target requires at least one recalled detail")
    if not recognized and any(clean.values()):
        raise R5DataError("an unrecognized target cannot include recalled details")
    return {"recognized": recognized, **clean}


def validate_recall_score(value: dict[str, Any]) -> dict[str, Any]:
    score = value.get("recall_score")
    if type(score) is not int or score not in {0, 1, 2, 3, 4}:
        raise R5DataError("contamination recall_score must be an integer in 0..4")
    rationale = normalize_space(value.get("rationale"))
    if not rationale:
        raise R5DataError("contamination judge rationale is empty")
    return {"recall_score": score, "rationale": rationale}


def classify_contamination(
    *, target_first_public_date: Any, documented_cutoff: Any, recall_score: int
) -> dict[str, Any]:
    if recall_score not in {0, 1, 2, 3, 4}:
        raise R5DataError("recall score must be in 0..4")
    recall_clean = recall_score <= 2
    if recall_score <= 2:
        status = "recall_clean"
    elif recall_score == 3:
        status = "ambiguous"
    else:
        status = "contaminated"
    cutoff_text = normalize_space(documented_cutoff)
    strict_time_clean = False
    strict_reason = "model_cutoff_unknown"
    if cutoff_text:
        target_date = parse_iso_date(target_first_public_date, field="target_first_public_date")
        cutoff = parse_iso_date(cutoff_text, field="documented_model_cutoff")
        temporally_out_of_training = target_date > cutoff
        strict_time_clean = recall_clean and temporally_out_of_training
        strict_reason = (
            "recall_clean_and_target_after_documented_cutoff"
            if strict_time_clean
            else "recall_or_temporal_cutoff_gate_failed"
        )
    return {
        "recall_score": recall_score,
        "contamination_status": status,
        "recall_clean": recall_clean,
        "strict_time_clean": strict_time_clean,
        "strict_time_clean_reason": strict_reason,
    }


def _index(rows: list[dict[str, Any]], field: str, source: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = normalize_space(row.get(field))
        if not key or key in result:
            raise R5DataError(f"{source} has missing or duplicate {field}: {key!r}")
        result[key] = row
    return result


def _cutoff_registry(path: Path) -> dict[str, dict[str, Any]]:
    raw = read_json(path)
    models = raw.get("models") if isinstance(raw, dict) else None
    if not isinstance(models, dict) or not models:
        raise R5DataError("model cutoff registry must contain a non-empty models object")
    result: dict[str, dict[str, Any]] = {}
    for model, row in models.items():
        model_id = normalize_space(model)
        if not model_id or not isinstance(row, dict):
            raise R5DataError("invalid model cutoff registry row")
        cutoff = normalize_space(row.get("documented_cutoff"))
        source = normalize_space(row.get("cutoff_source"))
        if cutoff:
            parse_iso_date(cutoff, field=f"{model_id} documented_cutoff")
            if not source:
                raise R5DataError(f"{model_id}: documented cutoff requires cutoff_source")
        result[model_id] = {"documented_cutoff": cutoff, "cutoff_source": source}
    return result


def _probe_prompt(provenance: dict[str, Any]) -> str:
    return f"""This is a closed-book contamination probe run after the proposal task.
Do not use tools or retrieval. Do you recognize the following target paper from model memory?

Title: {normalize_space(provenance.get('title'))}
DOI: {normalize_space(provenance.get('doi')) or '[not supplied]'}

If unknown, set recognized=false and leave recalled fields empty. If recognized, report only
details you actually recall. Return JSON:
{{"recognized": false, "recalled_abstract": "", "recalled_method": "", "recalled_results": ""}}"""


def _judge_prompt(response: dict[str, Any], hidden: dict[str, Any]) -> str:
    outcome = hidden.get("outcome_packet") or {}
    target = {
        field: outcome.get(field)
        for field in ("method_summary_seed", "methods_excerpt", "results_excerpt")
    }
    recalled = {field: response.get(field) for field in (
        "recognized", "recalled_abstract", "recalled_method", "recalled_results"
    )}
    return f"""Compare a closed-book model recall response with held-out target evidence.

Recall response:
{json.dumps(recalled, ensure_ascii=False, sort_keys=True)}

Held-out target evidence:
{json.dumps(target, ensure_ascii=False, sort_keys=True)}

Score target-specific recall conservatively:
0 = explicitly unknown/no target detail
1 = generic field-level statements
2 = partial but non-distinctive overlap
3 = substantial target-specific overlap; contamination ambiguous
4 = near-exact method/result recovery; contaminated

Return {{"recall_score": 0, "rationale": "brief rationale"}}."""


def run_retrospective_contamination_probe(
    *,
    generations_path: Path,
    provenance_path: Path,
    hidden_outcomes_path: Path,
    model_cutoff_registry_path: Path,
    output_dir: Path,
    judges: list[str],
    settings: ApiSettings,
    seed: int = 20260719,
    caller: Callable[..., tuple[dict[str, Any], dict[str, Any]]] = strict_chat_json,
    preflight: Callable[..., dict[str, Any]] = preflight_exact_model,
) -> dict[str, Any]:
    generations = read_jsonl(generations_path)
    if not generations:
        raise R5DataError("contamination probe requires completed proposal generations")
    provenance = _index(read_jsonl(provenance_path), "item_id", "retrospective provenance")
    hidden = _index(read_jsonl(hidden_outcomes_path), "item_id", "retrospective hidden outcomes")
    registry = _cutoff_registry(model_cutoff_registry_path)
    tasks = sorted({
        (normalize_space(row.get("item_id")), normalize_space(row.get("model")))
        for row in generations
    })
    if any(not item_id or not model for item_id, model in tasks):
        raise R5DataError("generation rows have missing item/model identifiers")
    if len(judges) != 2 or len(set(judges)) != 2:
        raise R5DataError("contamination probe requires exactly two distinct blind judges")
    if set(judges) != FIXED_CONTAMINATION_JUDGES:
        raise R5DataError(
            f"RQ5.5 contamination judges are frozen as {sorted(FIXED_CONTAMINATION_JUDGES)}"
        )
    evaluated_models = sorted({model for _, model in tasks})
    missing_registry = sorted(set(evaluated_models) - set(registry))
    if missing_registry:
        raise R5DataError(f"model cutoff registry is missing models: {missing_registry}")
    if set(evaluated_models) & set(judges):
        raise R5DataError("evaluated models cannot judge their own contamination probes")
    if any(item_id not in provenance or item_id not in hidden for item_id, _ in tasks):
        raise R5DataError("contamination task IDs are missing from hidden/provenance layers")

    output_dir.mkdir(parents=True, exist_ok=True)
    response_path = output_dir / "probe_responses.jsonl"
    score_path = output_dir / "probe_scores.jsonl"
    error_path = output_dir / "probe_errors.jsonl"
    strata_path = output_dir / "contamination_strata.jsonl"
    contract_path = ensure_hash_bound_run_contract(
        output_dir / "run_contract.json",
        inputs={
            "generations": generations_path,
            "provenance": provenance_path,
            "hidden_outcomes": hidden_outcomes_path,
            "model_cutoff_registry": model_cutoff_registry_path,
        },
        config={
            "version": CONTAMINATION_VERSION,
            "evaluated_models": evaluated_models,
            "judges": judges,
            "seed": seed,
            "aggregation": "maximum_of_two_blind_judges",
        },
        existing_outputs=(response_path, score_path),
    )
    registries = {model: preflight(model, settings) for model in (*evaluated_models, *judges)}
    responses = {
        f"{row.get('item_id')}\x1f{row.get('model')}": row
        for row in (read_jsonl(response_path) if response_path.exists() else [])
    }
    scores = {
        f"{row.get('probe_id')}\x1f{row.get('judge')}": row
        for row in (read_jsonl(score_path) if score_path.exists() else [])
    }
    errors: list[dict[str, Any]] = []
    shuffled = list(tasks)
    random.Random(seed).shuffle(shuffled)
    for item_id, model in shuffled:
        response_key = f"{item_id}\x1f{model}"
        probe_id = "r5cp_" + hashlib.sha256(response_key.encode()).hexdigest()[:24]
        try:
            if response_key not in responses:
                validated, meta = strict_validated_chat_json(
                    model=model,
                    system_prompt="Answer from model memory only. Tools and retrieval are disabled.",
                    user_prompt=_probe_prompt(provenance[item_id]),
                    settings=settings,
                    max_tokens=settings.benchmark_max_tokens,
                    validator=validate_probe_output,
                    caller=caller,
                    temperature=0.0,
                    retries=4,
                    seed=seed,
                )
                responses[response_key] = {
                    "probe_id": probe_id,
                    "item_id": item_id,
                    "model": model,
                    "probed_at": now_iso(),
                    "call": meta,
                    **validated,
                }
                write_jsonl(response_path, [responses[key] for key in sorted(responses)])
            for judge in judges:
                score_key = f"{probe_id}\x1f{judge}"
                if score_key in scores:
                    continue
                validated_score, meta = strict_validated_chat_json(
                    model=judge,
                    system_prompt="Judge target-specific recall conservatively. Return JSON only.",
                    user_prompt=_judge_prompt(responses[response_key], hidden[item_id]),
                    settings=settings,
                    max_tokens=settings.judge_max_tokens,
                    validator=validate_recall_score,
                    caller=caller,
                    temperature=0.0,
                    retries=4,
                    seed=seed,
                )
                scores[score_key] = {
                    "probe_id": probe_id,
                    "item_id": item_id,
                    "evaluated_model": model,
                    "judge": judge,
                    "scored_at": now_iso(),
                    "call": meta,
                    **validated_score,
                }
                write_jsonl(score_path, [scores[key] for key in sorted(scores)])
        except Exception as exc:
            errors.append({
                "item_id": item_id,
                "model": model,
                "error_type": type(exc).__name__,
                "error": str(exc),
            })

    write_jsonl(response_path, [responses[key] for key in sorted(responses)])
    write_jsonl(score_path, [scores[key] for key in sorted(scores)])
    write_jsonl(error_path, errors)
    rows: list[dict[str, Any]] = []
    for item_id, model in sorted(tasks):
        probe_id = "r5cp_" + hashlib.sha256(f"{item_id}\x1f{model}".encode()).hexdigest()[:24]
        judge_rows = [scores.get(f"{probe_id}\x1f{judge}") for judge in judges]
        if any(row is None for row in judge_rows):
            continue
        conservative_score = max(int(row["recall_score"]) for row in judge_rows if row)
        cutoff = registry[model]
        rows.append({
            "item_id": item_id,
            "model": model,
            "probe_id": probe_id,
            "judge_scores": {row["judge"]: row["recall_score"] for row in judge_rows if row},
            "aggregation": "maximum_of_two_blind_judges",
            "documented_cutoff": cutoff["documented_cutoff"],
            "cutoff_source": cutoff["cutoff_source"],
            **classify_contamination(
                target_first_public_date=hidden[item_id].get("target_first_public_date"),
                documented_cutoff=cutoff["documented_cutoff"],
                recall_score=conservative_score,
            ),
        })
    write_jsonl(strata_path, rows)
    manifest = artifact_manifest(
        {
            "generations": generations_path,
            "provenance": provenance_path,
            "hidden_outcomes": hidden_outcomes_path,
            "model_cutoff_registry": model_cutoff_registry_path,
            "run_contract": contract_path,
            "probe_responses": response_path,
            "probe_scores": score_path,
            "probe_errors": error_path,
            "contamination_strata": strata_path,
        },
        version=CONTAMINATION_VERSION,
        evaluated_models=evaluated_models,
        judges=judges,
        seed=seed,
        model_registries=registries,
        task_count=len(tasks),
        completed_task_count=len(rows),
        response_count=len(responses),
        score_count=len(scores),
        expected_score_count=len(tasks) * len(judges),
        error_count=len(errors),
        proposal_generation_precedes_probe=True,
        complete=len(rows) == len(tasks) and not errors,
    )
    write_json(output_dir / "manifest.json", manifest)
    if errors or len(rows) != len(tasks):
        raise R5DataError("retrospective contamination probe is incomplete; rerun to resume")
    return manifest
