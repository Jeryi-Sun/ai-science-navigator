"""Dual-solvedness and enabling-condition reassessment for the repaired R5 set."""
from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

from ..shared.settings import ApiSettings
from .r5_io import (
    R5DataError,
    artifact_manifest,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from .r5_llm import preflight_exact_model, strict_validated_chat_json
from .r5_schema import normalize_doi, normalize_space


REASSESSMENT_VERSION = "r5-dual-solvedness-sufficiency-v3"
SUFFICIENCY_STATUSES = {"absent", "partial_or_weak", "sufficient"}
ENABLING_DIMENSIONS = (
    "data_or_simulator",
    "objective_or_benchmark",
    "search_space",
    "incumbent_bottleneck",
    "validation_path",
    "evidence_quality",
)
CORE_EXECUTION_DIMENSIONS = (
    "data_or_simulator",
    "objective_or_benchmark",
    "search_space",
    "validation_path",
)
MATURITY_CLASSES = {"A", "B", "C", "D"}
OPPORTUNITY_CATEGORIES = (
    "ai_ready_open",
    "already_solved_success",
    "near_mature",
    "currently_immature",
)
_TOP_LEVEL_FIELDS = {
    "scientific_problem_solvedness",
    "ai_solvedness",
    "enabling_conditions",
    "scientific_objective",
    "target_endpoint",
    "evaluation_protocol",
}
_SOLVEDNESS_FIELDS = {
    "level",
    "key_evidence_urls",
    "reasoning",
    "missing_evidence",
    "confidence",
}
_SUFFICIENCY_FIELDS = {"status", "rationale", "evidence_urls"}


def _queue_item_id(row: dict[str, Any]) -> str:
    return normalize_space((row.get("_r5") or {}).get("stable_problem_id"))


def _index_unique(
    rows: list[dict[str, Any]],
    *,
    key_fn: Callable[[dict[str, Any]], str],
    source: str,
) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for row in rows:
        item_id = key_fn(row)
        if not item_id or item_id in index:
            raise R5DataError(f"{source}: missing or duplicate item ID {item_id!r}")
        index[item_id] = row
    return index


def _source_identity(source: dict[str, Any]) -> str:
    return normalize_doi(source.get("doi")) or normalize_space(source.get("url"))


def _source_sets(card: dict[str, Any]) -> dict[str, set[str]]:
    sources = card.get("sources") or []
    if not isinstance(sources, list) or not sources:
        raise R5DataError(f"{card.get('item_id')}: source card has no sources")
    all_urls = {
        normalize_space(source.get("url"))
        for source in sources
        if isinstance(source, dict) and normalize_space(source.get("url"))
    }
    exact_urls = {
        normalize_space(source.get("url"))
        for source in sources
        if isinstance(source, dict)
        and normalize_space(source.get("relevance")).lower() == "exact"
    }
    exact_ai_urls = {
        normalize_space(source.get("url"))
        for source in sources
        if isinstance(source, dict)
        and normalize_space(source.get("relevance")).lower() == "exact"
        and normalize_space(source.get("ai_primary_method")).lower() == "yes"
    }
    scientific_breakthrough_urls = {
        normalize_space(source.get("url"))
        for source in sources
        if isinstance(source, dict)
        and normalize_space(source.get("relevance")).lower() == "exact"
        and normalize_space(source.get("source_quality")).lower() == "high"
        and source.get("breakthrough_evidence") is True
    }
    ai_breakthrough_urls = scientific_breakthrough_urls & exact_ai_urls
    return {
        "all": all_urls,
        "exact": exact_urls,
        "exact_ai": exact_ai_urls,
        "scientific_breakthrough": scientific_breakthrough_urls,
        "ai_breakthrough": ai_breakthrough_urls,
    }


def evidence_quality_status(card: dict[str, Any]) -> str:
    """Rate source adequacy independently of the legacy binary support map."""
    exact_verified = [
        source
        for source in card.get("sources") or []
        if isinstance(source, dict)
        and normalize_space(source.get("relevance")).lower() == "exact"
        and normalize_space(source.get("source_quality")).lower()
        in {"high", "moderate"}
    ]
    exact_high_identities = {
        _source_identity(source)
        for source in exact_verified
        if normalize_space(source.get("source_quality")).lower() == "high"
        and _source_identity(source)
    }
    if not exact_verified:
        return "absent"
    if len(exact_high_identities) >= 2:
        return "sufficient"
    return "partial_or_weak"


def _deterministic_evidence_quality(card: dict[str, Any]) -> dict[str, Any]:
    status = evidence_quality_status(card)
    urls = sorted({
        normalize_space(source.get("url"))
        for source in card.get("sources") or []
        if isinstance(source, dict)
        and normalize_space(source.get("url"))
        and normalize_space(source.get("relevance")).lower() == "exact"
        and normalize_space(source.get("source_quality")).lower()
        in {"high", "moderate"}
    })
    rationales = {
        "absent": "No verified exact-problem source supports executable assessment.",
        "partial_or_weak": (
            "Exact evidence exists, but fewer than two independent high-quality "
            "source identities support the assessment."
        ),
        "sufficient": (
            "At least two independent exact high-quality source identities support "
            "the assessment."
        ),
    }
    return {
        "status": status,
        "rationale": rationales[status],
        "evidence_urls": urls,
    }


def _validate_confidence(value: Any, *, field: str) -> float:
    if isinstance(value, str):
        try:
            value = float(value.strip())
        except ValueError as exc:
            raise R5DataError(f"{field} confidence must be numeric") from exc
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise R5DataError(f"{field} confidence must be numeric")
    confidence = float(value)
    if not 0.0 <= confidence <= 1.0:
        raise R5DataError(f"{field} confidence must be in [0, 1]")
    return confidence


def _validate_solvedness(
    payload: Any,
    *,
    name: str,
    known_source_urls: set[str],
    allowed_exact_urls: set[str],
    breakthrough_urls: set[str],
) -> dict[str, Any]:
    if not isinstance(payload, dict) or set(payload) != _SOLVEDNESS_FIELDS:
        raise R5DataError(
            f"{name} fields must be exactly {sorted(_SOLVEDNESS_FIELDS)}"
        )
    level = payload.get("level")
    if isinstance(level, str) and level.strip().isdigit():
        level = int(level.strip())
    if isinstance(level, bool) or not isinstance(level, int) or level not in range(1, 6):
        raise R5DataError(f"{name}.level must be an integer from 1 to 5")
    urls = payload.get("key_evidence_urls")
    if not isinstance(urls, list) or any(not normalize_space(url) for url in urls):
        raise R5DataError(f"{name}.key_evidence_urls must be a list of URLs")
    normalized_urls = list(dict.fromkeys(normalize_space(url) for url in urls))
    unknown_urls = [
        url for url in normalized_urls if url not in known_source_urls
    ]
    normalized_urls = [
        url for url in normalized_urls if url in known_source_urls
    ]
    normalized_urls = [
        url for url in normalized_urls if url in allowed_exact_urls
    ]
    downgraded_for_no_exact = level > 1 and not normalized_urls
    if downgraded_for_no_exact:
        level = 1
    if not allowed_exact_urls and level != 1:
        raise R5DataError(f"{name} must be level 1 without exact evidence")
    if level == 1:
        normalized_urls = []
    if level > 1 and not normalized_urls:
        raise R5DataError(f"{name} level >1 requires exact solution evidence")
    downgraded_for_no_breakthrough = level >= 4 and not (
        set(normalized_urls) & breakthrough_urls
    )
    if downgraded_for_no_breakthrough:
        level = 3
    missing = payload.get("missing_evidence")
    if isinstance(missing, str):
        missing = [missing] if normalize_space(missing) else []
    if not isinstance(missing, list):
        raise R5DataError(f"{name}.missing_evidence must be a list")
    reasoning = normalize_space(payload.get("reasoning"))
    if not reasoning:
        raise R5DataError(f"{name}.reasoning is empty")
    normalized_missing = [
        normalize_space(value) for value in missing if normalize_space(value)
    ]
    if downgraded_for_no_exact:
        normalized_missing.append(
            "No cited frozen exact source supports solvedness above level 1."
        )
    if downgraded_for_no_breakthrough:
        normalized_missing.append(
            "No cited exact high-quality breakthrough source supports level 4 or 5."
        )
    if unknown_urls:
        normalized_missing.append(
            f"Ignored {len(unknown_urls)} URL(s) outside the frozen source card."
        )
    return {
        "level": level,
        "key_evidence_urls": normalized_urls,
        "reasoning": reasoning,
        "missing_evidence": normalized_missing,
        "confidence": _validate_confidence(payload.get("confidence"), field=name),
    }


def validate_reassessment_payload(
    payload: dict[str, Any], *, card: dict[str, Any]
) -> dict[str, Any]:
    if not isinstance(payload, dict) or set(payload) != _TOP_LEVEL_FIELDS:
        raise R5DataError(
            f"reassessment fields must be exactly {sorted(_TOP_LEVEL_FIELDS)}"
        )
    source_sets = _source_sets(card)
    scientific = _validate_solvedness(
        payload.get("scientific_problem_solvedness"),
        name="scientific_problem_solvedness",
        known_source_urls=source_sets["all"],
        allowed_exact_urls=source_sets["exact"],
        breakthrough_urls=source_sets["scientific_breakthrough"],
    )
    ai = _validate_solvedness(
        payload.get("ai_solvedness"),
        name="ai_solvedness",
        known_source_urls=source_sets["all"],
        allowed_exact_urls=source_sets["exact_ai"],
        breakthrough_urls=source_sets["ai_breakthrough"],
    )
    if ai["level"] > scientific["level"]:
        scientific = {
            **scientific,
            "level": ai["level"],
            "key_evidence_urls": sorted(
                set(scientific["key_evidence_urls"])
                | set(ai["key_evidence_urls"])
            ),
            "reasoning": (
                scientific["reasoning"]
                + " Scientific solvedness was raised to the AI solvedness level "
                "because AI is itself a scientific solution method."
            ),
        }

    conditions = payload.get("enabling_conditions")
    if not isinstance(conditions, dict) or set(conditions) != set(ENABLING_DIMENSIONS):
        raise R5DataError(
            f"enabling_conditions must contain exactly {list(ENABLING_DIMENSIONS)}"
        )
    validated_conditions: dict[str, dict[str, Any]] = {}
    for dimension in ENABLING_DIMENSIONS:
        value = conditions[dimension]
        if not isinstance(value, dict) or set(value) != _SUFFICIENCY_FIELDS:
            raise R5DataError(
                f"{dimension} fields must be exactly {sorted(_SUFFICIENCY_FIELDS)}"
            )
        status = normalize_space(value.get("status")).lower()
        if status not in SUFFICIENCY_STATUSES:
            raise R5DataError(f"{dimension} has invalid status {status!r}")
        rationale = normalize_space(value.get("rationale"))
        if not rationale:
            raise R5DataError(f"{dimension}.rationale is empty")
        urls = value.get("evidence_urls")
        if not isinstance(urls, list):
            raise R5DataError(f"{dimension}.evidence_urls must be a list")
        normalized_urls = list(dict.fromkeys(
            normalize_space(url) for url in urls if normalize_space(url)
        ))
        unknown_urls = [
            url for url in normalized_urls if url not in source_sets["all"]
        ]
        normalized_urls = [
            url for url in normalized_urls if url in source_sets["all"]
        ]
        if unknown_urls:
            rationale = (
                f"Ignored {len(unknown_urls)} URL(s) outside the frozen source card. "
                + rationale
            )
        if status == "sufficient" and not (
            set(normalized_urls) & source_sets["exact"]
        ):
            status = "partial_or_weak" if normalized_urls else "absent"
            rationale = (
                "Conservatively downgraded because no cited frozen exact-problem "
                "source supports sufficiency. " + rationale
            )
        validated_conditions[dimension] = {
            "status": status,
            "rationale": rationale,
            "evidence_urls": normalized_urls,
        }
    validated_conditions["evidence_quality"] = _deterministic_evidence_quality(
        card
    )
    descriptors = {}
    for field in ("scientific_objective", "target_endpoint", "evaluation_protocol"):
        descriptors[field] = normalize_space(payload.get(field)) or "not operationalized"
    return {
        "scientific_problem_solvedness": scientific,
        "ai_solvedness": ai,
        "enabling_conditions": validated_conditions,
        **descriptors,
    }


def derive_maturity_class(enabling_conditions: dict[str, dict[str, Any]]) -> str:
    statuses = {
        dimension: normalize_space(enabling_conditions[dimension].get("status")).lower()
        for dimension in ENABLING_DIMENSIONS
    }
    if any(status not in SUFFICIENCY_STATUSES for status in statuses.values()):
        raise R5DataError("cannot derive maturity from invalid sufficiency labels")
    sufficient_n = sum(status == "sufficient" for status in statuses.values())
    absent_n = sum(status == "absent" for status in statuses.values())
    if sufficient_n == len(ENABLING_DIMENSIONS):
        return "A"
    if sufficient_n >= 5 and absent_n == 0 and all(
        statuses[dimension] == "sufficient" for dimension in CORE_EXECUTION_DIMENSIONS
    ):
        return "B"
    if (
        sufficient_n >= 3
        and absent_n <= 1
        and statuses["evidence_quality"] != "absent"
    ):
        return "C"
    return "D"


def classify_reassessment(payload: dict[str, Any]) -> dict[str, Any]:
    maturity_class = derive_maturity_class(payload["enabling_conditions"])
    scientific_level = int(payload["scientific_problem_solvedness"]["level"])
    if maturity_class in {"A", "B"}:
        category = (
            "ai_ready_open" if scientific_level < 4 else "already_solved_success"
        )
        readiness_target = "method_ready"
    elif maturity_class == "C":
        category = "near_mature"
        readiness_target = "infrastructure_first"
    else:
        category = "currently_immature"
        readiness_target = "insufficient_evidence"
    bottlenecks = [
        dimension
        for dimension in ENABLING_DIMENSIONS
        if payload["enabling_conditions"][dimension]["status"] != "sufficient"
    ]
    return {
        "maturity_class": maturity_class,
        "readiness_target": readiness_target,
        "opportunity_category": category,
        "bottlenecks": bottlenecks,
    }


def _assessment_prompt(card: dict[str, Any], dossier: dict[str, Any]) -> tuple[str, str]:
    source_sets = _source_sets(card)
    evidence_card = {
        "item_id": card.get("item_id"),
        "research_question": card.get("research_question"),
        "domain": card.get("domain"),
        "search_result_status": card.get("search_result_status"),
        "sources": card.get("sources") or [],
    }
    evidence_dossier = {
        field: dossier.get(field)
        for field in (
            "problem_description",
            "search_space_evidence",
            "objective_function_evidence",
            "data_or_simulator_evidence",
            "existing_ai_attempts",
            "current_bottlenecks",
            "validation_path",
        )
    }
    system = (
        "You are a conservative scientific-evidence reviewer. Assess only the exact research "
        "question using the frozen sources. Separate whether the scientific problem has been "
        "solved by any method from whether AI has solved it. A source mentioning a condition "
        "does not make that condition sufficient for an executable AI project. Do not use the "
        "legacy binary support map or legacy Agent-3 labels. Return one JSON object only."
    )
    schema = {
        "scientific_problem_solvedness": {
            "level": "integer 1-5",
            "key_evidence_urls": ["exact source URL"],
            "reasoning": "string",
            "missing_evidence": ["string"],
            "confidence": "number 0-1",
        },
        "ai_solvedness": {
            "level": "integer 1-5",
            "key_evidence_urls": ["exact AI-primary source URL"],
            "reasoning": "string",
            "missing_evidence": ["string"],
            "confidence": "number 0-1",
        },
        "enabling_conditions": {
            dimension: {
                "status": "absent|partial_or_weak|sufficient",
                "rationale": "string",
                "evidence_urls": ["frozen source URL"],
            }
            for dimension in ENABLING_DIMENSIONS
        },
        "scientific_objective": "short normalized objective",
        "target_endpoint": "short measurable endpoint or 'not operationalized'",
        "evaluation_protocol": "short protocol or 'not operationalized'",
    }
    rubric = {
        "solvedness": {
            "1": "No exact evidence of a substantive solution attempt.",
            "2": "Exact preliminary attempts or proof of concept; core endpoint not met.",
            "3": "Strong progress or active SOTA effort; major limitations remain.",
            "4": "Explicit high-quality breakthrough that essentially solves the core objective, with remaining scope or generalization gaps.",
            "5": "Broadly established, replicated, near-ceiling solution to the exact problem.",
        },
        "data_or_simulator": "Sufficient only when accessible, adequate data, a validated simulator, or an automatic verifier can support training/search and evaluation now.",
        "objective_or_benchmark": "Sufficient only with an operational metric, endpoint, comparator, and usable benchmark or test protocol; a broad aspiration is partial.",
        "search_space": "Sufficient only when controllable variables or representations and important constraints are concrete enough for algorithmic search.",
        "incumbent_bottleneck": "Sufficient only when the current limitation is evidenced and measurable enough to define improvement over an incumbent.",
        "validation_path": "Sufficient only when an independent, feasible, reproducible evaluation path is available; saying experiments could be done is partial.",
        "evidence_quality": "Use absent when there is no verified exact source, partial_or_weak for one exact verified source, and sufficient only for at least two independent exact high-quality source identities.",
    }
    hard_gates = {
        "scientific_exact_evidence_exists": bool(source_sets["exact"]),
        "scientific_level_4_or_5_allowed": bool(
            source_sets["scientific_breakthrough"]
        ),
        "ai_exact_evidence_exists": bool(source_sets["exact_ai"]),
        "ai_level_4_or_5_allowed": bool(source_sets["ai_breakthrough"]),
        "required_evidence_quality_status": evidence_quality_status(card),
    }
    user = (
        f"Frozen source card:\n{json.dumps(evidence_card, ensure_ascii=False, sort_keys=True)}\n\n"
        f"Positive-evidence dossier (legacy missing labels removed):\n"
        f"{json.dumps(evidence_dossier, ensure_ascii=False, sort_keys=True)}\n\n"
        f"Rubric:\n{json.dumps(rubric, ensure_ascii=False, sort_keys=True)}\n\n"
        f"Hard validation gates for this item:\n"
        f"{json.dumps(hard_gates, ensure_ascii=False, sort_keys=True)}\n\n"
        f"Required schema:\n{json.dumps(schema, ensure_ascii=False, sort_keys=True)}\n\n"
        "For both solvedness dimensions, a level above 1 requires exact evidence. Level 4 or "
        "5 requires a frozen exact high-quality source explicitly marked breakthrough_evidence. "
        "AI solvedness may cite only exact sources with ai_primary_method=yes and cannot exceed "
        "scientific solvedness. For sufficient enabling conditions cite at least one exact source."
    )
    return system, user


def _load_inputs(
    *,
    queue_path: Path,
    source_card_paths: list[Path],
    dossier_paths: list[Path],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    queue = read_jsonl(queue_path)
    queue_index = _index_unique(queue, key_fn=_queue_item_id, source=str(queue_path))
    cards = _index_unique(
        [row for path in source_card_paths for row in read_jsonl(path)],
        key_fn=lambda row: normalize_space(row.get("item_id")),
        source="source cards",
    )
    dossiers = _index_unique(
        [row for path in dossier_paths for row in read_jsonl(path)],
        key_fn=lambda row: normalize_space((row.get("_r5_web_evidence") or {}).get("item_id")),
        source="dossiers",
    )
    if set(queue_index) != set(cards) or set(queue_index) != set(dossiers):
        raise R5DataError(
            "reassessment input coverage mismatch: "
            f"queue={len(queue_index)}, cards={len(cards)}, dossiers={len(dossiers)}"
        )
    return queue, cards, dossiers


def run_reassessment(
    *,
    queue_path: Path,
    source_card_paths: list[Path],
    dossier_paths: list[Path],
    output_dir: Path,
    model: str,
    settings: ApiSettings,
    max_workers: int = 5,
    limit: int | None = None,
    start_index: int = 1,
    end_index: int | None = None,
    checkpoint_every: int = 5,
    chat_fn: Callable[..., tuple[dict[str, Any], dict[str, Any]]] = strict_validated_chat_json,
    preflight_fn: Callable[..., dict[str, Any]] = preflight_exact_model,
) -> dict[str, Any]:
    if max_workers <= 0 or checkpoint_every <= 0:
        raise R5DataError("max_workers and checkpoint_every must be positive")
    queue, cards, dossiers = _load_inputs(
        queue_path=queue_path,
        source_card_paths=source_card_paths,
        dossier_paths=dossier_paths,
    )
    if start_index < 1 or start_index > len(queue):
        raise R5DataError(
            f"start_index={start_index} is outside the {len(queue)}-item queue"
        )
    resolved_end = len(queue) if end_index is None else end_index
    if resolved_end < start_index or resolved_end > len(queue):
        raise R5DataError(
            f"end_index={resolved_end} is invalid for start={start_index} "
            f"and queue_n={len(queue)}"
        )
    if limit is not None:
        if limit <= 0:
            raise R5DataError("limit must be positive")
        resolved_end = min(resolved_end, start_index + limit - 1)
    active_queue = queue[start_index - 1 : resolved_end]
    active_ids = [_queue_item_id(row) for row in active_queue]
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "reassessments.jsonl"
    calls_path = output_dir / "model_calls.jsonl"
    existing_rows = read_jsonl(output_path) if output_path.exists() else []
    existing_calls = read_jsonl(calls_path) if calls_path.exists() else []
    completed = _index_unique(
        existing_rows,
        key_fn=lambda row: normalize_space(row.get("item_id")),
        source=str(output_path),
    ) if existing_rows else {}
    unknown_completed = sorted(set(completed) - set(active_ids))
    if unknown_completed:
        raise R5DataError(f"resume output contains unknown items: {unknown_completed[:5]}")
    preflight = preflight_fn(model, settings)

    queue_by_id = {_queue_item_id(row): row for row in active_queue}
    pending_ids = [item_id for item_id in active_ids if item_id not in completed]

    def assess(item_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        card = cards[item_id]
        system, user = _assessment_prompt(card, dossiers[item_id])
        payload, call_meta = chat_fn(
            model=model,
            system_prompt=system,
            user_prompt=user,
            settings=settings,
            max_tokens=min(settings.judge_max_tokens, 3000),
            validator=lambda value, active_card=card: validate_reassessment_payload(
                value, card=active_card
            ),
            temperature=0.0,
            retries=settings.retries,
            validation_retries=2,
            seed=20263716 + start_index - 1 + active_ids.index(item_id),
            extra_payload={
                "chat_template_kwargs": {
                    "enable_thinking": False,
                }
            },
        )
        classification = classify_reassessment(payload)
        queue_row = queue_by_id[item_id]
        source_sets = _source_sets(card)
        source_dois = sorted({
            normalize_doi(source.get("doi"))
            for source in card.get("sources") or []
            if isinstance(source, dict) and normalize_doi(source.get("doi"))
        })
        row = {
            "item_id": item_id,
            "research_question": normalize_space(queue_row.get("canonical_problem")),
            "broad_domain": normalize_space((queue_row.get("_r5") or {}).get("broad_field")),
            "domain": normalize_space(queue_row.get("domain")),
            "legacy_problem_family_id": normalize_space(
                (queue_row.get("_r5") or {}).get("problem_family_id")
            ),
            "sample_role": normalize_space(
                (queue_row.get("_r5_pre_evidence") or {}).get("role")
            ),
            "prevalence_inclusion_probability": float(
                (queue_row.get("_r5_pre_evidence") or {}).get(
                    "prevalence_inclusion_probability"
                )
                or 0.0
            ),
            "scientific_problem_solvedness": payload[
                "scientific_problem_solvedness"
            ],
            "ai_solvedness": payload["ai_solvedness"],
            "enabling_conditions": payload["enabling_conditions"],
            "scientific_objective": payload["scientific_objective"],
            "target_endpoint": payload["target_endpoint"],
            "evaluation_protocol": payload["evaluation_protocol"],
            **classification,
            "source_dois": source_dois,
            "source_urls": sorted(source_sets["all"]),
            "breakthrough_source_urls": sorted(
                source_sets["scientific_breakthrough"]
            ),
            "breakthrough_review_required": bool(
                source_sets["scientific_breakthrough"]
            ),
            "reassessment_version": REASSESSMENT_VERSION,
            "model": model,
        }
        return row, {
            "item_id": item_id,
            "stage": "dual_solvedness_sufficiency",
            "model": model,
            **call_meta,
        }

    rows = list(existing_rows)
    calls = list(existing_calls)
    if pending_ids:
        executor = ThreadPoolExecutor(max_workers=max_workers)
        futures = {
            executor.submit(assess, item_id): item_id for item_id in pending_ids
        }
        try:
            for completed_n, future in enumerate(as_completed(futures), start=1):
                item_id = futures[future]
                try:
                    row, call = future.result()
                except Exception as exc:
                    raise R5DataError(f"reassessment failed for {item_id}: {exc}") from exc
                rows.append(row)
                calls.append(call)
                if completed_n % checkpoint_every == 0:
                    write_jsonl(output_path, rows)
                    write_jsonl(calls_path, calls)
        except BaseException:
            for future in futures:
                future.cancel()
            executor.shutdown(wait=False, cancel_futures=True)
            raise
        else:
            executor.shutdown(wait=True)
    row_by_id = _index_unique(
        rows,
        key_fn=lambda row: normalize_space(row.get("item_id")),
        source="reassessment output",
    )
    if set(row_by_id) != set(active_ids):
        raise R5DataError("reassessment output does not cover the active queue")
    ordered_rows = [row_by_id[item_id] for item_id in active_ids]
    write_jsonl(output_path, ordered_rows)
    write_jsonl(calls_path, calls)
    manifest_paths: dict[str, Path] = {
        "queue": queue_path,
        "reassessments": output_path,
        "model_calls": calls_path,
    }
    manifest_paths.update({
        f"source_cards_{index:03d}": path
        for index, path in enumerate(source_card_paths, start=1)
    })
    manifest_paths.update({
        f"dossiers_{index:03d}": path
        for index, path in enumerate(dossier_paths, start=1)
    })
    manifest = artifact_manifest(
        manifest_paths,
        reassessment_version=REASSESSMENT_VERSION,
        model=model,
        model_preflight=preflight,
        item_count=len(ordered_rows),
        source_start_index=start_index,
        source_end_index=resolved_end,
        full_queue_item_count=len(queue),
        source_card_count=len(cards),
        dossier_count=len(dossiers),
        input_queue_sha256=sha256_file(queue_path),
        legacy_support_map_used_as_sufficiency=False,
        legacy_agent3_class_used=False,
        open_definition=(
            "maturity_class in A/B and scientific_problem_solvedness.level < 4"
        ),
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def merge_reassessment_shards(
    *,
    queue_path: Path,
    shard_dirs: list[Path],
    output_dir: Path,
) -> dict[str, Any]:
    if not shard_dirs:
        raise R5DataError("at least one reassessment shard directory is required")
    queue = read_jsonl(queue_path)
    queue_ids = [_queue_item_id(row) for row in queue]
    if any(not item_id for item_id in queue_ids) or len(queue_ids) != len(set(queue_ids)):
        raise R5DataError("merge queue has missing or duplicate stable item IDs")
    row_by_id: dict[str, dict[str, Any]] = {}
    call_by_id: dict[str, dict[str, Any]] = {}
    shard_paths: dict[str, Path] = {"queue": queue_path}
    models: set[str] = set()
    for shard_index, shard_dir in enumerate(shard_dirs, start=1):
        reassessment_path = shard_dir / "reassessments.jsonl"
        calls_path = shard_dir / "model_calls.jsonl"
        manifest_path = shard_dir / "manifest.json"
        for path in (reassessment_path, calls_path, manifest_path):
            if not path.exists():
                raise R5DataError(f"reassessment shard is incomplete: {path}")
        shard_paths[f"shard_{shard_index:03d}_reassessments"] = reassessment_path
        shard_paths[f"shard_{shard_index:03d}_model_calls"] = calls_path
        shard_paths[f"shard_{shard_index:03d}_manifest"] = manifest_path
        for row in read_jsonl(reassessment_path):
            item_id = normalize_space(row.get("item_id"))
            if not item_id or item_id in row_by_id:
                raise R5DataError(
                    f"duplicate or missing reassessment item across shards: {item_id!r}"
                )
            if row.get("reassessment_version") != REASSESSMENT_VERSION:
                raise R5DataError(f"{item_id}: reassessment version mismatch")
            models.add(normalize_space(row.get("model")))
            row_by_id[item_id] = row
        for call in read_jsonl(calls_path):
            item_id = normalize_space(call.get("item_id"))
            if not item_id or item_id in call_by_id:
                raise R5DataError(
                    f"duplicate or missing model-call item across shards: {item_id!r}"
                )
            call_by_id[item_id] = call
    missing = [item_id for item_id in queue_ids if item_id not in row_by_id]
    extra = sorted(set(row_by_id) - set(queue_ids))
    if missing or extra:
        raise R5DataError(
            f"reassessment shard coverage mismatch: missing={missing[:8]}, extra={extra[:8]}"
        )
    if set(call_by_id) != set(row_by_id):
        raise R5DataError("model-call coverage does not match reassessment coverage")
    if len(models) != 1 or "" in models:
        raise R5DataError(f"reassessment shards use inconsistent models: {models}")
    ordered_rows = [row_by_id[item_id] for item_id in queue_ids]
    ordered_calls = [call_by_id[item_id] for item_id in queue_ids]
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = write_jsonl(output_dir / "reassessments.jsonl", ordered_rows)
    calls_output = write_jsonl(output_dir / "model_calls.jsonl", ordered_calls)
    manifest = artifact_manifest(
        {
            **shard_paths,
            "merged_reassessments": output_path,
            "merged_model_calls": calls_output,
        },
        reassessment_version=REASSESSMENT_VERSION,
        stage="reassessment_shard_merge",
        item_count=len(ordered_rows),
        shard_count=len(shard_dirs),
        model=next(iter(models)),
        stable_queue_order_enforced=True,
        duplicate_item_count=0,
        model_call_coverage_enforced=True,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def aggregate_reassessment_by_role(
    *, reassessments_path: Path, output_dir: Path
) -> dict[str, Any]:
    rows = read_jsonl(reassessments_path)
    if not rows:
        raise R5DataError("cannot aggregate an empty reassessment set")
    by_role: dict[str, list[dict[str, Any]]] = {"prevalence": [], "enrichment": []}
    for row in rows:
        role = normalize_space(row.get("sample_role"))
        if role not in by_role:
            raise R5DataError(f"{row.get('item_id')}: invalid sample role {role!r}")
        probability = float(row.get("prevalence_inclusion_probability") or 0.0)
        if role == "prevalence" and probability <= 0:
            raise R5DataError(f"{row.get('item_id')}: prevalence item has no probability")
        if role == "enrichment" and probability != 0.0:
            raise R5DataError(
                f"{row.get('item_id')}: enrichment item has prevalence probability"
            )
        category = normalize_space(row.get("opportunity_category"))
        if category not in OPPORTUNITY_CATEGORIES:
            raise R5DataError(f"{row.get('item_id')}: invalid opportunity category")
        scientific_level = int(
            (row.get("scientific_problem_solvedness") or {}).get("level") or 0
        )
        maturity_class = normalize_space(row.get("maturity_class")).upper()
        if category == "ai_ready_open" and (
            maturity_class not in {"A", "B"} or scientific_level >= 4
        ):
            raise R5DataError(
                f"{row.get('item_id')}: already-solved or non-A/B item marked open"
            )
        if category == "already_solved_success" and (
            maturity_class not in {"A", "B"} or scientific_level < 4
        ):
            raise R5DataError(
                f"{row.get('item_id')}: invalid already_solved_success classification"
            )
        by_role[role].append(row)

    output_dir.mkdir(parents=True, exist_ok=True)
    role_paths = {
        role: write_jsonl(output_dir / f"{role}_items.jsonl", role_rows)
        for role, role_rows in by_role.items()
    }
    summaries: dict[str, dict[str, Any]] = {}
    for role, role_rows in by_role.items():
        maturity_counts = Counter(row["maturity_class"] for row in role_rows)
        category_counts = Counter(row["opportunity_category"] for row in role_rows)
        scientific_counts = Counter(
            int(row["scientific_problem_solvedness"]["level"])
            for row in role_rows
        )
        ai_counts = Counter(int(row["ai_solvedness"]["level"]) for row in role_rows)
        domain_counts = Counter(row["broad_domain"] for row in role_rows)
        sufficiency_counts = {
            dimension: Counter(
                row["enabling_conditions"][dimension]["status"]
                for row in role_rows
            )
            for dimension in ENABLING_DIMENSIONS
        }
        summary = {
            "sample_role": role,
            "item_count": len(role_rows),
            "probability_sample": role == "prevalence",
            "publication_prevalence_valid": False,
            "publication_prevalence_blocker": "independent human audit pending",
            "maturity_class_counts": {
                name: maturity_counts.get(name, 0) for name in "ABCD"
            },
            "opportunity_category_counts": {
                name: category_counts.get(name, 0)
                for name in OPPORTUNITY_CATEGORIES
            },
            "scientific_problem_solvedness_counts": {
                str(level): scientific_counts.get(level, 0) for level in range(1, 6)
            },
            "ai_solvedness_counts": {
                str(level): ai_counts.get(level, 0) for level in range(1, 6)
            },
            "enabling_condition_status_counts": {
                dimension: {
                    status: sufficiency_counts[dimension].get(status, 0)
                    for status in sorted(SUFFICIENCY_STATUSES)
                }
                for dimension in ENABLING_DIMENSIONS
            },
            "domain_counts": dict(sorted(domain_counts.items())),
        }
        if role == "enrichment":
            summary["prevalence_interpretation_prohibited"] = True
        summaries[role] = summary
        write_json(output_dir / f"{role}_summary.json", summary)

    sufficient_fractions = {
        dimension: sum(
            row["enabling_conditions"][dimension]["status"] == "sufficient"
            for row in rows
        ) / len(rows)
        for dimension in ENABLING_DIMENSIONS
    }
    near_saturated = [
        dimension for dimension, fraction in sufficient_fractions.items()
        if fraction >= 0.95
    ]
    if near_saturated:
        raise R5DataError(
            "enabling-condition sufficiency remains near-saturated: "
            f"{near_saturated}"
        )
    manifest = artifact_manifest(
        {"reassessments": reassessments_path, **role_paths},
        reassessment_version=REASSESSMENT_VERSION,
        total_item_count=len(rows),
        role_counts={role: len(role_rows) for role, role_rows in by_role.items()},
        role_separation_enforced=True,
        mixed_prevalence_summary_emitted=False,
        enrichment_prevalence_interpretation_prohibited=True,
        enabling_sufficient_fractions=sufficient_fractions,
        saturation_gate_threshold=0.95,
        summaries=summaries,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest
