"""Prepare auditable Solved campaigns from managed Agent3 checkpoints."""
from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
import shutil
from pathlib import Path
from typing import Any


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    payload = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(payload, encoding="utf-8")
    tmp.replace(path)


def prepare_agent3_success_input(source: str | Path, output_dir: str | Path) -> dict[str, Any]:
    """Freeze successful Agent3 assessments into the legacy Solved cluster shape."""
    source_path = Path(source).resolve()
    target = Path(output_dir).resolve()
    target.mkdir(parents=True, exist_ok=True)

    clusters: list[dict[str, Any]] = []
    item_ids: set[str] = set()
    problem_keys: set[tuple[str, str]] = set()
    source_run_ids: set[str] = set()
    class_counts = {label: 0 for label in "ABCD"}
    for line_number, line in enumerate(source_path.open(encoding="utf-8"), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        dossier = row.get("dossier") or {}
        judge = row.get("judge") or {}
        item_id = str(row.get("item_id") or "").strip()
        problem = str(dossier.get("problem_name") or "").strip()
        domain = str(dossier.get("domain") or "").strip()
        overall_class = str(judge.get("overall_class") or "").strip()
        if not item_id or not problem or not domain or overall_class not in class_counts:
            raise ValueError(f"invalid successful Agent3 row at line {line_number}")
        if item_id in item_ids:
            raise ValueError(f"duplicate item_id at line {line_number}: {item_id}")
        if (problem, domain) in problem_keys:
            raise ValueError(f"duplicate problem/domain at line {line_number}")
        item_ids.add(item_id)
        problem_keys.add((problem, domain))
        class_counts[overall_class] += 1
        source_run_ids.add(str(row.get("run_id") or ""))
        source_run_id = str(row.get("run_id") or "")
        clusters.append({
            "rank": len(clusters) + 1,
            "item_id": item_id,
            "canonical_problem": problem,
            "domain": domain,
            "topic_id": str(dossier.get("topic_id") or ""),
            "agent3_class": overall_class,
            "agent3_confidence": float(judge.get("confidence") or 0.0),
            "ai_advance_mode": str(judge.get("ai_advance_mode") or ""),
            "input_content_sha256": str(row.get("input_content_sha256") or ""),
            "source_run_id": source_run_id,
        })
    source_run_ids.discard("")
    if len(source_run_ids) != 1:
        raise ValueError(f"expected exactly one Agent3 source run, got {sorted(source_run_ids)}")

    clusters_path = target / "clusters.json"
    _write_json(clusters_path, clusters)
    manifest = {
        "version": 1,
        "kind": "solved_agent3_success_input",
        "source_run_id": next(iter(source_run_ids)),
        "source_path": str(source_path),
        "source_sha256": _file_sha256(source_path),
        "clusters_path": str(clusters_path),
        "clusters_sha256": _file_sha256(clusters_path),
        "count": len(clusters),
        "class_counts": class_counts,
    }
    _write_json(target / "input_manifest.json", manifest)
    return manifest


def _seeded_order(row: dict[str, Any], seed: str) -> str:
    return hashlib.sha256(f"{seed}\0{row.get('item_id', '')}".encode("utf-8")).hexdigest()


def _select_with_domain_diversity(
    rows: list[dict[str, Any]],
    *,
    quotas: dict[str, int],
    seed: str,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    used_domains: set[str] = set()
    for class_name in "ABCD":
        candidates = sorted(
            (row for row in rows if row.get("agent3_class") == class_name),
            key=lambda row: _seeded_order(row, seed),
        )
        need = quotas.get(class_name, 0)
        picked: list[dict[str, Any]] = []
        for row in candidates:
            domain = str(row.get("domain") or "")
            if domain in used_domains:
                continue
            picked.append(row)
            used_domains.add(domain)
            if len(picked) == need:
                break
        if len(picked) < need:
            for row in candidates:
                if row in picked:
                    continue
                picked.append(row)
                if len(picked) == need:
                    break
        if len(picked) != need:
            raise ValueError(f"not enough class {class_name} rows for quota {need}")
        selected.extend(picked)
    return selected


def _confidence_bin(row: dict[str, Any]) -> int:
    value = max(0.0, min(1.0, float(row.get("agent3_confidence") or 0.0)))
    return min(3, int(value * 4))


def _select_balanced(
    rows: list[dict[str, Any]],
    *,
    quotas: dict[str, int],
    seed: str,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    used_domains: set[str] = set()
    used_topics: set[str] = set()
    mode_counts: dict[str, int] = {}
    confidence_counts: dict[int, int] = {}
    for class_name in "ABCD":
        remaining = [row for row in rows if row.get("agent3_class") == class_name]
        need = quotas.get(class_name, 0)
        while len([row for row in selected if row.get("agent3_class") == class_name]) < need:
            if not remaining:
                raise ValueError(f"not enough class {class_name} rows for quota {need}")
            row = min(
                remaining,
                key=lambda candidate: (
                    str(candidate.get("domain") or "") in used_domains,
                    mode_counts.get(str(candidate.get("ai_advance_mode") or ""), 0),
                    confidence_counts.get(_confidence_bin(candidate), 0),
                    str(candidate.get("topic_id") or "") in used_topics,
                    _seeded_order(candidate, seed),
                ),
            )
            remaining.remove(row)
            selected.append(row)
            used_domains.add(str(row.get("domain") or ""))
            used_topics.add(str(row.get("topic_id") or ""))
            mode = str(row.get("ai_advance_mode") or "")
            mode_counts[mode] = mode_counts.get(mode, 0) + 1
            confidence = _confidence_bin(row)
            confidence_counts[confidence] = confidence_counts.get(confidence, 0) + 1
    return selected


def prepare_pilot_inputs(
    clusters_path: str | Path,
    output_dir: str | Path,
    *,
    seed: str = "solved-pilot-v1",
) -> dict[str, Any]:
    """Create deterministic, class-stratified campaign subsets."""
    source = Path(clusters_path).resolve()
    target = Path(output_dir).resolve()
    target.mkdir(parents=True, exist_ok=True)
    rows = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError("clusters input must be a JSON list")
    pilot = _select_balanced(
        rows,
        quotas={"A": 16, "B": 20, "C": 16, "D": 12},
        seed=seed + ":pilot",
    )
    canary = _select_with_domain_diversity(
        pilot,
        quotas={"A": 2, "B": 2, "C": 2, "D": 2},
        seed=seed + ":canary",
    )
    repeat = _select_balanced(
        pilot,
        quotas={"A": 3, "B": 4, "C": 3, "D": 2},
        seed=seed + ":repeat",
    )
    _write_json(target / "canary8.json", canary)
    _write_json(target / "pilot64.json", pilot)
    _write_json(target / "repeat12.json", repeat)
    result = {
        "version": 1,
        "seed": seed,
        "source_path": str(source),
        "source_sha256": _file_sha256(source),
        "canary_count": len(canary),
        "canary_sha256": _file_sha256(target / "canary8.json"),
        "pilot_count": len(pilot),
        "pilot_sha256": _file_sha256(target / "pilot64.json"),
        "repeat_count": len(repeat),
        "repeat_sha256": _file_sha256(target / "repeat12.json"),
    }
    _write_json(target / "pilot_manifest.json", result)
    return result


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"expected object at {path}:{line_number}")
            rows.append(row)
    return rows


def _distribution(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0}
    ordered = sorted(float(value) for value in values)
    p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return {
        "mean": round(statistics.fmean(ordered), 8),
        "median": round(statistics.median(ordered), 8),
        "p95": round(ordered[p95_index], 8),
    }


def _canonical_record_hash_valid(row: dict[str, Any], field: str) -> bool:
    expected = str(row.get(field) or "")
    if len(expected) != 64:
        return False
    unsigned = dict(row)
    unsigned.pop(field, None)
    payload = json.dumps(
        unsigned, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest() == expected


def evaluate_canary_gate(
    run_dir: str | Path,
    *,
    expected_items: int = 8,
    required_model: str | None = None,
) -> dict[str, Any]:
    """Evaluate only machine-verifiable canary requirements."""
    target = Path(run_dir)
    rows = _read_jsonl(target / "solved_assessments.jsonl")
    evidence_packets = _read_jsonl(target / "evidence_packets.jsonl")
    evidence_packets = _read_jsonl(target / "evidence_packets.jsonl")
    query_plans = _read_jsonl(target / "query_plans.jsonl")
    attempt_events = _read_jsonl(target / "runtime_attempts.jsonl")
    progress_path = target / "progress.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else {}
    unique_ids = {str(row.get("item_id") or "") for row in rows}
    if required_model is None:
        from ..shared.settings import ApiSettings
        required_model = ApiSettings.from_env().openrouter_model
    model_errors: list[str] = []
    key2_items = 0
    schema_or_parse_retry_items: list[str] = []
    for row in rows:
        runtime = row.get("runtime_metrics") or {}
        llm = runtime.get("llm") or {}
        returned = list(llm.get("returned_models") or [])
        if not returned or any(model != required_model for model in returned):
            model_errors.append(str(row.get("item_id") or row.get("cluster_rank")))
        openalex = runtime.get("openalex") or {}
        if int((openalex.get("requests_by_key") or {}).get("key2") or 0) > 0:
            key2_items += 1
        retry_types = (llm.get("retries_by_error") or {})
        if any(
            int(retry_types.get(error_type) or 0) > 0
            for error_type in ("LLMOutputSchemaError", "JSONDecodeError")
        ):
            schema_or_parse_retry_items.append(
                str(row.get("item_id") or row.get("cluster_rank"))
            )
    for event in attempt_events:
        llm = ((event.get("runtime_metrics") or {}).get("llm") or {})
        retry_types = llm.get("retries_by_error") or {}
        if (
            str(event.get("error_type") or "")
            in {"LLMOutputSchemaError", "JSONDecodeError"}
            or any(
                int(retry_types.get(error_type) or 0) > 0
                for error_type in ("LLMOutputSchemaError", "JSONDecodeError")
            )
        ):
            schema_or_parse_retry_items.append(
                str(event.get("item_id") or event.get("cluster_rank"))
            )
    schema_or_parse_retry_items = sorted(set(schema_or_parse_retry_items))
    evidence_ids = {str(packet.get("item_id") or "") for packet in evidence_packets}
    query_plan_ids = {str(plan.get("item_id") or "") for plan in query_plans}
    checks = {
        "item_count": len(rows) == expected_items,
        "unique_item_ids": len(unique_ids) == expected_items and "" not in unique_ids,
        "progress_done": progress.get("status") == "done",
        "no_failed_ranks": not progress.get("failed_ranks"),
        "no_failed_attempts": not any(
            str(event.get("status") or "") != "success" for event in attempt_events
        ),
        "model_identity": not model_errors,
        "key2_used": key2_items > 0,
        "runtime_metrics_complete": all(
            bool((row.get("runtime_metrics") or {}).get("openalex"))
            and bool((row.get("runtime_metrics") or {}).get("llm"))
            and bool((row.get("runtime_metrics") or {}).get("retrieval"))
            for row in rows
        ),
        "evidence_packets_complete": (
            len(evidence_packets) == expected_items
            and len(evidence_ids) == expected_items
            and "" not in evidence_ids
            and evidence_ids == unique_ids
            and all(
                _canonical_record_hash_valid(packet, "evidence_sha256")
                for packet in evidence_packets
            )
        ),
        "query_plans_complete": (
            len(query_plans) == expected_items
            and len(query_plan_ids) == expected_items
            and "" not in query_plan_ids
            and query_plan_ids == unique_ids
            and all(
                _canonical_record_hash_valid(plan, "query_plan_sha256")
                and isinstance(plan.get("queries"), list)
                and len(plan["queries"]) == 2
                and str(plan.get("planner_model") or "") == required_model
                and int(plan.get("planner_seed") or 0) > 0
                for plan in query_plans
            )
        ),
        "no_schema_or_parse_retries": not schema_or_parse_retry_items,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "items": len(rows),
        "model_error_item_ids": model_errors,
        "key2_items": key2_items,
        "schema_or_parse_retry_item_ids": schema_or_parse_retry_items,
    }


def build_cost_quality_report(
    run_dir: str | Path,
    *,
    total_target: int = 8940,
) -> dict[str, Any]:
    """Aggregate per-item audit data and project a same-profile full run."""
    target = Path(run_dir)
    rows = _read_jsonl(target / "solved_assessments.jsonl")
    levels = {str(level): 0 for level in range(1, 6)}
    remaining_credits: dict[str, float] = {}
    attempt_events = _read_jsonl(target / "runtime_attempts.jsonl")
    evidence_packets = _read_jsonl(target / "evidence_packets.jsonl")

    def _row_key(row: dict[str, Any]) -> str:
        runtime = row.get("runtime_metrics") or {}
        return str(
            row.get("item_id")
            or runtime.get("item_id")
            or f"rank:{int(row.get('cluster_rank') or 0)}"
        )

    completed_keys = {_row_key(row) for row in rows}
    attempt_keys = {
        str(
            event.get("item_id")
            or (event.get("runtime_metrics") or {}).get("item_id")
            or f"rank:{int(event.get('cluster_rank') or 0)}"
        )
        for event in attempt_events
    }
    use_attempt_log = bool(attempt_events) and completed_keys.issubset(attempt_keys)
    per_item: dict[str, dict[str, float]] = {}

    def _accumulate(key: str, runtime: dict[str, Any], attempt_elapsed: float) -> None:
        aggregate = per_item.setdefault(key, {
            "oa_cost": 0.0,
            "oa_calls": 0.0,
            "llm_calls": 0.0,
            "llm_tokens": 0.0,
            "llm_latency": 0.0,
            "elapsed": 0.0,
            "candidates_total": 0.0,
            "tier1_count": 0.0,
            "tier2_count": 0.0,
            "fulltext_attempted": 0.0,
            "fulltext_success": 0.0,
        })
        oa = runtime.get("openalex") or {}
        llm = runtime.get("llm") or {}
        retrieval = runtime.get("retrieval") or {}
        aggregate["oa_cost"] += float(oa.get("cost_usd") or 0.0)
        aggregate["oa_calls"] += float(oa.get("requests") or 0.0)
        aggregate["llm_calls"] += float(llm.get("calls") or 0.0)
        aggregate["llm_tokens"] += float(llm.get("total_tokens") or 0.0)
        aggregate["llm_latency"] += float(llm.get("latency_seconds") or 0.0)
        aggregate["elapsed"] += max(0.0, float(attempt_elapsed))
        aggregate["candidates_total"] += float(retrieval.get("candidates_total") or 0.0)
        aggregate["tier1_count"] += float(retrieval.get("tier1_count") or 0.0)
        aggregate["tier2_count"] += float(retrieval.get("tier2_count") or 0.0)
        aggregate["fulltext_attempted"] += float(retrieval.get("fulltext_attempted") or 0.0)
        aggregate["fulltext_success"] += float(retrieval.get("fulltext_success") or 0.0)
        observed_remaining = (
            oa.get("remaining_credits")
            or oa.get("remaining_usd")  # legacy runs mislabeled credit counts as USD
            or {}
        )
        for key_label, value in observed_remaining.items():
            remaining_credits[str(key_label)] = float(value)

    if use_attempt_log:
        for event in attempt_events:
            runtime = event.get("runtime_metrics") or {}
            key = str(
                event.get("item_id")
                or runtime.get("item_id")
                or f"rank:{int(event.get('cluster_rank') or 0)}"
            )
            _accumulate(key, runtime, float(event.get("elapsed_seconds") or 0.0))
    else:
        for row in rows:
            runtime = row.get("runtime_metrics") or {}
            retrieval = runtime.get("retrieval") or {}
            _accumulate(
                _row_key(row), runtime, float(retrieval.get("elapsed_seconds") or 0.0),
            )

    # Historical runs counted the explicit [ABSTRACT] fallback as a successful
    # full-text fetch.  Frozen evidence packets let the report recompute this
    # accurately without mutating the source run.  Only override collection
    # items; assessor-only evidence replay intentionally attempted no full text.
    for packet in evidence_packets:
        key = str(packet.get("item_id") or "")
        metrics = per_item.get(key)
        if metrics is None or metrics["oa_calls"] <= 0:
            continue
        selected = list(packet.get("selected_candidates") or [])
        metrics["fulltext_attempted"] = float(len(selected))
        metrics["fulltext_success"] = float(sum(
            bool(str(candidate.get("excerpt") or "").lstrip())
            and not str(candidate.get("excerpt") or "").lstrip().startswith("[ABSTRACT]")
            for candidate in selected
        ))

    for row in rows:
        level = str(int(row.get("solved_level") or 0))
        if level in levels:
            levels[level] += 1
    oa_costs = [metrics["oa_cost"] for metrics in per_item.values()]
    oa_calls = [metrics["oa_calls"] for metrics in per_item.values()]
    llm_calls = [metrics["llm_calls"] for metrics in per_item.values()]
    llm_tokens = [metrics["llm_tokens"] for metrics in per_item.values()]
    llm_latency = [metrics["llm_latency"] for metrics in per_item.values()]
    elapsed = [metrics["elapsed"] for metrics in per_item.values()]
    candidates = [metrics["candidates_total"] for metrics in per_item.values()]
    tier1_counts = [metrics["tier1_count"] for metrics in per_item.values()]
    tier2_counts = [metrics["tier2_count"] for metrics in per_item.values()]
    fulltext_attempted_total = sum(
        metrics["fulltext_attempted"] for metrics in per_item.values()
    )
    fulltext_success_total = sum(
        metrics["fulltext_success"] for metrics in per_item.values()
    )
    fulltext_rates = [
        (
            metrics["fulltext_success"] / metrics["fulltext_attempted"]
            if metrics["fulltext_attempted"] else 0.0
        )
        for metrics in per_item.values()
    ]
    cost_dist = _distribution(oa_costs)
    mean_elapsed = _distribution(elapsed)["mean"]
    report = {
        "version": 3,
        "run_dir": str(target.resolve()),
        "items": len(rows),
        "accounted_items": len(per_item),
        "attempt_accounting": {
            "source": "runtime_attempts.jsonl" if use_attempt_log else "completed_rows",
            "events_seen": len(attempt_events),
            "failed_events": sum(
                str(event.get("status") or "") != "success" for event in attempt_events
            ),
            "complete_coverage": use_attempt_log,
        },
        "openalex_cost_usd": cost_dist,
        "openalex_calls_per_item": _distribution(oa_calls),
        "llm_calls_per_item": _distribution(llm_calls),
        "llm_tokens_per_item": _distribution(llm_tokens),
        "llm_latency_seconds_per_item": _distribution(llm_latency),
        "total_elapsed_seconds_per_item": _distribution(elapsed),
        "candidate_papers_per_item": _distribution(candidates),
        "tier1_papers_per_item": _distribution(tier1_counts),
        "tier2_papers_per_item": _distribution(tier2_counts),
        "fulltext_success_rate_per_item": _distribution(fulltext_rates),
        "fulltext": {
            "attempted": round(fulltext_attempted_total),
            "success": round(fulltext_success_total),
            "success_rate": round(
                fulltext_success_total / fulltext_attempted_total, 6,
            ) if fulltext_attempted_total else 0.0,
        },
        "openalex_remaining_credits": remaining_credits,
        "level_distribution": levels,
        "projection": {
            "target_items": int(total_target),
            "estimated_openalex_cost_usd": round(cost_dist["mean"] * total_target, 8),
            "estimated_openalex_calls": round(_distribution(oa_calls)["mean"] * total_target),
            "estimated_llm_calls": round(_distribution(llm_calls)["mean"] * total_target),
            "estimated_llm_tokens": round(_distribution(llm_tokens)["mean"] * total_target),
            "estimated_serial_hours": round(mean_elapsed * total_target / 3600.0, 3),
        },
    }
    _write_json(target / "cost_quality_report.json", report)
    return report


def compute_safe_n(*, available_budget: float, p95_item_cost: float) -> int:
    """Return the 80%-budget tranche size, or zero when cost is unknown."""
    if available_budget <= 0 or p95_item_cost <= 0:
        return 0
    return max(0, math.floor(0.8 * available_budget / p95_item_cost))


def evaluate_pilot_gate(
    pilot_run_dir: str | Path,
    repeat_run_dir: str | Path,
    human_review_jsonl: str | Path,
    *,
    required_model: str | None = None,
) -> dict[str, Any]:
    """Combine technical, human-review, and repeat-stability Pilot64 gates."""
    pilot_target = Path(pilot_run_dir)
    pilot = _read_jsonl(pilot_target / "solved_assessments.jsonl")
    repeat = _read_jsonl(Path(repeat_run_dir) / "solved_assessments.jsonl")
    pilot_evidence = _read_jsonl(pilot_target / "evidence_packets.jsonl")
    repeat_evidence = _read_jsonl(Path(repeat_run_dir) / "evidence_packets.jsonl")
    reviews = _read_jsonl(Path(human_review_jsonl))
    pilot_by_id = {str(row.get("item_id") or ""): row for row in pilot}
    repeat_by_id = {str(row.get("item_id") or ""): row for row in repeat}
    review_by_id = {str(row.get("item_id") or ""): row for row in reviews}
    pilot_evidence_by_id = {
        str(row.get("item_id") or ""): row for row in pilot_evidence
    }
    repeat_evidence_by_id = {
        str(row.get("item_id") or ""): row for row in repeat_evidence
    }
    progress_path = pilot_target / "progress.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else {}

    technical_success_rate = len(pilot) / 64.0
    if required_model is None:
        from ..shared.settings import ApiSettings
        required_model = ApiSettings.from_env().openrouter_model
    model_identity_ok = all(
        (row.get("runtime_metrics") or {}).get("llm", {}).get("returned_models")
        and all(
            model == required_model
            for model in (row.get("runtime_metrics") or {}).get("llm", {}).get("returned_models", [])
        )
        for row in pilot + repeat
    )
    reviewed = [review_by_id[item_id] for item_id in pilot_by_id if item_id in review_by_id]
    denominator = len(reviewed) or 1
    level_ok = sum(bool(row.get("level_exact_or_adjacent")) for row in reviewed) / denominator
    top1_applicable_ids = {
        item_id
        for item_id, packet in pilot_evidence_by_id.items()
        if packet.get("selected_candidates")
    }
    paper_reviews = [
        review_by_id[item_id]
        for item_id in sorted(top1_applicable_ids)
        if item_id in review_by_id
    ]
    paper_denominator = len(paper_reviews)

    def _paper_rate(field: str) -> float:
        if not paper_reviews:
            return 1.0
        return sum(bool(row.get(field)) for row in paper_reviews) / len(paper_reviews)

    top1_ok = _paper_rate("top1_relevant")
    ai_core_ok = _paper_rate("ai_core_method")
    venue_ok = _paper_rate("venue_tier_correct")
    key_url_ok = _paper_rate("key_paper_url_valid")
    evidence_ok = (
        sum(bool(row.get("evidence_supported")) for row in reviewed) / denominator
    )
    severe_ab = sum(bool(row.get("severe_ab_false_positive")) for row in reviewed)

    comparable = sorted(set(pilot_by_id) & set(repeat_by_id))
    exact = 0
    max_diff = 0
    for item_id in comparable:
        first = int(pilot_by_id[item_id].get("solved_level") or 0)
        second = int(repeat_by_id[item_id].get("solved_level") or 0)
        exact += int(first == second)
        max_diff = max(max_diff, abs(first - second))
    repeat_exact_rate = exact / len(comparable) if comparable else 0.0
    repeat_evidence_identical = len(comparable) == 12 and all(
        item_id in pilot_evidence_by_id
        and item_id in repeat_evidence_by_id
        and _canonical_record_hash_valid(
            pilot_evidence_by_id[item_id], "evidence_sha256",
        )
        and _canonical_record_hash_valid(
            repeat_evidence_by_id[item_id], "evidence_sha256",
        )
        and pilot_evidence_by_id[item_id].get("evidence_sha256")
            == repeat_evidence_by_id[item_id].get("evidence_sha256")
        for item_id in comparable
    )
    repeat_assessor_only = len(repeat) == 12 and all(
        int(((row.get("runtime_metrics") or {}).get("openalex") or {}).get("requests") or 0) == 0
        and set(
            (((row.get("runtime_metrics") or {}).get("llm") or {}).get("calls_by_stage") or {})
        ).issubset({"assessor"})
        and int(
            ((((row.get("runtime_metrics") or {}).get("llm") or {}).get("calls_by_stage") or {}).get("assessor") or 0)
        ) >= 1
        for row in repeat
    )
    required_human_fields_ok = len(reviewed) == 64 and all(
        all(field in row for field in (
            "level_exact_or_adjacent", "top1_relevant", "ai_core_method",
            "venue_tier_correct", "evidence_supported", "key_paper_url_valid",
            "severe_ab_false_positive",
        ))
        for row in reviewed
    )
    checks = {
        "technical_success": technical_success_rate >= 0.98 and progress.get("status") == "done",
        "model_identity": model_identity_ok,
        "human_review_complete": required_human_fields_ok,
        "level_quality": level_ok >= 0.90,
        "top1_relevance": top1_ok >= 0.90,
        "ai_core_method": ai_core_ok >= 0.90,
        "venue_tier_correct": venue_ok >= 0.90,
        "evidence_supported": evidence_ok >= 0.90,
        "key_paper_url_valid": key_url_ok >= 0.90,
        "no_severe_ab_false_positive": severe_ab == 0,
        "repeat_complete": len(comparable) == 12,
        "repeat_evidence_identical": repeat_evidence_identical,
        "repeat_assessor_only": repeat_assessor_only,
        "repeat_exact_stability": repeat_exact_rate >= 0.90,
        "repeat_no_two_level_jump": max_diff < 2,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "metrics": {
            "technical_success_rate": round(technical_success_rate, 6),
            "human_reviewed": len(reviewed),
            "level_exact_or_adjacent_rate": round(level_ok, 6),
            "top1_applicable": paper_denominator,
            "top1_relevance_rate": round(top1_ok, 6),
            "ai_core_method_rate": round(ai_core_ok, 6),
            "venue_tier_correct_rate": round(venue_ok, 6),
            "evidence_supported_rate": round(evidence_ok, 6),
            "key_paper_url_valid_rate": round(key_url_ok, 6),
            "severe_ab_false_positives": severe_ab,
            "repeat_compared": len(comparable),
            "repeat_exact_rate": round(repeat_exact_rate, 6),
            "repeat_max_level_diff": max_diff,
        },
    }


def repair_duplicate_checkpoint(
    checkpoint_path: str | Path,
    backup_path: str | Path,
) -> dict[str, Any]:
    """Back up a JSONL checkpoint and keep the latest row for each item_id."""
    checkpoint = Path(checkpoint_path).resolve()
    backup = Path(backup_path).resolve()
    if backup.exists():
        raise FileExistsError(f"backup already exists: {backup}")
    rows = _read_jsonl(checkpoint)
    latest: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    duplicate_ids: set[str] = set()
    for row in rows:
        identity = str(row.get("item_id") or "").strip()
        if not identity:
            raise ValueError("checkpoint repair requires item_id on every row")
        if identity in latest:
            duplicate_ids.add(identity)
        else:
            order.append(identity)
        latest[identity] = row
    shutil.copy2(checkpoint, backup)
    repaired = [latest[identity] for identity in order]
    tmp = checkpoint.with_suffix(checkpoint.suffix + ".repair.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in repaired:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(checkpoint)
    result = {
        "version": 1,
        "checkpoint": str(checkpoint),
        "backup": str(backup),
        "backup_sha256": _file_sha256(backup),
        "repaired_sha256": _file_sha256(checkpoint),
        "original_count": len(rows),
        "repaired_count": len(repaired),
        "duplicate_item_ids": sorted(duplicate_ids),
    }
    _write_json(checkpoint.parent / "checkpoint_repair_manifest.json", result)
    return result


def finalize_stopped_ground_truth(run_dir: str | Path, *, reason: str) -> dict[str, Any]:
    """Mark an intentionally stopped GT run and write a partial, fail-closed gate."""
    from .ground_truth import GROUND_TRUTH

    target = Path(run_dir).resolve()
    rows = _read_jsonl(target / "solved_assessments.jsonl")
    actual = {int(row.get("cluster_rank") or 0): row for row in rows}
    exact = 0
    within_one = 0
    severe: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []
    for rank, gt in enumerate(GROUND_TRUTH, 1):
        row = actual.get(rank)
        if row is None:
            continue
        predicted = int(row.get("solved_level") or 0)
        diff = abs(predicted - gt.expected_level)
        exact += int(diff == 0)
        within_one += int(diff <= 1)
        comparison = {
            "rank": rank,
            "problem": gt.canonical_problem,
            "expected": gt.expected_level,
            "predicted": predicted,
            "absolute_diff": diff,
        }
        comparisons.append(comparison)
        if diff >= 2:
            severe.append(comparison)
    total = len(GROUND_TRUTH)
    processed = len(comparisons)
    remaining = total - processed
    report = {
        "version": 1,
        "passed": False,
        "complete": processed == total,
        "stop_reason": reason,
        "processed": processed,
        "total": total,
        "partial_exact_accuracy": round(exact / processed, 6) if processed else 0.0,
        "partial_within_one_accuracy": round(within_one / processed, 6) if processed else 0.0,
        "best_possible_exact_accuracy": round((exact + remaining) / total, 6),
        "best_possible_within_one_accuracy": round((within_one + remaining) / total, 6),
        "severe_differences": severe,
        "comparisons": comparisons,
    }
    _write_json(target / "ground_truth_gate.json", report)
    progress_path = target / "progress.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else {}
    progress.update({
        "status": "stopped_quality_gate",
        "stop_reason": reason,
    })
    _write_json(progress_path, progress)
    return report
