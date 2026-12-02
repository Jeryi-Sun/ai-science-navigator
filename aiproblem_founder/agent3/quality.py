"""Mechanical quality gates and review-packet construction for Agent3-L1."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from ..shared.storage import write_jsonl


_SCORE_FIELDS = (
    "search_space_score",
    "objective_clarity_score",
    "data_or_simulator_score",
    "incumbent_bottleneck_score",
    "evidence_quality_score",
)
_KEY_MISSING_TOKENS = (
    "search_space",
    "objective",
    "data",
    "simulator",
    "metric",
    "incumbent",
    "bottleneck",
)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"non-object JSONL row at {path}:{line_number}")
            rows.append(row)
    return rows


def _distribution(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(rows)
    class_counts = Counter(str(row.get("overall_class") or "") for row in rows)
    scores = {
        field: dict(sorted(Counter(int(row.get(field, 0)) for row in rows).items()))
        for field in _SCORE_FIELDS
    }
    return {
        "count": len(rows),
        "class_counts": {name: class_counts.get(name, 0) for name in ("A", "B", "C", "D")},
        "score_counts": scores,
    }


def _group_distributions(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get(key) or "unknown")].append(row)
    return {name: _distribution(group) for name, group in sorted(grouped.items())}


def find_anomalies(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    anomalies: list[dict[str, Any]] = []
    for row in rows:
        kinds: list[str] = []
        missing = row.get("missing_evidence") or []
        if isinstance(missing, str):
            missing = [missing]
        missing_text = " ".join(str(item).casefold() for item in missing)
        if row.get("overall_class") in {"A", "B"} and any(
            token in missing_text for token in _KEY_MISSING_TOKENS
        ):
            kinds.append("ab_with_key_missing_evidence")
        if int(row.get("evidence_quality_score") or 0) >= 4 and not row.get("references"):
            kinds.append("high_evidence_quality_without_references")
        if not str(row.get("reasoning") or "").strip():
            kinds.append("empty_reasoning")
        try:
            confidence = float(row.get("confidence"))
        except (TypeError, ValueError):
            confidence = -1.0
        if not 0.0 <= confidence <= 1.0:
            kinds.append("invalid_confidence")
        elif row.get("overall_class") == "D" and confidence >= 0.8:
            kinds.append("high_confidence_d")
        elif row.get("overall_class") == "A" and confidence <= 0.2:
            kinds.append("low_confidence_a")
        if kinds:
            anomalies.append({
                "item_id": row.get("item_id"),
                "rank": row.get("rank"),
                "problem_name": row.get("problem_name"),
                "source_id": row.get("source_id"),
                "anomalies": kinds,
            })
    return anomalies


def _stratified(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(str(row.get("source_id") or ""), str(row.get("domain") or ""))].append(row)
    for group in groups.values():
        group.sort(key=lambda row: (int(row.get("rank") or 10**12), str(row.get("item_id") or "")))
    keys = sorted(groups)
    selected: list[dict[str, Any]] = []
    while keys and len(selected) < limit:
        remaining: list[tuple[str, str]] = []
        for key in keys:
            if len(selected) >= limit:
                break
            if groups[key]:
                selected.append(groups[key].pop(0))
            if groups[key]:
                remaining.append(key)
        keys = remaining
    return selected


def build_review_queue(
    rows: list[dict[str, Any]], anomalies: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    selected_ids: set[str] = set()
    reasons: dict[str, list[str]] = defaultdict(list)

    def add(row: dict[str, Any], reason: str) -> None:
        item_id = str(row.get("item_id") or "")
        if not item_id:
            return
        selected_ids.add(item_id)
        reasons[item_id].append(reason)

    for row in rows:
        if row.get("overall_class") == "A":
            add(row, "all_A")
    b_rows = sorted(
        (row for row in rows if row.get("overall_class") == "B"),
        key=lambda row: int(row.get("rank") or 10**12),
    )
    for row in b_rows[:50]:
        add(row, "top_50_B")
    for klass in ("C", "D"):
        for row in _stratified(
            [row for row in rows if row.get("overall_class") == klass], 25
        ):
            add(row, f"stratified_25_{klass}")
    by_id = {str(row.get("item_id") or ""): row for row in rows}
    for anomaly in anomalies:
        row = by_id.get(str(anomaly.get("item_id") or ""))
        if row:
            add(row, "anomaly")

    queue: list[dict[str, Any]] = []
    for item_id in sorted(selected_ids, key=lambda value: int(by_id[value].get("rank") or 10**12)):
        row = dict(by_id[item_id])
        row["review_reasons"] = sorted(set(reasons[item_id]))
        row["major_rubric_error"] = None
        row["severe_unfounded_judgment"] = None
        row["review_notes"] = ""
        queue.append(row)
    return queue


def _manual_gate(
    review_decisions: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    if not review_decisions:
        return {
            "complete": False,
            "reviewed": 0,
            "major_errors": None,
            "major_error_rate": None,
            "any_unfounded_A": None,
            "pass": False,
        }
    decided = [
        row for row in review_decisions
        if isinstance(row.get("major_rubric_error"), bool)
        and isinstance(row.get("severe_unfounded_judgment"), bool)
    ]
    major = sum(bool(row["major_rubric_error"]) for row in decided)
    unfounded_a = any(
        bool(row["severe_unfounded_judgment"])
        and row.get("overall_class") == "A"
        for row in decided
    )
    rate = major / len(decided) if decided else None
    complete = len(decided) == len(review_decisions)
    return {
        "complete": complete,
        "reviewed": len(decided),
        "major_errors": major,
        "major_error_rate": rate,
        "any_unfounded_A": unfounded_a,
        "pass": bool(decided) and complete and rate is not None and rate <= 0.10 and not unfounded_a,
    }


def build_quality_report(
    rows: list[dict[str, Any]],
    review_decisions: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    anomalies = find_anomalies(rows)
    review_queue = build_review_queue(rows, anomalies)
    required_ids = {str(row.get("item_id") or "") for row in review_queue}
    decisions_by_id = {
        str(row.get("item_id") or ""): row for row in (review_decisions or [])
    }
    covered_decisions = [decisions_by_id[item_id] for item_id in required_ids if item_id in decisions_by_id]
    manual = _manual_gate(covered_decisions)
    manual["required"] = len(required_ids)
    manual["coverage_complete"] = required_ids <= set(decisions_by_id)
    manual["pass"] = bool(manual["pass"] and manual["coverage_complete"])
    report = {
        "status": "release_ready" if manual["pass"] else "quality_hold",
        "overall": _distribution(rows),
        "by_source": _group_distributions(rows, "source_id"),
        "by_domain": _group_distributions(rows, "domain"),
        "anomaly_count": len(anomalies),
        "anomalies": anomalies,
        "review_queue_count": len(review_queue),
        "manual_review_gate": manual,
    }
    return report, review_queue


def evaluate_pilot(
    rows: list[dict[str, Any]],
    pilot_spec: dict[str, Any],
    *,
    repeat_rows: list[dict[str, Any]] | None = None,
    review_decisions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    expected = pilot_spec.get("items") or []
    by_id = {str(row.get("item_id") or ""): row for row in rows}
    expected_ids = {str(item.get("item_id") or "") for item in expected}
    schema_and_identity = len(by_id) == len(expected_ids) and all(
        item_id in by_id
        and by_id[item_id].get("judge_model") == by_id[item_id].get("requested_model")
        for item_id in expected_ids
    )
    gold = [item for item in expected if item.get("role") == "gold"]
    gold_pass = len(gold) == 4 and all(
        by_id.get(str(item.get("item_id") or ""), {}).get("overall_class") in {"A", "B"}
        for item in gold
    )
    negative = [item for item in expected if item.get("role") == "negative_control"]
    negative_hits = 0
    for item in negative:
        row = by_id.get(str(item.get("item_id") or ""), {})
        dimension = str(item.get("target_dimension") or "")
        if dimension in _SCORE_FIELDS and int(row.get(dimension) or 99) <= 2:
            negative_hits += 1
    negative_pass = len(negative) == 12 and negative_hits >= 11

    repeat_by_id = {
        str(row.get("item_id") or ""): row for row in (repeat_rows or [])
    }
    repeat_ids = set(repeat_by_id)
    agreements = sum(
        by_id.get(item_id, {}).get("overall_class")
        == repeat_by_id[item_id].get("overall_class")
        for item_id in repeat_ids
    )
    agreement_rate = agreements / len(repeat_ids) if repeat_ids else 0.0
    direct_flips = sum(
        {by_id.get(item_id, {}).get("overall_class"), repeat_by_id[item_id].get("overall_class")}
        in ({"A", "D"}, {"B", "D"})
        for item_id in repeat_ids
    )
    repeat_pass = len(repeat_ids) == 20 and agreement_rate >= 0.90 and direct_flips == 0
    manual = _manual_gate(review_decisions)
    gates = {
        "schema_and_model_identity_100pct": schema_and_identity,
        "gold_4_of_4_ab": gold_pass,
        "negative_controls_11_of_12": negative_pass,
        "repeat_20_class_agreement_90pct_no_direct_flip": repeat_pass,
        "manual_major_error_rate_at_most_10pct": manual["pass"],
    }
    return {
        "status": "pass" if all(gates.values()) else "fail",
        "gates": gates,
        "metrics": {
            "expected": len(expected_ids),
            "received": len(by_id),
            "gold_count": len(gold),
            "negative_count": len(negative),
            "negative_hits": negative_hits,
            "repeat_count": len(repeat_ids),
            "repeat_agreement_rate": agreement_rate,
            "direct_flips": direct_flips,
            "manual_review": manual,
        },
    }


def write_quality_artifacts(
    ranked_jsonl: str | Path,
    output_dir: str | Path,
    *,
    review_decisions_jsonl: str | Path | None = None,
) -> dict[str, Any]:
    rows = read_jsonl(ranked_jsonl)
    decisions = read_jsonl(review_decisions_jsonl) if review_decisions_jsonl else None
    report, queue = build_quality_report(rows, decisions)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "quality_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    queue_path = write_jsonl(output_dir / "quality_review_queue.jsonl", queue)
    return {**report, "report_path": str(report_path), "review_queue_path": str(queue_path)}
