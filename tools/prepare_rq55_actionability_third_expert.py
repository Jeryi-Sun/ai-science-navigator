#!/usr/bin/env python3
"""Prepare blind third-expert packets for RQ5.5 actionability disagreements."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


VERSION = "r5-rq55-actionability-third-expert-v1"
SEED = 20260808
EXPECTED_FINAL70 = 126
EXPECTED_COMBINED = 292


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected JSON object")
            rows.append(value)
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact(path: Path) -> dict[str, Any]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": _sha256_file(path)}


def _blind_id(original_id: str) -> str:
    token = hashlib.sha256(f"{SEED}|{original_id}|third-expert".encode()).hexdigest()[:24]
    return f"r5fa_t3_{token}"


def _order_key(original_id: str, scope: str) -> str:
    return hashlib.sha256(f"{SEED}|{scope}|{original_id}".encode()).hexdigest()


def _condition_winner(side_winner: str, key: dict[str, Any]) -> str:
    if side_winner == "tie":
        return "tie"
    if side_winner == "A":
        return key["a_condition"]
    if side_winner == "B":
        return key["b_condition"]
    raise ValueError(f"invalid side winner: {side_winner!r}")


def _packet_row(packet: dict[str, Any]) -> dict[str, Any]:
    return {
        "packet_type": "rq55_actionability_third_expert",
        "version": VERSION,
        "third_expert_review_id": _blind_id(packet["blind_review_id"]),
        "actionability_rubric": packet["actionability_rubric"],
        "research_question": packet["research_question"],
        "maturity_evidence": packet["maturity_evidence"],
        "proposal_a": packet["proposal_a"],
        "proposal_b": packet["proposal_b"],
        "third_expert_annotation": {
            "status": "pending",
            "proposal_a": {"actionability_score": None, "decisive_spans": []},
            "proposal_b": {"actionability_score": None, "decisive_spans": []},
            "actionability_winner": None,
            "confidence": None,
            "rationale": "",
        },
    }


def _key_row(
    packet: dict[str, Any], imported: dict[str, Any], key: dict[str, Any]
) -> dict[str, Any]:
    return {
        "third_expert_review_id": _blind_id(packet["blind_review_id"]),
        "blind_review_id": packet["blind_review_id"],
        "pair_id": key["pair_id"],
        "item_id": key["item_id"],
        "cohort": key["cohort"],
        "broad_domain": key["broad_domain"],
        "generator": key["generator"],
        "sampling_reason": key["sampling_reason"],
        "a_condition": key["a_condition"],
        "b_condition": key["b_condition"],
        "proxy_actionability_winner": imported["proxy_winners"]["actionability"],
        "human_actionability_winner": imported["human_winners"]["actionability"],
        "proxy_condition_scores": imported["proxy_condition_scores"],
        "human_condition_scores": imported["condition_scores"],
    }


def _validate_blind_packet(rows: list[dict[str, Any]]) -> None:
    forbidden = {
        "blind_review_id",
        "pair_id",
        "item_id",
        "cohort",
        "broad_domain",
        "generator",
        "sampling_reason",
        "a_condition",
        "b_condition",
        "proxy_winners",
        "human_winners",
        "human_annotation",
        "feasibility_rubric",
    }
    for row in rows:
        leaked = forbidden.intersection(row)
        if leaked:
            raise ValueError(f"review packet leaks restricted keys: {sorted(leaked)}")
        annotation = row["third_expert_annotation"]
        if annotation["status"] != "pending":
            raise ValueError("third-expert annotation must start pending")


def _transition_summary(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(
        f"{row['proxy_winners']['actionability']}->{row['human_winners']['actionability']}"
        for row in rows
    )
    return dict(sorted(counts.items()))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--completed-packet", type=Path, required=True)
    parser.add_argument("--imported-scores", type=Path, required=True)
    parser.add_argument("--coordinator-key", type=Path, required=True)
    parser.add_argument("--instructions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    packets = _read_jsonl(args.completed_packet)
    imported_rows = _read_jsonl(args.imported_scores)
    key_rows = _read_jsonl(args.coordinator_key)
    imported_by_id = {row["blind_review_id"]: row for row in imported_rows}
    key_by_id = {row["blind_review_id"]: row for row in key_rows}
    if len(imported_by_id) != len(imported_rows) or len(key_by_id) != len(key_rows):
        raise ValueError("duplicate blind_review_id in source data")

    disagreements: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    for packet in packets:
        blind_id = packet["blind_review_id"]
        imported = imported_by_id.get(blind_id)
        key = key_by_id.get(blind_id)
        if imported is None or key is None:
            raise ValueError(f"missing imported score or coordinator key for {blind_id}")
        side_winner = packet["human_annotation"]["actionability_winner"]
        if _condition_winner(side_winner, key) != imported["human_winners"]["actionability"]:
            raise ValueError(f"human winner mapping mismatch for {blind_id}")
        if imported["human_winners"]["actionability"] != imported["proxy_winners"]["actionability"]:
            disagreements.append((packet, imported, key))

    final70 = [triple for triple in disagreements if triple[2]["cohort"] == "final70"]
    if len(final70) != EXPECTED_FINAL70 or len(disagreements) != EXPECTED_COMBINED:
        raise ValueError(
            f"unexpected disagreement counts: final70={len(final70)}, combined={len(disagreements)}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    scopes = {
        "final70": (
            final70,
            args.output_dir
            / "reviewer_primary"
            / "RQ55_actionability_disagreements_FINAL70_126_TO_COMPLETE.jsonl",
            args.output_dir
            / "coordinator_only"
            / "RQ55_actionability_disagreements_FINAL70_126_KEY.restricted.jsonl",
        ),
        "combined120": (
            disagreements,
            args.output_dir
            / "reviewer_extended"
            / "RQ55_actionability_disagreements_COMBINED120_292_TO_COMPLETE.jsonl",
            args.output_dir
            / "coordinator_only"
            / "RQ55_actionability_disagreements_COMBINED120_292_KEY.restricted.jsonl",
        ),
    }

    artifacts: dict[str, Any] = {}
    for scope, (triples, packet_path, key_path) in scopes.items():
        ordered = sorted(triples, key=lambda triple: _order_key(triple[0]["blind_review_id"], scope))
        review_rows = [_packet_row(packet) for packet, _, _ in ordered]
        restricted_rows = [_key_row(packet, imported, key) for packet, imported, key in ordered]
        _validate_blind_packet(review_rows)
        _write_jsonl(packet_path, review_rows)
        _write_jsonl(key_path, restricted_rows)
        artifacts[f"{scope}_review_packet"] = _artifact(packet_path)
        artifacts[f"{scope}_restricted_key"] = _artifact(key_path)

    summary = {
        "version": VERSION,
        "status": "blind_third_expert_packets_prepared",
        "seed": SEED,
        "selection_rule": "human_actionability_winner != proxy_actionability_winner",
        "recommended_scope": "final70",
        "final70_disagreement_count": len(final70),
        "combined120_disagreement_count": len(disagreements),
        "counts_by_cohort": dict(Counter(triple[2]["cohort"] for triple in disagreements)),
        "transitions_by_cohort": {
            cohort: _transition_summary([triple[1] for triple in disagreements if triple[2]["cohort"] == cohort])
            for cohort in ("final70", "pilot50")
        },
        "warning": "Use one review packet only; final70 rows are duplicated in the optional combined120 packet.",
    }
    summary_path = args.output_dir / "coordinator_only" / "DISAGREEMENT_SUMMARY.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    artifacts["disagreement_summary"] = _artifact(summary_path)
    artifacts["review_instructions"] = _artifact(args.instructions)

    manifest = {
        "version": VERSION,
        "status": "complete",
        "created_at": "2026-08-08",
        "selection_outcome_blind": False,
        "selection_basis": "known human-proxy actionability disagreement",
        "reviewer_blinded_to_disagreement_direction": True,
        "reviewer_blinded_to_conditions_models_and_prior_scores": True,
        "source_artifacts": {
            "completed_packet": _artifact(args.completed_packet),
            "imported_scores": _artifact(args.imported_scores),
            "coordinator_key": _artifact(args.coordinator_key),
        },
        "artifacts": artifacts,
        "counts": {"final70": len(final70), "combined120": len(disagreements)},
        "complete": True,
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
