"""Blind human contribution-review packets and overrides for RQ5.5."""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from .r5_io import (
    R5DataError,
    artifact_manifest,
    read_jsonl,
    write_json,
    write_jsonl,
)
from .r5_schema import normalize_space


CONTRIBUTION_AUDIT_VERSION = "r5-retrospective-contribution-human-audit-v1"
CONTRIBUTION_PROXY_ADJUDICATION_VERSION = (
    "r5-retrospective-contribution-model-proxy-adjudication-v1"
)
RQ55_CONTRIBUTION_JUDGES = {"J02", "J01"}


def _index(rows: list[dict[str, Any]], field: str, source: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = normalize_space(row.get(field))
        if not key or key in result:
            raise R5DataError(f"{source} has missing or duplicate {field}: {key!r}")
        result[key] = row
    return result


def _cohen_kappa(left: list[str], right: list[str]) -> float | None:
    if len(left) != len(right) or not left:
        return None
    labels = sorted(set(left) | set(right))
    observed = sum(a == b for a, b in zip(left, right)) / len(left)
    left_counts = Counter(left)
    right_counts = Counter(right)
    expected = sum(
        left_counts[label] / len(left) * right_counts[label] / len(right)
        for label in labels
    )
    if expected == 1:
        return 1.0 if observed == 1 else 0.0
    return (observed - expected) / (1 - expected)


def _proposal_text(generation: dict[str, Any]) -> str:
    return json.dumps(generation.get("proposal") or {}, ensure_ascii=False, sort_keys=True)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _packet_sha256(packet: dict[str, Any]) -> str:
    payload = {key: value for key, value in packet.items() if key != "packet_sha256"}
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _proxy_output_schema(contribution_ids: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["contribution_matches", "rationale"],
        "properties": {
            "contribution_matches": {
                "type": "array",
                "minItems": len(contribution_ids),
                "maxItems": len(contribution_ids),
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["contribution_id", "covered", "evidence"],
                    "properties": {
                        "contribution_id": {
                            "type": "string",
                            "enum": contribution_ids,
                        },
                        "covered": {"type": "boolean"},
                        "evidence": {"type": "string"},
                    },
                },
            },
            "rationale": {"type": "string"},
        },
    }


def validate_proxy_contribution_response(
    response: dict[str, Any],
    *,
    contribution_ids: list[str],
    proposal_text: str,
) -> dict[str, Any]:
    matches = response.get("contribution_matches")
    if not isinstance(matches, list) or len(matches) != len(contribution_ids):
        raise R5DataError("proxy adjudication must score every contribution exactly once")
    normalized_proposal = normalize_space(proposal_text)
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for match in matches:
        if not isinstance(match, dict):
            raise R5DataError("proxy contribution match must be an object")
        contribution_id = normalize_space(match.get("contribution_id"))
        covered = match.get("covered")
        evidence = normalize_space(match.get("evidence"))
        if (
            contribution_id not in contribution_ids
            or contribution_id in seen
            or type(covered) is not bool
        ):
            raise R5DataError("proxy contribution match has an invalid ID or label")
        if covered and (not evidence or evidence not in normalized_proposal):
            raise R5DataError(
                f"{contribution_id}: covered proxy judgment needs a verbatim proposal span"
            )
        if not covered and evidence:
            raise R5DataError(
                f"{contribution_id}: uncovered proxy judgment must have empty evidence"
            )
        seen.add(contribution_id)
        result.append({
            "contribution_id": contribution_id,
            "covered": covered,
            "evidence": evidence,
        })
    if seen != set(contribution_ids):
        raise R5DataError("proxy adjudication contribution IDs do not match the packet")
    rationale = normalize_space(response.get("rationale"))
    if not rationale:
        raise R5DataError("proxy adjudication rationale is empty")
    return {
        "contribution_matches": sorted(result, key=lambda row: row["contribution_id"]),
        "rationale": rationale,
    }


def export_blind_contribution_review(
    *,
    generations_path: Path,
    scores_path: Path,
    hidden_outcomes_path: Path,
    output_dir: Path,
    agreement_sample_fraction: float = 0.25,
    seed: int = 20260719,
    expected_judges: set[str] | None = None,
) -> dict[str, Any]:
    if not 0 <= agreement_sample_fraction <= 1:
        raise R5DataError("agreement sample fraction must be in [0, 1]")
    generations = _index(read_jsonl(generations_path), "generation_id", "generations")
    hidden = _index(read_jsonl(hidden_outcomes_path), "item_id", "hidden outcomes")
    score_groups: dict[str, list[dict[str, Any]]] = {}
    for row in read_jsonl(scores_path):
        generation_id = normalize_space(row.get("generation_id"))
        if generation_id not in generations:
            raise R5DataError(f"score references unknown generation {generation_id!r}")
        score_groups.setdefault(generation_id, []).append(row)
    if set(score_groups) != set(generations):
        raise R5DataError("contribution audit requires judge scores for every generation")
    required_judges = expected_judges or RQ55_CONTRIBUTION_JUDGES
    observed_judges = {
        normalize_space(row.get("judge"))
        for rows in score_groups.values()
        for row in rows
    }
    if observed_judges != required_judges:
        raise R5DataError(
            "RQ5.5 contribution-judge set mismatch: "
            f"expected={sorted(required_judges)}, found={sorted(observed_judges)}"
        )

    disagreement_ids: list[str] = []
    agreement_ids: list[str] = []
    proxy_labels: dict[str, dict[str, dict[str, bool]]] = {}
    for generation_id, rows in score_groups.items():
        judges = {normalize_space(row.get("judge")) for row in rows}
        if len(rows) != 2 or len(judges) != 2:
            raise R5DataError("contribution audit requires exactly two scores per generation")
        by_judge: dict[str, dict[str, bool]] = {}
        for row in rows:
            recovery = row.get("contribution_recovery") or {}
            matches = recovery.get("matches") if isinstance(recovery, dict) else None
            if not isinstance(matches, list) or not matches:
                raise R5DataError(f"{generation_id}: missing contribution recovery scores")
            labels: dict[str, bool] = {}
            for match in matches:
                if not isinstance(match, dict):
                    raise R5DataError(f"{generation_id}: invalid contribution match row")
                contribution_id = normalize_space(match.get("contribution_id"))
                covered = match.get("covered")
                if not contribution_id or contribution_id in labels or type(covered) is not bool:
                    raise R5DataError(f"{generation_id}: invalid proxy contribution label")
                labels[contribution_id] = covered
            by_judge[normalize_space(row.get("judge"))] = labels
        values = list(by_judge.values())
        if set(values[0]) != set(values[1]):
            raise R5DataError(f"{generation_id}: judges scored different contribution IDs")
        proxy_labels[generation_id] = by_judge
        if values[0] == values[1]:
            agreement_ids.append(generation_id)
        else:
            disagreement_ids.append(generation_id)

    rng = random.Random(seed)
    agreement_ids = sorted(agreement_ids)
    agreement_sample_n = (
        0 if not agreement_ids or agreement_sample_fraction == 0
        else max(1, round(len(agreement_ids) * agreement_sample_fraction))
    )
    sampled_agreements = set(rng.sample(agreement_ids, agreement_sample_n))
    selected = sorted(set(disagreement_ids) | sampled_agreements)
    packets: list[dict[str, Any]] = []
    keys: list[dict[str, Any]] = []
    for generation_id in selected:
        generation = generations[generation_id]
        item_id = normalize_space(generation.get("item_id"))
        target = hidden.get(item_id) or {}
        contributions = target.get("atomic_contributions") or []
        if not contributions:
            raise R5DataError(f"{generation_id}: no held-out contributions")
        review_id = "r5hr_" + hashlib.sha256(f"{seed}:{generation_id}".encode()).hexdigest()[:20]
        packets.append({
            "review_id": review_id,
            "anonymous_proposal": generation.get("proposal"),
            "atomic_contributions": [
                {
                    "contribution_id": normalize_space(row.get("contribution_id")),
                    "description": normalize_space(row.get("description")),
                    "required": row.get("required") is True,
                }
                for row in contributions
            ],
            "contribution_matches": [
                {
                    "contribution_id": normalize_space(row.get("contribution_id")),
                    "covered": None,
                    "evidence": "",
                }
                for row in contributions
            ],
            "reviewer_id": "",
            "reviewer_qualification": "",
            "reviewer_notes": "",
        })
        keys.append({
            "review_id": review_id,
            "generation_id": generation_id,
            "proposal_id": normalize_space(score_groups[generation_id][0].get("proposal_id")),
            "item_id": item_id,
            "evaluated_model": generation.get("model"),
            "condition": generation.get("condition"),
            "sampling_reason": (
                "judge_disagreement" if generation_id in disagreement_ids else "sampled_judge_agreement"
            ),
            "proxy_labels": proxy_labels[generation_id],
        })
    rng.shuffle(packets)
    output_dir.mkdir(parents=True, exist_ok=True)
    packet_path = write_jsonl(output_dir / "human_contribution_review_blind.jsonl", packets)
    key_path = write_jsonl(output_dir / "human_contribution_review_key.hidden.jsonl", keys)
    manifest = artifact_manifest(
        {
            "generations": generations_path,
            "scores": scores_path,
            "hidden_outcomes": hidden_outcomes_path,
            "human_review_packet": packet_path,
            "hidden_key": key_path,
        },
        version=CONTRIBUTION_AUDIT_VERSION,
        seed=seed,
        generation_count=len(generations),
        judge_disagreement_count=len(disagreement_ids),
        judge_agreement_count=len(agreement_ids),
        sampled_agreement_count=len(sampled_agreements),
        agreement_sample_fraction=agreement_sample_fraction,
        judges=sorted(required_judges),
        human_review_count=len(packets),
        blind_fields=["evaluated_model", "condition", "target_paper_identity", "target_doi"],
        all_disagreements_included=set(disagreement_ids) <= set(selected),
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def _validate_human_matches(packet: dict[str, Any]) -> dict[str, bool]:
    contribution_ids = {
        normalize_space(row.get("contribution_id"))
        for row in packet.get("atomic_contributions") or []
        if isinstance(row, dict)
    }
    matches = packet.get("contribution_matches")
    if not contribution_ids or not isinstance(matches, list):
        raise R5DataError("human contribution review has invalid targets or matches")
    result: dict[str, bool] = {}
    proposal_text = normalize_space(_proposal_text({"proposal": packet.get("anonymous_proposal")}))
    for row in matches:
        if not isinstance(row, dict):
            raise R5DataError("human contribution match must be an object")
        contribution_id = normalize_space(row.get("contribution_id"))
        covered = row.get("covered")
        evidence = normalize_space(row.get("evidence"))
        if contribution_id not in contribution_ids or contribution_id in result:
            raise R5DataError(f"invalid human contribution ID {contribution_id!r}")
        if type(covered) is not bool:
            raise R5DataError("human contribution covered must be boolean")
        if covered and (not evidence or evidence not in proposal_text):
            raise R5DataError(
                f"{contribution_id}: covered human judgment requires a verbatim proposal span"
            )
        result[contribution_id] = covered
    if set(result) != contribution_ids:
        raise R5DataError("human review must score every atomic contribution")
    if not normalize_space(packet.get("reviewer_id")):
        raise R5DataError("human review requires reviewer_id")
    if not normalize_space(packet.get("reviewer_qualification")):
        raise R5DataError("human review requires domain qualification")
    return result


def import_blind_contribution_review(
    *,
    completed_review_path: Path,
    source_packet_path: Path,
    hidden_key_path: Path,
    output_dir: Path,
    minimum_kappa: float = 0.60,
) -> dict[str, Any]:
    source = _index(read_jsonl(source_packet_path), "review_id", "source review packet")
    completed = _index(read_jsonl(completed_review_path), "review_id", "completed human review")
    keys = _index(read_jsonl(hidden_key_path), "review_id", "hidden review key")
    if set(source) != set(completed) or set(source) != set(keys):
        raise R5DataError("human contribution review coverage does not match the frozen packet")
    overrides: list[dict[str, Any]] = []
    human_vs_judges: dict[str, tuple[list[str], list[str]]] = {}
    consensus_left: list[str] = []
    consensus_right: list[str] = []
    consensus_overturns = 0
    consensus_total = 0
    for review_id in sorted(source):
        frozen = source[review_id]
        reviewed = completed[review_id]
        immutable_fields = ("anonymous_proposal", "atomic_contributions")
        if any(reviewed.get(field) != frozen.get(field) for field in immutable_fields):
            raise R5DataError(f"{review_id}: completed review changed frozen blind fields")
        human = _validate_human_matches(reviewed)
        proxy = keys[review_id].get("proxy_labels") or {}
        for judge, labels in proxy.items():
            left, right = human_vs_judges.setdefault(judge, ([], []))
            for contribution_id in sorted(human):
                if contribution_id not in labels:
                    raise R5DataError(f"{review_id}: proxy labels miss {contribution_id}")
                left.append(str(bool(labels[contribution_id])))
                right.append(str(human[contribution_id]))
        proxy_rows = list(proxy.values())
        if len(proxy_rows) != 2:
            raise R5DataError("human contribution audit requires two proxy judges")
        for contribution_id in sorted(human):
            if proxy_rows[0][contribution_id] == proxy_rows[1][contribution_id]:
                proxy_value = bool(proxy_rows[0][contribution_id])
                consensus_left.append(str(proxy_value))
                consensus_right.append(str(human[contribution_id]))
                consensus_total += 1
                consensus_overturns += int(proxy_value != human[contribution_id])
        overrides.append({
            "review_id": review_id,
            "generation_id": keys[review_id]["generation_id"],
            "proposal_id": keys[review_id]["proposal_id"],
            "item_id": keys[review_id]["item_id"],
            "sampling_reason": keys[review_id]["sampling_reason"],
            "contribution_matches": [
                {"contribution_id": contribution_id, "covered": covered}
                for contribution_id, covered in sorted(human.items())
            ],
            "reviewer_id": normalize_space(reviewed.get("reviewer_id")),
            "reviewer_qualification": normalize_space(reviewed.get("reviewer_qualification")),
            "reviewer_notes": normalize_space(reviewed.get("reviewer_notes")),
        })
    agreement = {
        "human_vs_proxy_consensus_kappa": _cohen_kappa(consensus_left, consensus_right),
        "human_vs_proxy_consensus_n": len(consensus_left),
        "human_overturn_rate_on_proxy_agreements": (
            consensus_overturns / consensus_total if consensus_total else None
        ),
        "human_vs_each_judge_kappa": {
            judge: _cohen_kappa(left, right)
            for judge, (left, right) in sorted(human_vs_judges.items())
        },
    }
    proxy_kappa = agreement["human_vs_proxy_consensus_kappa"]
    requires_full = proxy_kappa is None or proxy_kappa < minimum_kappa
    output_dir.mkdir(parents=True, exist_ok=True)
    override_path = write_jsonl(output_dir / "human_contribution_overrides.jsonl", overrides)
    agreement_path = output_dir / "human_proxy_agreement.json"
    write_json(agreement_path, agreement)
    manifest = artifact_manifest(
        {
            "completed_review": completed_review_path,
            "source_packet": source_packet_path,
            "hidden_key": hidden_key_path,
            "human_overrides": override_path,
            "human_proxy_agreement": agreement_path,
        },
        version=CONTRIBUTION_AUDIT_VERSION,
        reviewed_proposal_count=len(overrides),
        minimum_kappa=minimum_kappa,
        requires_full_human_review=requires_full,
        complete=True,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def export_proxy_contribution_adjudication(
    *,
    generations_path: Path,
    scores_path: Path,
    hidden_outcomes_path: Path,
    output_dir: Path,
    requested_model: str,
    expected_judges: set[str] | None = None,
) -> dict[str, Any]:
    """Export only dual-judge contribution disagreements for a blind third model."""
    requested_model = normalize_space(requested_model)
    if not requested_model:
        raise R5DataError("proxy adjudication requested_model must be non-empty")
    generations = _index(read_jsonl(generations_path), "generation_id", "generations")
    hidden = _index(read_jsonl(hidden_outcomes_path), "item_id", "hidden outcomes")
    score_groups: dict[str, list[dict[str, Any]]] = {}
    for row in read_jsonl(scores_path):
        generation_id = normalize_space(row.get("generation_id"))
        if generation_id not in generations:
            raise R5DataError(f"score references unknown generation {generation_id!r}")
        score_groups.setdefault(generation_id, []).append(row)
    if set(score_groups) != set(generations):
        raise R5DataError("proxy adjudication requires scores for every generation")
    required_judges = expected_judges or RQ55_CONTRIBUTION_JUDGES
    observed_judges = {
        normalize_space(row.get("judge"))
        for rows in score_groups.values()
        for row in rows
    }
    if observed_judges != required_judges:
        raise R5DataError(
            "proxy adjudication judge set mismatch: "
            f"expected={sorted(required_judges)}, found={sorted(observed_judges)}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    packets: list[dict[str, Any]] = []
    keys: list[dict[str, Any]] = []
    for generation_id, generation in sorted(generations.items()):
        rows = score_groups[generation_id]
        judges = {normalize_space(row.get("judge")) for row in rows}
        if len(rows) != 2 or len(judges) != 2:
            raise R5DataError(f"{generation_id}: exactly two contribution judges are required")
        judge_labels: dict[str, dict[str, bool]] = {}
        for row in rows:
            recovery = row.get("contribution_recovery") or {}
            matches = recovery.get("matches") if isinstance(recovery, dict) else None
            if not isinstance(matches, list) or not matches:
                raise R5DataError(f"{generation_id}: contribution-recovery scores are missing")
            labels = {
                normalize_space(match.get("contribution_id")): match.get("covered")
                for match in matches
                if isinstance(match, dict)
            }
            if (
                not labels
                or any(not key or type(value) is not bool for key, value in labels.items())
                or len(labels) != len(matches)
            ):
                raise R5DataError(f"{generation_id}: contribution labels are invalid")
            judge_labels[normalize_space(row.get("judge"))] = labels
        label_rows = list(judge_labels.values())
        if set(label_rows[0]) != set(label_rows[1]):
            raise R5DataError(f"{generation_id}: judges scored different contributions")
        if label_rows[0] == label_rows[1]:
            continue

        item_id = normalize_space(generation.get("item_id"))
        contributions = (hidden.get(item_id) or {}).get("atomic_contributions") or []
        contribution_rows = [
            {
                "contribution_id": normalize_space(row.get("contribution_id")),
                "description": normalize_space(row.get("description")),
                "required": row.get("required") is True,
            }
            for row in contributions
            if isinstance(row, dict)
        ]
        contribution_ids = [row["contribution_id"] for row in contribution_rows]
        if (
            not contribution_ids
            or len(contribution_ids) != len(set(contribution_ids))
            or set(contribution_ids) != set(label_rows[0])
        ):
            raise R5DataError(f"{generation_id}: contribution truth and judge labels differ")
        proposal_text = normalize_space(_proposal_text(generation))
        packet_id = "r5pa_" + hashlib.sha256(
            f"{generation_id}|{requested_model}".encode()
        ).hexdigest()[:24]
        packet = {
            "score_packet_id": packet_id,
            "packet_type": "rq55_contribution_adjudication",
            "requested_model": requested_model,
            "system_prompt": (
                "Independently judge whether an anonymous research proposal explicitly "
                "recovers each held-out contribution. Tools and retrieval are disabled. "
                "Return JSON only."
            ),
            "user_prompt": (
                "Anonymous proposal:\n"
                + proposal_text
                + "\n\nHeld-out atomic contributions:\n"
                + json.dumps(contribution_rows, ensure_ascii=False, sort_keys=True)
                + "\n\nFor every contribution, set covered=true only when the proposal "
                "contains the substantive method contribution, not a generic field-level "
                "idea. A covered judgment requires evidence copied as one exact contiguous "
                "span from the anonymous proposal. For uncovered contributions use an empty "
                "evidence string."
            ),
            "output_schema": _proxy_output_schema(contribution_ids),
            "validation_context": {
                "contribution_ids": contribution_ids,
                "proposal_text": proposal_text,
            },
        }
        packet["packet_sha256"] = _packet_sha256(packet)
        packets.append(packet)
        keys.append({
            "score_packet_id": packet_id,
            "generation_id": generation_id,
            "proposal_id": normalize_space(rows[0].get("proposal_id")),
            "item_id": item_id,
            "evaluated_model": normalize_space(generation.get("model")),
            "condition": normalize_space(generation.get("condition")).upper(),
            "judge_labels": judge_labels,
        })

    packets_path = write_jsonl(output_dir / "packets.prompt_safe.jsonl", packets)
    key_path = write_jsonl(output_dir / "selection_key.restricted.jsonl", keys)
    manifest = artifact_manifest(
        {
            "generations": generations_path,
            "scores": scores_path,
            "hidden_outcomes": hidden_outcomes_path,
            "packets": packets_path,
            "selection_key": key_path,
        },
        version=CONTRIBUTION_PROXY_ADJUDICATION_VERSION,
        requested_model=requested_model,
        generation_count=len(generations),
        disagreement_proposal_count=len(packets),
        judges=sorted(required_judges),
        blind_fields=[
            "evaluated_model",
            "condition",
            "target_paper_identity",
            "target_doi",
            "prior_judge_labels",
        ],
        human_review_verified=False,
        reviewer_kind="model_proxy_adjudication",
        complete=True,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def import_proxy_contribution_adjudication(
    *,
    packets_path: Path,
    selection_key_path: Path,
    external_outputs_path: Path,
    output_dir: Path,
    requested_model: str,
) -> dict[str, Any]:
    """Validate exact-model third-proxy outputs and emit disclosed proxy overrides."""
    requested_model = normalize_space(requested_model)
    packets = _index(read_jsonl(packets_path), "score_packet_id", "proxy packets")
    keys = _index(read_jsonl(selection_key_path), "score_packet_id", "proxy selection key")
    outputs = _index(read_jsonl(external_outputs_path), "score_packet_id", "proxy outputs")
    if set(packets) != set(keys) or set(packets) != set(outputs):
        raise R5DataError("proxy adjudication packet, key, and output coverage differ")
    overrides: list[dict[str, Any]] = []
    for packet_id in sorted(packets):
        packet = packets[packet_id]
        if (
            packet.get("packet_sha256") != _packet_sha256(packet)
            or normalize_space(packet.get("requested_model")) != requested_model
        ):
            raise R5DataError(f"{packet_id}: frozen proxy packet provenance is invalid")
        output = outputs[packet_id]
        if (
            normalize_space(output.get("requested_model")) != requested_model
            or normalize_space(output.get("actual_model")) != requested_model
        ):
            raise R5DataError(f"{packet_id}: exact proxy model provenance is missing")
        context = packet.get("validation_context") or {}
        response = validate_proxy_contribution_response(
            output.get("response") or {},
            contribution_ids=list(context.get("contribution_ids") or []),
            proposal_text=normalize_space(context.get("proposal_text")),
        )
        key = keys[packet_id]
        overrides.append({
            "review_id": packet_id,
            "generation_id": key["generation_id"],
            "proposal_id": key["proposal_id"],
            "item_id": key["item_id"],
            "sampling_reason": "dual_judge_disagreement",
            "contribution_matches": [
                {
                    "contribution_id": row["contribution_id"],
                    "covered": row["covered"],
                }
                for row in response["contribution_matches"]
            ],
            "reviewer_kind": "model_proxy_adjudication",
            "reviewer_model": requested_model,
            "human_review_verified": False,
            "rationale": response["rationale"],
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    override_path = write_jsonl(output_dir / "proxy_contribution_overrides.jsonl", overrides)
    manifest = artifact_manifest(
        {
            "packets": packets_path,
            "selection_key": selection_key_path,
            "external_outputs": external_outputs_path,
            "proxy_overrides": override_path,
        },
        version=CONTRIBUTION_PROXY_ADJUDICATION_VERSION,
        requested_model=requested_model,
        reviewed_proposal_count=len(overrides),
        reviewer_kind="model_proxy_adjudication",
        human_review_verified=False,
        complete=True,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest
