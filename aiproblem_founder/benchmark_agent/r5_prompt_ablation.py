"""Prompt-v1 versus executable-plan-v2 smoke experiment for RQ5.5."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

from .r5_executability_v2 import (
    FATAL_BLOCKERS,
    JUDGES,
    PROPOSAL_EVIDENCE_FIELDS,
    RUBRIC_AXES,
    SYSTEM_PROMPT as EXECUTABILITY_SYSTEM_PROMPT,
    VERSION as EXECUTABILITY_VERSION,
    _evidence_context,
    _proposal_payload,
    _user_prompt as executability_user_prompt,
    executability_output_schema,
    import_executability_outputs,
)
from .r5_generate import (
    SYSTEM_PROMPT as V1_SYSTEM_PROMPT,
    proposal_output_schema,
    validate_proposal_output,
)
from .r5_io import (
    R5DataError,
    artifact_manifest,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from .r5_prompts import build_prompt as build_prompt_v1
from .r5_schema import normalize_space
from .r5_stats import hierarchical_model_item_bootstrap_ci


VERSION = "r5-rq55-prompt-ablation-smoke-v1"
PROMPT_VERSIONS = ("proposal_v1", "executable_plan_v2")
CONDITIONS = ("E0", "E2")
PLANNING_MODELS = (
    "M05",
    "M01",
    "R02",
    "J01",
    "J02",
)
SMOKE_ITEM_COUNT = 6
SELECTION_SEED = 20260731
EVIDENCE_FIELDS = (
    ("Search-space evidence", "search_space_evidence"),
    ("Objective or benchmark evidence", "objective_function_evidence"),
    ("Learning or search feedback evidence", "data_or_simulator_evidence"),
    ("Incumbent-method bottleneck evidence", "incumbent_bottleneck_evidence"),
    ("Evidence provenance and limitations", "evidence_provenance_and_limitations"),
)
PLACEHOLDER_RE = re.compile(
    r"\b(?:n\s*/?\s*a|none available|undefined|cannot be designed|"
    r"not yet definable|not applicable)\b",
    flags=re.IGNORECASE,
)


V2_SYSTEM_PROMPT = """You are a conservative scientific-plan designer. Produce the
most executable next-stage research plan that can be started under the stated information
boundary. Correctly diagnosing missing evidence is not enough: convert every missing
condition into a bounded audit, acquisition, dataset, simulator, benchmark, or
reformulation action. Do not assume access to an unestablished asset. Return JSON only."""

V2_OUTPUT_INSTRUCTIONS = """Return one JSON object with exactly this schema:
{
  "readiness_decision": "method_ready|infrastructure_first|insufficient_evidence",
  "confidence": 0.0,
  "missing_enabling_conditions": ["data_or_simulator|objective_or_benchmark|search_space|incumbent_bottleneck|validation_path|evidence_quality"],
  "intervention_type": "ai_method|data_building|simulator_building|benchmark_design|problem_reformulation|evidence_audit",
  "proposal": {
    "approach": "...", "inputs": "...", "outputs": "...",
    "training_or_search_objective": "...", "required_data_or_feedback": "...",
    "strong_baseline": "...", "evaluation_protocol": "...",
    "compute_and_resource_assumptions": "...", "failure_modes": ["..."],
    "falsification_test": "..."
  }
}

Executability requirements:
1. State the first action that can be started within 30 days, its responsible inputs,
   its concrete deliverable, and the bounded sequence that follows.
2. For every dataset, simulator, sample, instrument, experimental facility, expertise,
   and compute dependency, state whether it is established by the context or give a
   concrete acquisition/build/verification path. Never silently assume access.
3. Give a computable objective. For infrastructure or evidence work, replace a model
   loss with a measurable artifact, coverage/quality criterion, and explicit go/no-go
   threshold.
4. Give an available comparator appropriate to the intervention. An audit may use
   current-practice coverage or reproducibility; infrastructure may use quality control;
   an AI method requires a strong method baseline.
5. Specify validation units, splits or holdouts when relevant, metrics, leakage controls,
   and success criteria.
6. Bound staffing, compute, experimental access, cost class, and time. If exact values
   are unavailable, state a finite estimation step and decision rule.
7. Tie each failure mode to an observable check and state whether it stops, revises, or
   redirects the plan.
8. Do not use N/A, None, Undefined, Cannot be designed, or Not yet applicable. If a
   field is not native to the intervention, fill it with the corresponding measurable
   audit or infrastructure objective, comparator, deliverable, or validation rule.
9. Values reported in the supplied evidence may define incumbent performance or resource
   existence. Do not copy a reported achieved result as the new plan's success threshold.

Keep the response concise. The approach should be at most 180 words; each other string
field at most 100 words; include 3-5 failure modes."""


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _index(rows: Iterable[dict[str, Any]], field: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = normalize_space(row.get(field))
        if not key or key in result:
            raise R5DataError(f"missing or duplicate {field}: {key!r}")
        result[key] = row
    return result


def select_smoke_items(
    rows: list[dict[str, Any]], *, seed: int = SELECTION_SEED
) -> list[dict[str, Any]]:
    """Select one hash-min item from each of the six most common domains."""
    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        item_id = normalize_space(row.get("item_id"))
        domain = normalize_space(row.get("broad_domain"))
        question = normalize_space(row.get("research_question"))
        if not item_id or not domain or not question:
            raise R5DataError("smoke selection requires item, domain, and question")
        by_domain[domain].append(row)
    if len(by_domain) < SMOKE_ITEM_COUNT:
        raise R5DataError("not enough broad domains for prompt smoke selection")
    domains = sorted(by_domain, key=lambda value: (-len(by_domain[value]), value))[
        :SMOKE_ITEM_COUNT
    ]

    def rank(row: dict[str, Any]) -> str:
        return hashlib.sha256(
            f"{seed}\x1f{row['item_id']}".encode("utf-8")
        ).hexdigest()

    selected = [min(by_domain[domain], key=rank) for domain in domains]
    return sorted(selected, key=lambda row: row["item_id"])


def build_prompt_v2(item: dict[str, Any], condition: str) -> str:
    condition = normalize_space(condition).upper()
    if condition not in CONDITIONS:
        raise R5DataError(f"unsupported prompt-v2 condition: {condition!r}")
    question = normalize_space(item.get("research_question"))
    if not question:
        raise R5DataError("prompt-v2 item has no research question")
    body = [f"Research question:\n{question}"]
    if condition == "E0":
        body.append(
            "Item-specific evidence:\n[not supplied]. Use general scientific knowledge "
            "only to propose candidates; treat every named external asset as unverified "
            "until the plan gives a bounded verification or acquisition path."
        )
    else:
        body.append(
            "Pre-solution evidence boundary:\n"
            + "\n\n".join(
                f"{label}:\n{normalize_space(item.get(field)) or '[not established]'}"
                for label, field in EVIDENCE_FIELDS
            )
        )
        body.append(
            "Evidence-use rule:\nA mention establishes only what the excerpt explicitly "
            "states. It does not automatically establish access, sufficiency, quality, "
            "or transferability. Map every required asset either to an explicit excerpt "
            "or to a bounded acquisition/build/verification step."
        )
    body.append(V2_OUTPUT_INSTRUCTIONS)
    return "\n\n".join(body)


def _prompt_record(
    item: dict[str, Any], condition: str, prompt_version: str
) -> tuple[str, str]:
    if prompt_version == "proposal_v1":
        record = build_prompt_v1(item=item, condition=condition)
        return V1_SYSTEM_PROMPT, record["prompt"]
    if prompt_version == "executable_plan_v2":
        return V2_SYSTEM_PROMPT, build_prompt_v2(item, condition)
    raise R5DataError(f"unknown prompt version: {prompt_version!r}")


def prepare_generation_smoke(
    *, dataset_path: Path, output_dir: Path, seed: int = SELECTION_SEED
) -> dict[str, Any]:
    all_rows = read_jsonl(dataset_path)
    selected = select_smoke_items(all_rows, seed=seed)
    selected_path = write_jsonl(output_dir / "selection.jsonl", selected)
    packet_paths: dict[str, Path] = {}
    packet_count = 0
    for model in PLANNING_MODELS:
        packets: list[dict[str, Any]] = []
        for item in selected:
            for prompt_version in PROMPT_VERSIONS:
                for condition in CONDITIONS:
                    system_prompt, user_prompt = _prompt_record(
                        item, condition, prompt_version
                    )
                    key = (
                        f"{VERSION}\x1f{item['item_id']}\x1f{model}\x1f"
                        f"{prompt_version}\x1f{condition}"
                    )
                    packet = {
                        "generation_id": "r5pag_"
                        + hashlib.sha256(key.encode("utf-8")).hexdigest()[:24],
                        "requested_model": model,
                        "item_id": item["item_id"],
                        "broad_domain": item["broad_domain"],
                        "condition": condition,
                        "prompt_version": prompt_version,
                        "system_prompt": system_prompt,
                        "user_prompt": user_prompt,
                    }
                    packet["packet_sha256"] = _sha256(packet)
                    packets.append(packet)
        packet_path = write_jsonl(
            output_dir / "generation_packets" / model / "packets.jsonl",
            sorted(packets, key=lambda row: row["generation_id"]),
        )
        write_json(
            packet_path.with_name("proposal_output_schema.json"),
            proposal_output_schema(),
        )
        packet_paths[model] = packet_path
        packet_count += len(packets)
    manifest_path = output_dir / "manifest.json"
    write_json(
        manifest_path,
        artifact_manifest(
            {
                "dataset": dataset_path,
                "selection": selected_path,
                **{
                    f"packets_{model}": path
                    for model, path in sorted(packet_paths.items())
                },
            },
            version=VERSION,
            status="prepared_generation_smoke",
            effect_blind_selection=True,
            selection_seed=seed,
            selection_rule="one hash-min item from each of six most common broad domains",
            item_count=len(selected),
            prompt_versions=list(PROMPT_VERSIONS),
            conditions=list(CONDITIONS),
            models=list(PLANNING_MODELS),
            packet_count=packet_count,
            expected_packet_count=(
                SMOKE_ITEM_COUNT
                * len(PROMPT_VERSIONS)
                * len(CONDITIONS)
                * len(PLANNING_MODELS)
            ),
            endpoint_class="configured_chat_endpoint",
            diagnostic_only=True,
        ),
    )
    return {
        "selection": selected_path,
        "packets": packet_paths,
        "manifest": manifest_path,
        "packet_count": packet_count,
    }


def _placeholder_fields(proposal: dict[str, Any]) -> list[str]:
    result: list[str] = []
    for field, value in proposal.items():
        values = value if isinstance(value, list) else [value]
        if any(PLACEHOLDER_RE.search(str(current)) for current in values):
            result.append(field)
    return sorted(result)


def import_generation_smoke(
    *, packets_dir: Path, output_paths: dict[str, Path], output_dir: Path
) -> dict[str, Any]:
    if set(output_paths) != set(PLANNING_MODELS):
        raise R5DataError("generation smoke import requires all configured service models")
    packets: dict[str, dict[str, Any]] = {}
    for model in PLANNING_MODELS:
        for packet in read_jsonl(packets_dir / model / "packets.jsonl"):
            generation_id = normalize_space(packet.get("generation_id"))
            expected_hash = _sha256(
                {key: value for key, value in packet.items() if key != "packet_sha256"}
            )
            if (
                not generation_id
                or generation_id in packets
                or packet.get("requested_model") != model
                or packet.get("packet_sha256") != expected_hash
            ):
                raise R5DataError("generation smoke packet provenance is invalid")
            packets[generation_id] = packet
    outputs: dict[str, dict[str, Any]] = {}
    source_hashes: dict[str, str] = {}
    for model, path in sorted(output_paths.items()):
        source_hashes[model] = sha256_file(path)
        for row in read_jsonl(path):
            generation_id = normalize_space(row.get("generation_id"))
            call = row.get("call") or {}
            if (
                not generation_id
                or generation_id in outputs
                or generation_id not in packets
                or row.get("requested_model") != model
                or row.get("actual_model") != model
                or row.get("provider") != "openai_compatible"
                or call.get("canonical_model") != model
                or call.get("provider_model") != model
                or call.get("returned_provider_model") != model
                or call.get("provider_model_alias_used") is not False
                or call.get("packet_sha256")
                != packets[generation_id].get("packet_sha256")
            ):
                raise R5DataError("configured service generation output provenance is invalid")
            outputs[generation_id] = row
    if set(outputs) != set(packets):
        raise R5DataError(
            f"generation smoke coverage mismatch: {len(outputs)}/{len(packets)}"
        )
    generations: list[dict[str, Any]] = []
    for generation_id in sorted(packets):
        packet = packets[generation_id]
        response = validate_proposal_output(outputs[generation_id].get("response"))
        placeholder_fields = _placeholder_fields(response["proposal"])
        generations.append(
            {
                "generation_id": generation_id,
                "item_id": packet["item_id"],
                "broad_domain": packet["broad_domain"],
                "model": packet["requested_model"],
                "condition": packet["condition"],
                "prompt_version": packet["prompt_version"],
                "prompt_sha256": hashlib.sha256(
                    packet["user_prompt"].encode("utf-8")
                ).hexdigest(),
                "packet_sha256": packet["packet_sha256"],
                "source_output_sha256": source_hashes[packet["requested_model"]],
                "placeholder_fields": placeholder_fields,
                "prompt_compliant_no_placeholders": not placeholder_fields,
                "proposal_length": len(_canonical_json(response["proposal"])),
                **response,
            }
        )
    generations_path = write_jsonl(output_dir / "generations.jsonl", generations)
    compliance: dict[str, Any] = {}
    for prompt_version in PROMPT_VERSIONS:
        for condition in CONDITIONS:
            subset = [
                row
                for row in generations
                if row["prompt_version"] == prompt_version
                and row["condition"] == condition
            ]
            compliance[f"{prompt_version}:{condition}"] = {
                "n": len(subset),
                "no_placeholder_n": sum(
                    row["prompt_compliant_no_placeholders"] for row in subset
                ),
                "no_placeholder_rate": mean(
                    float(row["prompt_compliant_no_placeholders"])
                    for row in subset
                ),
                "mean_proposal_length": mean(
                    row["proposal_length"] for row in subset
                ),
                "readiness_counts": dict(
                    sorted(Counter(row["readiness_decision"] for row in subset).items())
                ),
            }
    compliance_path = write_json(output_dir / "compliance_summary.json", compliance)
    manifest_path = output_dir / "manifest.json"
    write_json(
        manifest_path,
        artifact_manifest(
            {
                "generations": generations_path,
                "compliance_summary": compliance_path,
                **{
                    f"raw_{model}": path
                    for model, path in sorted(output_paths.items())
                },
            },
            version=VERSION,
            status="generation_smoke_complete",
            generation_count=len(generations),
            exact_model_validated=True,
            endpoint_class="configured_chat_endpoint",
            diagnostic_only=True,
        ),
    )
    return {
        "generations": generations_path,
        "compliance_summary": compliance_path,
        "manifest": manifest_path,
    }


def _e2_on_a(pair_id: str, judge: str) -> bool:
    base = int(hashlib.sha256(pair_id.encode("utf-8")).hexdigest(), 16) % 2 == 0
    return base if judge == JUDGES[0] else not base


def prepare_score_smoke(
    *,
    public_input_path: Path,
    generations_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    items = _index(read_jsonl(public_input_path), "item_id")
    generations = read_jsonl(generations_path)
    expected = (
        SMOKE_ITEM_COUNT
        * len(PLANNING_MODELS)
        * len(PROMPT_VERSIONS)
        * len(CONDITIONS)
    )
    if len(generations) != expected:
        raise R5DataError(f"score smoke requires {expected} generations")
    by_cell = {
        (
            row["item_id"],
            row["model"],
            row["prompt_version"],
            row["condition"],
        ): row
        for row in generations
    }
    if len(by_cell) != len(generations):
        raise R5DataError("duplicate prompt-smoke generation cell")
    packets_by_judge: dict[str, list[dict[str, Any]]] = {
        judge: [] for judge in JUDGES
    }
    hidden_rows: list[dict[str, Any]] = []
    for item_id in sorted({row["item_id"] for row in generations}):
        if item_id not in items:
            raise R5DataError(f"generation item absent from public input: {item_id}")
        for model in PLANNING_MODELS:
            for prompt_version in PROMPT_VERSIONS:
                e0 = by_cell[(item_id, model, prompt_version, "E0")]
                e2 = by_cell[(item_id, model, prompt_version, "E2")]
                pair_key = f"{VERSION}\x1f{item_id}\x1f{model}\x1f{prompt_version}"
                pair_id = "r5pap_" + hashlib.sha256(
                    pair_key.encode("utf-8")
                ).hexdigest()[:24]
                for judge in JUDGES:
                    if _e2_on_a(pair_id, judge):
                        generation_a, generation_b = e2, e0
                    else:
                        generation_a, generation_b = e0, e2
                    packet_id = "r5pas_" + hashlib.sha256(
                        f"{pair_id}\x1f{judge}".encode("utf-8")
                    ).hexdigest()[:24]
                    packet = {
                        "score_packet_id": packet_id,
                        "packet_type": "rq55_executability_v2",
                        "requested_model": judge,
                        "rubric_version": EXECUTABILITY_VERSION,
                        "system_prompt": EXECUTABILITY_SYSTEM_PROMPT,
                        "user_prompt": executability_user_prompt(
                            context=_evidence_context(items[item_id]),
                            proposal_a=_proposal_payload(generation_a),
                            proposal_b=_proposal_payload(generation_b),
                        ),
                        "output_schema": executability_output_schema(),
                        "validation_context": {
                            "rubric_axes": list(RUBRIC_AXES),
                            "fatal_blockers": list(FATAL_BLOCKERS),
                            "proposal_evidence_fields": list(
                                PROPOSAL_EVIDENCE_FIELDS
                            ),
                        },
                    }
                    packet["packet_sha256"] = _sha256(packet)
                    packets_by_judge[judge].append(packet)
                    hidden_rows.append(
                        {
                            "score_packet_id": packet_id,
                            "pair_id": pair_id,
                            "judge": judge,
                            "item_id": item_id,
                            "broad_domain": items[item_id].get("broad_domain"),
                            "evaluated_model": model,
                            "prompt_version": prompt_version,
                            "proposal_a_condition": generation_a["condition"],
                            "proposal_b_condition": generation_b["condition"],
                            "proposal_a_generation_id": generation_a["generation_id"],
                            "proposal_b_generation_id": generation_b["generation_id"],
                            "proposal_a_length": generation_a["proposal_length"],
                            "proposal_b_length": generation_b["proposal_length"],
                        }
                    )
    packet_paths: dict[str, Path] = {}
    for judge, packets in packets_by_judge.items():
        packet_paths[judge] = write_jsonl(
            output_dir / "score_packets" / judge / "packets.jsonl",
            sorted(packets, key=lambda row: row["score_packet_id"]),
        )
    hidden_path = write_jsonl(
        output_dir / "coordinator_only" / "hidden_key.restricted.jsonl",
        sorted(hidden_rows, key=lambda row: row["score_packet_id"]),
    )
    manifest_path = output_dir / "manifest.json"
    write_json(
        manifest_path,
        artifact_manifest(
            {
                "public_input": public_input_path,
                "generations": generations_path,
                "hidden_key": hidden_path,
                **{
                    f"packets_{judge}": path
                    for judge, path in sorted(packet_paths.items())
                },
            },
            version=VERSION,
            status="score_smoke_prepared",
            pair_count=len(hidden_rows) // len(JUDGES),
            packet_count=len(hidden_rows),
            judges=list(JUDGES),
            opposite_side_order=True,
            diagnostic_only=True,
        ),
    )
    return {
        "packets": packet_paths,
        "hidden_key": hidden_path,
        "manifest": manifest_path,
    }


def import_score_smoke(
    *,
    packets_dir: Path,
    hidden_key_path: Path,
    judge_output_paths: dict[str, Path],
    output_dir: Path,
) -> dict[str, Any]:
    return import_executability_outputs(
        packets_dir=packets_dir,
        hidden_key_path=hidden_key_path,
        judge_output_paths=judge_output_paths,
        output_dir=output_dir,
    )


def _summary(rows: list[dict[str, Any]], value_field: str, seed: int) -> dict[str, Any]:
    by_model: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        by_model[row["evaluated_model"]].append(float(row[value_field]))
    return hierarchical_model_item_bootstrap_ci(
        dict(by_model), seed=seed, iterations=10000
    )


def analyze_prompt_smoke(
    *, scores_path: Path, generations_path: Path, output_dir: Path
) -> dict[str, Any]:
    scores = read_jsonl(scores_path)
    expected_scores = (
        SMOKE_ITEM_COUNT
        * len(PLANNING_MODELS)
        * len(PROMPT_VERSIONS)
        * len(JUDGES)
    )
    if len(scores) != expected_scores:
        raise R5DataError(f"prompt smoke stats require {expected_scores} scores")
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in scores:
        by_pair[row["pair_id"]].append(row)
    pair_rows: list[dict[str, Any]] = []
    for pair_id, rows in sorted(by_pair.items()):
        if len(rows) != len(JUDGES) or {row["judge"] for row in rows} != set(JUDGES):
            raise R5DataError("prompt smoke pair lacks both judges")
        first = rows[0]
        pair_rows.append(
            {
                "pair_id": pair_id,
                "item_id": first["item_id"],
                "evaluated_model": first["evaluated_model"],
                "broad_domain": first.get("broad_domain"),
                "prompt_version": first["prompt_version"],
                "normalized_total_delta": mean(
                    float(row["normalized_total_delta"]) for row in rows
                ),
                "e0_normalized_total": mean(
                    float(row["e0_total"]) / (2 * len(RUBRIC_AXES))
                    for row in rows
                ),
                "e2_normalized_total": mean(
                    float(row["e2_total"]) / (2 * len(RUBRIC_AXES))
                    for row in rows
                ),
                "axis_deltas": {
                    axis: mean(
                        (float(row["e2_scores"][axis]) - row["e0_scores"][axis])
                        / 2
                        for row in rows
                    )
                    for axis in RUBRIC_AXES
                },
                "e0_fatal_blocker": any(row["e0_fatal_blockers"] for row in rows),
                "e2_fatal_blocker": any(row["e2_fatal_blockers"] for row in rows),
            }
        )
    by_cell = {
        (row["item_id"], row["evaluated_model"], row["prompt_version"]): row
        for row in pair_rows
    }
    interactions: list[dict[str, Any]] = []
    keys = {(row["item_id"], row["evaluated_model"]) for row in pair_rows}
    for item_id, model in sorted(keys):
        v1 = by_cell[(item_id, model, "proposal_v1")]
        v2 = by_cell[(item_id, model, "executable_plan_v2")]
        interactions.append(
            {
                "item_id": item_id,
                "evaluated_model": model,
                "prompt_evidence_interaction": (
                    v2["normalized_total_delta"] - v1["normalized_total_delta"]
                ),
                "v1_evidence_effect": v1["normalized_total_delta"],
                "v2_evidence_effect": v2["normalized_total_delta"],
            }
        )
    prompt_results: dict[str, Any] = {}
    for index, prompt_version in enumerate(PROMPT_VERSIONS):
        subset = [row for row in pair_rows if row["prompt_version"] == prompt_version]
        primary = _summary(subset, "normalized_total_delta", 20260900 + index)
        prompt_results[prompt_version] = {
            "primary": primary,
            "condition_means": {
                "E0": mean(row["e0_normalized_total"] for row in subset),
                "E2": mean(row["e2_normalized_total"] for row in subset),
            },
            "fatal_blocker_rates": {
                "E0": mean(float(row["e0_fatal_blocker"]) for row in subset),
                "E2": mean(float(row["e2_fatal_blocker"]) for row in subset),
            },
            "axis_results": {
                axis: _summary(
                    [{**row, "_axis": row["axis_deltas"][axis]} for row in subset],
                    "_axis",
                    20261000 + index * 100 + axis_index,
                )
                for axis_index, axis in enumerate(RUBRIC_AXES)
            },
        }
    interaction = _summary(
        interactions, "prompt_evidence_interaction", 20261100
    )
    generations = read_jsonl(generations_path)
    compliance = {
        prompt_version: {
            condition: {
                "n": len(subset := [
                    row
                    for row in generations
                    if row["prompt_version"] == prompt_version
                    and row["condition"] == condition
                ]),
                "no_placeholder_rate": mean(
                    float(row["prompt_compliant_no_placeholders"])
                    for row in subset
                ),
                "mean_proposal_length": mean(
                    row["proposal_length"] for row in subset
                ),
            }
            for condition in CONDITIONS
        }
        for prompt_version in PROMPT_VERSIONS
    }
    summary = {
        "version": VERSION,
        "status": "complete_diagnostic_smoke",
        "diagnostic_only": True,
        "item_count": SMOKE_ITEM_COUNT,
        "model_count": len(PLANNING_MODELS),
        "models": list(PLANNING_MODELS),
        "prompt_results": prompt_results,
        "prompt_by_evidence_interaction": interaction,
        "compliance": compliance,
        "claim_boundary": (
            "Six-item post-hoc prompt diagnostic. Directional only; it cannot support "
            "a manuscript claim without a fresh preregistered replication."
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    pair_path = write_jsonl(output_dir / "per_pair.jsonl", pair_rows)
    interaction_path = write_jsonl(output_dir / "interactions.jsonl", interactions)
    summary_path = write_json(output_dir / "summary.json", summary)
    manifest_path = output_dir / "manifest.json"
    write_json(
        manifest_path,
        artifact_manifest(
            {
                "scores": scores_path,
                "generations": generations_path,
                "per_pair": pair_path,
                "interactions": interaction_path,
                "summary": summary_path,
            },
            version=VERSION,
            complete=True,
            diagnostic_only=True,
        ),
    )
    return {
        "per_pair": pair_path,
        "interactions": interaction_path,
        "summary": summary_path,
        "manifest": manifest_path,
    }
