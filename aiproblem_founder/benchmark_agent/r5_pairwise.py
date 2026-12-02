"""Fail-closed pairwise proposal-quality evaluation for RQ5.5."""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from .r5_common_support import load_common_support_item_ids
from .r5_io import (
    R5DataError,
    artifact_manifest,
    now_iso,
    read_json,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from .r5_schema import normalize_doi, normalize_space


VERSION = "r5-rq55-pairwise-preference-v2"
REPLICATION_SELECTION_VERSION = "r5-rq55-pairwise-replication-selection-v1"
REPLICATION_TECHNICAL_REPLACEMENT_VERSION = (
    "r5-rq55-pairwise-replication-technical-replacement-v1"
)
REPLICATION_FREEZE_VERSION = "r5-rq55-pairwise-replication-freeze-v1"
HUMAN_AUDIT_VERSION = "r5-rq55-pairwise-human-audit-v1"
PACKET_TYPE = "rq55_pairwise_preference"
PAIRWISE_JUDGES = ("J02", "J01")
PAIRWISE_MODELS = (
    "M04",
    "M05",
    "M01",
    "M03",
    "M02",
    "M06",
)
COMMON_DIMENSIONS = (
    "problem_fit",
    "technical_specificity",
    "executability",
    "evaluation_rigor",
    "resource_realism",
    "failure_handling",
)
EVIDENCE_DIMENSIONS = (
    "evidence_grounding",
    "readiness_fit",
    "unsupported_dependencies",
)
CONTEXT_MODES = ("evidence_aware", "question_only")
COMPARISONS = {
    "E2_vs_E0": ("E2", "E0"),
    "E4_vs_E2": ("E4", "E2"),
}
WINNERS = ("A", "B", "tie")
COMPACT_OUTPUT_FIELDS = (
    "score_packet_id",
    "requested_model",
    "actual_model",
    "provider_model",
    "provider",
    "generated_at",
    "response",
    "call",
)
COMPACT_OUTPUT_FIELDS_WITHOUT_PROVIDER_MODEL = tuple(
    field for field in COMPACT_OUTPUT_FIELDS if field != "provider_model"
)
SYSTEM_PROMPT = (
    "You are a conservative blind evaluator of scientific research plans. Compare only "
    "the two anonymous proposals against the supplied context. Do not infer their source, "
    "condition, model, or relationship to any later paper. Prefer a tie when the evidence "
    "does not support a meaningful difference. Every decisive span must be copied verbatim "
    "from Proposal A or Proposal B. Return JSON only."
)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _index(
    rows: Iterable[dict[str, Any]], field: str, source: str
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = normalize_space(row.get(field))
        if not key or key in result:
            raise R5DataError(f"{source}: missing or duplicate {field}: {key!r}")
        result[key] = row
    return result


def _family_id(row: dict[str, Any]) -> str:
    return normalize_space(row.get("problem_family_id") or row.get("family_id"))


def _narrow_family(row: dict[str, Any]) -> str:
    return normalize_space(
        row.get("narrow_family") or row.get("topic_id") or _family_id(row)
    )


def _proposal_payload(generation: dict[str, Any]) -> dict[str, Any]:
    proposal = generation.get("proposal")
    if not isinstance(proposal, dict) or not proposal:
        raise R5DataError(
            f"generation has no proposal object: {generation.get('generation_id')}"
        )
    return {
        "readiness_decision": generation.get("readiness_decision"),
        "confidence": generation.get("confidence"),
        "missing_enabling_conditions": generation.get(
            "missing_enabling_conditions"
        )
        or [],
        "intervention_type": generation.get("intervention_type"),
        "proposal": proposal,
    }


def _evidence_context(
    item: dict[str, Any], literature: dict[str, Any] | None
) -> dict[str, Any]:
    context = {
        "research_question": item.get("research_question"),
        "pre_solution_maturity_evidence": {
            field: item.get(field)
            for field in (
                "search_space_evidence",
                "objective_function_evidence",
                "data_or_simulator_evidence",
                "incumbent_bottleneck_evidence",
                "evidence_provenance_and_limitations",
            )
        },
    }
    if literature:
        sources = literature.get("sources")
        if not isinstance(sources, list):
            sources = literature.get("selected_sources")
        if not isinstance(sources, list):
            sources = literature.get("retrieved_literature")
        if not isinstance(sources, list):
            raise R5DataError("E4 literature row has no source list")
        context["additional_pre_cutoff_literature"] = [
            {
                key: source.get(key)
                for key in ("title", "publication_date", "excerpt", "source_quality")
                if source.get(key) not in (None, "")
            }
            for source in sources
            if isinstance(source, dict)
        ]
    return context


def pairwise_output_schema(dimensions: Iterable[str]) -> dict[str, Any]:
    dimension_names = tuple(dimensions)
    if not dimension_names:
        raise R5DataError("pairwise schema requires dimensions")
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "overall_winner",
            "dimension_winners",
            "confidence",
            "decisive_spans",
            "rationale",
        ],
        "properties": {
            "overall_winner": {"type": "string", "enum": list(WINNERS)},
            "dimension_winners": {
                "type": "object",
                "additionalProperties": False,
                "required": list(dimension_names),
                "properties": {
                    dimension: {"type": "string", "enum": list(WINNERS)}
                    for dimension in dimension_names
                },
            },
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "decisive_spans": {
                "type": "array",
                "minItems": 1,
                "maxItems": 3,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["proposal", "span"],
                    "properties": {
                        "proposal": {"type": "string", "enum": ["A", "B"]},
                        "span": {"type": "string", "minLength": 1},
                    },
                },
            },
            "rationale": {"type": "string", "minLength": 1},
        },
    }


def validate_pairwise_response(
    packet: dict[str, Any], response: Any
) -> dict[str, Any]:
    if not isinstance(response, dict):
        raise R5DataError("pairwise response must be a JSON object")
    required = {
        "overall_winner",
        "dimension_winners",
        "confidence",
        "decisive_spans",
        "rationale",
    }
    if set(response) != required:
        raise R5DataError(
            "pairwise response fields do not match the frozen schema; "
            f"expected={sorted(required)!r}, actual={sorted(str(key) for key in response)!r}"
        )
    winner = normalize_space(response.get("overall_winner"))
    if winner not in WINNERS:
        raise R5DataError(f"invalid pairwise overall winner: {winner!r}")
    context = packet.get("validation_context")
    if not isinstance(context, dict):
        raise R5DataError("pairwise packet has no validation context")
    expected_dimensions = tuple(context.get("dimensions") or [])
    dimension_winners = response.get("dimension_winners")
    if (
        not isinstance(dimension_winners, dict)
        or set(dimension_winners) != set(expected_dimensions)
        or any(normalize_space(value) not in WINNERS for value in dimension_winners.values())
    ):
        actual_dimensions = (
            sorted(str(key) for key in dimension_winners)
            if isinstance(dimension_winners, dict)
            else type(dimension_winners).__name__
        )
        raise R5DataError(
            "pairwise dimension winners do not match the frozen dimensions; "
            f"expected={sorted(expected_dimensions)!r}, actual={actual_dimensions!r}"
        )
    confidence = response.get("confidence")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise R5DataError("pairwise confidence must be numeric")
    confidence = float(confidence)
    if not 0 <= confidence <= 1:
        raise R5DataError("pairwise confidence must be in [0, 1]")
    proposal_text = {
        "A": normalize_space(context.get("proposal_a_text")),
        "B": normalize_space(context.get("proposal_b_text")),
    }
    spans = response.get("decisive_spans")
    if not isinstance(spans, list) or not 1 <= len(spans) <= 3:
        raise R5DataError("pairwise response requires 1-3 decisive spans")
    normalized_spans: list[dict[str, str]] = []
    for raw in spans:
        if not isinstance(raw, dict) or set(raw) != {"proposal", "span"}:
            raise R5DataError("malformed decisive span")
        side = normalize_space(raw.get("proposal"))
        span = normalize_space(raw.get("span"))
        if side not in ("A", "B") or not span:
            raise R5DataError("decisive span has an invalid side or empty text")
        if span not in proposal_text[side]:
            raise R5DataError("decisive span is not verbatim in the named proposal")
        normalized_spans.append({"proposal": side, "span": span})
    rationale = normalize_space(response.get("rationale"))
    if not rationale:
        raise R5DataError("pairwise rationale is empty")
    return {
        "overall_winner": winner,
        "dimension_winners": {
            dimension: normalize_space(dimension_winners[dimension])
            for dimension in expected_dimensions
        },
        "confidence": confidence,
        "decisive_spans": normalized_spans,
        "rationale": rationale,
    }


def pairwise_verbatim_repair_hint(packet: dict[str, Any]) -> str:
    """Build retry-only exact substrings without adding external information."""
    if packet.get("packet_type") != PACKET_TYPE:
        return ""
    context = packet.get("validation_context")
    if not isinstance(context, dict):
        return ""
    lines: list[str] = []
    for label, field in (
        ("A", "proposal_a_text"),
        ("B", "proposal_b_text"),
    ):
        raw = context.get(field)
        if not isinstance(raw, str):
            continue
        try:
            proposal = json.loads(raw)
        except json.JSONDecodeError:
            continue
        normalized_raw = normalize_space(raw)
        body = proposal.get("proposal") if isinstance(proposal, dict) else None
        if not isinstance(body, dict):
            continue
        values: list[str] = []
        for key in ("approach", "evaluation_protocol", "falsification_test"):
            value = body.get(key)
            if not isinstance(value, str) or not value.strip():
                continue
            candidate = value.strip()
            sentence_end = candidate.find(". ")
            if sentence_end >= 24:
                candidate = candidate[: sentence_end + 1]
            elif len(candidate) > 240:
                candidate = candidate[:240]
            if normalize_space(candidate) in normalized_raw:
                values.append(candidate)
        failure_modes = body.get("failure_modes")
        if (
            isinstance(failure_modes, list)
            and failure_modes
            and isinstance(failure_modes[0], str)
            and failure_modes[0].strip()
        ):
            failure_mode = failure_modes[0].strip()
            if normalize_space(failure_mode) in normalized_raw:
                values.append(failure_mode)
        if values:
            lines.append(
                f"Proposal {label} exact-span options: "
                + json.dumps(values[:3], ensure_ascii=False)
            )
    if not lines:
        return ""
    return (
        "\nTo repair decisive_spans, return exactly one decisive_spans entry. "
        "Copy one string below exactly and character-for-character, and set its "
        "proposal field to the A or B label that prefixes that string. The "
        "following precomputed substrings are guaranteed verbatim; do not "
        "paraphrase them:\n"
        + "\n".join(lines)
    )


def pairwise_verbatim_repair_schema(
    output_schema: dict[str, Any],
) -> dict[str, Any]:
    """Narrow retry output to one span while preserving all score fields."""
    repaired = json.loads(json.dumps(output_schema))
    try:
        decisive_spans = repaired["properties"]["decisive_spans"]
    except (KeyError, TypeError) as exc:
        raise R5DataError(
            "pairwise output schema has no decisive_spans property"
        ) from exc
    if not isinstance(decisive_spans, dict):
        raise R5DataError("pairwise decisive_spans schema must be an object")
    decisive_spans["maxItems"] = 1
    return repaired


def _prompt(
    *,
    context_mode: str,
    context: dict[str, Any],
    proposal_a: dict[str, Any],
    proposal_b: dict[str, Any],
    dimensions: tuple[str, ...],
) -> str:
    context_label = (
        "Research question and pre-solution evidence"
        if context_mode == "evidence_aware"
        else "Research question"
    )
    dimension_contract = ", ".join(
        f'"{dimension}": "A|B|tie"' for dimension in dimensions
    )
    return (
        "Compare Proposal A and Proposal B as research plans. Judge which proposal is "
        "better on each frozen dimension and overall. A winner means the stronger plan; "
        "for unsupported_dependencies, the winner is the proposal with fewer or less "
        "serious unsupported assumptions. Use tie when neither has a meaningful edge.\n\n"
        f"Frozen dimensions: {', '.join(dimensions)}\n\n"
        "Return exactly one JSON object with exactly these five top-level keys: "
        "overall_winner, dimension_winners, confidence, decisive_spans, rationale. "
        "overall_winner must be A, B, or tie. dimension_winners must be one object "
        f"with exactly these entries: {{{dimension_contract}}}. confidence must be a "
        "number from 0 to 1. decisive_spans must contain 1-3 objects with exactly the "
        "keys proposal and span; proposal must be A or B and span must be copied "
        "verbatim from that proposal. rationale must be a non-empty string. Do not "
        "place dimension names at the top level and do not add any other keys.\n\n"
        f"{context_label}:\n{json.dumps(context, ensure_ascii=False, sort_keys=True)}\n\n"
        f"Proposal A:\n{json.dumps(proposal_a, ensure_ascii=False, sort_keys=True)}\n\n"
        f"Proposal B:\n{json.dumps(proposal_b, ensure_ascii=False, sort_keys=True)}"
    )


def _pair_id(
    dataset_set: str, item_id: str, model: str, comparison: str
) -> str:
    key = "\x1f".join((dataset_set, item_id, model, comparison, VERSION))
    return "r5pair_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]


def _balanced_high_condition_on_a(
    pairs: list[tuple[str, str]], judge: str
) -> dict[tuple[str, str], bool]:
    """Balance orientation within each evaluated model and reverse it across judges."""
    by_model: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for item_id, model in pairs:
        by_model[model].append((item_id, model))
    result: dict[tuple[str, str], bool] = {}
    judge_index = PAIRWISE_JUDGES.index(judge)
    for model, members in sorted(by_model.items()):
        ordered = sorted(
            members,
            key=lambda pair: hashlib.sha256(
                "\x1f".join((*pair, VERSION)).encode("utf-8")
            ).hexdigest(),
        )
        split = math.ceil(len(ordered) / 2)
        for index, pair in enumerate(ordered):
            canonical = index < split
            result[pair] = canonical if judge_index == 0 else not canonical
    return result


def prepare_pairwise_packets(
    *,
    generations_path: Path,
    dataset_path: Path,
    requested_judge: str,
    comparison: str,
    context_mode: str,
    dataset_set: str,
    output_dir: Path,
    authorization_path: Path,
    literature_path: Path | None = None,
    item_selection_path: Path | None = None,
    item_selection_manifest_path: Path | None = None,
    expected_models: Iterable[str] = PAIRWISE_MODELS,
) -> dict[str, Any]:
    judge = normalize_space(requested_judge)
    if judge not in PAIRWISE_JUDGES:
        raise R5DataError("pairwise judging requires a frozen judge")
    if comparison not in COMPARISONS:
        raise R5DataError(f"unknown pairwise comparison: {comparison}")
    if context_mode not in CONTEXT_MODES:
        raise R5DataError(f"unknown pairwise context mode: {context_mode}")
    if comparison == "E4_vs_E2" and context_mode != "evidence_aware":
        raise R5DataError("E4/E2 is frozen as evidence-aware only")
    if (comparison == "E4_vs_E2") != (literature_path is not None):
        raise R5DataError("E4/E2 requires literature; E2/E0 must not attach it")
    if not authorization_path.is_file():
        raise R5DataError("pairwise external authorization record is missing")

    if (item_selection_path is None) != (item_selection_manifest_path is None):
        raise R5DataError("pairwise item selection and manifest must be supplied together")
    all_items = _index(read_jsonl(dataset_path), "item_id", "pairwise public dataset")
    items = all_items
    if item_selection_path and item_selection_manifest_path:
        selected_ids = load_common_support_item_ids(
            manifest_path=item_selection_manifest_path,
            selected_items_path=item_selection_path,
        )
        if not selected_ids <= set(all_items):
            raise R5DataError("pairwise item selection contains unknown public items")
        items = {item_id: all_items[item_id] for item_id in sorted(selected_ids)}
    literature = (
        _index(read_jsonl(literature_path), "item_id", "pairwise E4 literature")
        if literature_path
        else {}
    )
    generations = read_jsonl(generations_path)
    models = tuple(sorted(normalize_space(value) for value in expected_models))
    if not models or "" in models or len(models) != len(set(models)):
        raise R5DataError("expected pairwise model panel is empty or duplicated")
    if judge in models:
        raise R5DataError("an evaluated model cannot judge its own proposal")
    high_condition, low_condition = COMPARISONS[comparison]
    by_cell: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in generations:
        item_id = normalize_space(row.get("item_id"))
        model = normalize_space(row.get("model"))
        condition = normalize_space(row.get("condition")).upper()
        if item_id not in items or model not in models or condition not in {
            high_condition,
            low_condition,
        }:
            continue
        if int(row.get("replicate") or 0) != 1:
            raise R5DataError("pairwise evaluation requires replicate=1")
        key = (item_id, model, condition)
        if key in by_cell:
            raise R5DataError(f"duplicate pairwise generation cell: {key}")
        by_cell[key] = row
    expected = {
        (item_id, model, condition)
        for item_id in items
        for model in models
        for condition in (high_condition, low_condition)
    }
    if set(by_cell) != expected:
        missing = sorted(expected - set(by_cell))
        extra = sorted(set(by_cell) - expected)
        raise R5DataError(
            f"pairwise generation coverage mismatch: missing={missing[:3]}, "
            f"extra={extra[:3]}"
        )
    if literature and not set(items) <= set(literature):
        raise R5DataError("E4 literature does not cover every pairwise item")

    pair_cells = [(item_id, model) for item_id in sorted(items) for model in models]
    orientation = _balanced_high_condition_on_a(pair_cells, judge)
    dimensions = COMMON_DIMENSIONS + (
        EVIDENCE_DIMENSIONS if context_mode == "evidence_aware" else ()
    )
    packets: list[dict[str, Any]] = []
    keys: list[dict[str, Any]] = []
    for item_id, model in pair_cells:
        high = by_cell[(item_id, model, high_condition)]
        low = by_cell[(item_id, model, low_condition)]
        high_on_a = orientation[(item_id, model)]
        generation_a, generation_b = (high, low) if high_on_a else (low, high)
        proposal_a = _proposal_payload(generation_a)
        proposal_b = _proposal_payload(generation_b)
        item = items[item_id]
        context = (
            _evidence_context(item, literature.get(item_id))
            if context_mode == "evidence_aware"
            else {"research_question": item.get("research_question")}
        )
        pair_id = _pair_id(dataset_set, item_id, model, comparison)
        packet_key = "\x1f".join((pair_id, judge, context_mode, VERSION))
        packet_id = "r5pp_" + hashlib.sha256(
            packet_key.encode("utf-8")
        ).hexdigest()[:24]
        proposal_a_text = normalize_space(_canonical_json(proposal_a))
        proposal_b_text = normalize_space(_canonical_json(proposal_b))
        if proposal_a_text == proposal_b_text:
            raise R5DataError(
                f"pairwise proposals are text-identical: item={item_id}, model={model}"
            )
        packet = {
            "score_packet_id": packet_id,
            "packet_type": PACKET_TYPE,
            "requested_model": judge,
            "rubric_version": VERSION,
            "system_prompt": SYSTEM_PROMPT,
            "user_prompt": _prompt(
                context_mode=context_mode,
                context=context,
                proposal_a=proposal_a,
                proposal_b=proposal_b,
                dimensions=dimensions,
            ),
            "output_schema": pairwise_output_schema(dimensions),
            "validation_context": {
                "dimensions": list(dimensions),
                "proposal_a_text": proposal_a_text,
                "proposal_b_text": proposal_b_text,
            },
        }
        packet["packet_sha256"] = _sha256(packet)
        packets.append(packet)
        keys.append(
            {
                "score_packet_id": packet_id,
                "pair_id": pair_id,
                "dataset_set": dataset_set,
                "dataset_name": generation_a.get("dataset_name"),
                "dataset_version": generation_a.get("dataset_version"),
                "item_id": item_id,
                "broad_domain": item.get("broad_domain"),
                "evaluated_model": model,
                "comparison": comparison,
                "context_mode": context_mode,
                "high_condition": high_condition,
                "low_condition": low_condition,
                "proposal_a_condition": generation_a.get("condition"),
                "proposal_b_condition": generation_b.get("condition"),
                "proposal_a_generation_id": generation_a.get("generation_id"),
                "proposal_b_generation_id": generation_b.get("generation_id"),
                "proposal_a_length": len(proposal_a_text),
                "proposal_b_length": len(proposal_b_text),
                "high_condition_on_a": high_on_a,
                "judge": judge,
            }
        )
    pair_ids = [normalize_space(row.get("pair_id")) for row in keys]
    packet_ids = [normalize_space(row.get("score_packet_id")) for row in packets]
    if len(set(pair_ids)) != len(pair_ids) or len(set(packet_ids)) != len(packet_ids):
        raise R5DataError("pairwise packet freeze produced duplicate pair or packet IDs")

    output_dir.mkdir(parents=True, exist_ok=True)
    packets_path = write_jsonl(
        output_dir / "pairwise_packets.prompt_safe.jsonl",
        sorted(packets, key=lambda row: row["score_packet_id"]),
    )
    key_path = write_jsonl(
        output_dir / "pairwise_condition_key.restricted.jsonl",
        sorted(keys, key=lambda row: row["score_packet_id"]),
    )
    orientation_counts = Counter(
        "high_on_a" if row["high_condition_on_a"] else "high_on_b" for row in keys
    )
    source_paths: dict[str, Path] = {
        "generations": generations_path,
        "dataset": dataset_path,
        "packets": packets_path,
        "condition_key": key_path,
        "external_authorization": authorization_path,
    }
    if literature_path:
        source_paths["literature"] = literature_path
    if item_selection_path and item_selection_manifest_path:
        source_paths["item_selection"] = item_selection_path
        source_paths["item_selection_manifest"] = item_selection_manifest_path
    manifest = artifact_manifest(
        source_paths,
        version=VERSION,
        artifact_type="rq55_pairwise_preference_packets",
        packet_type=PACKET_TYPE,
        requested_judge=judge,
        evaluated_models=list(models),
        dataset_set=dataset_set,
        item_count=len(items),
        pair_count=len(keys),
        packet_count=len(packets),
        comparison=comparison,
        context_mode=context_mode,
        dimensions=list(dimensions),
        orientation_counts=dict(sorted(orientation_counts.items())),
        opposite_orientation_across_frozen_judges=True,
        target_identity_or_doi_in_packet=False,
        evaluated_model_and_condition_blinded=True,
        condition_mapping_separate_restricted_artifact=True,
        disclosure_class="prompt_safe",
        external_authorization_recorded=True,
        complete=len(packets) == len(items) * len(models),
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def _read_compact_outputs(paths: Iterable[Path]) -> dict[str, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        rows.extend(read_jsonl(path))
    result = _index(rows, "score_packet_id", "pairwise compact outputs")
    for packet_id, row in result.items():
        if frozenset(row) not in {
            frozenset(COMPACT_OUTPUT_FIELDS),
            frozenset(COMPACT_OUTPUT_FIELDS_WITHOUT_PROVIDER_MODEL),
        }:
            raise R5DataError(f"unexpected compact output fields: {packet_id}")
        if any(
            not normalize_space(row.get(field))
            for field in (
                "requested_model",
                "actual_model",
                "provider",
                "generated_at",
            )
        ):
            raise R5DataError(f"empty compact output provenance: {packet_id}")
        if not isinstance(row.get("response"), dict) or not isinstance(
            row.get("call"), dict
        ):
            raise R5DataError(f"malformed compact output: {packet_id}")
        provider_model = normalize_space(
            row.get("provider_model") or row["call"].get("provider_model")
        )
        if not provider_model:
            raise R5DataError(f"compact output lacks provider model: {packet_id}")
        requested_model = normalize_space(row.get("requested_model"))
        provider = normalize_space(row.get("provider"))
        if provider == "openai_compatible" and (
            normalize_space(row["call"].get("canonical_model")) != requested_model
            or normalize_space(row["call"].get("provider_model")) != provider_model
            or normalize_space(row["call"].get("returned_provider_model"))
            != provider_model
        ):
            raise R5DataError(
                f"openai-compatible compact output model provenance mismatch: {packet_id}"
            )
        if provider == "transcript_runner":
            model_flag = row["call"].get("model_flag")
            if (
                not isinstance(model_flag, dict)
                or normalize_space(model_flag.get("value")) != provider_model
            ):
                raise R5DataError(
                    f"reviewer compact output model provenance mismatch: {packet_id}"
                )
        row["provider_model"] = provider_model
    return result


def _mapped_winner(side_winner: str, key: dict[str, Any]) -> str:
    if side_winner == "tie":
        return "tie"
    return normalize_space(key[f"proposal_{side_winner.lower()}_condition"]).upper()


def import_pairwise_scores(
    *,
    packets_path: Path,
    condition_key_path: Path,
    packet_manifest_path: Path,
    external_output_paths: Iterable[Path],
    output_dir: Path,
    external_error_paths: Iterable[Path] = (),
) -> dict[str, Any]:
    manifest = read_json(packet_manifest_path)
    if (
        not isinstance(manifest, dict)
        or manifest.get("version") != VERSION
        or manifest.get("complete") is not True
    ):
        raise R5DataError("invalid pairwise packet manifest")
    artifacts = manifest.get("artifacts") or {}
    for name, path in (("packets", packets_path), ("condition_key", condition_key_path)):
        record = artifacts.get(name)
        if not isinstance(record, dict) or record.get("sha256") != sha256_file(path):
            raise R5DataError(f"pairwise manifest does not hash-bind {name}")
    packets = _index(
        read_jsonl(packets_path), "score_packet_id", "pairwise packets"
    )
    keys = _index(
        read_jsonl(condition_key_path), "score_packet_id", "pairwise condition key"
    )
    if set(packets) != set(keys):
        raise R5DataError("pairwise packets and condition key do not align")
    for packet_id, packet in packets.items():
        if packet.get("packet_type") != PACKET_TYPE:
            raise R5DataError(f"unexpected pairwise packet type: {packet_id}")
        supplied_hash = normalize_space(packet.get("packet_sha256"))
        if supplied_hash != _sha256(
            {key: value for key, value in packet.items() if key != "packet_sha256"}
        ):
            raise R5DataError(f"pairwise packet hash mismatch: {packet_id}")

    output_paths = list(external_output_paths)
    error_paths = list(external_error_paths)
    if not output_paths and not error_paths:
        raise R5DataError(
            "at least one external pairwise output or technical error is required"
        )
    outputs = _read_compact_outputs(output_paths)
    technical_failures: dict[str, dict[str, Any]] = {}
    for path in error_paths:
        for row in read_jsonl(path):
            packet_id = normalize_space(row.get("score_packet_id"))
            if not packet_id or packet_id not in packets:
                raise R5DataError("pairwise technical error has an unknown packet ID")
            if packet_id in technical_failures:
                raise R5DataError(
                    f"duplicate pairwise technical error: {packet_id}"
                )
            if (
                normalize_space(row.get("requested_model"))
                != normalize_space(packets[packet_id].get("requested_model"))
                or not normalize_space(row.get("error_type"))
                or not normalize_space(row.get("error"))
            ):
                raise R5DataError(
                    f"invalid pairwise technical error provenance: {packet_id}"
                )
            technical_failures[packet_id] = row
    missing_packet_ids = set(packets) - set(outputs)
    if missing_packet_ids != set(technical_failures):
        raise R5DataError(
            "pairwise outputs and technical errors do not exactly account for packets"
        )
    if set(outputs) & set(technical_failures):
        raise R5DataError("a pairwise packet cannot be both scored and failed")
    scores: list[dict[str, Any]] = []
    score_errors: list[dict[str, Any]] = []
    providers: set[str] = set()
    for packet_id in sorted(packets):
        packet = packets[packet_id]
        key = keys[packet_id]
        requested = normalize_space(packet.get("requested_model"))
        common_fields = {
            field: key.get(field)
            for field in (
                "pair_id",
                "dataset_set",
                "dataset_name",
                "dataset_version",
                "item_id",
                "broad_domain",
                "evaluated_model",
                "comparison",
                "context_mode",
                "high_condition",
                "low_condition",
                "proposal_a_condition",
                "proposal_b_condition",
                "proposal_a_generation_id",
                "proposal_b_generation_id",
                "proposal_a_length",
                "proposal_b_length",
                "high_condition_on_a",
            )
        }
        score_id = "r5pps_" + hashlib.sha256(
            "\x1f".join((packet_id, requested, VERSION)).encode("utf-8")
        ).hexdigest()[:24]
        if packet_id in technical_failures:
            failure = technical_failures[packet_id]
            provider = normalize_space(failure.get("provider"))
            providers.add(provider)
            scores.append(
                {
                    "score_id": score_id,
                    **common_fields,
                    "judge": requested,
                    "score_status": "technical_missing",
                    "overall_winner_blind": None,
                    "overall_winner_condition": None,
                    "high_condition_preference_vote": None,
                    "dimension_winners_blind": {},
                    "dimension_winner_conditions": {},
                    "confidence": None,
                    "decisive_spans": [],
                    "rationale": "",
                    "scored_at": None,
                    "call": {
                        "provider": provider,
                        "requested_model": requested,
                        "actual_model": requested,
                        "external_scoring": True,
                        "model_proxy_judge": True,
                        "packet_sha256": packet["packet_sha256"],
                        "technical_failure": {
                            "error_type": failure.get("error_type"),
                            "error": failure.get("error"),
                            "failed_at": failure.get("failed_at"),
                        },
                    },
                }
            )
            score_errors.append(
                {
                    "score_packet_id": packet_id,
                    "pair_id": key.get("pair_id"),
                    "judge": requested,
                    "score_status": "technical_missing",
                    "provider": provider,
                    "error_type": failure.get("error_type"),
                    "error": failure.get("error"),
                    "human_override_required": True,
                }
            )
            continue
        output = outputs[packet_id]
        if (
            normalize_space(output.get("requested_model")) != requested
            or normalize_space(output.get("actual_model")) != requested
        ):
            raise R5DataError(f"pairwise judge model substitution: {packet_id}")
        response = validate_pairwise_response(packet, output["response"])
        overall_condition = _mapped_winner(response["overall_winner"], key)
        high = normalize_space(key.get("high_condition")).upper()
        low = normalize_space(key.get("low_condition")).upper()
        vote = 0 if overall_condition == "tie" else (1 if overall_condition == high else -1)
        mapped_dimensions = {
            dimension: _mapped_winner(winner, key)
            for dimension, winner in response["dimension_winners"].items()
        }
        provider = normalize_space(output.get("provider"))
        providers.add(provider)
        scores.append(
            {
                "score_id": score_id,
                **common_fields,
                "judge": requested,
                "score_status": "scored",
                "overall_winner_blind": response["overall_winner"],
                "overall_winner_condition": overall_condition,
                "high_condition_preference_vote": vote,
                "dimension_winners_blind": response["dimension_winners"],
                "dimension_winner_conditions": mapped_dimensions,
                "confidence": response["confidence"],
                "decisive_spans": response["decisive_spans"],
                "rationale": response["rationale"],
                "scored_at": now_iso(),
                "call": {
                    "provider": provider,
                    "requested_model": requested,
                    "actual_model": requested,
                    "provider_model": normalize_space(output.get("provider_model")),
                    "external_scoring": True,
                    "model_proxy_judge": True,
                    "packet_sha256": packet["packet_sha256"],
                    "external_call": output["call"],
                },
            }
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    scores_path = write_jsonl(output_dir / "pairwise_scores.jsonl", scores)
    errors_path = write_jsonl(
        output_dir / "pairwise_score_errors.jsonl", score_errors
    )
    artifact_paths = {
        "packets": packets_path,
        "condition_key": condition_key_path,
        "packet_manifest": packet_manifest_path,
        "scores": scores_path,
        "errors": errors_path,
    }
    for index, path in enumerate(output_paths):
        artifact_paths[f"external_output_{index:02d}"] = path
    for index, path in enumerate(error_paths):
        artifact_paths[f"external_error_{index:02d}"] = path
    completed_score_count = len(scores) - len(score_errors)
    result = artifact_manifest(
        artifact_paths,
        version=VERSION,
        artifact_type="rq55_pairwise_preference_scores",
        requested_judge=manifest.get("requested_judge"),
        external_providers=sorted(providers),
        pair_count=len(scores),
        expected_score_count=int(manifest.get("packet_count") or -1),
        completed_score_count=completed_score_count,
        technical_missing_count=len(score_errors),
        error_count=len(score_errors),
        exact_packet_accounting=True,
        exact_packet_coverage=not score_errors,
        human_override_required=bool(score_errors),
        model_proxy_judge=True,
        complete=len(scores) == int(manifest.get("packet_count") or -1),
    )
    write_json(output_dir / "manifest.json", result)
    return result


def select_pairwise_replication_set(
    *,
    candidates_path: Path,
    current_rows_path: Path,
    pilot_rows_path: Path,
    output_dir: Path,
    target_n: int = 60,
    seed: int = 20260731,
) -> dict[str, Any]:
    if target_n != 60:
        raise R5DataError("the frozen RQ5.5 replication design requires target_n=60")
    candidates = read_jsonl(candidates_path)
    current = read_jsonl(current_rows_path)
    pilot = read_jsonl(pilot_rows_path)
    excluded_families = {
        _family_id(row) for row in (*current, *pilot) if _family_id(row)
    }
    excluded_dois = {
        normalize_doi(row.get("doi"))
        for row in (*current, *pilot)
        if normalize_doi(row.get("doi"))
    }
    eligible: list[dict[str, Any]] = []
    seen_family: set[str] = set()
    seen_doi: set[str] = set()
    for row in candidates:
        family = _family_id(row)
        doi = normalize_doi(row.get("doi"))
        domain = normalize_space(row.get("broad_domain"))
        narrow = _narrow_family(row)
        if not family or not doi or not domain or not narrow:
            continue
        if family in excluded_families or doi in excluded_dois:
            continue
        if family in seen_family or doi in seen_doi:
            continue
        seen_family.add(family)
        seen_doi.add(doi)
        eligible.append(row)

    domain_cap = int(target_n * 0.25)
    narrow_cap = int(target_n * 0.10)
    rng = random.Random(seed)
    shuffled = list(eligible)
    rng.shuffle(shuffled)
    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in shuffled:
        by_domain[normalize_space(row.get("broad_domain"))].append(row)
    selected: list[dict[str, Any]] = []
    domain_counts: Counter[str] = Counter()
    narrow_counts: Counter[str] = Counter()
    progress = True
    while len(selected) < target_n and progress:
        progress = False
        for domain in sorted(by_domain):
            if domain_counts[domain] >= domain_cap:
                continue
            queue = by_domain[domain]
            position = next(
                (
                    index
                    for index, row in enumerate(queue)
                    if narrow_counts[_narrow_family(row)] < narrow_cap
                ),
                None,
            )
            if position is None:
                continue
            row = queue.pop(position)
            selected.append(row)
            domain_counts[domain] += 1
            narrow_counts[_narrow_family(row)] += 1
            progress = True
            if len(selected) == target_n:
                break
    if len(selected) != target_n or len(domain_counts) < 6:
        raise R5DataError(
            f"replication selection found {len(selected)}/{target_n} items "
            f"across {len(domain_counts)} domains"
        )
    selected_families = {_family_id(row) for row in selected}
    selected_dois = {normalize_doi(row.get("doi")) for row in selected}
    output_dir.mkdir(parents=True, exist_ok=True)
    selection_path = write_jsonl(
        output_dir / "replication60_candidates.jsonl", selected
    )
    manifest = artifact_manifest(
        {
            "candidates": candidates_path,
            "current_rows": current_rows_path,
            "pilot_rows": pilot_rows_path,
            "replication_candidates": selection_path,
        },
        version=REPLICATION_SELECTION_VERSION,
        seed=seed,
        target_n=target_n,
        eligible_after_exclusion=len(eligible),
        selected_n=len(selected),
        broad_domain_count=len(domain_counts),
        broad_domain_counts=dict(sorted(domain_counts.items())),
        maximum_domain_fraction=max(domain_counts.values()) / target_n,
        maximum_narrow_family_fraction=max(narrow_counts.values()) / target_n,
        excluded_family_overlap_count=len(selected_families & excluded_families),
        excluded_doi_overlap_count=len(selected_dois & excluded_dois),
        duplicate_family_count=target_n - len(selected_families),
        duplicate_doi_count=target_n - len(selected_dois),
        effect_statistics_used=False,
        confirmatory_replication_eligible=(
            len(domain_counts) >= 6
            and max(domain_counts.values()) / target_n <= 0.25
            and max(narrow_counts.values()) / target_n <= 0.10
            and not (selected_families & excluded_families)
            and not (selected_dois & excluded_dois)
        ),
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def replace_pairwise_replication_technical_failures(
    *,
    candidates_path: Path,
    current_rows_path: Path,
    pilot_rows_path: Path,
    selection_path: Path,
    selection_manifest_path: Path,
    generation_packets_path: Path,
    technical_errors_paths: list[Path],
    output_dir: Path,
    seed: int = 20260802,
) -> dict[str, Any]:
    """Effect-blind replacement of whole items with repeated provider failures."""
    if not technical_errors_paths:
        raise R5DataError("at least one technical error artifact is required")
    selection_manifest = read_json(selection_manifest_path)
    if (
        not isinstance(selection_manifest, dict)
        or selection_manifest.get("version") != REPLICATION_SELECTION_VERSION
        or selection_manifest.get("confirmatory_replication_eligible") is not True
    ):
        raise R5DataError("original replication selection manifest is invalid")
    selection_artifact = (
        selection_manifest.get("artifacts", {}).get("replication_candidates")
    )
    if (
        not isinstance(selection_artifact, dict)
        or selection_artifact.get("sha256") != sha256_file(selection_path)
    ):
        raise R5DataError("selection manifest does not hash-bind original rows")

    selected = read_jsonl(selection_path)
    if len(selected) != 60:
        raise R5DataError("technical replacement requires the frozen 60-item set")
    selected_by_id = _index(selected, "item_id", "original replication selection")
    packets = _index(
        read_jsonl(generation_packets_path),
        "generation_id",
        "generation packets",
    )
    technical_errors: list[dict[str, Any]] = []
    for path in technical_errors_paths:
        technical_errors.extend(read_jsonl(path))
    if not technical_errors:
        raise R5DataError("technical error artifacts are empty")

    error_generation_ids: set[str] = set()
    failed_models: set[str] = set()
    failed_item_ids: set[str] = set()
    for error in technical_errors:
        generation_id = normalize_space(error.get("generation_id"))
        if not generation_id or generation_id not in packets:
            raise R5DataError(
                f"technical error references unknown generation: {generation_id!r}"
            )
        detail = normalize_space(error.get("error")).lower()
        terminal_refusal = error.get("terminal_provider_refusal") is True
        repeated_empty = (
            "model returned empty content" in detail
            and int(error.get("attempts") or 0) >= 3
        )
        if not terminal_refusal and not repeated_empty:
            raise R5DataError(
                f"replacement error is not an eligible provider failure: {generation_id}"
            )
        packet = packets[generation_id]
        item_id = normalize_space(packet.get("item_id"))
        model = normalize_space(packet.get("requested_model"))
        if item_id not in selected_by_id or not model:
            raise R5DataError(
                f"technical error packet is outside the selected set: {generation_id}"
            )
        error_generation_ids.add(generation_id)
        failed_item_ids.add(item_id)
        failed_models.add(model)
    if len(failed_models) != 1:
        raise R5DataError("technical replacement must concern one evaluated model")
    if not 1 <= len(failed_item_ids) <= 6:
        raise R5DataError("technical replacement item count is outside the safety bound")

    current = read_jsonl(current_rows_path)
    pilot = read_jsonl(pilot_rows_path)
    candidates = read_jsonl(candidates_path)
    external_reference_dois = {
        normalize_doi(row.get("doi"))
        for row in (*current, *pilot)
        if normalize_doi(row.get("doi"))
    }
    excluded_families = {
        _family_id(row)
        for row in (*current, *pilot, *selected)
        if _family_id(row)
    }
    excluded_families.update(
        _family_id(row)
        for row in candidates
        if normalize_doi(row.get("doi")) in external_reference_dois
        and _family_id(row)
    )
    excluded_dois = {
        normalize_doi(row.get("doi"))
        for row in (*current, *pilot, *selected)
        if normalize_doi(row.get("doi"))
    }
    used_items = set(selected_by_id)
    replacement_pool: list[dict[str, Any]] = []
    seen_family: set[str] = set()
    seen_doi: set[str] = set()
    for row in candidates:
        item_id = normalize_space(row.get("item_id"))
        family = _family_id(row)
        doi = normalize_doi(row.get("doi"))
        domain = normalize_space(row.get("broad_domain"))
        narrow = _narrow_family(row)
        if (
            not item_id
            or not family
            or not doi
            or not domain
            or not narrow
            or item_id in used_items
            or family in excluded_families
            or doi in excluded_dois
            or family in seen_family
            or doi in seen_doi
        ):
            continue
        seen_family.add(family)
        seen_doi.add(doi)
        replacement_pool.append(row)

    retained = [
        row
        for row in selected
        if normalize_space(row.get("item_id")) not in failed_item_ids
    ]
    domain_counts = Counter(
        normalize_space(row.get("broad_domain")) for row in retained
    )
    narrow_counts = Counter(_narrow_family(row) for row in retained)
    replacements: dict[str, dict[str, Any]] = {}
    replacement_modes: dict[str, str] = {}
    for failed_item_id in sorted(failed_item_ids):
        failed_row = selected_by_id[failed_item_id]
        failed_domain = normalize_space(failed_row.get("broad_domain"))
        same_domain = [
            row
            for row in replacement_pool
            if normalize_space(row.get("broad_domain")) == failed_domain
            and narrow_counts[_narrow_family(row)] < 6
        ]
        eligible = same_domain or [
            row
            for row in replacement_pool
            if domain_counts[normalize_space(row.get("broad_domain"))] < 15
            and narrow_counts[_narrow_family(row)] < 6
        ]
        eligible.sort(
            key=lambda row: (
                0
                if normalize_space(row.get("broad_domain")) == failed_domain
                else domain_counts[
                    normalize_space(row.get("broad_domain"))
                ],
                hashlib.sha256(
                    (
                        f"{seed}:{failed_item_id}:"
                        f"{normalize_space(row.get('item_id'))}"
                    ).encode("utf-8")
                ).hexdigest(),
            )
        )
        if not eligible:
            raise R5DataError(
                f"no constraint-preserving technical replacement for {failed_item_id}"
            )
        replacement = eligible[0]
        replacements[failed_item_id] = replacement
        replacement_modes[failed_item_id] = (
            "same_domain"
            if normalize_space(replacement.get("broad_domain"))
            == failed_domain
            else "least_represented_eligible_domain"
        )
        replacement_pool.remove(replacement)
        domain_counts[normalize_space(replacement.get("broad_domain"))] += 1
        narrow_counts[_narrow_family(replacement)] += 1

    replaced_rows = [
        replacements.get(normalize_space(row.get("item_id")), row)
        for row in selected
    ]
    replacement_families = {_family_id(row) for row in replaced_rows}
    replacement_dois = {normalize_doi(row.get("doi")) for row in replaced_rows}
    external_families = {
        _family_id(row) for row in (*current, *pilot) if _family_id(row)
    }
    external_families.update(
        _family_id(row)
        for row in candidates
        if normalize_doi(row.get("doi")) in external_reference_dois
        and _family_id(row)
    )
    external_dois = {
        normalize_doi(row.get("doi"))
        for row in (*current, *pilot)
        if normalize_doi(row.get("doi"))
    }
    if (
        len(replaced_rows) != 60
        or len(replacement_families) != 60
        or len(replacement_dois) != 60
        or replacement_families & external_families
        or replacement_dois & external_dois
        or len(domain_counts) < 6
        or max(domain_counts.values()) > 15
        or max(narrow_counts.values()) > 6
    ):
        raise R5DataError("technical replacement violates replication constraints")

    output_dir.mkdir(parents=True, exist_ok=True)
    replaced_path = write_jsonl(
        output_dir / "replication60_candidates.jsonl", replaced_rows
    )
    replacement_map = {
        failed_item_id: normalize_space(row.get("item_id"))
        for failed_item_id, row in sorted(replacements.items())
    }
    artifacts = {
        "candidates": candidates_path,
        "current_rows": current_rows_path,
        "pilot_rows": pilot_rows_path,
        "original_selection": selection_path,
        "original_selection_manifest": selection_manifest_path,
        "generation_packets": generation_packets_path,
        "replication_candidates": replaced_path,
    }
    for index, path in enumerate(technical_errors_paths, start=1):
        artifacts[f"technical_errors_{index:02d}"] = path
    manifest = artifact_manifest(
        artifacts,
        version=REPLICATION_TECHNICAL_REPLACEMENT_VERSION,
        seed=seed,
        target_n=60,
        selected_n=60,
        failed_model=next(iter(failed_models)),
        failed_generation_ids=sorted(error_generation_ids),
        removed_item_ids=sorted(failed_item_ids),
        replacement_map=replacement_map,
        replacement_modes=replacement_modes,
        replacement_count=len(replacements),
        replacement_rule=(
            "same_domain_first_then_least_represented_eligible_domain"
        ),
        effect_statistics_used=False,
        broad_domain_count=len(domain_counts),
        broad_domain_counts=dict(sorted(domain_counts.items())),
        maximum_domain_fraction=max(domain_counts.values()) / 60,
        maximum_narrow_family_fraction=max(narrow_counts.values()) / 60,
        excluded_family_overlap_count=len(
            replacement_families & external_families
        ),
        excluded_doi_overlap_count=len(replacement_dois & external_dois),
        duplicate_family_count=60 - len(replacement_families),
        duplicate_doi_count=60 - len(replacement_dois),
        confirmatory_replication_eligible=True,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def freeze_pairwise_replication_dataset(
    *,
    selection_path: Path,
    selection_manifest_path: Path,
    validated_evidence_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    selection_manifest = read_json(selection_manifest_path)
    if (
        not isinstance(selection_manifest, dict)
        or selection_manifest.get("version")
        not in {
            REPLICATION_SELECTION_VERSION,
            REPLICATION_TECHNICAL_REPLACEMENT_VERSION,
        }
        or selection_manifest.get("confirmatory_replication_eligible") is not True
    ):
        raise R5DataError("replication freeze requires an eligible selection manifest")
    selection_record = (selection_manifest.get("artifacts") or {}).get(
        "replication_candidates"
    )
    if (
        not isinstance(selection_record, dict)
        or selection_record.get("sha256") != sha256_file(selection_path)
    ):
        raise R5DataError("selection manifest does not hash-bind replication rows")
    selected = _index(
        read_jsonl(selection_path), "item_id", "replication selection"
    )
    evidence = _index(
        read_jsonl(validated_evidence_path), "item_id", "validated evidence"
    )
    if not set(selected) <= set(evidence):
        raise R5DataError("validated evidence does not cover replication selection")
    dataset_version = "rq55-pairwise-replication-20260731-v1"
    public: list[dict[str, Any]] = []
    hidden: list[dict[str, Any]] = []
    provenance: list[dict[str, Any]] = []
    for item_id in sorted(selected):
        candidate = selected[item_id]
        evidence_row = evidence[item_id]
        research_question = normalize_space(
            evidence_row.get("research_question") or candidate.get("research_question")
        )
        if not research_question:
            raise R5DataError(f"replication item has no research question: {item_id}")
        target_title = normalize_space(candidate.get("title"))
        target_doi = normalize_doi(candidate.get("doi"))
        prompt_text = normalize_space(
            " ".join(
                str(evidence_row.get(field) or "")
                for field in (
                    "research_question",
                    "search_space_evidence",
                    "objective_function_evidence",
                    "data_or_simulator_evidence",
                    "incumbent_bottleneck_evidence",
                    "evidence_provenance_and_limitations",
                )
            )
        ).casefold()
        if target_doi and target_doi.casefold() in prompt_text:
            raise R5DataError(f"target DOI leaked into replication prompt: {item_id}")
        if target_title and len(target_title) >= 20 and target_title.casefold() in prompt_text:
            raise R5DataError(f"target title leaked into replication prompt: {item_id}")
        public.append(
            {
                "dataset_name": "retrospective_known_positive",
                "dataset_version": dataset_version,
                "item_id": item_id,
                "topic_id": candidate.get("topic_id"),
                "broad_domain": candidate.get("broad_domain"),
                "research_question": research_question,
                **{
                    field: evidence_row.get(field)
                    for field in (
                        "search_space_evidence",
                        "objective_function_evidence",
                        "data_or_simulator_evidence",
                        "incumbent_bottleneck_evidence",
                        "evidence_provenance_and_limitations",
                    )
                },
            }
        )
        hidden.append(
            {
                "dataset_version": dataset_version,
                "item_id": item_id,
                "target_first_public_date": candidate.get("target_first_public_date"),
                "ai_core_review_status": candidate.get("ai_core_review_status"),
                "outcome_packet": candidate.get("outcome_packet"),
                "atomic_contributions": [],
            }
        )
        provenance.append(
            {
                "dataset_version": dataset_version,
                "item_id": item_id,
                "paper_id": candidate.get("paper_id"),
                "doi": candidate.get("doi"),
                "title": candidate.get("title"),
                "target_first_public_date": candidate.get(
                    "target_first_public_date"
                ),
                "evidence_cutoff": evidence_row.get("evidence_cutoff"),
                "problem_family_id": _family_id(candidate),
                "narrow_family": _narrow_family(candidate),
                "broad_domain": candidate.get("broad_domain"),
                "sources": evidence_row.get("sources") or candidate.get("sources") or [],
            }
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    public_path = write_jsonl(output_dir / "retrospective_public_input.jsonl", public)
    hidden_path = write_jsonl(
        output_dir / "retrospective_hidden_outcomes.restricted.jsonl", hidden
    )
    provenance_path = write_jsonl(
        output_dir / "retrospective_provenance.restricted.jsonl", provenance
    )
    manifest = artifact_manifest(
        {
            "selection": selection_path,
            "selection_manifest": selection_manifest_path,
            "validated_evidence": validated_evidence_path,
            "public_input": public_path,
            "hidden_outcomes": hidden_path,
            "provenance": provenance_path,
        },
        version=REPLICATION_FREEZE_VERSION,
        dataset_version=dataset_version,
        item_count=len(public),
        conditions=["E0", "E2"],
        contribution_truth_built=False,
        e4_built=False,
        prompt_safe_public_input=True,
        target_identity_or_doi_in_public_input=False,
        hidden_outcomes_disclosure_class="restricted_target_identity",
        complete=len(public) == 60,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def _categorical_kappa(left: list[str], right: list[str]) -> float | None:
    if len(left) != len(right) or not left:
        return None
    labels = set(left) | set(right)
    observed = sum(a == b for a, b in zip(left, right)) / len(left)
    expected = sum(
        (sum(value == label for value in left) / len(left))
        * (sum(value == label for value in right) / len(right))
        for label in labels
    )
    if expected == 1:
        return 1.0 if observed == 1 else 0.0
    return (observed - expected) / (1 - expected)


def export_pairwise_human_audit(
    *,
    score_paths: Iterable[Path],
    generations_paths: Iterable[Path],
    dataset_paths: Iterable[Path],
    output_dir: Path,
    hidden_output_dir: Path | None = None,
    agreement_sample_fraction: float = 0.25,
    seed: int = 20260731,
) -> dict[str, Any]:
    if not 0 <= agreement_sample_fraction <= 1:
        raise R5DataError("agreement sample fraction must be in [0, 1]")
    score_path_list = list(score_paths)
    generation_path_list = list(generations_paths)
    dataset_path_list = list(dataset_paths)
    score_rows = [row for path in score_path_list for row in read_jsonl(path)]
    scores_by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in score_rows:
        if (
            normalize_space(row.get("context_mode")) != "evidence_aware"
            or normalize_space(row.get("comparison")) != "E2_vs_E0"
        ):
            continue
        scores_by_pair[normalize_space(row.get("pair_id"))].append(row)
    if not scores_by_pair:
        raise R5DataError("no evidence-aware E2/E0 pairwise scores found")
    generation_rows = [
        row for path in generation_path_list for row in read_jsonl(path)
    ]
    generations = _index(generation_rows, "generation_id", "human-audit generations")
    item_rows = [row for path in dataset_path_list for row in read_jsonl(path)]
    items = _index(item_rows, "item_id", "human-audit datasets")

    disagreements: list[str] = []
    technical_missing: list[str] = []
    agreement_strata: dict[tuple[str, ...], list[str]] = defaultdict(list)
    replication_judge_left: list[str] = []
    replication_judge_right: list[str] = []
    replication_pair_ids: list[str] = []
    for pair_id, rows in sorted(scores_by_pair.items()):
        if len(rows) != 2 or {
            normalize_space(row.get("judge")) for row in rows
        } != set(PAIRWISE_JUDGES):
            raise R5DataError(f"pair does not have both frozen judges: {pair_id}")
        missing_rows = [
            row
            for row in rows
            if normalize_space(row.get("score_status")) == "technical_missing"
        ]
        scored_rows = [row for row in rows if row not in missing_rows]
        if missing_rows:
            if len(missing_rows) != 1 or len(scored_rows) != 1:
                raise R5DataError(
                    f"pair has unsupported technical-missing pattern: {pair_id}"
                )
            technical_missing.append(pair_id)
            continue
        winners = {
            normalize_space(row.get("overall_winner_condition")) for row in rows
        }
        ordered_rows = sorted(rows, key=lambda value: normalize_space(value.get("judge")))
        if normalize_space(rows[0].get("dataset_set")) == "replication60":
            replication_pair_ids.append(pair_id)
            replication_judge_left.append(
                normalize_space(ordered_rows[0].get("overall_winner_condition"))
            )
            replication_judge_right.append(
                normalize_space(ordered_rows[1].get("overall_winner_condition"))
            )
        if len(winners) > 1:
            disagreements.append(pair_id)
        else:
            row = rows[0]
            agreement_strata[
                (
                    normalize_space(row.get("dataset_set")),
                    normalize_space(row.get("evaluated_model")),
                    normalize_space(row.get("broad_domain")),
                    next(iter(winners)),
                )
            ].append(pair_id)
    sampled_agreements: list[str] = []
    rng = random.Random(seed)
    for stratum in sorted(agreement_strata):
        members = sorted(agreement_strata[stratum])
        rng.shuffle(members)
        take = int(round(len(members) * agreement_sample_fraction))
        if agreement_sample_fraction > 0 and members:
            take = max(1, take)
        sampled_agreements.extend(members[:take])
    replication_judge_kappa = _categorical_kappa(
        replication_judge_left, replication_judge_right
    )
    full_replication_review_required = bool(
        replication_judge_kappa is not None and replication_judge_kappa < 0.40
    )
    full_replication_ids = (
        set(replication_pair_ids) if full_replication_review_required else set()
    )
    selected_ids = sorted(
        set(disagreements)
        | set(sampled_agreements)
        | full_replication_ids
        | set(technical_missing)
    )

    packets: list[dict[str, Any]] = []
    keys: list[dict[str, Any]] = []
    for pair_id in selected_ids:
        rows = scores_by_pair[pair_id]
        reference = rows[0]
        item_id = normalize_space(reference.get("item_id"))
        high_generation = generations[
            next(
                normalize_space(row.get("proposal_a_generation_id"))
                if normalize_space(row.get("proposal_a_condition")) == "E2"
                else normalize_space(row.get("proposal_b_generation_id"))
                for row in rows
            )
        ]
        low_generation = generations[
            next(
                normalize_space(row.get("proposal_a_generation_id"))
                if normalize_space(row.get("proposal_a_condition")) == "E0"
                else normalize_space(row.get("proposal_b_generation_id"))
                for row in rows
            )
        ]
        high_on_a = int(
            hashlib.sha256(
                f"{pair_id}\x1f{seed}\x1fhuman".encode("utf-8")
            ).hexdigest(),
            16,
        ) % 2 == 0
        generation_a, generation_b = (
            (high_generation, low_generation)
            if high_on_a
            else (low_generation, high_generation)
        )
        proposal_a = _proposal_payload(generation_a)
        proposal_b = _proposal_payload(generation_b)
        dimensions = COMMON_DIMENSIONS + EVIDENCE_DIMENSIONS
        review_id = "r5phr_" + hashlib.sha256(
            f"{pair_id}\x1f{seed}".encode("utf-8")
        ).hexdigest()[:24]
        packets.append(
            {
                "review_id": review_id,
                "context": _evidence_context(items[item_id], None),
                "proposal_a": proposal_a,
                "proposal_b": proposal_b,
                "dimensions": list(dimensions),
                "review": {
                    "overall_winner": None,
                    "dimension_winners": {
                        dimension: None for dimension in dimensions
                    },
                    "confidence": None,
                    "decisive_spans": [],
                    "rationale": "",
                },
            }
        )
        keys.append(
            {
                "review_id": review_id,
                "pair_id": pair_id,
                "dataset_set": reference.get("dataset_set"),
                "item_id": item_id,
                "evaluated_model": reference.get("evaluated_model"),
                "broad_domain": reference.get("broad_domain"),
                "proposal_a_condition": generation_a.get("condition"),
                "proposal_b_condition": generation_b.get("condition"),
                "selection_reason": (
                    "judge_technical_missing"
                    if pair_id in technical_missing
                    else (
                        "judge_disagreement"
                        if pair_id in disagreements
                        else (
                            "stratified_judge_agreement_sample"
                            if pair_id in sampled_agreements
                            else "full_replication_low_judge_kappa"
                        )
                    )
                ),
                "proxy_winners": [
                    normalize_space(row.get("overall_winner_condition"))
                    for row in sorted(rows, key=lambda value: value["judge"])
                    if normalize_space(row.get("score_status"))
                    != "technical_missing"
                ],
                "technical_missing_judges": [
                    normalize_space(row.get("judge"))
                    for row in rows
                    if normalize_space(row.get("score_status"))
                    == "technical_missing"
                ],
            }
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    packet_path = write_jsonl(
        output_dir / "RQ55_pairwise_human_review_TO_COMPLETE.jsonl", packets
    )
    hidden_output_dir = hidden_output_dir or output_dir
    hidden_output_dir.mkdir(parents=True, exist_ok=True)
    key_path = write_jsonl(
        hidden_output_dir / "RQ55_pairwise_human_review_key.restricted.jsonl",
        keys,
    )
    instructions_path = output_dir / "ANNOTATION_INSTRUCTIONS.md"
    instructions_path.write_text(
        "# RQ5.5 Pairwise Proposal Review\n\n"
        "For each row, compare Proposal A and Proposal B only against the anonymous "
        "scientific context. Fill every field in `review`: choose `A`, `B`, or `tie` "
        "overall and for every dimension; set confidence from 0 to 1; copy 1-3 exact "
        "decisive spans from the proposals; and give a short rationale. Do not identify "
        "the source paper, model, or experimental condition. Prefer `tie` when there is "
        "no meaningful difference.\n",
        encoding="utf-8",
    )
    manifest = artifact_manifest(
        {
            "review_packet": packet_path,
            "hidden_key": key_path,
            "instructions": instructions_path,
            **{
                f"score_source_{index:02d}": path
                for index, path in enumerate(score_path_list)
            },
        },
        version=HUMAN_AUDIT_VERSION,
        disagreement_count=len(disagreements),
        technical_missing_count=len(technical_missing),
        agreement_population_count=sum(map(len, agreement_strata.values())),
        agreement_sample_count=len(set(sampled_agreements)),
        review_count=len(packets),
        agreement_sample_fraction=agreement_sample_fraction,
        replication_judge_kappa=replication_judge_kappa,
        full_replication_review_required=full_replication_review_required,
        full_replication_review_threshold=0.40,
        seed=seed,
        reviewer_count=1,
        reviewer_qualification_required=True,
        evaluated_model_condition_and_item_id_blinded=True,
        reviewer_and_hidden_key_separated=(
            hidden_output_dir.resolve() != output_dir.resolve()
        ),
        complete=True,
    )
    manifest_dir = (
        hidden_output_dir
        if hidden_output_dir.resolve() != output_dir.resolve()
        else output_dir
    )
    write_json(manifest_dir / "manifest.json", manifest)
    return manifest


def _validate_human_review(
    packet: dict[str, Any], completed: dict[str, Any]
) -> dict[str, Any]:
    if normalize_space(completed.get("review_id")) != normalize_space(
        packet.get("review_id")
    ):
        raise R5DataError("human review ID was modified")
    review = completed.get("review")
    if not isinstance(review, dict):
        raise R5DataError("human review payload is missing")
    review = dict(review)
    proposal_text = {
        "A": normalize_space(_canonical_json(packet.get("proposal_a"))),
        "B": normalize_space(_canonical_json(packet.get("proposal_b"))),
    }
    raw_spans = review.get("decisive_spans")
    if isinstance(raw_spans, list):
        normalized_spans: list[Any] = []
        for raw in raw_spans:
            if isinstance(raw, dict):
                normalized_spans.append(raw)
                continue
            span = normalize_space(raw)
            matching_sides = [
                side for side, text in proposal_text.items() if span and span in text
            ]
            if len(matching_sides) != 1:
                raise R5DataError(
                    "human decisive span must map verbatim to exactly one proposal"
                )
            normalized_spans.append(
                {"proposal": matching_sides[0], "span": span}
            )
        review["decisive_spans"] = normalized_spans
    validation_packet = {
        "validation_context": {
            "dimensions": packet.get("dimensions"),
            "proposal_a_text": proposal_text["A"],
            "proposal_b_text": proposal_text["B"],
        }
    }
    return validate_pairwise_response(validation_packet, review)


def import_pairwise_human_audit(
    *,
    completed_review_path: Path,
    source_packet_path: Path,
    hidden_key_path: Path,
    output_dir: Path,
    reviewer_qualification: str,
    minimum_kappa: float = 0.60,
    maximum_agreement_overturn_rate: float = 0.20,
) -> dict[str, Any]:
    qualification = normalize_space(reviewer_qualification)
    if not qualification:
        raise R5DataError("human reviewer qualification is required")
    source = _index(
        read_jsonl(source_packet_path), "review_id", "source human-review packet"
    )
    completed = _index(
        read_jsonl(completed_review_path), "review_id", "completed human review"
    )
    keys = _index(read_jsonl(hidden_key_path), "review_id", "human-review key")
    if set(source) != set(completed) or set(source) != set(keys):
        raise R5DataError("human review coverage does not match the source packet")
    rows: list[dict[str, Any]] = []
    agreement_proxy: list[str] = []
    agreement_human: list[str] = []
    agreement_overturns = 0
    agreement_count = 0
    for review_id in sorted(source):
        validated = _validate_human_review(source[review_id], completed[review_id])
        key = keys[review_id]
        condition = _mapped_winner(validated["overall_winner"], key)
        proxy_winners = [normalize_space(value) for value in key["proxy_winners"]]
        if (
            normalize_space(key.get("selection_reason"))
            != "judge_technical_missing"
            and len(set(proxy_winners)) == 1
        ):
            agreement_count += 1
            agreement_proxy.append(proxy_winners[0])
            agreement_human.append(condition)
            agreement_overturns += int(condition != proxy_winners[0])
        rows.append(
            {
                "review_id": review_id,
                "pair_id": key.get("pair_id"),
                "dataset_set": key.get("dataset_set"),
                "item_id": key.get("item_id"),
                "evaluated_model": key.get("evaluated_model"),
                "broad_domain": key.get("broad_domain"),
                "selection_reason": key.get("selection_reason"),
                "proposal_a_condition": key.get("proposal_a_condition"),
                "proposal_b_condition": key.get("proposal_b_condition"),
                "overall_winner_blind": validated["overall_winner"],
                "overall_winner_condition": condition,
                "e2_preference_vote": (
                    0 if condition == "tie" else (1 if condition == "E2" else -1)
                ),
                "dimension_winners_blind": validated["dimension_winners"],
                "dimension_winner_conditions": {
                    dimension: _mapped_winner(winner, key)
                    for dimension, winner in validated["dimension_winners"].items()
                },
                "confidence": validated["confidence"],
                "decisive_spans": validated["decisive_spans"],
                "rationale": validated["rationale"],
                "review_provenance": "independent_domain_human",
                "reviewer_qualification": qualification,
                "reviewed_at": now_iso(),
            }
        )
    kappa = _categorical_kappa(agreement_proxy, agreement_human)
    overturn_rate = (
        agreement_overturns / agreement_count if agreement_count else None
    )
    validity_passed = bool(
        kappa is not None
        and kappa >= minimum_kappa
        and overturn_rate is not None
        and overturn_rate <= maximum_agreement_overturn_rate
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    reviews_path = write_jsonl(output_dir / "human_pairwise_reviews.jsonl", rows)
    summary = {
        "review_count": len(rows),
        "agreement_sample_count": agreement_count,
        "human_proxy_kappa_on_agreement_sample": kappa,
        "agreement_overturn_count": agreement_overturns,
        "agreement_overturn_rate": overturn_rate,
        "minimum_kappa": minimum_kappa,
        "maximum_agreement_overturn_rate": maximum_agreement_overturn_rate,
        "human_validity_gate_passed": validity_passed,
        "claim_language": (
            "human_validated_pairwise_preference"
            if validity_passed
            else "model_proxy_pairwise_preference_only"
        ),
    }
    summary_path = write_json(output_dir / "human_validation_summary.json", summary)
    manifest = artifact_manifest(
        {
            "completed_review": completed_review_path,
            "source_packet": source_packet_path,
            "hidden_key": hidden_key_path,
            "human_reviews": reviews_path,
            "summary": summary_path,
        },
        version=HUMAN_AUDIT_VERSION,
        reviewer_count=1,
        reviewer_qualification=qualification,
        complete=len(rows) == len(source),
        **summary,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest
