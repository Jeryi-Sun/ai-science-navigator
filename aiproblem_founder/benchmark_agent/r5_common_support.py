"""Effect-blind common-support freeze for RQ5.5 technical provider exclusions."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from .r5_e4_literature import validate_formal_e4_manifest
from .r5_freeze import validate_retrospective_freeze_manifest
from .r5_io import (
    R5DataError,
    artifact_manifest,
    read_json,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from .r5_schema import normalize_space


COMMON_SUPPORT_VERSION = "r5-rq55-effect-blind-common-support-v1"
ANALYSIS_SELECTION_VERSION = "r5-retrospective-effect-blind-analysis-selection-v1"
TECHNICAL_REPLACEMENT_VERSION = (
    "r5-rq55-pairwise-replication-technical-replacement-v1"
)
TECHNICAL_EXCLUSION_MODEL = "M03"
TECHNICAL_EXCLUSION_CONDITIONS = {"E0", "E2", "E4"}
FORBIDDEN_PREANALYSIS_FILENAMES = {
    "judge_scores.jsonl",
    "contamination_strata.jsonl",
    "per_proposal_metrics.jsonl",
    "paired_deltas.jsonl",
    "results_tables.md",
    "human_overrides.jsonl",
}


def freeze_common_support_external_score_outputs(
    *,
    common_packets_path: Path,
    source_outputs_path: Path,
    source_errors_path: Path,
    requested_model: str,
    output_dir: Path,
) -> dict[str, Any]:
    """Freeze complete external scores after an effect-blind item exclusion."""
    requested_model = normalize_space(requested_model)
    packets = _index(
        read_jsonl(common_packets_path), "score_packet_id", "common score packets"
    )
    outputs = _index(
        read_jsonl(source_outputs_path), "score_packet_id", "source score outputs"
    )
    errors = _index(
        read_jsonl(source_errors_path), "score_packet_id", "source score errors"
    )
    if set(packets) & set(errors):
        raise R5DataError(
            "common-support score packets include a terminal provider error"
        )
    filtered = [outputs[packet_id] for packet_id in sorted(packets) if packet_id in outputs]
    if len(filtered) != len(packets):
        missing = sorted(set(packets) - set(outputs))
        raise R5DataError(
            f"common-support score output coverage is incomplete: {missing[:5]}"
        )
    for row in filtered:
        if (
            normalize_space(row.get("requested_model")) != requested_model
            or normalize_space(row.get("actual_model")) != requested_model
        ):
            raise R5DataError("common-support score output lacks exact-model provenance")
        if (row.get("call") or {}).get("validation_feedback_applied") is True:
            raise R5DataError(
                "common-support score output used validation-feedback prompt modification"
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = write_jsonl(output_dir / "outputs.jsonl", filtered)
    error_path = write_jsonl(output_dir / "errors.jsonl", [])
    manifest = artifact_manifest(
        {
            "common_packets": common_packets_path,
            "source_outputs": source_outputs_path,
            "source_errors": source_errors_path,
            "outputs": output_path,
            "errors": error_path,
        },
        version="r5-common-support-external-score-run-v1",
        provider="usage_verified_runner",
        requested_model=requested_model,
        packet_count=len(packets),
        completed_shard_count=len(filtered),
        failed_shard_count=0,
        prompt_modified_on_retry=False,
        common_support_filtered=True,
        excluded_source_error_count=len(errors),
        complete=True,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def freeze_common_support_generation_run(
    *,
    generations_path: Path,
    item_selection_path: Path,
    item_selection_manifest_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Freeze one model's generation run on the effect-blind common support."""
    selected_items = load_common_support_item_ids(
        manifest_path=item_selection_manifest_path,
        selected_items_path=item_selection_path,
    )
    source_manifest_path = generations_path.parent / "manifest.json"
    source_manifest = read_json(source_manifest_path)
    _require_artifact_sha(
        source_manifest,
        "generations",
        generations_path,
        source="source generation manifest",
    )
    if source_manifest.get("complete") is not True:
        raise R5DataError("source generation manifest is incomplete")
    rows = read_jsonl(generations_path)
    filtered = [
        row
        for row in rows
        if normalize_space(row.get("item_id")) in selected_items
    ]
    models = {normalize_space(row.get("model")) for row in filtered}
    cells = {
        (
            normalize_space(row.get("item_id")),
            normalize_space(row.get("condition")).upper(),
        )
        for row in filtered
    }
    expected_cells = {
        (item_id, condition)
        for item_id in selected_items
        for condition in TECHNICAL_EXCLUSION_CONDITIONS
    }
    if len(models) != 1 or "" in models or cells != expected_cells:
        raise R5DataError(
            "source generation run lacks exact common-support item-condition coverage"
        )
    if len(filtered) != len(expected_cells):
        raise R5DataError("source generation run has duplicate common-support cells")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = write_jsonl(
        output_dir / "generations.jsonl",
        sorted(
            filtered,
            key=lambda row: (
                normalize_space(row.get("item_id")),
                normalize_space(row.get("condition")).upper(),
            ),
        ),
    )
    error_path = write_jsonl(output_dir / "generation_errors.jsonl", [])
    manifest = artifact_manifest(
        {
            "source_generation_manifest": source_manifest_path,
            "source_generations": generations_path,
            "item_selection": item_selection_path,
            "item_selection_manifest": item_selection_manifest_path,
            "generations": output_path,
            "errors": error_path,
        },
        version="r5-common-support-generation-run-v1",
        model=next(iter(models)),
        item_count=len(selected_items),
        completed_count=len(filtered),
        error_count=0,
        common_support_filtered=True,
        complete=True,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def finalize_provider_policy_refusal_partial(
    *,
    packets_path: Path,
    partial_outputs_path: Path,
    technical_errors_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Hash-bind one exact-model, all-condition reviewer policy refusal."""
    packets = _index(read_jsonl(packets_path), "generation_id", "generation packets")
    outputs = _index(
        read_jsonl(partial_outputs_path), "generation_id", "partial outputs"
    )
    errors = _index(
        read_jsonl(technical_errors_path), "generation_id", "technical errors"
    )
    if set(outputs) & set(errors):
        raise R5DataError("partial outputs and technical errors overlap")
    if set(outputs) | set(errors) != set(packets):
        raise R5DataError("partial outputs and technical errors do not cover all packets")
    refused_packets = [packets[generation_id] for generation_id in sorted(errors)]
    refused_items = {normalize_space(row.get("item_id")) for row in refused_packets}
    refused_conditions = {
        normalize_space(row.get("condition")).upper() for row in refused_packets
    }
    if len(refused_items) != 1 or refused_conditions != TECHNICAL_EXCLUSION_CONDITIONS:
        raise R5DataError(
            "technical exclusion must be one item refused in all E0/E2/E4 conditions"
        )
    for generation_id, row in errors.items():
        if (
            row.get("error_type") != "TerminalProviderRefusal"
            or row.get("terminal_provider_refusal") is not True
            or int(row.get("attempts") or -1) != 1
        ):
            raise R5DataError(
                f"technical error is not an audited terminal provider refusal: "
                f"{generation_id}"
            )
    for row in packets.values():
        if normalize_space(row.get("requested_model")) != TECHNICAL_EXCLUSION_MODEL:
            raise R5DataError("technical-exclusion packets use an unexpected model")

    manifest = artifact_manifest(
        {
            "outputs": partial_outputs_path,
            "technical_refusals": technical_errors_path,
            "source_packets": packets_path,
        },
        version="r5-provider-policy-refusal-partial-v1",
        complete=False,
        canonical_import_eligible=False,
        prompt_modified=False,
        completed_count=len(outputs),
        technical_refusal_count=len(errors),
        excluded_item_id=next(iter(refused_items)),
        excluded_conditions=sorted(refused_conditions),
        exclusion_reason="provider_policy_refusal_on_one_item_all_conditions",
    )
    write_json(output_path, manifest)
    return manifest


def derive_final_common_support_selection(
    *,
    final_selection_path: Path,
    final_selection_manifest_path: Path,
    common_support_path: Path,
    common_support_manifest_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Derive the final effect-blind selection after a technical provider refusal."""
    final_ids = load_common_support_item_ids(
        manifest_path=final_selection_manifest_path,
        selected_items_path=final_selection_path,
    )
    common_ids = load_common_support_item_ids(
        manifest_path=common_support_manifest_path,
        selected_items_path=common_support_path,
    )
    if not common_ids < final_ids or len(final_ids - common_ids) != 1:
        raise R5DataError(
            "final common support must remove exactly one technical-refusal item"
        )
    source_rows = _index(
        read_jsonl(final_selection_path), "item_id", "final selection rows"
    )
    selected_rows = [source_rows[item_id] for item_id in sorted(common_ids)]
    if len(selected_rows) < 60:
        raise R5DataError("technical common support leaves fewer than 60 final items")

    domain_counts = Counter(
        normalize_space(row.get("broad_domain")) for row in selected_rows
    )
    narrow_counts = Counter(
        normalize_space(row.get("narrow_family")) for row in selected_rows
    )
    if "" in domain_counts or "" in narrow_counts or len(domain_counts) < 6:
        raise R5DataError("derived final selection lacks valid domain/family coverage")
    maximum_domain_fraction = max(domain_counts.values()) / len(selected_rows)
    maximum_narrow_family_fraction = max(narrow_counts.values()) / len(selected_rows)
    if maximum_domain_fraction > 0.25 or maximum_narrow_family_fraction > 0.10:
        raise R5DataError("derived final selection violates frozen diversity quotas")

    source_manifest = read_json(final_selection_manifest_path)
    excluded_item_id = next(iter(final_ids - common_ids))
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_path = write_jsonl(
        output_dir / "fresh_final_candidates.jsonl", selected_rows
    )
    exclusions_path = write_jsonl(
        output_dir / "technical_exclusions.jsonl",
        [
            {
                "item_id": excluded_item_id,
                "exclusion_reason": "provider_policy_refusal_all_conditions",
                "effect_direction_inspected": False,
                "prompt_modified": False,
            }
        ],
    )
    manifest = artifact_manifest(
        {
            "source_final_selection": final_selection_path,
            "source_final_selection_manifest": final_selection_manifest_path,
            "common_support": common_support_path,
            "common_support_manifest": common_support_manifest_path,
            "fresh_final_candidates": selected_path,
            "technical_exclusions": exclusions_path,
        },
        version=ANALYSIS_SELECTION_VERSION,
        selected_n=len(selected_rows),
        minimum_n=60,
        broad_domain_count=len(domain_counts),
        maximum_domain_fraction=maximum_domain_fraction,
        maximum_narrow_family_fraction=maximum_narrow_family_fraction,
        pilot_family_overlap_count=int(
            source_manifest.get("pilot_family_overlap_count", -1)
        ),
        pilot_doi_overlap_count=int(
            source_manifest.get("pilot_doi_overlap_count", -1)
        ),
        duplicate_family_count=int(source_manifest.get("duplicate_family_count", -1)),
        duplicate_doi_count=int(source_manifest.get("duplicate_doi_count", -1)),
        effect_direction_used=False,
        technical_exclusion_count=1,
        technical_exclusion_item_id=excluded_item_id,
        fresh_selection_eligible=True,
        confirmatory_fresh_set_eligible=False,
        human_review_verified=False,
        model_proxy_only=True,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def _index(rows: list[dict[str, Any]], field: str, source: str) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = normalize_space(row.get(field))
        if not key or key in indexed:
            raise R5DataError(f"{source}: missing or duplicate {field}: {key!r}")
        indexed[key] = row
    return indexed


def _require_artifact_sha(
    manifest: dict[str, Any], name: str, path: Path, *, source: str
) -> None:
    record = (manifest.get("artifacts") or {}).get(name)
    if not isinstance(record, dict) or record.get("sha256") != sha256_file(path):
        raise R5DataError(f"{source} does not hash-bind {name}")


def load_common_support_item_ids(
    *,
    manifest_path: Path,
    selected_items_path: Path,
) -> set[str]:
    """Validate and load a frozen RQ5.5 common-support item set."""
    manifest = read_json(manifest_path)
    if not isinstance(manifest, dict):
        raise R5DataError("RQ5.5 common-support manifest is missing or invalid")
    version = manifest.get("version")
    if version == COMMON_SUPPORT_VERSION:
        if (
            manifest.get("complete") is not True
            or manifest.get("effect_blind_preanalysis") is not True
        ):
            raise R5DataError("RQ5.5 common-support manifest is missing or invalid")
        artifact_name = "selected_items"
        selected_count = int(manifest.get("selected_item_count") or -1)
        minimum_count = int(manifest.get("minimum_common_items") or 0)
    elif version == ANALYSIS_SELECTION_VERSION:
        if (
            manifest.get("effect_direction_used") is not False
            or manifest.get("fresh_selection_eligible") is not True
            or int(manifest.get("pilot_family_overlap_count", -1)) != 0
            or int(manifest.get("pilot_doi_overlap_count", -1)) != 0
            or int(manifest.get("duplicate_family_count", -1)) != 0
            or int(manifest.get("duplicate_doi_count", -1)) != 0
            or float(manifest.get("maximum_domain_fraction") or 1.0) > 0.25
            or float(manifest.get("maximum_narrow_family_fraction") or 1.0) > 0.10
        ):
            raise R5DataError("RQ5.5 analysis selection is not a valid effect-blind common set")
        artifact_name = "fresh_final_candidates"
        selected_count = int(manifest.get("selected_n") or -1)
        minimum_count = int(manifest.get("minimum_n") or 0)
    elif version == TECHNICAL_REPLACEMENT_VERSION:
        selected_count = int(manifest.get("selected_n") or -1)
        target_count = int(manifest.get("target_n") or -1)
        if (
            manifest.get("effect_statistics_used") is not False
            or manifest.get("confirmatory_replication_eligible") is not True
            or selected_count != target_count
            or target_count != 60
            or int(manifest.get("excluded_family_overlap_count", -1)) != 0
            or int(manifest.get("excluded_doi_overlap_count", -1)) != 0
            or int(manifest.get("duplicate_family_count", -1)) != 0
            or int(manifest.get("duplicate_doi_count", -1)) != 0
            or float(manifest.get("maximum_domain_fraction") or 1.0) > 0.25
            or float(manifest.get("maximum_narrow_family_fraction") or 1.0)
            > 0.10
        ):
            raise R5DataError(
                "RQ5.5 technical replacement is not a valid effect-blind "
                "common set"
            )
        artifact_name = "replication_candidates"
        minimum_count = target_count
    else:
        raise R5DataError("RQ5.5 common-support manifest is missing or invalid")
    _require_artifact_sha(
        manifest, artifact_name, selected_items_path, source="common-support manifest"
    )
    selected = _index(read_jsonl(selected_items_path), "item_id", "common-support items")
    if len(selected) != selected_count:
        raise R5DataError("common-support selected-item count does not match its manifest")
    if len(selected) < minimum_count:
        raise R5DataError("common-support item count is below the frozen minimum")
    return set(selected)


def freeze_effect_blind_common_support(
    *,
    dataset_path: Path,
    hidden_outcomes_path: Path,
    provenance_path: Path,
    literature_path: Path,
    packets_path: Path,
    partial_outputs_path: Path,
    technical_errors_path: Path,
    partial_manifest_path: Path,
    pilot_root: Path,
    output_dir: Path,
    expected_items: int = 26,
    minimum_common_items: int = 20,
) -> dict[str, Any]:
    """Freeze a common item set before any RQ5.5 outcome scoring is inspected."""
    if expected_items <= 0 or minimum_common_items <= 0:
        raise R5DataError("common-support item thresholds must be positive")
    if minimum_common_items > expected_items:
        raise R5DataError("minimum common support cannot exceed expected pilot items")

    freeze_manifest_path = dataset_path.parent / "manifest.json"
    e4_manifest_path = literature_path.parent / "manifest.json"
    validate_retrospective_freeze_manifest(
        manifest_path=freeze_manifest_path,
        public_input_path=dataset_path,
        hidden_outcomes_path=hidden_outcomes_path,
        provenance_path=provenance_path,
    )
    validate_formal_e4_manifest(
        manifest_path=e4_manifest_path,
        literature_path=literature_path,
        freeze_manifest_path=freeze_manifest_path,
    )

    dataset = _index(read_jsonl(dataset_path), "item_id", "public dataset")
    hidden = _index(read_jsonl(hidden_outcomes_path), "item_id", "hidden outcomes")
    provenance = _index(read_jsonl(provenance_path), "item_id", "provenance")
    literature = _index(read_jsonl(literature_path), "item_id", "E4 literature")
    if len(dataset) != expected_items:
        raise R5DataError(
            f"common-support source count mismatch: {len(dataset)} != {expected_items}"
        )
    if set(hidden) != set(dataset) or set(provenance) != set(dataset):
        raise R5DataError("hidden/provenance coverage must match the public dataset")
    if not set(literature).issubset(dataset):
        raise R5DataError("E4 literature contains an unknown item")

    packets = _index(read_jsonl(packets_path), "generation_id", "generation packets")
    expected_packet_count = expected_items * len(TECHNICAL_EXCLUSION_CONDITIONS)
    if len(packets) != expected_packet_count:
        raise R5DataError(
            f"technical-exclusion packet count mismatch: {len(packets)} != "
            f"{expected_packet_count}"
        )
    for row in packets.values():
        if normalize_space(row.get("requested_model")) != TECHNICAL_EXCLUSION_MODEL:
            raise R5DataError("technical-exclusion packets use an unexpected model")
        if normalize_space(row.get("condition")).upper() not in TECHNICAL_EXCLUSION_CONDITIONS:
            raise R5DataError("technical-exclusion packets use an unexpected condition")

    outputs = _index(read_jsonl(partial_outputs_path), "generation_id", "partial outputs")
    errors = _index(read_jsonl(technical_errors_path), "generation_id", "technical errors")
    if set(outputs) & set(errors):
        raise R5DataError("partial outputs and technical errors overlap")
    if set(outputs) | set(errors) != set(packets):
        raise R5DataError("partial outputs and technical errors do not cover all packets")

    refused_packets = [packets[generation_id] for generation_id in sorted(errors)]
    refused_items = {normalize_space(row.get("item_id")) for row in refused_packets}
    refused_conditions = {
        normalize_space(row.get("condition")).upper() for row in refused_packets
    }
    if len(refused_items) != 1 or refused_conditions != TECHNICAL_EXCLUSION_CONDITIONS:
        raise R5DataError(
            "technical exclusion must be one item refused in all E0/E2/E4 conditions"
        )
    excluded_item_id = next(iter(refused_items))
    if excluded_item_id not in dataset:
        raise R5DataError("technical exclusion references an unknown dataset item")

    partial_manifest = read_json(partial_manifest_path)
    if (
        partial_manifest.get("version") != "r5-provider-policy-refusal-partial-v1"
        or partial_manifest.get("complete") is not False
        or partial_manifest.get("canonical_import_eligible") is not False
        or partial_manifest.get("prompt_modified") is not False
        or int(partial_manifest.get("completed_count") or -1) != len(outputs)
        or int(partial_manifest.get("technical_refusal_count") or -1) != len(errors)
        or partial_manifest.get("exclusion_reason")
        != "provider_policy_refusal_on_one_item_all_conditions"
    ):
        raise R5DataError("partial reviewer refusal manifest violates the frozen contract")
    _require_artifact_sha(
        partial_manifest, "outputs", partial_outputs_path, source="partial reviewer manifest"
    )
    _require_artifact_sha(
        partial_manifest,
        "technical_refusals",
        technical_errors_path,
        source="partial reviewer manifest",
    )
    _require_artifact_sha(
        partial_manifest, "source_packets", packets_path, source="partial reviewer manifest"
    )

    forbidden = sorted(
        str(path)
        for path in pilot_root.rglob("*")
        if path.is_file()
        and path.name in FORBIDDEN_PREANALYSIS_FILENAMES
        and path.stat().st_size > 0
    )
    for summary_path in pilot_root.rglob("summary.json"):
        if summary_path.is_file() and summary_path.stat().st_size > 0:
            forbidden.append(str(summary_path))
    if forbidden:
        raise R5DataError(
            "effect-blind common support must be frozen before scoring/analysis: "
            + ", ".join(sorted(set(forbidden))[:5])
        )

    selected_item_ids = sorted(set(dataset) - {excluded_item_id})
    if len(selected_item_ids) < minimum_common_items:
        raise R5DataError("technical exclusion leaves too few pilot items")
    selected_rows = [
        {
            "item_id": item_id,
            "included": True,
            "selection_reason": "effect_blind_common_support",
        }
        for item_id in selected_item_ids
    ]
    exclusion_rows = [
        {
            "item_id": excluded_item_id,
            "included": False,
            "excluded_model": TECHNICAL_EXCLUSION_MODEL,
            "excluded_conditions": sorted(TECHNICAL_EXCLUSION_CONDITIONS),
            "generation_ids": sorted(errors),
            "exclusion_reason": "provider_policy_refusal_all_conditions",
            "effect_direction_inspected": False,
            "prompt_modified": False,
        }
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    selected_path = write_jsonl(output_dir / "selected_items.jsonl", selected_rows)
    exclusions_path = write_jsonl(
        output_dir / "technical_exclusions.jsonl", exclusion_rows
    )
    manifest = artifact_manifest(
        {
            "dataset": dataset_path,
            "hidden_outcomes": hidden_outcomes_path,
            "provenance": provenance_path,
            "literature": literature_path,
            "freeze_manifest": freeze_manifest_path,
            "e4_manifest": e4_manifest_path,
            "source_packets": packets_path,
            "partial_outputs": partial_outputs_path,
            "technical_errors": technical_errors_path,
            "partial_manifest": partial_manifest_path,
            "selected_items": selected_path,
            "technical_exclusions": exclusions_path,
        },
        version=COMMON_SUPPORT_VERSION,
        complete=True,
        effect_blind_preanalysis=True,
        effect_direction_inspected=False,
        prompt_modified=False,
        source_item_count=len(dataset),
        selected_item_count=len(selected_item_ids),
        excluded_item_count=1,
        excluded_item_id=excluded_item_id,
        excluded_model=TECHNICAL_EXCLUSION_MODEL,
        excluded_conditions=sorted(TECHNICAL_EXCLUSION_CONDITIONS),
        minimum_common_items=minimum_common_items,
        scoring_or_analysis_artifacts_present=False,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest
