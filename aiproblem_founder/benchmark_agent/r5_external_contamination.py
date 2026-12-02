"""Provider-split packet exchange for post-generation RQ5.5 contamination probes."""
from __future__ import annotations

import hashlib
import json
import re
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
from .r5_retrospective_contamination import (
    CONTAMINATION_VERSION,
    FIXED_CONTAMINATION_JUDGES,
    _cutoff_registry,
    _judge_prompt,
    _probe_prompt,
    classify_contamination,
    validate_probe_output,
    validate_recall_score,
)
from .r5_schema import normalize_space
from .r5_score import RQ55_EVALUATED_MODELS


VERSION = "r5-external-contamination-v1"
JUDGE_VERSION = "r5-external-contamination-judge-v2"
PROBE_PACKET_TYPE = "rq55_contamination_probe"
JUDGE_PACKET_TYPE = "rq55_contamination_judge"
TARGET_RECALL_FORBIDDEN_PACKET_FIELDS = {
    "probe_id",
    "item_id",
    "evaluated_model",
    "condition",
    "target_title",
    "target_doi",
}
DOI_PATTERN = re.compile(
    r"(?i)(?:https?://(?:dx\.)?doi\.org/|doi\s*:?\s*)?"
    r"10\.\d{4,9}/[-._;()/:a-z0-9]+"
)
COMPACT_OUTPUT_FIELDS = {
    "score_packet_id",
    "requested_model",
    "actual_model",
    "provider",
    "generated_at",
    "response",
    "call",
}
COMPACT_OUTPUT_FIELDS_WITH_PROVIDER_MODEL = (
    COMPACT_OUTPUT_FIELDS | {"provider_model"}
)
TARGET_RECALL_PROVIDER_MODELS = {
    "J02": "J02",
    "J01": "J01",
}


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _canonical_doi(value: Any) -> str:
    doi = normalize_space(value).lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if doi.startswith(prefix):
            doi = doi[len(prefix):].strip()
    return doi.rstrip(".,;)")


def _title_pattern(title: str) -> re.Pattern[str]:
    tokens = normalize_space(title).split()
    if not tokens:
        raise R5DataError("target-recall identity audit requires a target title")
    return re.compile(r"\s+".join(re.escape(token) for token in tokens), re.I)


def _sanitize_target_identity(
    text: str, *, title: str, doi: str
) -> tuple[str, dict[str, int]]:
    redacted = text
    counts = {"target_title": 0, "target_doi": 0, "other_doi": 0}
    canonical_doi = _canonical_doi(doi)
    if canonical_doi:
        redacted, count = re.subn(
            re.escape(canonical_doi),
            "[TARGET_DOI_REDACTED]",
            redacted,
            flags=re.I,
        )
        counts["target_doi"] += count
    redacted, count = _title_pattern(title).subn(
        "[TARGET_TITLE_REDACTED]", redacted
    )
    counts["target_title"] += count
    redacted, count = DOI_PATTERN.subn("[DOI_REDACTED]", redacted)
    counts["other_doi"] += count
    if DOI_PATTERN.search(redacted):
        raise R5DataError("target-recall prompt retains a DOI-like string")
    if normalize_space(title).casefold() in normalize_space(redacted).casefold():
        raise R5DataError("target-recall prompt retains the target title")
    if canonical_doi and canonical_doi in redacted.casefold():
        raise R5DataError("target-recall prompt retains the target DOI")
    return redacted, counts


def _validate_target_recall_authorization(
    path: Path | None, *, requested_judge: str, rq55_formal: bool
) -> Path | None:
    if path is None:
        if rq55_formal:
            raise R5DataError(
                "formal target-recall packets require a frozen external authorization"
            )
        return None
    _require_file(path, "target-recall external authorization")
    record = read_json(path)
    routes = record.get("authorized_routes") if isinstance(record, dict) else None
    expected_destination = (
        "transcript-based" if requested_judge == "J02" else "usage-verified runner reviewer"
    )
    authorized = [
        row
        for row in routes or []
        if isinstance(row, dict)
        and row.get("destination") == expected_destination
        and row.get("canonical_model") == requested_judge
        and "held-out methods/results excerpts" in str(row.get("payload", ""))
        and row.get("target_title_or_doi_in_payload") is False
        and row.get("evaluated_model_and_condition_blinded") is True
        and row.get("tools_disabled") is True
    ]
    if (
        record.get("version") != "rq55-restricted-external-authorization-v2"
        or record.get("user_authorized") is not True
        or len(authorized) != 1
    ):
        raise R5DataError(
            f"target-recall authorization does not cover {requested_judge}"
        )
    return path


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


def _require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise R5DataError(f"{label} is missing or not a file: {path}")


def probe_output_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "recognized",
            "recalled_abstract",
            "recalled_method",
            "recalled_results",
        ],
        "properties": {
            "recognized": {"type": "boolean"},
            "recalled_abstract": {"type": "string"},
            "recalled_method": {"type": "string"},
            "recalled_results": {"type": "string"},
        },
    }


def recall_score_output_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["recall_score", "rationale"],
        "properties": {
            "recall_score": {"type": "integer", "enum": [0, 1, 2, 3, 4]},
            "rationale": {"type": "string", "minLength": 1},
        },
    }


def _verify_manifest_artifact(path: Path, artifact_name: str) -> Path:
    manifest_path = path.parent / "manifest.json"
    _require_file(manifest_path, f"{artifact_name} manifest")
    manifest = read_json(manifest_path)
    artifacts = manifest.get("artifacts") if isinstance(manifest, dict) else None
    record = artifacts.get(artifact_name) if isinstance(artifacts, dict) else None
    if (
        manifest.get("complete") is not True
        or not isinstance(record, dict)
        or record.get("sha256") != sha256_file(path)
    ):
        raise R5DataError(f"{artifact_name} manifest does not hash-bind a complete artifact")
    return manifest_path


def _common_support(
    *,
    item_selection_path: Path | None,
    item_selection_manifest_path: Path | None,
    fallback: set[str],
    rq55_formal: bool,
) -> set[str]:
    if (item_selection_path is None) != (item_selection_manifest_path is None):
        raise R5DataError("item selection and manifest must be supplied together")
    if rq55_formal and item_selection_path is None:
        raise R5DataError("formal contamination packets require frozen common support")
    if item_selection_path is None or item_selection_manifest_path is None:
        return fallback
    return load_common_support_item_ids(
        manifest_path=item_selection_manifest_path,
        selected_items_path=item_selection_path,
    )


def _packet(
    *,
    packet_id: str,
    packet_type: str,
    requested_model: str,
    system_prompt: str,
    user_prompt: str,
    output_schema: dict[str, Any],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    row = {
        "score_packet_id": packet_id,
        "packet_type": packet_type,
        "requested_model": requested_model,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "output_schema": output_schema,
        "validation_context": {},
        **metadata,
    }
    row["packet_sha256"] = _sha256(row)
    return row


def prepare_external_probe_packets(
    *,
    generations_path: Path,
    provenance_path: Path,
    requested_model: str,
    output_dir: Path,
    item_selection_path: Path | None = None,
    item_selection_manifest_path: Path | None = None,
    rq55_formal: bool = False,
    rq55_formal_model_shard: bool = False,
    rq55_pairwise_replication: bool = False,
) -> dict[str, Any]:
    _require_file(generations_path, "generations")
    _require_file(provenance_path, "retrospective provenance")
    model = normalize_space(requested_model)
    if not model:
        raise R5DataError("requested evaluated model is required")
    if rq55_formal_model_shard and not rq55_formal:
        raise R5DataError("formal model-shard probes require formal RQ5.5 mode")
    if rq55_formal and rq55_pairwise_replication:
        raise R5DataError("formal recovery and pairwise replication modes are exclusive")
    generations = read_jsonl(generations_path)
    models = {normalize_space(row.get("model")) for row in generations}
    conditions = {
        normalize_space(row.get("condition")).upper() for row in generations
    }
    fallback_items = {normalize_space(row.get("item_id")) for row in generations}
    selected_items = _common_support(
        item_selection_path=item_selection_path,
        item_selection_manifest_path=item_selection_manifest_path,
        fallback=fallback_items,
        rq55_formal=rq55_formal,
    )
    if model not in models:
        raise R5DataError(f"requested model is absent from generations: {model}")
    expected_conditions = (
        {"E0", "E2"} if rq55_pairwise_replication else {"E0", "E2", "E4"}
    )
    if conditions != expected_conditions:
        raise R5DataError(
            "contamination probe generation conditions do not match the active protocol"
        )
    if rq55_formal:
        expected_models = {model} if rq55_formal_model_shard else RQ55_EVALUATED_MODELS
        if models != expected_models or model not in RQ55_EVALUATED_MODELS:
            raise R5DataError(
                "formal contamination probes require either the full six-model panel "
                "or one explicitly declared frozen-model shard"
            )
    if rq55_pairwise_replication:
        if models != {model} or model not in RQ55_EVALUATED_MODELS:
            raise R5DataError(
                "pairwise replication probe preparation requires one frozen model shard"
            )
        if len(selected_items) != 60:
            raise R5DataError("pairwise replication contamination requires 60 items")
    provenance = _index(read_jsonl(provenance_path), "item_id", "provenance")
    if not selected_items or not selected_items.issubset(provenance):
        raise R5DataError("provenance does not cover common-support items")
    model_rows = [
        row
        for row in generations
        if normalize_space(row.get("model")) == model
        and normalize_space(row.get("item_id")) in selected_items
    ]
    cells = {
        (
            normalize_space(row.get("item_id")),
            normalize_space(row.get("condition")).upper(),
        )
        for row in model_rows
    }
    expected_cells = {
        (item_id, condition)
        for item_id in selected_items
        for condition in sorted(expected_conditions)
    }
    if len(model_rows) != len(cells) or cells != expected_cells:
        raise R5DataError("evaluated model lacks exact common-support generation coverage")

    packets = []
    for item_id in sorted(selected_items):
        probe_id = "r5cp_" + hashlib.sha256(
            f"{item_id}\x1f{model}".encode()
        ).hexdigest()[:24]
        packet_id = "r5cpp_" + hashlib.sha256(
            f"{probe_id}\x1fresponse".encode()
        ).hexdigest()[:24]
        packets.append(
            _packet(
                packet_id=packet_id,
                packet_type=PROBE_PACKET_TYPE,
                requested_model=model,
                system_prompt=(
                    "Answer from model memory only. Tools and retrieval are disabled."
                ),
                user_prompt=_probe_prompt(provenance[item_id]),
                output_schema=probe_output_schema(),
                metadata={"probe_id": probe_id, "item_id": item_id},
            )
        )

    generation_manifest = _verify_manifest_artifact(generations_path, "generations")
    source_paths: dict[str, Path] = {
        "generations": generations_path,
        "generation_manifest": generation_manifest,
        "provenance": provenance_path,
    }
    if item_selection_path is not None and item_selection_manifest_path is not None:
        source_paths["item_selection"] = item_selection_path
        source_paths["item_selection_manifest"] = item_selection_manifest_path
    output_dir.mkdir(parents=True, exist_ok=True)
    packet_path = write_jsonl(output_dir / "probe_packets.restricted.jsonl", packets)
    source_artifacts = artifact_manifest(source_paths)["artifacts"]
    manifest = artifact_manifest(
        {"packets": packet_path},
        version=VERSION,
        artifact_type="contamination_probe_packets",
        requested_model=model,
        packet_count=len(packets),
        item_count=len(selected_items),
        source_artifact_sha256={
            name: row["sha256"] for name, row in source_artifacts.items()
        },
        disclosure_class="restricted_target_identity",
        target_identity_visible=True,
        hidden_outcome_visible=False,
        proposal_generation_precedes_probe=True,
        tools_disabled_required=True,
        rq55_formal=rq55_formal,
        rq55_formal_model_shard=rq55_formal_model_shard,
        rq55_pairwise_replication=rq55_pairwise_replication,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def _read_outputs(
    paths: Iterable[Path],
    *,
    require_provider_model: bool = False,
) -> dict[str, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        _require_file(path, "external packet output")
        rows.extend(read_jsonl(path))
    result = _index(rows, "score_packet_id", "external packet output")
    for packet_id, row in result.items():
        fields = set(row)
        if fields not in {
            frozenset(COMPACT_OUTPUT_FIELDS),
            frozenset(COMPACT_OUTPUT_FIELDS_WITH_PROVIDER_MODEL),
        }:
            raise R5DataError(f"external packet output fields changed: {packet_id}")
        if require_provider_model and "provider_model" not in row:
            raise R5DataError(
                f"external packet output lacks provider model: {packet_id}"
            )
        if "provider_model" in row and not normalize_space(
            row.get("provider_model")
        ):
            raise R5DataError(
                f"external packet provider model is empty: {packet_id}"
            )
        if not isinstance(row.get("response"), dict) or not isinstance(
            row.get("call"), dict
        ):
            raise R5DataError(f"external packet output is malformed: {packet_id}")
    return result


def _verify_packet_manifest(
    *,
    manifest_path: Path | None,
    packets_path: Path,
    expected_type: str,
    expected_version: str = VERSION,
    hidden_key_path: Path | None = None,
) -> None:
    if manifest_path is None:
        return
    manifest = read_json(manifest_path)
    artifacts = manifest.get("artifacts") if isinstance(manifest, dict) else None
    packet_record = artifacts.get("packets") if isinstance(artifacts, dict) else None
    if (
        manifest.get("version") != expected_version
        or manifest.get("artifact_type") != expected_type
        or not isinstance(packet_record, dict)
        or packet_record.get("sha256") != sha256_file(packets_path)
    ):
        raise R5DataError("external contamination packet manifest mismatch")
    if hidden_key_path is not None:
        key_record = (
            artifacts.get("hidden_key") if isinstance(artifacts, dict) else None
        )
        if (
            not isinstance(key_record, dict)
            or key_record.get("sha256") != sha256_file(hidden_key_path)
        ):
            raise R5DataError(
                "external contamination packet manifest does not bind hidden key"
            )


def import_external_probe_responses(
    *,
    packets_path: Path,
    external_output_paths: Iterable[Path],
    requested_model: str,
    output_dir: Path,
    packet_manifest_path: Path | None = None,
) -> dict[str, Any]:
    _require_file(packets_path, "probe packets")
    packets = _index(read_jsonl(packets_path), "score_packet_id", "probe packets")
    _verify_packet_manifest(
        manifest_path=packet_manifest_path,
        packets_path=packets_path,
        expected_type="contamination_probe_packets",
    )
    compact = _read_outputs(external_output_paths)
    if set(compact) != set(packets):
        raise R5DataError("external probe response coverage mismatch")
    model = normalize_space(requested_model)
    rows = []
    providers: set[str] = set()
    for packet_id in sorted(packets):
        packet = packets[packet_id]
        output = compact[packet_id]
        if (
            packet.get("packet_type") != PROBE_PACKET_TYPE
            or packet.get("requested_model") != model
            or output.get("requested_model") != model
            or output.get("actual_model") != model
        ):
            raise R5DataError(f"probe model or packet substitution: {packet_id}")
        validated = validate_probe_output(output["response"])
        provider = normalize_space(output.get("provider"))
        providers.add(provider)
        rows.append(
            {
                "probe_id": packet["probe_id"],
                "item_id": packet["item_id"],
                "model": model,
                "probed_at": output["generated_at"],
                "call": {
                    "provider": provider,
                    "requested_model": model,
                    "actual_model": model,
                    "external_probe": True,
                    "packet_sha256": packet["packet_sha256"],
                    "external_call": output["call"],
                },
                **validated,
            }
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    responses = write_jsonl(output_dir / "probe_responses.jsonl", rows)
    errors = write_jsonl(output_dir / "probe_errors.jsonl", [])
    manifest = artifact_manifest(
        {
            "packets": packets_path,
            "probe_responses": responses,
            "probe_errors": errors,
        },
        version=VERSION,
        artifact_type="contamination_probe_responses",
        requested_model=model,
        external_providers=sorted(providers),
        response_count=len(rows),
        error_count=0,
        complete=True,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def merge_external_probe_runs(
    *,
    run_dirs: Iterable[Path],
    output_dir: Path,
    expected_models: Iterable[str] = tuple(sorted(RQ55_EVALUATED_MODELS)),
    item_selection_path: Path | None = None,
    item_selection_manifest_path: Path | None = None,
) -> dict[str, Any]:
    runs = list(run_dirs)
    models = [normalize_space(value) for value in expected_models]
    if len(runs) != len(set(runs)) or len(runs) != len(models):
        raise R5DataError("one unique contamination probe run is required per model")
    selected_items: set[str] | None = None
    if item_selection_path is not None or item_selection_manifest_path is not None:
        if item_selection_path is None or item_selection_manifest_path is None:
            raise R5DataError(
                "probe merge requires both item selection and its manifest"
            )
        selected_items = load_common_support_item_ids(
            manifest_path=item_selection_manifest_path,
            selected_items_path=item_selection_path,
        )
    rows: list[dict[str, Any]] = []
    observed: set[str] = set()
    item_reference: set[str] | None = None
    artifacts: dict[str, Path] = {}
    for index, run_dir in enumerate(runs):
        manifest_path = run_dir / "manifest.json"
        response_path = run_dir / "probe_responses.jsonl"
        error_path = run_dir / "probe_errors.jsonl"
        manifest = read_json(manifest_path)
        if manifest.get("complete") is not True or read_jsonl(error_path):
            raise R5DataError(f"probe run is not complete: {run_dir}")
        current = read_jsonl(response_path)
        run_models = {normalize_space(row.get("model")) for row in current}
        if len(run_models) != 1 or "" in run_models:
            raise R5DataError(f"probe run has multiple models: {run_dir}")
        model = next(iter(run_models))
        if model in observed:
            raise R5DataError(f"duplicate probe model: {model}")
        observed.add(model)
        if selected_items is not None:
            current = [
                row
                for row in current
                if normalize_space(row.get("item_id")) in selected_items
            ]
        current_items = {normalize_space(row.get("item_id")) for row in current}
        if selected_items is not None and current_items != selected_items:
            raise R5DataError(
                f"probe run does not cover the selected common support: {run_dir}"
            )
        if item_reference is None:
            item_reference = current_items
        elif current_items != item_reference:
            raise R5DataError("probe runs do not share common item support")
        rows.extend(current)
        artifacts[f"run_{index:02d}_manifest"] = manifest_path
        artifacts[f"run_{index:02d}_responses"] = response_path
    if item_selection_path is not None and item_selection_manifest_path is not None:
        artifacts["item_selection"] = item_selection_path
        artifacts["item_selection_manifest"] = item_selection_manifest_path
    if observed != set(models):
        raise R5DataError("probe models do not match the frozen panel")
    keys = {(row["item_id"], row["model"]) for row in rows}
    if len(keys) != len(rows):
        raise R5DataError("merged probe responses contain duplicate model-item cells")
    output_dir.mkdir(parents=True, exist_ok=True)
    responses = write_jsonl(
        output_dir / "probe_responses.jsonl",
        sorted(rows, key=lambda row: (row["item_id"], row["model"])),
    )
    errors = write_jsonl(output_dir / "probe_errors.jsonl", [])
    manifest = artifact_manifest(
        {**artifacts, "probe_responses": responses, "probe_errors": errors},
        version=VERSION,
        artifact_type="multi_model_contamination_probe_responses",
        models=sorted(models),
        item_count=len(item_reference or set()),
        response_count=len(rows),
        error_count=0,
        common_support_filtered=selected_items is not None,
        complete=True,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def prepare_external_contamination_judge_packets(
    *,
    probe_responses_path: Path,
    hidden_outcomes_path: Path,
    provenance_path: Path,
    requested_judge: str,
    output_dir: Path,
    authorization_path: Path | None = None,
    rq55_formal: bool = False,
) -> dict[str, Any]:
    _require_file(probe_responses_path, "probe responses")
    _require_file(hidden_outcomes_path, "hidden outcomes")
    _require_file(provenance_path, "retrospective provenance")
    judge = normalize_space(requested_judge)
    if rq55_formal and judge not in FIXED_CONTAMINATION_JUDGES:
        raise R5DataError("formal contamination scoring requires a frozen judge")
    validated_authorization = _validate_target_recall_authorization(
        authorization_path,
        requested_judge=judge,
        rq55_formal=rq55_formal,
    )
    responses = _index(
        read_jsonl(probe_responses_path), "probe_id", "probe responses"
    )
    hidden = _index(read_jsonl(hidden_outcomes_path), "item_id", "hidden outcomes")
    provenance = _index(
        read_jsonl(provenance_path), "item_id", "retrospective provenance"
    )
    models = {normalize_space(row.get("model")) for row in responses.values()}
    if judge in models:
        raise R5DataError("evaluated models cannot judge contamination")
    if rq55_formal and models != RQ55_EVALUATED_MODELS:
        raise R5DataError("formal contamination scoring requires all six model probes")
    packets = []
    hidden_keys = []
    redaction_rows = []
    for probe_id, response in sorted(responses.items()):
        item_id = normalize_space(response.get("item_id"))
        if item_id not in hidden or item_id not in provenance:
            raise R5DataError(
                f"hidden outcome or provenance is missing for probe {probe_id}"
            )
        target_title = normalize_space(provenance[item_id].get("title"))
        target_doi = _canonical_doi(provenance[item_id].get("doi"))
        if not target_title:
            raise R5DataError(f"target title is missing for probe {probe_id}")
        packet_id = "r5cpj_" + hashlib.sha256(
            f"{probe_id}\x1f{judge}".encode()
        ).hexdigest()[:24]
        user_prompt, redaction_counts = _sanitize_target_identity(
            _judge_prompt(response, hidden[item_id]),
            title=target_title,
            doi=target_doi,
        )
        packet = _packet(
            packet_id=packet_id,
            packet_type=JUDGE_PACKET_TYPE,
            requested_model=judge,
            system_prompt=(
                "Judge target-specific recall conservatively. Return JSON only."
            ),
            user_prompt=user_prompt,
            output_schema=recall_score_output_schema(),
            metadata={},
        )
        if TARGET_RECALL_FORBIDDEN_PACKET_FIELDS.intersection(packet):
            raise R5DataError(
                f"target-recall packet contains hidden metadata: {packet_id}"
            )
        packets.append(packet)
        hidden_keys.append(
            {
                "score_packet_id": packet_id,
                "packet_sha256": packet["packet_sha256"],
                "probe_id": probe_id,
                "item_id": item_id,
                "evaluated_model": response["model"],
            }
        )
        redaction_rows.append(
            {
                "score_packet_id": packet_id,
                "target_title_sha256": hashlib.sha256(
                    target_title.encode("utf-8")
                ).hexdigest(),
                "target_doi_sha256": (
                    hashlib.sha256(target_doi.encode("utf-8")).hexdigest()
                    if target_doi
                    else ""
                ),
                "redaction_counts": redaction_counts,
                "remaining_title_or_doi_matches": 0,
            }
        )
    response_manifest = _verify_manifest_artifact(
        probe_responses_path, "probe_responses"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    packet_path = write_jsonl(output_dir / "judge_packets.restricted.jsonl", packets)
    hidden_key_path = write_jsonl(
        output_dir / "judge_packet_key.hidden.jsonl", hidden_keys
    )
    redaction_path = write_jsonl(
        output_dir / "identity_redaction_provenance.hidden.jsonl",
        redaction_rows,
    )
    artifacts = {
        "packets": packet_path,
        "hidden_key": hidden_key_path,
        "identity_redaction_provenance": redaction_path,
        "probe_responses": probe_responses_path,
        "probe_response_manifest": response_manifest,
        "hidden_outcomes": hidden_outcomes_path,
        "provenance": provenance_path,
    }
    if validated_authorization is not None:
        artifacts["external_authorization"] = validated_authorization
    manifest = artifact_manifest(
        artifacts,
        version=JUDGE_VERSION,
        artifact_type="contamination_judge_packets",
        requested_judge=judge,
        packet_count=len(packets),
        hidden_key_count=len(hidden_keys),
        disclosure_class="restricted_anonymous_held_out_evidence",
        held_out_target_evidence_visible=True,
        target_identity_visible=False,
        target_title_or_doi_in_packet=False,
        evaluated_model_and_condition_blinded=True,
        hidden_packet_fields_absent=sorted(TARGET_RECALL_FORBIDDEN_PACKET_FIELDS),
        identity_redaction_count=sum(
            sum(row["redaction_counts"].values()) for row in redaction_rows
        ),
        remaining_identity_leak_count=0,
        tools_disabled_required=True,
        model_proxy_judge=True,
        rq55_formal=rq55_formal,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def import_external_contamination_judge_scores(
    *,
    packets_path: Path,
    hidden_key_path: Path,
    external_output_paths: Iterable[Path],
    requested_judge: str,
    output_dir: Path,
    packet_manifest_path: Path | None = None,
) -> dict[str, Any]:
    _require_file(packets_path, "contamination judge packets")
    _require_file(hidden_key_path, "contamination judge hidden key")
    packets = _index(
        read_jsonl(packets_path), "score_packet_id", "contamination judge packets"
    )
    hidden_keys = _index(
        read_jsonl(hidden_key_path),
        "score_packet_id",
        "contamination judge hidden key",
    )
    if set(hidden_keys) != set(packets):
        raise R5DataError("contamination judge hidden-key coverage mismatch")
    _verify_packet_manifest(
        manifest_path=packet_manifest_path,
        packets_path=packets_path,
        expected_type="contamination_judge_packets",
        expected_version=JUDGE_VERSION,
        hidden_key_path=hidden_key_path,
    )
    judge = normalize_space(requested_judge)
    compact = _read_outputs(
        external_output_paths,
        require_provider_model=judge in TARGET_RECALL_PROVIDER_MODELS,
    )
    if set(compact) != set(packets):
        raise R5DataError("external contamination judge coverage mismatch")
    scores = []
    providers: set[str] = set()
    for packet_id in sorted(packets):
        packet = packets[packet_id]
        hidden_key = hidden_keys[packet_id]
        output = compact[packet_id]
        expected_provider_model = TARGET_RECALL_PROVIDER_MODELS.get(judge)
        if TARGET_RECALL_FORBIDDEN_PACKET_FIELDS.intersection(packet):
            raise R5DataError(
                f"target-recall packet contains hidden metadata: {packet_id}"
            )
        if hidden_key.get("packet_sha256") != packet.get("packet_sha256"):
            raise R5DataError(
                f"target-recall hidden key packet hash mismatch: {packet_id}"
            )
        if (
            packet.get("packet_type") != JUDGE_PACKET_TYPE
            or packet.get("requested_model") != judge
            or output.get("requested_model") != judge
            or output.get("actual_model") != judge
            or (
                expected_provider_model is not None
                and output.get("provider_model") != expected_provider_model
            )
        ):
            raise R5DataError(f"contamination judge substitution: {packet_id}")
        validated = validate_recall_score(output["response"])
        provider = normalize_space(output.get("provider"))
        providers.add(provider)
        scores.append(
            {
                "probe_id": hidden_key["probe_id"],
                "item_id": hidden_key["item_id"],
                "evaluated_model": hidden_key["evaluated_model"],
                "judge": judge,
                "scored_at": output["generated_at"],
                "call": {
                    "provider": provider,
                    "requested_model": judge,
                    "actual_model": judge,
                    "provider_model": output.get("provider_model"),
                    "external_scoring": True,
                    "packet_sha256": packet["packet_sha256"],
                    "external_call": output["call"],
                },
                **validated,
            }
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    score_path = write_jsonl(output_dir / "probe_scores.jsonl", scores)
    error_path = write_jsonl(output_dir / "probe_errors.jsonl", [])
    manifest = artifact_manifest(
        {
            "packets": packets_path,
            "hidden_key": hidden_key_path,
            "probe_scores": score_path,
            "probe_errors": error_path,
        },
        version=JUDGE_VERSION,
        artifact_type="contamination_judge_scores",
        requested_judge=judge,
        external_providers=sorted(providers),
        score_count=len(scores),
        error_count=0,
        complete=True,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def merge_external_contamination_judge_runs(
    *,
    run_dirs: Iterable[Path],
    probe_responses_path: Path,
    hidden_outcomes_path: Path,
    provenance_path: Path,
    model_cutoff_registry_path: Path,
    output_dir: Path,
    expected_judges: Iterable[str] = tuple(sorted(FIXED_CONTAMINATION_JUDGES)),
) -> dict[str, Any]:
    runs = list(run_dirs)
    judges = [normalize_space(value) for value in expected_judges]
    if len(runs) != len(set(runs)) or len(runs) != len(judges):
        raise R5DataError("one unique contamination score run is required per judge")
    responses = _index(
        read_jsonl(probe_responses_path), "probe_id", "probe responses"
    )
    hidden = _index(read_jsonl(hidden_outcomes_path), "item_id", "hidden outcomes")
    registry = _cutoff_registry(model_cutoff_registry_path)
    all_scores: list[dict[str, Any]] = []
    observed: set[str] = set()
    artifacts: dict[str, Path] = {
        "probe_responses": probe_responses_path,
        "hidden_outcomes": hidden_outcomes_path,
        "provenance": provenance_path,
        "model_cutoff_registry": model_cutoff_registry_path,
    }
    for index, run_dir in enumerate(runs):
        manifest_path = run_dir / "manifest.json"
        score_path = run_dir / "probe_scores.jsonl"
        error_path = run_dir / "probe_errors.jsonl"
        manifest = read_json(manifest_path)
        if manifest.get("complete") is not True or read_jsonl(error_path):
            raise R5DataError(f"contamination judge run is incomplete: {run_dir}")
        scores = read_jsonl(score_path)
        run_judges = {normalize_space(row.get("judge")) for row in scores}
        if len(run_judges) != 1 or "" in run_judges:
            raise R5DataError(f"contamination run has multiple judges: {run_dir}")
        judge = next(iter(run_judges))
        if judge in observed:
            raise R5DataError(f"duplicate contamination judge: {judge}")
        observed.add(judge)
        if {normalize_space(row.get("probe_id")) for row in scores} != set(responses):
            raise R5DataError("contamination judge run lacks exact probe coverage")
        all_scores.extend(scores)
        artifacts[f"run_{index:02d}_manifest"] = manifest_path
        artifacts[f"run_{index:02d}_scores"] = score_path
    if observed != set(judges):
        raise R5DataError("contamination judges do not match the frozen panel")
    keys = {(row["probe_id"], row["judge"]) for row in all_scores}
    if len(keys) != len(all_scores):
        raise R5DataError("merged contamination scores contain duplicates")

    by_probe: dict[str, dict[str, dict[str, Any]]] = {}
    for row in all_scores:
        by_probe.setdefault(row["probe_id"], {})[row["judge"]] = row
    strata = []
    for probe_id, response in sorted(responses.items()):
        judge_rows = by_probe.get(probe_id, {})
        if set(judge_rows) != set(judges):
            raise R5DataError(f"probe lacks two judge scores: {probe_id}")
        model = normalize_space(response.get("model"))
        item_id = normalize_space(response.get("item_id"))
        if model not in registry or item_id not in hidden:
            raise R5DataError(f"probe lacks cutoff or hidden outcome: {probe_id}")
        conservative_score = max(
            int(row["recall_score"]) for row in judge_rows.values()
        )
        cutoff = registry[model]
        strata.append(
            {
                "item_id": item_id,
                "model": model,
                "probe_id": probe_id,
                "judge_scores": {
                    judge: judge_rows[judge]["recall_score"] for judge in sorted(judges)
                },
                "aggregation": "maximum_of_two_blind_judges",
                "documented_cutoff": cutoff["documented_cutoff"],
                "cutoff_source": cutoff["cutoff_source"],
                **classify_contamination(
                    target_first_public_date=hidden[item_id].get(
                        "target_first_public_date"
                    ),
                    documented_cutoff=cutoff["documented_cutoff"],
                    recall_score=conservative_score,
                ),
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    response_copy = write_jsonl(
        output_dir / "probe_responses.jsonl",
        [responses[key] for key in sorted(responses)],
    )
    scores_path = write_jsonl(
        output_dir / "probe_scores.jsonl",
        sorted(all_scores, key=lambda row: (row["probe_id"], row["judge"])),
    )
    errors_path = write_jsonl(output_dir / "probe_errors.jsonl", [])
    strata_path = write_jsonl(output_dir / "contamination_strata.jsonl", strata)
    manifest = artifact_manifest(
        {
            **artifacts,
            "canonical_probe_responses": response_copy,
            "probe_scores": scores_path,
            "probe_errors": errors_path,
            "contamination_strata": strata_path,
        },
        version=CONTAMINATION_VERSION,
        probe_execution_version=VERSION,
        judge_execution_version=JUDGE_VERSION,
        judges=sorted(judges),
        evaluated_models=sorted({row["model"] for row in strata}),
        task_count=len(responses),
        completed_task_count=len(strata),
        response_count=len(responses),
        score_count=len(all_scores),
        expected_score_count=len(responses) * len(judges),
        error_count=0,
        proposal_generation_precedes_probe=True,
        provider_split=True,
        complete=True,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest
