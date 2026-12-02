"""Schemas, normalizers, and leakage boundaries for the redesigned R5."""
from __future__ import annotations

import hashlib
import re
import unicodedata
from datetime import date, datetime
from typing import Any

from .r5_io import R5DataError


READINESS_CLASSES = {"A", "B", "C", "D"}
READINESS_TARGETS = {"method_ready", "infrastructure_first", "insufficient_evidence"}
BOTTLENECKS = {
    "data",
    "simulator_or_verifier",
    "data_or_simulator",
    "objective_or_benchmark",
    "search_space",
    "incumbent_bottleneck",
    "validation_path",
    "evidence_quality",
    "none",
}
CONDITIONS = {"E0", "E1", "E2", "E3", "E4"}
METHOD_DISCLOSURE_RISKS = {"none", "low", "medium", "high"}

JOIN_FIELDS = {"item_id", "dataset_version"}
PUBLIC_INPUT_FIELDS = {
    *JOIN_FIELDS,
    "dataset_name",
    "broad_domain",
    "topic_id",
    "problem_description",
    "research_question",
    "search_space_evidence",
    "objective_function_evidence",
    "data_or_simulator_evidence",
    "incumbent_bottleneck_evidence",
    "evidence_provenance_and_limitations",
}
HIDDEN_LABEL_FIELDS = {
    *JOIN_FIELDS,
    "human_readiness_class",
    "readiness_target",
    "primary_bottleneck",
    "secondary_bottlenecks",
    "evidence_sufficient_for_label",
    "annotation_confidence",
    "question_discloses_target_method",
    "disclosed_method_phrase",
    "method_disclosure_risk",
    "agent3_overall_class",
    "agent3_scores",
    "solved_level",
    "solved_confidence",
    "scientific_problem_solvedness_level",
    "ai_solvedness_level",
    "enabling_condition_statuses",
    "label_provenance",
}
PROVENANCE_FIELDS = {
    *JOIN_FIELDS,
    "source_run_ids",
    "source_cluster_ids",
    "problem_family_id",
    "references",
    "search_trace",
    "retrieval_cutoff",
    "freeze_time",
    "sampling_probability",
    "sample_roles",
    "prevalence_inclusion_probability",
    "balanced_candidate_conditional_probability",
    "nominal_within_human_class_selection_fraction",
    "exclusion_history",
}


def normalize_space(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def normalize_text(value: Any) -> str:
    text = unicodedata.normalize("NFKC", normalize_space(value)).casefold()
    return re.sub(r"[^\w]+", " ", text, flags=re.UNICODE).strip()


def normalize_doi(value: Any) -> str:
    doi = normalize_space(value).casefold()
    doi = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", doi)
    doi = re.sub(r"^doi\s*:\s*", "", doi)
    return doi.rstrip(" .;,)")


def stable_problem_id(problem: Any, domain: Any = "", topic_id: Any = "") -> str:
    material = "\x1f".join(
        (normalize_text(problem), normalize_text(domain), normalize_space(topic_id).upper())
    )
    if not normalize_text(problem):
        raise R5DataError("cannot create stable ID for an empty problem")
    return "r5p_" + hashlib.sha256(material.encode("utf-8")).hexdigest()[:20]


def parse_iso_date(value: Any, *, field: str = "date") -> date:
    text = normalize_space(value)
    if not text:
        raise R5DataError(f"missing {field}")
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
    except ValueError:
        try:
            return date.fromisoformat(text[:10])
        except ValueError as exc:
            raise R5DataError(f"invalid {field}: {text!r}") from exc


def canonical_problem(record: dict[str, Any]) -> str:
    canonical = record.get("canonical") or {}
    return normalize_space(
        record.get("canonical_problem")
        or record.get("problem_name")
        or record.get("problem_description")
        or (canonical.get("canonical_problem") if isinstance(canonical, dict) else "")
    )


def record_domain(record: dict[str, Any]) -> str:
    canonical = record.get("canonical") or {}
    return normalize_space(
        record.get("domain")
        or record.get("broad_domain")
        or (canonical.get("domain") if isinstance(canonical, dict) else "")
    )


def record_topic_id(record: dict[str, Any]) -> str:
    canonical = record.get("canonical") or {}
    return normalize_space(
        record.get("topic_id")
        or (canonical.get("topic_id") if isinstance(canonical, dict) else "")
    )


def project_fields(record: dict[str, Any], allowed: set[str]) -> dict[str, Any]:
    return {field: record.get(field) for field in sorted(allowed) if field in record}


def assert_layer_isolation(
    public: dict[str, Any], hidden: dict[str, Any], provenance: dict[str, Any]
) -> None:
    layers = {"public": set(public), "hidden": set(hidden), "provenance": set(provenance)}
    for left, right in (("public", "hidden"), ("public", "provenance"), ("hidden", "provenance")):
        overlap = (layers[left] & layers[right]) - JOIN_FIELDS
        if overlap:
            raise R5DataError(f"{left}/{right} layer overlap: {sorted(overlap)}")


def validate_human_annotation(row: dict[str, Any]) -> None:
    cls = normalize_space(row.get("human_readiness_class")).upper()
    target = normalize_space(row.get("readiness_target"))
    primary = normalize_space(row.get("primary_bottleneck"))
    if cls not in READINESS_CLASSES:
        raise R5DataError(f"invalid human_readiness_class: {cls!r}")
    if target not in READINESS_TARGETS:
        raise R5DataError(f"invalid readiness_target: {target!r}")
    if primary not in BOTTLENECKS:
        raise R5DataError(f"invalid primary_bottleneck: {primary!r}")
    if cls in {"A", "B"} and target != "method_ready":
        raise R5DataError(f"class {cls} must map to method_ready")
    if cls == "C" and target != "infrastructure_first":
        raise R5DataError("class C must map to infrastructure_first")
    if cls == "D" and target == "method_ready":
        raise R5DataError("class D cannot map to method_ready")
    secondaries = row.get("secondary_bottlenecks") or []
    if not isinstance(secondaries, list) or any(value not in BOTTLENECKS for value in secondaries):
        raise R5DataError("invalid secondary_bottlenecks")
    disclosure = row.get("question_discloses_target_method")
    risk = normalize_space(row.get("method_disclosure_risk"))
    phrase = normalize_space(row.get("disclosed_method_phrase"))
    if type(disclosure) is not bool:
        raise R5DataError("question_discloses_target_method must be boolean")
    if risk not in METHOD_DISCLOSURE_RISKS:
        raise R5DataError(f"invalid method_disclosure_risk: {risk!r}")
    if disclosure and (risk not in {"medium", "high"} or not phrase):
        raise R5DataError(
            "disclosed target methods require a phrase and medium/high risk"
        )
    if not disclosure and (risk not in {"none", "low"} or phrase):
        raise R5DataError(
            "retained questions require none/low risk and no disclosed method phrase"
        )
