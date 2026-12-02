"""Quality-only pilot gate and fresh-set selection for RQ5.5."""
from __future__ import annotations

import random
from collections import Counter
from pathlib import Path
from typing import Any

from .r5_annotation import validate_retrospective_annotation
from .r5_io import (
    R5DataError,
    artifact_manifest,
    read_json,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from .r5_schema import normalize_doi, normalize_space
from .r5_review_policy import (
    DOMAIN_HUMAN_REVIEWER_KIND,
    HUMAN_VERIFIED_LLM_DRAFTED_KIND,
    evaluation_review_provenance_is_eligible,
)


PILOT_GATE_VERSION = "r5-retrospective-pilot-quality-gate-v1"
FINAL_SELECTION_VERSION = "r5-retrospective-fresh-final-selection-v1"
ANALYSIS_SELECTION_VERSION = "r5-retrospective-effect-blind-analysis-selection-v1"
RQ55_EVALUATED_MODELS = {
    "M04",
    "M05",
    "M01",
    "M03",
    "M02",
    "M06",
}


def _index(rows: list[dict[str, Any]], field: str, source: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = normalize_space(row.get(field))
        if not key or key in result:
            raise R5DataError(f"{source} has missing or duplicate {field}: {key!r}")
        result[key] = row
    return result


def _categorical_kappa(left: list[str], right: list[str]) -> float | None:
    if len(left) != len(right) or not left:
        return None
    labels = set(left) | set(right)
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


def _required_count(row: dict[str, Any]) -> str:
    contributions = row.get("atomic_contributions") or []
    return str(
        sum(
            isinstance(contribution, dict) and contribution.get("required") is True
            for contribution in contributions
        )
    )


def evaluate_retrospective_pilot_gate(
    *,
    reviewer_a_path: Path,
    reviewer_b_path: Path,
    reviewer_a_manifest_path: Path,
    reviewer_b_manifest_path: Path,
    human_annotations_path: Path,
    human_review_manifest_path: Path,
    e4_literature_path: Path,
    contamination_path: Path,
    output_path: Path,
    common_support_path: Path | None = None,
    common_support_manifest_path: Path | None = None,
    expected_pilot_n: int = 26,
    minimum_included: int = 20,
    minimum_kappa: float = 0.60,
    maximum_human_overturn_rate: float = 0.20,
    minimum_e4_coverage: float = 0.80,
    minimum_contamination_coverage: float = 1.0,
    expected_models: set[str] | None = None,
) -> dict[str, Any]:
    if not 0 <= minimum_e4_coverage <= 1 or not 0 <= minimum_contamination_coverage <= 1:
        raise R5DataError("pilot coverage thresholds must be in [0, 1]")
    proxy_manifests = [read_json(reviewer_a_manifest_path), read_json(reviewer_b_manifest_path)]
    expected_proxy_models = {"X04", "R02"}
    found_models = {
        normalize_space(manifest.get("actual_model_id"))
        for manifest in proxy_manifests if isinstance(manifest, dict)
    }
    if found_models != expected_proxy_models:
        raise R5DataError(
            "pilot gate requires exact proxy models "
            f"{sorted(expected_proxy_models)}, found {sorted(found_models)}"
        )
    for path, manifest, reviewer_path in zip(
        (reviewer_a_manifest_path, reviewer_b_manifest_path),
        proxy_manifests,
        (reviewer_a_path, reviewer_b_path),
    ):
        if (
            not isinstance(manifest, dict)
            or manifest.get("complete") is not True
            or manifest.get("fallback_allowed") is not False
            or manifest.get("output_sha256") != sha256_file(reviewer_path)
        ):
            raise R5DataError(f"invalid exact proxy manifest: {path}")
    human_manifest = read_json(human_review_manifest_path)
    if (
        not isinstance(human_manifest, dict)
        or human_manifest.get("complete") is not True
        or not evaluation_review_provenance_is_eligible(human_manifest)
        or not normalize_space(human_manifest.get("reviewer_qualification"))
        or human_manifest.get("output_sha256") != sha256_file(human_annotations_path)
    ):
        raise R5DataError("pilot gate requires a complete evaluation-eligible review manifest")
    reviewers = [
        _index(read_jsonl(reviewer_a_path), "annotation_id", "retrospective reviewer A"),
        _index(read_jsonl(reviewer_b_path), "annotation_id", "retrospective reviewer B"),
    ]
    human = _index(read_jsonl(human_annotations_path), "annotation_id", "human annotations")
    if set(reviewers[0]) != set(reviewers[1]) or set(human) != set(reviewers[0]):
        raise R5DataError("pilot proxy and human annotation item sets do not match")
    if len(human) != expected_pilot_n:
        raise R5DataError(f"pilot gate expected {expected_pilot_n} items, found {len(human)}")
    for rows in (*reviewers, human):
        for row in rows.values():
            validate_retrospective_annotation(row)

    e4_ids = {
        normalize_space(row.get("item_id")) for row in read_jsonl(e4_literature_path)
        if normalize_space(row.get("item_id"))
    }
    # Human annotations may be blind. The exporter preserves item_id only after unblinding;
    # require it here so E4 coverage cannot be estimated from annotation order.
    human_item_ids = {
        annotation_id: normalize_space(row.get("item_id"))
        for annotation_id, row in human.items()
    }
    if any(not value for value in human_item_ids.values()):
        raise R5DataError("pilot gate requires unblinded human annotations with item_id")

    status_proxy: list[str] = []
    status_human: list[str] = []
    required_proxy: list[str] = []
    required_human: list[str] = []
    consensus_items = 0
    overturned_items = 0
    for annotation_id in sorted(human):
        left = reviewers[0][annotation_id]
        right = reviewers[1][annotation_id]
        left_status = normalize_space(left.get("annotation_status"))
        right_status = normalize_space(right.get("annotation_status"))
        left_required = _required_count(left)
        right_required = _required_count(right)
        if left_status == right_status:
            status_proxy.append(left_status)
            status_human.append(normalize_space(human[annotation_id].get("annotation_status")))
        if left_required == right_required:
            required_proxy.append(left_required)
            required_human.append(_required_count(human[annotation_id]))
        if left_status == right_status and left_required == right_required:
            consensus_items += 1
            overturned_items += int(
                left_status != normalize_space(human[annotation_id].get("annotation_status"))
                or left_required != _required_count(human[annotation_id])
            )

    included_ids = {
        human_item_ids[annotation_id]
        for annotation_id, row in human.items()
        if normalize_space(row.get("annotation_status")) == "included"
    }
    included_count = len(included_ids)
    if (common_support_path is None) != (common_support_manifest_path is None):
        raise R5DataError("pilot common support requires both rows and manifest")
    analysis_eligible_ids = set(included_ids)
    common_support_used = False
    if common_support_path and common_support_manifest_path:
        common_support_manifest = read_json(common_support_manifest_path)
        selected_record = (
            (common_support_manifest.get("artifacts") or {}).get("selected_items") or {}
            if isinstance(common_support_manifest, dict) else {}
        )
        if (
            not isinstance(common_support_manifest, dict)
            or common_support_manifest.get("complete") is not True
            or common_support_manifest.get("effect_blind_preanalysis") is not True
            or common_support_manifest.get("effect_direction_inspected") is not False
            or common_support_manifest.get("scoring_or_analysis_artifacts_present") is not False
            or selected_record.get("sha256") != sha256_file(common_support_path)
        ):
            raise R5DataError("pilot common support is not a valid effect-blind selection")
        common_support_rows = read_jsonl(common_support_path)
        selected_ids = {
            normalize_space(row.get("item_id")) for row in common_support_rows
            if row.get("included") is True and normalize_space(row.get("item_id"))
        }
        if (
            len(selected_ids) != len(common_support_rows)
            or not selected_ids <= included_ids
            or int(common_support_manifest.get("selected_item_count") or -1)
            != len(selected_ids)
        ):
            raise R5DataError("pilot common support does not match included human labels")
        analysis_eligible_ids = selected_ids
        common_support_used = True
    analysis_eligible_count = len(analysis_eligible_ids)
    e4_covered_count = len(analysis_eligible_ids & e4_ids)
    e4_coverage = (
        e4_covered_count / analysis_eligible_count if analysis_eligible_count else 0.0
    )
    required_models = expected_models or RQ55_EVALUATED_MODELS
    if not required_models or any(not normalize_space(model) for model in required_models):
        raise R5DataError("pilot contamination gate requires non-empty evaluated-model IDs")
    contamination_rows = read_jsonl(contamination_path)
    contamination_pairs: dict[tuple[str, str], dict[str, Any]] = {}
    for row in contamination_rows:
        key = (normalize_space(row.get("item_id")), normalize_space(row.get("model")))
        if not all(key) or key in contamination_pairs:
            raise R5DataError("contamination rows have missing or duplicate item/model pairs")
        if type(row.get("recall_clean")) is not bool or type(row.get("strict_time_clean")) is not bool:
            raise R5DataError("contamination rows require boolean clean-stratum fields")
        contamination_pairs[key] = row
    expected_contamination_pairs = {
        (item_id, model) for item_id in analysis_eligible_ids for model in required_models
    }
    completed_contamination_pairs = expected_contamination_pairs & set(contamination_pairs)
    contamination_coverage = (
        len(completed_contamination_pairs) / len(expected_contamination_pairs)
        if expected_contamination_pairs else 0.0
    )
    unexpected_contamination_pairs = set(contamination_pairs) - expected_contamination_pairs
    if unexpected_contamination_pairs:
        raise R5DataError(
            "contamination artifact does not match the included-item/model pilot denominator"
        )
    status_kappa = _categorical_kappa(status_proxy, status_human)
    required_kappa = _categorical_kappa(required_proxy, required_human)
    overturn_rate = overturned_items / consensus_items if consensus_items else 1.0
    independent_human_reference = (
        human_manifest.get("reviewer_kind") == DOMAIN_HUMAN_REVIEWER_KIND
    )
    checks = {
        "included_count": included_count >= minimum_included,
        "analysis_eligible_count": analysis_eligible_count >= minimum_included,
        "e4_coverage": e4_coverage >= minimum_e4_coverage,
        "contamination_coverage": contamination_coverage >= minimum_contamination_coverage,
    }
    diagnostic_checks = {
        "status_kappa": status_kappa is not None and status_kappa >= minimum_kappa,
        "required_count_kappa": required_kappa is not None and required_kappa >= minimum_kappa,
        "reference_overturn_rate": overturn_rate <= maximum_human_overturn_rate,
    }
    if independent_human_reference:
        checks.update(diagnostic_checks)
    passed = all(checks.values())
    result = {
        "version": PILOT_GATE_VERSION,
        "passed": passed,
        "expansion_eligible": passed,
        "effect_direction_used": False,
        "effect_statistics_accepted_as_input": False,
        "proxy_models": sorted(found_models),
        "human_reviewer_kind": human_manifest.get("reviewer_kind"),
        "human_reviewer_qualification": human_manifest.get("reviewer_qualification"),
        "reference_validation_mode": (
            "independent_domain_human"
            if independent_human_reference
            else "model_assisted_human_verified"
        ),
        "proxy_reference_agreement_role": (
            "quality_gate" if independent_human_reference else "diagnostic_only"
        ),
        "expected_pilot_n": expected_pilot_n,
        "included_count": included_count,
        "analysis_eligible_count": analysis_eligible_count,
        "minimum_included": minimum_included,
        "common_support_used": common_support_used,
        "proxy_consensus_status_human_kappa": status_kappa,
        "proxy_consensus_required_count_human_kappa": required_kappa,
        "minimum_kappa": minimum_kappa,
        "proxy_consensus_item_count": consensus_items,
        "human_overturn_count": overturned_items,
        "human_overturn_rate": overturn_rate,
        "maximum_human_overturn_rate": maximum_human_overturn_rate,
        "e4_covered_included_count": e4_covered_count,
        "e4_coverage": e4_coverage,
        "minimum_e4_coverage": minimum_e4_coverage,
        "contamination_models": sorted(required_models),
        "expected_contamination_pair_count": len(expected_contamination_pairs),
        "completed_contamination_pair_count": len(completed_contamination_pairs),
        "contamination_coverage": contamination_coverage,
        "minimum_contamination_coverage": minimum_contamination_coverage,
        "checks": checks,
        "diagnostic_checks": diagnostic_checks,
    }
    write_json(output_path, result)
    return result


def _family_id(row: dict[str, Any]) -> str:
    return normalize_space(row.get("problem_family_id") or row.get("family_id"))


def _narrow_family(row: dict[str, Any]) -> str:
    return normalize_space(row.get("narrow_family") or row.get("topic_id") or _family_id(row))


def _try_select(rows: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    domain_cap = max(1, int(n * 0.25))
    narrow_cap = max(1, int(n * 0.10))
    rng = random.Random(seed + n)
    shuffled = list(rows)
    rng.shuffle(shuffled)
    by_domain: dict[str, list[dict[str, Any]]] = {}
    for row in shuffled:
        by_domain.setdefault(normalize_space(row.get("broad_domain")), []).append(row)
    domains = sorted(by_domain)
    selected: list[dict[str, Any]] = []
    domain_counts: Counter[str] = Counter()
    narrow_counts: Counter[str] = Counter()
    progress = True
    while len(selected) < n and progress:
        progress = False
        for domain in domains:
            if domain_counts[domain] >= domain_cap:
                continue
            queue = by_domain[domain]
            candidate_index = next(
                (
                    index for index, row in enumerate(queue)
                    if narrow_counts[_narrow_family(row)] < narrow_cap
                ),
                None,
            )
            if candidate_index is None:
                continue
            row = queue.pop(candidate_index)
            selected.append(row)
            domain_counts[domain] += 1
            narrow_counts[_narrow_family(row)] += 1
            progress = True
            if len(selected) == n:
                break
    if len(selected) != n or len({normalize_space(row.get("broad_domain")) for row in selected}) < 6:
        return []
    return selected


def select_fresh_retrospective_final_set(
    *,
    candidates_path: Path,
    pilot_rows_path: Path,
    pilot_gate_path: Path,
    output_dir: Path,
    target_n: int = 120,
    minimum_n: int = 60,
    seed: int = 20260719,
) -> dict[str, Any]:
    gate = read_json(pilot_gate_path)
    if (
        not isinstance(gate, dict)
        or gate.get("passed") is not True
        or gate.get("expansion_eligible") is not True
    ):
        raise R5DataError("fresh final selection requires a passed quality-only pilot gate")
    if gate.get("effect_direction_used") is not False:
        raise R5DataError("pilot gate is invalid because it used effect direction")
    if minimum_n < 60 or target_n < minimum_n:
        raise R5DataError("final RQ5.5 set requires target >= minimum >= 60")

    pilot = read_jsonl(pilot_rows_path)
    if not pilot or any(not _family_id(row) or not normalize_doi(row.get("doi")) for row in pilot):
        raise R5DataError("pilot rows must expose every frozen problem family and target DOI")
    pilot_families = {_family_id(row) for row in pilot if _family_id(row)}
    pilot_dois = {normalize_doi(row.get("doi")) for row in pilot if normalize_doi(row.get("doi"))}
    candidates = read_jsonl(candidates_path)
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
        if family in pilot_families or doi in pilot_dois:
            continue
        if family in seen_family or doi in seen_doi:
            continue
        seen_family.add(family)
        seen_doi.add(doi)
        eligible.append(row)
    selected: list[dict[str, Any]] = []
    for n in range(min(target_n, len(eligible)), minimum_n - 1, -1):
        selected = _try_select(eligible, n, seed)
        if selected:
            break
    if not selected:
        raise R5DataError(
            f"only {len(eligible)} fresh candidates are available; no set >= {minimum_n} satisfies quotas"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    selection_path = write_jsonl(output_dir / "fresh_final_candidates.jsonl", selected)
    domains = Counter(normalize_space(row.get("broad_domain")) for row in selected)
    narrow = Counter(_narrow_family(row) for row in selected)
    selected_families = {_family_id(row) for row in selected}
    selected_dois = {normalize_doi(row.get("doi")) for row in selected}
    manifest = artifact_manifest(
        {
            "candidates": candidates_path,
            "pilot_rows": pilot_rows_path,
            "pilot_gate": pilot_gate_path,
            "fresh_final_candidates": selection_path,
        },
        version=FINAL_SELECTION_VERSION,
        seed=seed,
        target_n=target_n,
        minimum_n=minimum_n,
        eligible_after_pilot_exclusion=len(eligible),
        selected_n=len(selected),
        broad_domain_count=len(domains),
        broad_domain_counts=dict(sorted(domains.items())),
        maximum_domain_fraction=max(domains.values()) / len(selected),
        maximum_narrow_family_fraction=max(narrow.values()) / len(selected),
        pilot_family_overlap_count=len(selected_families & pilot_families),
        pilot_doi_overlap_count=len(selected_dois & pilot_dois),
        duplicate_family_count=len(selected) - len(selected_families),
        duplicate_doi_count=len(selected) - len(selected_dois),
        effect_direction_used=False,
        confirmatory_fresh_set_eligible=(
            len(selected) >= minimum_n
            and len(domains) >= 6
            and max(domains.values()) / len(selected) <= 0.25
            and max(narrow.values()) / len(selected) <= 0.10
        ),
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def freeze_effect_blind_analysis_selection(
    *,
    parent_selection_manifest_path: Path,
    freeze_manifest_path: Path,
    dataset_path: Path,
    e4_literature_path: Path,
    output_dir: Path,
    minimum_n: int = 60,
) -> dict[str, Any]:
    """Freeze the pre-effect E4 common subset without implying a human-valid gate."""
    if minimum_n < 60:
        raise R5DataError("RQ5.5 analysis selection requires minimum_n >= 60")
    parent = read_json(parent_selection_manifest_path)
    freeze = read_json(freeze_manifest_path)
    if not isinstance(parent, dict) or not isinstance(freeze, dict):
        raise R5DataError("analysis selection manifests must be JSON objects")
    parent_record = (parent.get("artifacts") or {}).get("fresh_final_candidates") or {}
    parent_path = Path(normalize_space(parent_record.get("path")))
    if (
        not parent_path.exists()
        or parent_record.get("sha256") != sha256_file(parent_path)
        or parent.get("effect_direction_used") is not False
        or int(parent.get("pilot_family_overlap_count", -1)) != 0
        or int(parent.get("pilot_doi_overlap_count", -1)) != 0
    ):
        raise R5DataError("parent fresh selection is not hash-bound, pilot-disjoint, and effect-blind")
    public_record = (freeze.get("artifacts") or {}).get("public_input") or {}
    if (
        public_record.get("sha256") != sha256_file(dataset_path)
        or freeze.get("reference_review_verified") is not True
        or freeze.get("human_review_verified") is not False
        or freeze.get("model_proxy_only") is not True
        or freeze.get("evaluation_gate_eligible") is not True
        or freeze.get("confirmatory_human_gate_eligible") is not False
    ):
        raise R5DataError("analysis dataset is not an honest reference-gated model-proxy freeze")

    parent_rows = _index(read_jsonl(parent_path), "item_id", "parent fresh selection")
    dataset_rows = _index(read_jsonl(dataset_path), "item_id", "analysis dataset")
    e4_rows = _index(read_jsonl(e4_literature_path), "item_id", "formal E4 literature")
    if not set(dataset_rows) <= set(parent_rows):
        raise R5DataError("analysis dataset is not a subset of the fresh parent selection")
    if set(e4_rows) != set(dataset_rows):
        raise R5DataError("analysis selection requires complete E4 common support")
    if len(dataset_rows) < minimum_n:
        raise R5DataError(
            f"analysis selection has {len(dataset_rows)} items; minimum is {minimum_n}"
        )

    selected = [parent_rows[item_id] for item_id in sorted(dataset_rows)]
    domains = Counter(normalize_space(row.get("broad_domain")) for row in selected)
    narrow = Counter(_narrow_family(row) for row in selected)
    families = {_family_id(row) for row in selected}
    dois = {normalize_doi(row.get("doi")) for row in selected}
    if (
        "" in domains
        or "" in narrow
        or "" in families
        or "" in dois
        or len(families) != len(selected)
        or len(dois) != len(selected)
    ):
        raise R5DataError("analysis selection has missing or duplicate domain/family/DOI fields")
    fresh_selection_eligible = (
        len(selected) >= minimum_n
        and len(domains) >= 6
        and max(domains.values()) / len(selected) <= 0.25
        and max(narrow.values()) / len(selected) <= 0.10
    )
    if not fresh_selection_eligible:
        raise R5DataError("E4 common subset fails the frozen final-set diversity quotas")

    output_dir.mkdir(parents=True, exist_ok=True)
    selected_path = write_jsonl(output_dir / "fresh_final_candidates.jsonl", selected)
    manifest = artifact_manifest(
        {
            "parent_selection_manifest": parent_selection_manifest_path,
            "freeze_manifest": freeze_manifest_path,
            "dataset": dataset_path,
            "e4_literature": e4_literature_path,
            "fresh_final_candidates": selected_path,
        },
        version=ANALYSIS_SELECTION_VERSION,
        selected_n=len(selected),
        minimum_n=minimum_n,
        broad_domain_count=len(domains),
        broad_domain_counts=dict(sorted(domains.items())),
        maximum_domain_fraction=max(domains.values()) / len(selected),
        maximum_narrow_family_fraction=max(narrow.values()) / len(selected),
        pilot_family_overlap_count=0,
        pilot_doi_overlap_count=0,
        duplicate_family_count=0,
        duplicate_doi_count=0,
        effect_direction_used=False,
        selection_basis="fresh_parent_intersection_reference_included_and_formal_e4_available",
        fresh_selection_eligible=True,
        confirmatory_fresh_set_eligible=False,
        human_review_verified=False,
        model_proxy_only=True,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest
