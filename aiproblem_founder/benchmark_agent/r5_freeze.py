"""Freeze R5 datasets into physically separated input, label, and audit layers."""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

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
from .r5_schema import (
    HIDDEN_LABEL_FIELDS,
    PROVENANCE_FIELDS,
    PUBLIC_INPUT_FIELDS,
    assert_layer_isolation,
    normalize_space,
    project_fields,
    validate_human_annotation,
)
from .r5_annotation import validate_retrospective_annotation
from .r5_review_policy import (
    DOMAIN_HUMAN_REVIEWER_KIND,
    HUMAN_VERIFIED_LLM_DRAFTED_KIND,
    LLM_DRAFTED_PROXY_REFERENCE_KIND,
    evaluation_review_provenance_is_eligible,
)


RETROSPECTIVE_FREEZE_VERSION = "r5-retrospective-human-gated-freeze-v1"
RETROSPECTIVE_REFERENCE_FREEZE_VERSION = "r5-retrospective-reference-gated-freeze-v2"
RETROSPECTIVE_FREEZE_VERSIONS = {
    RETROSPECTIVE_FREEZE_VERSION,
    RETROSPECTIVE_REFERENCE_FREEZE_VERSION,
}


def validate_retrospective_freeze_manifest(
    *,
    manifest_path: Path,
    public_input_path: Path,
    hidden_outcomes_path: Path,
    provenance_path: Path | None,
    validated_evidence_path: Path | None = None,
) -> dict[str, Any]:
    """Require a hash-bound Dataset A freeze produced after domain-human review."""
    manifest = read_json(manifest_path)
    if (
        not isinstance(manifest, dict)
        or manifest.get("freeze_version") not in RETROSPECTIVE_FREEZE_VERSIONS
        or not (
            manifest.get("reference_review_verified") is True
            or manifest.get("human_review_verified") is True
        )
        or not evaluation_review_provenance_is_eligible(manifest)
    ):
        raise R5DataError("invalid or non-evaluation-gated retrospective freeze manifest")
    reviewer_kind = normalize_space(
        manifest.get("reference_reviewer_kind")
        or manifest.get("human_reviewer_kind")
    )
    if (
        reviewer_kind != LLM_DRAFTED_PROXY_REFERENCE_KIND
        and not normalize_space(manifest.get("human_reviewer_qualification"))
    ):
        raise R5DataError("human-reviewed retrospective freeze lacks qualification")
    artifacts = manifest.get("artifacts") or {}
    required = {
        "public_input": public_input_path,
        "hidden_outcomes": hidden_outcomes_path,
    }
    if provenance_path is not None:
        required["provenance"] = provenance_path
    elif not (artifacts.get("provenance") or {}).get("sha256"):
        raise R5DataError("retrospective freeze manifest lacks provenance")
    if validated_evidence_path is not None:
        required["validated_evidence"] = validated_evidence_path
    for name, path in required.items():
        record = artifacts.get(name) or {}
        if record.get("sha256") != sha256_file(path):
            raise R5DataError(
                f"retrospective freeze manifest does not hash-bind {name}"
            )
    review_record = (
        artifacts.get("reference_review_manifest")
        or artifacts.get("human_review_manifest")
        or {}
    )
    if not review_record.get("sha256"):
        raise R5DataError("retrospective freeze manifest lacks reference-review provenance")
    return manifest


def _unique(rows: list[dict[str, Any]], field: str, source: str) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = normalize_space(row.get(field))
        if not key or key in index:
            raise R5DataError(f"missing or duplicate {field} in {source}: {key!r}")
        index[key] = row
    return index


def _annotation_index(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    index = _unique(rows, "item_id", "annotations")
    for annotation in index.values():
        validate_human_annotation(annotation)
        if annotation.get("evidence_sufficient_for_label") is not True:
            raise R5DataError(f"item {annotation['item_id']} is not evidence-sufficient")
        scientific = annotation.get("scientific_problem_solvedness_level")
        if scientific is not None:
            if type(scientific) is not int or scientific not in {1, 2, 3, 4, 5}:
                raise R5DataError(
                    f"item {annotation['item_id']} has invalid scientific solvedness"
                )
            if int(annotation.get("solved_level") or 0) != scientific:
                raise R5DataError(
                    f"item {annotation['item_id']} has inconsistent scientific solvedness alias"
                )
        ai_solvedness = annotation.get("ai_solvedness_level")
        if ai_solvedness is not None and (
            type(ai_solvedness) is not int or ai_solvedness not in {1, 2, 3, 4, 5}
        ):
            raise R5DataError(f"item {annotation['item_id']} has invalid AI solvedness")
        statuses = annotation.get("enabling_condition_statuses")
        if statuses is not None and (
            not isinstance(statuses, dict)
            or set(statuses.values()) - {"absent", "partial_or_weak", "sufficient"}
        ):
            raise R5DataError(
                f"item {annotation['item_id']} has invalid enabling-condition statuses"
            )
    return index


def _maturity_layers(
    row: dict[str, Any], annotation: dict[str, Any], dataset_version: str,
    nominal_within_human_class_selection_fraction: float,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    sampling = row.get("_r5_sampling") or {}
    prevalence_probability = float(
        sampling.get("prevalence_inclusion_probability") or 0.0
    )
    merged = {
        **row,
        **annotation,
        "dataset_version": dataset_version,
        "freeze_time": now_iso(),
        "sampling_probability": prevalence_probability,
        "sample_roles": sampling.get("roles") or [],
        "prevalence_inclusion_probability": prevalence_probability,
        "balanced_candidate_conditional_probability": float(
            sampling.get("balanced_candidate_conditional_probability") or 0.0
        ),
        "nominal_within_human_class_selection_fraction": (
            nominal_within_human_class_selection_fraction
        ),
        "retrieval_cutoff": row.get("solved_assessed_at") or "",
        "exclusion_history": row.get("exclusion_history") or [],
    }
    public = project_fields(merged, PUBLIC_INPUT_FIELDS)
    hidden = project_fields(merged, HIDDEN_LABEL_FIELDS)
    provenance = project_fields(merged, PROVENANCE_FIELDS)
    assert_layer_isolation(public, hidden, provenance)
    return public, hidden, provenance


def _evidence_tokens(row: dict[str, Any]) -> int:
    fields = (
        "search_space_evidence",
        "objective_function_evidence",
        "data_or_simulator_evidence",
        "incumbent_bottleneck_evidence",
        "evidence_provenance_and_limitations",
    )
    return max(1, sum(len(normalize_space(row.get(field))) for field in fields) // 4)


def _token_relative_delta(left: dict[str, Any], right: dict[str, Any]) -> float:
    left_tokens = _evidence_tokens(left)
    right_tokens = _evidence_tokens(right)
    return max(
        abs(right_tokens - left_tokens) / left_tokens,
        abs(left_tokens - right_tokens) / right_tokens,
    )


def _domain_selection_options(
    rows: list[dict[str, Any]], *, max_token_ratio_delta: float
) -> dict[int, list[dict[str, Any]]]:
    ordered = sorted(rows, key=lambda row: row["item_id"])
    rows_by_id = {row["item_id"]: row for row in ordered}
    adjacency: dict[str, set[str]] = {item_id: set() for item_id in rows_by_id}
    for left_index, left in enumerate(ordered):
        for right in ordered[left_index + 1:]:
            if _token_relative_delta(left, right) <= max_token_ratio_delta:
                adjacency[left["item_id"]].add(right["item_id"])
                adjacency[right["item_id"]].add(left["item_id"])

    components: list[list[dict[str, Any]]] = []
    remaining = {item_id for item_id, neighbors in adjacency.items() if neighbors}
    while remaining:
        start = min(remaining)
        component_ids: set[str] = set()
        stack = [start]
        while stack:
            item_id = stack.pop()
            if item_id in component_ids:
                continue
            component_ids.add(item_id)
            stack.extend(sorted(adjacency[item_id] - component_ids, reverse=True))
        remaining -= component_ids

        edges = sorted(
            (
                _token_relative_delta(rows_by_id[left], rows_by_id[right]),
                left,
                right,
            )
            for left in component_ids
            for right in adjacency[left]
            if left < right and right in component_ids
        )
        _, left, right = edges[0]
        connected_order = [left, right]
        selected_ids = {left, right}
        while len(selected_ids) < len(component_ids):
            frontier = sorted(
                item_id
                for item_id in component_ids - selected_ids
                if adjacency[item_id] & selected_ids
            )
            if not frontier:
                raise R5DataError("token-compatibility component is disconnected")
            item_id = frontier[0]
            connected_order.append(item_id)
            selected_ids.add(item_id)
        components.append([rows_by_id[item_id] for item_id in connected_order])

    options: dict[int, list[dict[str, Any]]] = {0: []}
    for component in components:
        updated = dict(options)
        for current_n, current_rows in options.items():
            for take_n in range(2, len(component) + 1):
                updated.setdefault(
                    current_n + take_n,
                    [*current_rows, *component[:take_n]],
                )
        options = updated
    return {count: selected for count, selected in options.items() if count >= 2}


def _select_domain_matched_class(
    rows: list[dict[str, Any]],
    *,
    target_n: int,
    min_domains: int,
    max_token_ratio_delta: float,
    rng: random.Random,
) -> list[dict[str, Any]]:
    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        domain = normalize_space(row.get("broad_domain"))
        if domain:
            by_domain[domain].append(row)
    domain_options = {
        domain: _domain_selection_options(
            values, max_token_ratio_delta=max_token_ratio_delta
        )
        for domain, values in by_domain.items()
    }
    viable = [domain for domain, options in domain_options.items() if options]
    if len(viable) < min_domains:
        raise R5DataError(
            f"only {len(viable)} domains have donor pairs within token ratio delta; "
            f"need {min_domains}"
        )
    viable.sort()
    rng.shuffle(viable)
    states: dict[tuple[int, int], list[dict[str, Any]]] = {(0, 0): []}
    for domain in viable:
        updated = dict(states)
        option_counts = sorted(domain_options[domain])
        rng.shuffle(option_counts)
        for (current_n, domain_n), current_rows in states.items():
            for option_n in option_counts:
                total = current_n + option_n
                if total > target_n:
                    continue
                updated.setdefault(
                    (total, domain_n + 1),
                    [*current_rows, *domain_options[domain][option_n]],
                )
        states = updated
    feasible = sorted(
        (domain_n, selected)
        for (count, domain_n), selected in states.items()
        if count == target_n and domain_n >= min_domains
    )
    if not feasible:
        raise R5DataError(
            f"domain-matched class cannot supply target_n={target_n} with "
            "token-compatible paired donors"
        )
    selected = feasible[0][1]
    if len(selected) != target_n:
        raise R5DataError(f"domain-matched selection produced {len(selected)} of {target_n}")
    return selected


def _condition_map(
    rows: list[dict[str, Any]],
    annotations: dict[str, dict[str, Any]],
    seed: int,
    max_token_ratio_delta: float,
) -> list[dict[str, Any]]:
    if not 0 <= max_token_ratio_delta <= 1:
        raise R5DataError("max_token_ratio_delta must be in [0, 1]")

    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        annotation = annotations[row["item_id"]]
        groups[(normalize_space(row.get("broad_domain")), annotation["human_readiness_class"])].append(row)
    rng = random.Random(seed)
    mapping: list[dict[str, Any]] = []
    for row in rows:
        annotation = annotations[row["item_id"]]
        key = (normalize_space(row.get("broad_domain")), annotation["human_readiness_class"])
        recipient_tokens = _evidence_tokens(row)
        donors = [
            candidate
            for candidate in groups[key]
            if candidate["item_id"] != row["item_id"]
            and candidate.get("problem_family_id") != row.get("problem_family_id")
        ]
        if not donors:
            raise R5DataError(
                f"no E3 donor for {row['item_id']} in domain/class {key}; "
                "expand the frozen sample rather than weakening the matching rule"
            )
        donor_rows = []
        for candidate in donors:
            donor_tokens = _evidence_tokens(candidate)
            relative_delta = abs(donor_tokens - recipient_tokens) / recipient_tokens
            if relative_delta <= max_token_ratio_delta:
                donor_rows.append((relative_delta, candidate["item_id"], candidate, donor_tokens))
        if not donor_rows:
            raise R5DataError(
                f"no E3 donor for {row['item_id']} within token ratio delta "
                f"{max_token_ratio_delta:.3f}; expand the matched cell"
            )
        best_delta = min(value[0] for value in donor_rows)
        best = [value for value in donor_rows if value[0] == best_delta]
        relative_delta, _, donor, donor_tokens = rng.choice(sorted(best, key=lambda value: value[1]))
        mapping.append({
            "item_id": row["item_id"],
            "condition": "E3",
            "donor_item_id": donor["item_id"],
            "matching_domain": key[0],
            "matching_human_class": key[1],
            "different_problem_family": True,
            "recipient_estimated_evidence_tokens": recipient_tokens,
            "donor_estimated_evidence_tokens": donor_tokens,
            "relative_token_delta": relative_delta,
            "max_relative_token_delta": max_token_ratio_delta,
        })
    return mapping


def freeze_maturity_dataset(
    *,
    candidates_path: Path,
    annotations_path: Path,
    output_dir: Path,
    dataset_version: str,
    per_class: int,
    prevalence_sample_size: int,
    screening_pool_path: Path | None = None,
    min_domains_per_class: int = 4,
    max_e3_token_ratio_delta: float = 0.20,
    seed: int = 20260716,
) -> dict[str, Any]:
    if min_domains_per_class <= 0:
        raise R5DataError("min_domains_per_class must be positive")
    candidates = read_jsonl(candidates_path)
    candidate_index = _unique(candidates, "item_id", "maturity candidates")
    annotations = _annotation_index(read_jsonl(annotations_path))
    unknown = sorted(set(annotations) - set(candidate_index))
    if unknown:
        raise R5DataError(f"annotations contain unknown item IDs: {unknown[:5]}")
    annotated = [
        candidate_index[item_id]
        for item_id in sorted(set(candidate_index) & set(annotations))
    ]
    missing_roles = [
        row["item_id"] for row in annotated
        if not isinstance((row.get("_r5_sampling") or {}).get("roles"), list)
    ]
    if missing_roles:
        raise R5DataError(
            f"maturity candidates were not sampled before annotation: {missing_roles[:5]}"
        )
    prevalence = [
        row for row in annotated
        if "prevalence" in (row.get("_r5_sampling") or {}).get("roles", [])
    ]
    invalid_role_probabilities = [
        row["item_id"]
        for row in annotated
        if (
            "prevalence" in (row.get("_r5_sampling") or {}).get("roles", [])
        ) != (
            float(
                (row.get("_r5_sampling") or {}).get(
                    "prevalence_inclusion_probability"
                )
                or 0.0
            )
            > 0.0
        )
    ]
    if invalid_role_probabilities:
        raise R5DataError(
            "prevalence roles and inclusion probabilities disagree: "
            f"{invalid_role_probabilities[:5]}"
        )
    if prevalence_sample_size <= 0 or prevalence_sample_size != len(prevalence):
        raise R5DataError(
            "prevalence_sample_size must equal the frozen pre-annotation sample: "
            f"expected {prevalence_sample_size}, found {len(prevalence)}"
        )
    open_annotated = [
        row for row in annotated if int(row.get("solved_level") or 0) < 4
    ]
    method_disclosure_excluded = [
        row
        for row in open_annotated
        if annotations[row["item_id"]]["question_discloses_target_method"] is True
    ]
    eligible = [
        row
        for row in open_annotated
        if annotations[row["item_id"]]["question_discloses_target_method"] is False
    ]
    rng = random.Random(seed)
    balanced_candidates = [
        row for row in eligible
        if "balanced_candidate" in (row.get("_r5_sampling") or {}).get("roles", [])
    ]

    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in balanced_candidates:
        by_class[str(annotations[row["item_id"]]["human_readiness_class"])].append(row)
    shortages = {cls: len(by_class[cls]) for cls in "ABCD" if len(by_class[cls]) < per_class}
    if shortages:
        raise R5DataError(f"insufficient human-confirmed maturity classes: {shortages}")
    balanced: list[dict[str, Any]] = []
    for cls in "ABCD":
        try:
            balanced.extend(_select_domain_matched_class(
                by_class[cls],
                target_n=per_class,
                min_domains=min_domains_per_class,
                max_token_ratio_delta=max_e3_token_ratio_delta,
                rng=rng,
            ))
        except R5DataError as exc:
            raise R5DataError(f"class {cls} domain-matched selection failed: {exc}") from exc
    rng.shuffle(balanced)
    nominal_class_selection_fraction = {
        cls: per_class / len(by_class[cls]) for cls in "ABCD"
    }

    public_rows: list[dict[str, Any]] = []
    hidden_rows: list[dict[str, Any]] = []
    provenance_rows: list[dict[str, Any]] = []
    for row in balanced:
        public, hidden, provenance = _maturity_layers(
            row,
            annotations[row["item_id"]],
            dataset_version,
            nominal_class_selection_fraction[
                annotations[row["item_id"]]["human_readiness_class"]
            ],
        )
        public_rows.append(public)
        hidden_rows.append(hidden)
        provenance_rows.append(provenance)

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "public_input": write_jsonl(output_dir / "maturity_public_input.jsonl", public_rows),
        "hidden_labels": write_jsonl(output_dir / "maturity_hidden_labels.jsonl", hidden_rows),
        "provenance": write_jsonl(output_dir / "maturity_provenance.jsonl", provenance_rows),
        "screening_pool": write_jsonl(
            output_dir / "screening_pool.jsonl",
            read_jsonl(screening_pool_path) if screening_pool_path else candidates,
        ),
        "prevalence_sample": write_jsonl(
            output_dir / "prevalence_sample.jsonl",
            [{**row, **annotations[row["item_id"]]} for row in prevalence],
        ),
        "condition_map": write_jsonl(
            output_dir / "condition_map.jsonl",
            _condition_map(
                balanced,
                annotations,
                seed,
                max_token_ratio_delta=max_e3_token_ratio_delta,
            ),
        ),
    }
    balanced_ids = {row["item_id"] for row in balanced}
    paths.update({
        "open_method_public_input": write_jsonl(
            output_dir / "open_method_public_input.jsonl",
            [
                row
                for row in public_rows
                if annotations[row["item_id"]]["human_readiness_class"] in {"A", "B"}
            ],
        ),
        "open_method_hidden_labels": write_jsonl(
            output_dir / "open_method_hidden_labels.jsonl",
            [
                row
                for row in hidden_rows
                if row["item_id"] in balanced_ids
                and annotations[row["item_id"]]["human_readiness_class"] in {"A", "B"}
            ],
        ),
        "open_method_provenance": write_jsonl(
            output_dir / "open_method_provenance.jsonl",
            [
                row
                for row in provenance_rows
                if row["item_id"] in balanced_ids
                and annotations[row["item_id"]]["human_readiness_class"] in {"A", "B"}
            ],
        ),
        "already_solved_controls": write_jsonl(
            output_dir / "already_solved_controls.jsonl",
            [
                {**row, **annotations[row["item_id"]]}
                for row in prevalence
                if int(row.get("solved_level") or 0) >= 4
            ],
        ),
    })
    manifest = artifact_manifest(
        paths,
        dataset_version=dataset_version,
        seed=seed,
        screening_count=len(candidates),
        human_annotated_count=len(annotated),
        human_annotated_eligible_count=len(eligible),
        open_human_annotated_count=len(open_annotated),
        method_disclosure_excluded_open_count=len(method_disclosure_excluded),
        method_disclosure_policy=(
            "retain all frozen prevalence rows for maturity estimation; exclude only "
            "question-disclosing rows from the balanced method-proposal benchmark"
        ),
        prevalence_sample_count=len(prevalence),
        prevalence_already_solved_count=sum(
            int(row.get("solved_level") or 0) >= 4 for row in prevalence
        ),
        prevalence_sampling_stage="pre_annotation_frozen_queue",
        prevalence_estimand_policy=(
            "prevalence_sample contains only probability-sample rows with positive "
            "frozen inclusion probability; enrichment rows are excluded"
        ),
        balanced_overlap_with_prevalence_count=sum(
            "prevalence" in (row.get("_r5_sampling") or {}).get("roles", [])
            for row in balanced
        ),
        balanced_candidate_count=len(balanced_candidates),
        balanced_candidate_class_counts={cls: len(by_class[cls]) for cls in "ABCD"},
        balanced_count=len(balanced),
        balanced_class_counts=dict(Counter(annotations[row["item_id"]]["human_readiness_class"] for row in balanced)),
        balanced_selection_design="human_class_x_broad_domain_matched_quota",
        min_domains_per_class=min_domains_per_class,
        max_e3_token_ratio_delta=max_e3_token_ratio_delta,
        nominal_within_human_class_selection_fraction=nominal_class_selection_fraction,
        population_weight_policy="use_prevalence_inclusion_probability_only",
        open_definition=(
            "human_readiness_class in A/B and scientific_problem_solvedness_level < 4"
        ),
        legacy_solved_level_semantics=(
            "compatibility alias for scientific_problem_solvedness_level"
        ),
        ai_solvedness_used_to_define_open=False,
        open_method_count=sum(
            annotations[row["item_id"]]["human_readiness_class"] in {"A", "B"}
            for row in balanced
        ),
        join_fields=["item_id", "dataset_version"],
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def freeze_retrospective_dataset(
    *,
    candidates_path: Path,
    validated_evidence_path: Path,
    annotations_path: Path,
    output_dir: Path,
    dataset_version: str,
    target_n: int,
    human_review_manifest_path: Path | None = None,
    seed: int = 20260716,
) -> dict[str, Any]:
    candidates = _unique(read_jsonl(candidates_path), "item_id", "retrospective candidates")
    evidence = _unique(read_jsonl(validated_evidence_path), "item_id", "pre-solution evidence")
    annotations = _unique(read_jsonl(annotations_path), "item_id", "retrospective annotations")
    for annotation in annotations.values():
        validate_retrospective_annotation(annotation)
    eligible_ids = sorted(set(candidates) & set(evidence) & set(annotations))
    eligible_ids = [
        item_id
        for item_id in eligible_ids
        if candidates[item_id].get("ai_core_review_status") == "verified"
        and candidates[item_id].get("outcome_packet", {}).get("raw_available") is True
        and annotations[item_id].get("annotation_status") == "included"
    ]
    if len(eligible_ids) < target_n:
        raise R5DataError(f"only {len(eligible_ids)} retrospective items pass all gates; need {target_n}")
    if human_review_manifest_path is None:
        raise R5DataError(
            "retrospective freeze requires an evaluation-eligible review manifest"
        )
    human_manifest = read_json(human_review_manifest_path)
    human_artifacts = human_manifest.get("artifacts") if isinstance(human_manifest, dict) else {}
    human_artifact = (
        (human_artifacts or {}).get("reference_final_annotations")
        or (human_artifacts or {}).get("human_final_annotations")
    )
    reviewer_kind = normalize_space(
        human_manifest.get("reviewer_kind") if isinstance(human_manifest, dict) else ""
    )
    if (
        not isinstance(human_manifest, dict)
        or human_manifest.get("complete") is not True
        or not evaluation_review_provenance_is_eligible(human_manifest)
        or human_manifest.get("output_sha256") != sha256_file(annotations_path)
        or not isinstance(human_artifact, dict)
        or human_artifact.get("sha256") != sha256_file(annotations_path)
        or int(human_manifest.get("reviewed_item_count") or -1) != len(annotations)
    ):
        raise R5DataError(
            "retrospective annotations are not bound to an evaluation-eligible review"
        )
    if (
        reviewer_kind != LLM_DRAFTED_PROXY_REFERENCE_KIND
        and not normalize_space(human_manifest.get("reviewer_qualification"))
    ):
        raise R5DataError("human retrospective review lacks reviewer qualification")
    amendment_record = (human_manifest.get("artifacts") or {}).get(
        "review_policy_amendment"
    ) or {}
    amendment_path: Path | None = None
    if reviewer_kind in {
        HUMAN_VERIFIED_LLM_DRAFTED_KIND,
        LLM_DRAFTED_PROXY_REFERENCE_KIND,
    }:
        amendment_path = Path(normalize_space(amendment_record.get("path")))
        if (
            not amendment_path.exists()
            or amendment_record.get("sha256") != sha256_file(amendment_path)
        ):
            raise R5DataError(
                "mixed-provenance review-policy amendment is missing or hash-mismatched"
            )
    selected_ids = random.Random(seed).sample(eligible_ids, target_n)
    public_rows: list[dict[str, Any]] = []
    hidden_rows: list[dict[str, Any]] = []
    provenance_rows: list[dict[str, Any]] = []
    for item_id in selected_ids:
        candidate = candidates[item_id]
        evidence_row = evidence[item_id]
        annotation = annotations[item_id]
        public = {
            "item_id": item_id,
            "dataset_version": dataset_version,
            "dataset_name": "retrospective_known_positive",
            "broad_domain": normalize_space(annotation.get("broad_domain")),
            "topic_id": normalize_space(annotation.get("topic_id")),
            **{field: evidence_row.get(field, "") for field in (
                "research_question",
                "search_space_evidence",
                "objective_function_evidence",
                "data_or_simulator_evidence",
                "incumbent_bottleneck_evidence",
                "evidence_provenance_and_limitations",
            )},
        }
        hidden = {
            "item_id": item_id,
            "dataset_version": dataset_version,
            "target_first_public_date": candidate["target_first_public_date"],
            "outcome_packet": candidate["outcome_packet"],
            "atomic_contributions": annotation.get("atomic_contributions") or [],
            "ai_core_review_status": candidate["ai_core_review_status"],
        }
        provenance = {
            "item_id": item_id,
            "dataset_version": dataset_version,
            "paper_id": candidate["paper_id"],
            "doi": candidate["doi"],
            "title": candidate["title"],
            "evidence_cutoff": evidence_row["evidence_cutoff"],
            "sources": evidence_row["sources"],
            "freeze_time": now_iso(),
        }
        assert_layer_isolation(public, hidden, provenance)
        public_rows.append(public)
        hidden_rows.append(hidden)
        provenance_rows.append(provenance)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "candidates": candidates_path,
        "validated_evidence": validated_evidence_path,
        "annotations": annotations_path,
        "human_review_manifest": human_review_manifest_path,
        "reference_review_manifest": human_review_manifest_path,
        "public_input": write_jsonl(output_dir / "retrospective_public_input.jsonl", public_rows),
        "hidden_outcomes": write_jsonl(output_dir / "retrospective_hidden_outcomes.jsonl", hidden_rows),
        "provenance": write_jsonl(output_dir / "retrospective_provenance.jsonl", provenance_rows),
    }
    if amendment_path is not None:
        paths["review_policy_amendment"] = amendment_path
    manifest = artifact_manifest(
        paths,
        freeze_version=RETROSPECTIVE_REFERENCE_FREEZE_VERSION,
        dataset_version=dataset_version,
        seed=seed,
        target_n=target_n,
        eligible_before_sampling=len(eligible_ids),
        reference_review_verified=True,
        human_review_verified=(
            reviewer_kind != LLM_DRAFTED_PROXY_REFERENCE_KIND
        ),
        evaluation_gate_eligible=True,
        confirmatory_human_gate_eligible=(
            reviewer_kind == DOMAIN_HUMAN_REVIEWER_KIND
        ),
        model_proxy_only=(
            reviewer_kind == LLM_DRAFTED_PROXY_REFERENCE_KIND
        ),
        reference_reviewer_kind=reviewer_kind,
        human_reviewer_kind=reviewer_kind,
        human_reviewer_id=human_manifest.get("reviewer_id"),
        human_reviewer_qualification=human_manifest.get(
            "reviewer_qualification", ""
        ),
        reference_reviewer_qualification=human_manifest.get(
            "reviewer_qualification", "not_applicable_model_proxy"
        ),
        reviewed_item_count=human_manifest["reviewed_item_count"],
        review_process_note=human_manifest.get("review_process_note", ""),
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest
