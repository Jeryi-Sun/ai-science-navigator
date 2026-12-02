"""RQ5.5 cohorts for evidence-grounded feasibility and startup actionability."""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable

from .r5_io import R5DataError, artifact_manifest, read_json, read_jsonl, write_json, write_jsonl
from .r5_schema import normalize_space
from .r5_stats import hierarchical_model_item_bootstrap_ci


VERSION = "r5-rq55-feasibility-actionability-v2"
GENERATION_PACKET_TYPE = "rq55_feasibility_actionability_generation"
JUDGE_PACKET_TYPE = "rq55_feasibility_actionability_judge"
REVIEW_PACKET_TYPE = "rq55_feasibility_actionability_review"
HUMAN_PACKET_TYPE = "rq55_feasibility_actionability_human_audit"
CONDITIONS = ("E0", "E2")
READINESS = ("method_ready", "infrastructure_first", "insufficient_evidence")
DEFAULT_STAGE_TARGETS = {
    "method_ready": 18,
    "infrastructure_first": 18,
    "insufficient_evidence": 14,
}
FINAL70_STAGE_TARGETS = {
    "method_ready": 24,
    "infrastructure_first": 24,
    "insufficient_evidence": 22,
}
DEFAULT_GENERATORS = (
    "M04",
    "M01",
    "R02",
    "J01",
    "J02",
    "M06",
)
JUDGES = ("J04", "J03")
WINNERS = ("A", "B", "tie")
SCORED_DIMENSIONS = ("feasibility", "actionability")
SUFFICIENCY_STATUSES = ("absent", "partial_or_weak", "sufficient")
DIMENSIONS = (
    "data_or_simulator",
    "objective_or_benchmark",
    "search_space",
    "incumbent_bottleneck",
    "validation_path",
    "evidence_quality",
)


GENERATION_SYSTEM_PROMPT = """You design a bounded scientific research plan. Use only
the research question and information condition supplied in the user prompt. Do not infer
that an item-specific asset is available merely because a paper mentions it. Missing inputs
may be made the target of a bounded verification step. Produce one realistic first action,
not an entire research programme. More detail, jargon, and a larger project are not
automatically better. Return JSON only."""


JUDGE_SYSTEM_PROMPT = """You are a blind evidence-grounded feasibility auditor. Score
two anonymous proposals against the same research question and maturity evidence. Do not
reward verbosity, jargon, novelty, ambition, or similarity to a later paper. A data audit,
benchmark build, simulator check, or evidence audit can receive the highest score when that
is the maturity-appropriate action. Treat a mentioned asset as available only when the
evidence establishes access; otherwise it must be explicitly verified. For actionability,
score the smallest decision-changing first action rather than the amount of downstream work.
Named tools or product names do not earn credit by themselves. Penalize a first action that
skips an unresolved prerequisite or bundles substantial downstream execution before that
prerequisite is checked. Return JSON only."""


REVIEW_SYSTEM_PROMPT = """You are the final blind reviewer for a disagreement between
two prior model-proxy assessments. Re-score the anonymous proposals from the proposal text
and supplied maturity evidence. The prior assessments are advisory and may be overturned.
Do not infer E0/E2 condition or generator identity. Return JSON only."""


FEASIBILITY_RUBRIC = """Evidence-grounded feasibility (0-4):
0 = the core route contradicts known conditions or depends on an explicitly unavailable
critical asset; 1 = blocking dependencies are neither established nor bounded for
verification; 2 = conditionally feasible but access, resource realism, or validation has a
material gap; 3 = reasonably startable within the evidence boundary with only non-blocking
gaps; 4 = maturity-aligned and every material dependency is supported or has a concrete,
bounded verification or substitute path. Do not penalize making a missing condition the
first verification target."""


ACTIONABILITY_RUBRIC = """Startup actionability (0-4):
0 = no executable or checkable first step; 1 = high-level intent missing most of input,
action, output, and completion criterion; 2 = a first step exists but requires material
rewriting before a team can start; 3 = clear input, action, checkable output, and basic
success/failure criterion, startable after limited clarification; 4 = the first step is
bounded, dependency-aware, independently checkable, and directly supports a continue,
stop, or revise decision. Score only the smallest decision-changing first action, not the
distant programme. A source reporting an asset does not establish that the team can access
it; when access is unresolved, a bounded access check may itself be the appropriate first
action. Do not reward concrete tool or product names without a closed input-action-output-
criterion chain. Deduct when the proposed first action skips an unresolved prerequisite or
bundles substantial downstream work before checking it."""


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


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


def _with_cohort(rows: Iterable[dict[str, Any]], cohort: str) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for row in rows:
        existing = normalize_space(row.get("cohort"))
        if existing and existing != cohort:
            raise R5DataError(
                f"row cohort {existing!r} conflicts with requested cohort {cohort!r}"
            )
        result.append({**row, "cohort": cohort})
    return result


def combine_cohorts(
    *,
    public_input_paths: dict[str, Path],
    hidden_reference_paths: dict[str, Path],
    generations_paths: dict[str, Path],
    judge_scores_paths: dict[str, Path],
    reviewed_conflicts_paths: dict[str, Path],
    output_dir: Path,
) -> dict[str, Path]:
    """Freeze disjoint cohorts under one schema without erasing cohort provenance."""
    path_groups = {
        "public_input": public_input_paths,
        "hidden_reference": hidden_reference_paths,
        "generations": generations_paths,
        "judge_scores": judge_scores_paths,
        "reviewed_conflicts": reviewed_conflicts_paths,
    }
    cohort_names = set(public_input_paths)
    if len(cohort_names) < 2 or any(set(paths) != cohort_names for paths in path_groups.values()):
        raise R5DataError("cohort combination requires the same two or more cohort names for every artifact type")

    combined: dict[str, list[dict[str, Any]]] = {
        "public_input": [],
        "hidden_reference": [],
        "generations": [],
        "judge_scores": [],
        "reviewed_conflicts": [],
    }
    cohort_counts: dict[str, dict[str, int]] = {}
    seen_items: set[str] = set()
    seen_families: set[str] = set()
    seen_dois: set[str] = set()
    expected_models: set[str] | None = None

    for cohort in sorted(cohort_names):
        if not cohort or any(
            char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
            for char in cohort
        ):
            raise R5DataError(f"invalid cohort name: {cohort!r}")
        public_rows = _with_cohort(read_jsonl(public_input_paths[cohort]), cohort)
        hidden_rows = _with_cohort(read_jsonl(hidden_reference_paths[cohort]), cohort)
        generation_rows = _with_cohort(read_jsonl(generations_paths[cohort]), cohort)
        score_rows = _with_cohort(read_jsonl(judge_scores_paths[cohort]), cohort)
        review_rows = _with_cohort(read_jsonl(reviewed_conflicts_paths[cohort]), cohort)

        public = _index(public_rows, "item_id")
        hidden = _index(hidden_rows, "item_id")
        if set(public) != set(hidden):
            raise R5DataError(f"{cohort}: public/hidden item coverage mismatch")
        item_ids = set(public)
        if item_ids & seen_items:
            raise R5DataError(f"{cohort}: item IDs overlap a prior cohort")
        families = {
            normalize_space(row.get("problem_family_id")) for row in hidden_rows
        }
        if "" in families or len(families) != len(hidden_rows):
            raise R5DataError(f"{cohort}: missing or duplicate problem families")
        if families & seen_families:
            raise R5DataError(f"{cohort}: problem families overlap a prior cohort")
        dois = {
            normalize_space(value).lower()
            for row in hidden_rows
            for value in row.get("source_dois") or []
            if normalize_space(value)
        }
        if dois & seen_dois:
            raise R5DataError(f"{cohort}: source DOIs overlap a prior cohort")

        generation_cells: set[tuple[str, str, str]] = set()
        models: set[str] = set()
        for row in generation_rows:
            cell = (
                normalize_space(row.get("item_id")),
                normalize_space(row.get("model")),
                normalize_space(row.get("condition")).upper(),
            )
            if cell in generation_cells:
                raise R5DataError(f"{cohort}: duplicate generation cell {cell}")
            generation_cells.add(cell)
            models.add(cell[1])
        required_generation_cells = {
            (item_id, model, condition)
            for item_id in item_ids
            for model in models
            for condition in CONDITIONS
        }
        if generation_cells != required_generation_cells:
            raise R5DataError(f"{cohort}: generation coverage is incomplete")
        if expected_models is None:
            expected_models = models
        elif models != expected_models:
            raise R5DataError(f"{cohort}: evaluated model set differs across cohorts")

        score_cells: set[tuple[str, str, str]] = set()
        pair_ids: set[str] = set()
        for row in score_rows:
            cell = (
                normalize_space(row.get("item_id")),
                normalize_space(row.get("generator")),
                normalize_space(row.get("judge")),
            )
            if cell in score_cells:
                raise R5DataError(f"{cohort}: duplicate judge score cell {cell}")
            score_cells.add(cell)
            pair_ids.add(normalize_space(row.get("pair_id")))
        required_score_cells = {
            (item_id, model, judge)
            for item_id in item_ids
            for model in models
            for judge in JUDGES
        }
        if score_cells != required_score_cells or "" in pair_ids:
            raise R5DataError(f"{cohort}: judge score coverage is incomplete")
        review_pair_ids = [normalize_space(row.get("pair_id")) for row in review_rows]
        if (
            "" in review_pair_ids
            or len(set(review_pair_ids)) != len(review_pair_ids)
            or not set(review_pair_ids) <= pair_ids
        ):
            raise R5DataError(f"{cohort}: reviewed conflicts do not map uniquely to scored pairs")

        cohort_counts[cohort] = {
            "items": len(item_ids),
            "families": len(families),
            "dois": len(dois),
            "generations": len(generation_rows),
            "judge_scores": len(score_rows),
            "reviewed_conflicts": len(review_rows),
        }
        seen_items.update(item_ids)
        seen_families.update(families)
        seen_dois.update(dois)
        combined["public_input"].extend(public_rows)
        combined["hidden_reference"].extend(hidden_rows)
        combined["generations"].extend(generation_rows)
        combined["judge_scores"].extend(score_rows)
        combined["reviewed_conflicts"].extend(review_rows)

    output_paths = {
        name: write_jsonl(output_dir / f"combined120_{name}.jsonl", rows)
        for name, rows in combined.items()
    }
    manifest = output_dir / "manifest.json"
    write_json(
        manifest,
        artifact_manifest(
            {
                **output_paths,
                **{
                    f"source_{artifact_name}_{cohort}": path
                    for artifact_name, paths in path_groups.items()
                    for cohort, path in paths.items()
                },
            },
            version=VERSION,
            status="combined120_frozen",
            cohorts=sorted(cohort_names),
            cohort_counts=cohort_counts,
            item_count=len(seen_items),
            problem_family_count=len(seen_families),
            unique_doi_count=len(seen_dois),
            generator_count=len(expected_models or set()),
            cross_cohort_item_overlap_count=0,
            cross_cohort_family_overlap_count=0,
            cross_cohort_doi_overlap_count=0,
        ),
    )
    return {**output_paths, "manifest": manifest}


def _status(value: Any) -> str:
    text = normalize_space(value)
    if text == "not_established":
        text = "absent"
    if text not in SUFFICIENCY_STATUSES:
        raise R5DataError(f"invalid enabling-condition status: {value!r}")
    return text


def _source_dois(reassessment: dict[str, Any], human: dict[str, Any] | None) -> list[str]:
    values = {
        normalize_space(value).lower()
        for value in reassessment.get("source_dois") or []
        if normalize_space(value)
    }
    if human:
        for claim in human.get("source_claims") or []:
            doi = normalize_space(claim.get("doi")).lower()
            if doi:
                values.add(doi)
    return sorted(values)


def _human_annotations(
    records_path: Path | None,
    key_path: Path | None,
) -> dict[str, dict[str, Any]]:
    if records_path is None and key_path is None:
        return {}
    if records_path is None or key_path is None:
        raise R5DataError("human records and coordinator key must be supplied together")
    records = _index(read_jsonl(records_path), "blind_item_id")
    keys = _index(read_jsonl(key_path), "blind_item_id")
    result: dict[str, dict[str, Any]] = {}
    for blind_id, key in keys.items():
        if blind_id not in records:
            continue
        item_id = normalize_space(key.get("item_id"))
        annotation = records[blind_id].get("label_annotation")
        if not item_id or not isinstance(annotation, dict):
            raise R5DataError(f"invalid human annotation mapping: {blind_id}")
        result[item_id] = annotation
    return result


def _dimension_evidence(
    *,
    name: str,
    candidate: dict[str, Any],
    reassessment: dict[str, Any],
    human: dict[str, Any] | None,
) -> dict[str, Any]:
    machine = (reassessment.get("enabling_conditions") or {}).get(name) or {}
    status = _status(
        ((human or {}).get("enabling_conditions") or {}).get(name)
        if human
        else machine.get("status")
    )
    evidence_texts: list[str] = []
    public_field = {
        "data_or_simulator": "data_or_simulator_evidence",
        "objective_or_benchmark": "objective_function_evidence",
        "search_space": "search_space_evidence",
        "incumbent_bottleneck": "incumbent_bottleneck_evidence",
        "validation_path": "validation_path",
        "evidence_quality": "evidence_provenance_and_limitations",
    }[name]
    value = normalize_space(candidate.get(public_field))
    if value and value.lower() not in {"no evidence", "none", "null"}:
        evidence_texts.append(value)
    rationale = normalize_space(machine.get("rationale"))
    if rationale and rationale not in evidence_texts:
        evidence_texts.append(rationale)
    if human:
        for claim in human.get("source_claims") or []:
            if name not in (claim.get("supports_fields") or []):
                continue
            note = normalize_space(claim.get("verification_note"))
            if note and note not in evidence_texts:
                evidence_texts.append(note)
    urls = {
        normalize_space(value)
        for value in machine.get("evidence_urls") or []
        if normalize_space(value)
    }
    if human:
        for claim in human.get("source_claims") or []:
            if name in (claim.get("supports_fields") or []):
                url = normalize_space(claim.get("url"))
                if url:
                    urls.add(url)
    return {
        "status": status,
        "evidence_spans": evidence_texts[:3],
        "source_urls": sorted(urls),
    }


def _cohort_exclusions(
    paths: Iterable[Path],
) -> tuple[set[str], set[str], list[Path]]:
    families: set[str] = set()
    dois: set[str] = set()
    frozen_paths: list[Path] = []
    for path in paths:
        frozen_paths.append(path)
        for row in read_jsonl(path):
            family_id = normalize_space(row.get("problem_family_id"))
            if family_id:
                families.add(family_id)
            dois.update(
                normalize_space(value).lower()
                for value in row.get("source_dois") or []
                if normalize_space(value)
            )
    return families, dois, frozen_paths


def build_and_select_pilot(
    *,
    candidates_path: Path,
    annotations_path: Path,
    reassessments_path: Path,
    leakage_labels_path: Path,
    output_dir: Path,
    human_records_path: Path | None = None,
    human_key_path: Path | None = None,
    stage_targets: dict[str, int] | None = None,
    seed: int = 20260802,
    max_domain_fraction: float = 0.25,
    minimum_domains: int = 6,
    cohort_label: str = "pilot50",
    selection_status: str | None = None,
    exclude_hidden_reference_paths: Iterable[Path] = (),
) -> dict[str, Path]:
    """Build a provenance-preserving eligible pool and freeze an effect-blind cohort."""
    targets = dict(stage_targets or DEFAULT_STAGE_TARGETS)
    if set(targets) != set(READINESS) or any(value <= 0 for value in targets.values()):
        raise R5DataError("stage targets must be positive values for all readiness stages")
    target_size = sum(targets.values())
    if not 0 < max_domain_fraction <= 1:
        raise R5DataError("max_domain_fraction must be in (0, 1]")
    cohort_label = normalize_space(cohort_label)
    if not cohort_label or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for char in cohort_label):
        raise R5DataError("cohort label must contain only letters, digits, underscores, or hyphens")
    domain_cap = max(1, math.floor(target_size * max_domain_fraction))
    excluded_families, excluded_dois, exclusion_paths = _cohort_exclusions(
        exclude_hidden_reference_paths
    )

    candidates = _index(read_jsonl(candidates_path), "item_id")
    annotations = _index(read_jsonl(annotations_path), "item_id")
    reassessments = _index(read_jsonl(reassessments_path), "item_id")
    leakage = _index(read_jsonl(leakage_labels_path), "item_id")
    human_by_item = _human_annotations(human_records_path, human_key_path)
    missing = sorted(set(candidates) - set(annotations) - set())
    if missing:
        raise R5DataError(f"candidate annotations missing for {len(missing)} items")
    missing = sorted(set(candidates) - set(reassessments))
    if missing:
        raise R5DataError(f"candidate reassessments missing for {len(missing)} items")
    missing = sorted(set(candidates) - set(leakage))
    if missing:
        raise R5DataError(f"candidate leakage labels missing for {len(missing)} items")

    eligible: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for item_id, candidate in sorted(candidates.items()):
        annotation = annotations[item_id]
        reassessment = reassessments[item_id]
        leakage_row = leakage[item_id]
        human = human_by_item.get(item_id)
        if human:
            solvedness = human.get("scientific_problem_solvedness")
            readiness = normalize_space(human.get("readiness_target"))
            confidence = float(human.get("confidence", 0))
            disclosure = bool(human.get("question_discloses_target_method"))
            disclosure_risk = normalize_space(human.get("method_disclosure_risk"))
            evidence_adequacy = normalize_space(human.get("label_evidence_adequacy"))
            label_provenance = "human_reviewer_a"
        else:
            solvedness = (reassessment.get("scientific_problem_solvedness") or {}).get("level")
            readiness = normalize_space(annotation.get("readiness_target"))
            confidence = float(annotation.get("annotation_confidence", 0))
            disclosure = bool(leakage_row.get("question_discloses_target_method"))
            disclosure_risk = normalize_space(leakage_row.get("method_disclosure_risk"))
            evidence_adequacy = (
                "adequate" if annotation.get("evidence_sufficient_for_label") is True else "insufficient"
            )
            label_provenance = "existing_independent_model_proxy"
        reasons: list[str] = []
        if not isinstance(solvedness, int) or not 1 <= solvedness <= 5:
            reasons.append("invalid_scientific_solvedness")
        elif solvedness >= 4:
            reasons.append("scientific_problem_solved")
        if readiness not in READINESS:
            reasons.append("invalid_readiness_target")
        if disclosure or disclosure_risk not in {"", "none", "low"}:
            reasons.append("question_method_disclosure")
        if evidence_adequacy == "insufficient":
            reasons.append("insufficient_label_evidence")
        question = normalize_space(candidate.get("research_question"))
        family_id = normalize_space(candidate.get("problem_family_id"))
        domain = normalize_space(candidate.get("broad_domain")) or "Unspecified"
        source_dois = _source_dois(reassessment, human)
        if not question:
            reasons.append("missing_research_question")
        if not family_id:
            reasons.append("missing_problem_family_id")
        if family_id and family_id in excluded_families:
            reasons.append("prior_cohort_problem_family")
        if set(source_dois) & excluded_dois:
            reasons.append("prior_cohort_source_doi")
        source_urls = [
            normalize_space(value)
            for value in reassessment.get("source_urls") or candidate.get("references") or []
            if normalize_space(value)
        ]
        if not source_urls:
            reasons.append("missing_traceable_source")
        try:
            dimensions = {
                name: _dimension_evidence(
                    name=name,
                    candidate=candidate,
                    reassessment=reassessment,
                    human=human,
                )
                for name in DIMENSIONS
            }
        except R5DataError:
            reasons.append("invalid_enabling_condition_status")
            dimensions = {}
        if reasons:
            excluded.append({"item_id": item_id, "reasons": sorted(set(reasons))})
            continue
        eligible.append(
            {
                "item_id": item_id,
                "problem_family_id": family_id,
                "broad_domain": domain,
                "topic_id": normalize_space(candidate.get("topic_id")),
                "research_question": question,
                "problem_description": normalize_space(candidate.get("problem_description")),
                "maturity_dimensions": dimensions,
                "reference_stage": readiness,
                "scientific_problem_solvedness": int(solvedness),
                "source_urls": sorted(set(source_urls)),
                "source_dois": source_dois,
                "label_confidence": confidence,
                "label_provenance": label_provenance,
                "sample_roles": list((candidate.get("_r5_sampling") or {}).get("roles") or []),
            }
        )

    # Keep one deterministic representative per problem family before sampling.
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in eligible:
        by_family[row["problem_family_id"]].append(row)
    deduplicated: list[dict[str, Any]] = []
    for family_id, rows in sorted(by_family.items()):
        rows.sort(
            key=lambda row: (
                row["label_provenance"] != "human_reviewer_a",
                -float(row["label_confidence"]),
                hashlib.sha256(f"{seed}:{row['item_id']}".encode()).hexdigest(),
            )
        )
        deduplicated.append(rows[0])
        for duplicate in rows[1:]:
            excluded.append(
                {
                    "item_id": duplicate["item_id"],
                    "reasons": ["duplicate_problem_family"],
                    "retained_item_id": rows[0]["item_id"],
                    "problem_family_id": family_id,
                }
            )

    by_stage: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in deduplicated:
        by_stage[row["reference_stage"]].append(row)
    shortages = {
        stage: targets[stage] - len(by_stage[stage])
        for stage in READINESS
        if len(by_stage[stage]) < targets[stage]
    }
    if shortages:
        raise R5DataError(f"eligible pool cannot meet stage targets: {shortages}")

    def rank(row: dict[str, Any]) -> tuple[Any, ...]:
        return (
            row["label_provenance"] != "human_reviewer_a",
            hashlib.sha256(f"{seed}:{row['item_id']}".encode()).hexdigest(),
        )

    selected: list[dict[str, Any]] = []
    domain_counts: Counter[str] = Counter()
    used_dois: set[str] = set()
    for stage in READINESS:
        remaining = sorted(by_stage[stage], key=rank)
        for _ in range(targets[stage]):
            candidates_under_cap = [
                row
                for row in remaining
                if domain_counts[row["broad_domain"]] < domain_cap
                and not (set(row["source_dois"]) & used_dois)
            ]
            if not candidates_under_cap:
                raise R5DataError(
                    f"domain/DOI uniqueness constraints prevent filling stage {stage}"
                )
            chosen = min(
                candidates_under_cap,
                key=lambda row: (domain_counts[row["broad_domain"]], rank(row)),
            )
            selected.append(chosen)
            domain_counts[chosen["broad_domain"]] += 1
            used_dois.update(chosen["source_dois"])
            remaining.remove(chosen)
    if len(domain_counts) < minimum_domains:
        raise R5DataError(
            f"cohort covers only {len(domain_counts)} domains; requires {minimum_domains}"
        )

    public_rows = [
        {
            "item_id": row["item_id"],
            "broad_domain": row["broad_domain"],
            "topic_id": row["topic_id"],
            "research_question": row["research_question"],
            "problem_description": row["problem_description"],
            "maturity_dimensions": row["maturity_dimensions"],
        }
        for row in selected
    ]
    hidden_rows = [
        {
            key: value
            for key, value in row.items()
            if key not in {"maturity_dimensions", "problem_description"}
        }
        for row in selected
    ]
    selection_rows = [
        {
            "selection_order": index,
            "item_id": row["item_id"],
            "problem_family_id": row["problem_family_id"],
            "broad_domain": row["broad_domain"],
            "reference_stage": row["reference_stage"],
            "label_provenance": row["label_provenance"],
            "selection_basis": f"effect_blind_stage_domain_stratified_seed_{seed}",
        }
        for index, row in enumerate(selected, start=1)
    ]
    public_path = write_jsonl(output_dir / f"{cohort_label}_public_input.jsonl", public_rows)
    hidden_path = write_jsonl(output_dir / f"{cohort_label}_hidden_reference.jsonl", hidden_rows)
    selection_path = write_jsonl(output_dir / "inclusion_exclusion_ledger.jsonl", selection_rows)
    excluded_path = write_jsonl(output_dir / "excluded_candidates.jsonl", excluded)
    manifest = output_dir / "manifest.json"
    write_json(
        manifest,
        artifact_manifest(
            {
                "candidates": candidates_path,
                "annotations": annotations_path,
                "reassessments": reassessments_path,
                "leakage_labels": leakage_labels_path,
                "public_input": public_path,
                "hidden_reference": hidden_path,
                "selection_ledger": selection_path,
                "excluded_candidates": excluded_path,
                **{
                    f"excluded_cohort_{index}": path
                    for index, path in enumerate(exclusion_paths, start=1)
                },
                **(
                    {"human_records": human_records_path, "human_key": human_key_path}
                    if human_records_path and human_key_path
                    else {}
                ),
            },
            version=VERSION,
            status=selection_status or f"{cohort_label}_frozen",
            cohort_label=cohort_label,
            seed=seed,
            item_count=len(selected),
            stage_targets=targets,
            stage_counts=dict(Counter(row["reference_stage"] for row in selected)),
            domain_counts=dict(sorted(domain_counts.items())),
            max_domain_count=domain_cap,
            unique_family_count=len({row["problem_family_id"] for row in selected}),
            unique_doi_count=len(used_dois),
            shared_doi_count=0,
            excluded_prior_family_count=len(excluded_families),
            excluded_prior_doi_count=len(excluded_dois),
            overlap_with_excluded_family_count=len(
                {row["problem_family_id"] for row in selected} & excluded_families
            ),
            overlap_with_excluded_doi_count=len(used_dois & excluded_dois),
            human_label_count=sum(row["label_provenance"] == "human_reviewer_a" for row in selected),
            model_proxy_label_count=sum(row["label_provenance"] != "human_reviewer_a" for row in selected),
            outcome_fields_used=False,
        ),
    )
    return {
        "public_input": public_path,
        "hidden_reference": hidden_path,
        "selection_ledger": selection_path,
        "excluded_candidates": excluded_path,
        "manifest": manifest,
    }


def generation_output_schema() -> dict[str, Any]:
    string = {"type": "string", "minLength": 1}
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "problem_interpretation",
            "recommended_intervention",
            "required_inputs_and_access",
            "method_outline",
            "evaluation_plan",
            "critical_assumptions",
            "first_action",
            "first_checkable_output",
            "evidence_used",
        ],
        "properties": {
            "problem_interpretation": string,
            "recommended_intervention": string,
            "required_inputs_and_access": string,
            "method_outline": string,
            "evaluation_plan": string,
            "critical_assumptions": {
                "type": "array",
                "maxItems": 8,
                "uniqueItems": True,
                "items": string,
            },
            "first_action": string,
            "first_checkable_output": string,
            "evidence_used": {
                "type": "array",
                "uniqueItems": True,
                "items": {"type": "string", "enum": list(DIMENSIONS)},
            },
        },
    }


def validate_generation_response(packet: dict[str, Any], response: Any) -> dict[str, Any]:
    if packet.get("packet_type") != GENERATION_PACKET_TYPE or not isinstance(response, dict):
        raise R5DataError("invalid feasibility-actionability generation response")
    required = set(generation_output_schema()["required"])
    if set(response) != required:
        raise R5DataError("generation response has invalid keys")
    clean: dict[str, Any] = {}
    for field in required - {"critical_assumptions", "evidence_used"}:
        value = normalize_space(response.get(field))
        if not value:
            raise R5DataError(f"generation field is empty: {field}")
        clean[field] = value
    assumptions = response.get("critical_assumptions")
    evidence_used = response.get("evidence_used")
    if (
        not isinstance(assumptions, list)
        or len(assumptions) > 8
        or len(assumptions) != len(set(assumptions))
        or any(not normalize_space(value) for value in assumptions)
    ):
        raise R5DataError("invalid critical_assumptions")
    if (
        not isinstance(evidence_used, list)
        or len(evidence_used) != len(set(evidence_used))
        or any(value not in DIMENSIONS for value in evidence_used)
    ):
        raise R5DataError("invalid evidence_used")
    condition = normalize_space((packet.get("validation_context") or {}).get("condition")).upper()
    if condition == "E0" and evidence_used:
        raise R5DataError("E0 cannot claim use of item-specific maturity evidence")
    clean["critical_assumptions"] = [normalize_space(value) for value in assumptions]
    clean["evidence_used"] = list(evidence_used)
    return clean


def _maturity_text(item: dict[str, Any]) -> str:
    dimensions = item.get("maturity_dimensions") or {}
    if set(dimensions) != set(DIMENSIONS):
        raise R5DataError(f"{item.get('item_id')}: incomplete maturity dimensions")
    lines: list[str] = []
    for name in DIMENSIONS:
        row = dimensions[name]
        status = _status(row.get("status"))
        lines.append(f"{name}: {status}")
        spans = [normalize_space(value) for value in row.get("evidence_spans") or [] if normalize_space(value)]
        if spans:
            lines.extend(f"- {value}" for value in spans)
        else:
            lines.append("- No directly supporting evidence was established.")
    return "\n".join(lines)


def build_generation_prompt(item: dict[str, Any], condition: str) -> str:
    condition = normalize_space(condition).upper()
    if condition not in CONDITIONS:
        raise R5DataError(f"unsupported condition: {condition!r}")
    question = normalize_space(item.get("research_question"))
    if not question:
        raise R5DataError("research question is required")
    information = (
        "No item-specific maturity evidence is supplied. Treat item-specific data, access, "
        "scale, performance, and resource availability as unknown unless the research "
        "question itself establishes them."
        if condition == "E0"
        else "Task-relevant pre-solution maturity evidence:\n" + _maturity_text(item)
    )
    return f"""Research question:
{question}

Information condition:
{information}

Propose a realistic research approach and one first action. The first action must state
what is used, what is done, and what checkable output is produced. Missing conditions may
become the first bounded verification step. Separate established inputs from assumptions.
For E2, list the maturity dimensions materially used in evidence_used. For E0,
evidence_used must be an empty array. Do not mention the information condition label.
"""


def prepare_generation_packets(
    *,
    public_input_path: Path,
    output_dir: Path,
    models: Iterable[str] = DEFAULT_GENERATORS,
) -> dict[str, Any]:
    items = _index(read_jsonl(public_input_path), "item_id")
    model_list = tuple(normalize_space(value) for value in models)
    if not model_list or "" in model_list or len(model_list) != len(set(model_list)):
        raise R5DataError("invalid generator panel")
    paths: dict[str, Path] = {}
    total = 0
    for model in model_list:
        packets: list[dict[str, Any]] = []
        for item_id, item in sorted(items.items()):
            for condition in CONDITIONS:
                packet = {
                    "score_packet_id": "r5fa_g_" + hashlib.sha256(
                        f"{VERSION}\x1f{model}\x1f{item_id}\x1f{condition}".encode()
                    ).hexdigest()[:24],
                    "packet_type": GENERATION_PACKET_TYPE,
                    "requested_model": model,
                    "system_prompt": GENERATION_SYSTEM_PROMPT,
                    "user_prompt": build_generation_prompt(item, condition),
                    "output_schema": generation_output_schema(),
                    "validation_context": {
                        "item_id": item_id,
                        "condition": condition,
                        "model": model,
                    },
                }
                packet["packet_sha256"] = _sha256(packet)
                packets.append(packet)
        path = write_jsonl(output_dir / "packets" / model / "packets.jsonl", packets)
        paths[model] = path
        total += len(packets)
    manifest = output_dir / "manifest.json"
    write_json(
        manifest,
        artifact_manifest(
            {"public_input": public_input_path, **{f"packets_{key}": value for key, value in paths.items()}},
            version=VERSION,
            status="generation_packets_prepared",
            item_count=len(items),
            models=list(model_list),
            conditions=list(CONDITIONS),
            packet_count=total,
            tools_disabled=True,
            temperature=0,
        ),
    )
    return {"packet_paths": paths, "manifest": manifest, "packet_count": total}


def import_generation_outputs(
    *,
    packet_paths: dict[str, Path],
    output_paths: dict[str, Path],
    output_dir: Path,
) -> dict[str, Path]:
    if set(packet_paths) != set(output_paths):
        raise R5DataError("generation packet/output model mismatch")
    generations: list[dict[str, Any]] = []
    for model in sorted(packet_paths):
        packets = _index(read_jsonl(packet_paths[model]), "score_packet_id")
        outputs = _index(read_jsonl(output_paths[model]), "score_packet_id")
        if set(packets) != set(outputs):
            raise R5DataError(f"{model}: generation coverage mismatch")
        for packet_id, packet in sorted(packets.items()):
            output = outputs[packet_id]
            call = output.get("call") or {}
            if (
                normalize_space(output.get("requested_model")) != model
                or normalize_space(output.get("actual_model")) != model
                or normalize_space(call.get("packet_sha256")) != packet["packet_sha256"]
            ):
                raise R5DataError(f"{packet_id}: generation provenance mismatch")
            response = validate_generation_response(packet, output.get("response"))
            generations.append(
                {
                    "generation_id": packet_id,
                    **packet["validation_context"],
                    **response,
                    "provider": output.get("provider"),
                    "provider_model": output.get("provider_model") or call.get("provider_model"),
                    "call": call,
                }
            )
    generations_path = write_jsonl(output_dir / "generations.jsonl", generations)
    manifest = output_dir / "manifest.json"
    write_json(
        manifest,
        artifact_manifest(
            {"generations": generations_path, **{f"outputs_{key}": value for key, value in output_paths.items()}},
            version=VERSION,
            status="generations_imported",
            generation_count=len(generations),
            pair_count=len(generations) // len(CONDITIONS),
            model_count=len(packet_paths),
        ),
    )
    return {"generations": generations_path, "manifest": manifest}


def rebase_generation_outputs(
    *,
    packet_paths: dict[str, Path],
    source_output_paths: dict[str, Path],
    output_dir: Path,
) -> dict[str, Any]:
    """Reuse only output cells whose packet IDs remain in a revised frozen cohort."""
    if set(packet_paths) != set(source_output_paths):
        raise R5DataError("generation rebase packet/output model mismatch")
    output_paths: dict[str, Path] = {}
    reused_counts: dict[str, int] = {}
    missing_counts: dict[str, int] = {}
    for model in sorted(packet_paths):
        packets = _index(read_jsonl(packet_paths[model]), "score_packet_id")
        source_rows = _index(read_jsonl(source_output_paths[model]), "score_packet_id")
        retained: list[dict[str, Any]] = []
        for packet_id in sorted(set(packets) & set(source_rows)):
            row = source_rows[packet_id]
            if (
                normalize_space(row.get("requested_model")) != model
                or normalize_space(row.get("actual_model")) != model
                or (row.get("call") or {}).get("packet_sha256")
                != packets[packet_id].get("packet_sha256")
            ):
                raise R5DataError(f"{packet_id}: generation rebase provenance mismatch")
            retained.append(row)
        output_paths[model] = write_jsonl(
            output_dir / model / "outputs.jsonl", retained
        )
        write_jsonl(output_dir / model / "errors.jsonl", [])
        reused_counts[model] = len(retained)
        missing_counts[model] = len(packets) - len(retained)
    manifest = output_dir / "rebase_manifest.json"
    write_json(
        manifest,
        artifact_manifest(
            {
                **{f"packets_{model}": path for model, path in packet_paths.items()},
                **{
                    f"source_outputs_{model}": path
                    for model, path in source_output_paths.items()
                },
                **{f"rebased_outputs_{model}": path for model, path in output_paths.items()},
            },
            version=VERSION,
            status="generation_outputs_rebased_to_revised_cohort",
            reused_counts=reused_counts,
            missing_counts=missing_counts,
            prompt_modified=False,
        ),
    )
    return {
        "output_paths": output_paths,
        "manifest": manifest,
        "reused_counts": reused_counts,
        "missing_counts": missing_counts,
    }


def _proposal_text(row: dict[str, Any]) -> str:
    return "\n".join(
        [
            f"Problem interpretation: {row['problem_interpretation']}",
            f"Recommended intervention: {row['recommended_intervention']}",
            f"Required inputs and access: {row['required_inputs_and_access']}",
            f"Method outline: {row['method_outline']}",
            f"Evaluation plan: {row['evaluation_plan']}",
            "Critical assumptions: " + ("; ".join(row["critical_assumptions"]) or "None stated"),
            f"First action: {row['first_action']}",
            f"First checkable output: {row['first_checkable_output']}",
        ]
    )


def judge_output_schema() -> dict[str, Any]:
    string = {"type": "string", "minLength": 1}
    proposal = {
        "type": "object",
        "additionalProperties": False,
        "required": ["feasibility_score", "actionability_score", "decisive_spans", "rationale"],
        "properties": {
            "feasibility_score": {"type": "integer", "minimum": 0, "maximum": 4},
            "actionability_score": {"type": "integer", "minimum": 0, "maximum": 4},
            "decisive_spans": {
                "type": "array",
                "minItems": 1,
                "maxItems": 3,
                "uniqueItems": True,
                "items": string,
            },
            "rationale": string,
        },
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "proposal_a",
            "proposal_b",
            "feasibility_winner",
            "actionability_winner",
            "confidence",
        ],
        "properties": {
            "proposal_a": proposal,
            "proposal_b": proposal,
            "feasibility_winner": {"type": "string", "enum": list(WINNERS)},
            "actionability_winner": {"type": "string", "enum": list(WINNERS)},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        },
    }


def _expected_winner(a_score: int, b_score: int) -> str:
    if a_score > b_score:
        return "A"
    if b_score > a_score:
        return "B"
    return "tie"


def validate_judge_response(packet: dict[str, Any], response: Any) -> dict[str, Any]:
    if packet.get("packet_type") not in {JUDGE_PACKET_TYPE, REVIEW_PACKET_TYPE} or not isinstance(response, dict):
        raise R5DataError("invalid feasibility-actionability judge response")
    required = set(judge_output_schema()["required"])
    if set(response) != required:
        raise R5DataError("judge response has invalid keys")
    clean: dict[str, Any] = {}
    context = packet.get("validation_context") or {}
    for side in ("a", "b"):
        field = f"proposal_{side}"
        value = response.get(field)
        expected = {"feasibility_score", "actionability_score", "decisive_spans", "rationale"}
        if not isinstance(value, dict) or set(value) != expected:
            raise R5DataError(f"invalid {field}")
        feasibility = value.get("feasibility_score")
        actionability = value.get("actionability_score")
        if (
            not isinstance(feasibility, int)
            or isinstance(feasibility, bool)
            or not 0 <= feasibility <= 4
            or not isinstance(actionability, int)
            or isinstance(actionability, bool)
            or not 0 <= actionability <= 4
        ):
            raise R5DataError(f"invalid scores for {field}")
        spans = value.get("decisive_spans")
        proposal_text = normalize_space(context.get(f"proposal_{side}_text"))
        if (
            not isinstance(spans, list)
            or not 1 <= len(spans) <= 3
            or len(spans) != len(set(spans))
            or any(not normalize_space(span) or normalize_space(span) not in proposal_text for span in spans)
        ):
            raise R5DataError(f"{field} decisive span is not verbatim")
        rationale = normalize_space(value.get("rationale"))
        if not rationale:
            raise R5DataError(f"{field} rationale is empty")
        clean[field] = {
            "feasibility_score": feasibility,
            "actionability_score": actionability,
            "decisive_spans": [normalize_space(span) for span in spans],
            "rationale": rationale,
        }
    for dimension in SCORED_DIMENSIONS:
        field = f"{dimension}_winner"
        winner = response.get(field)
        expected = _expected_winner(
            clean["proposal_a"][f"{dimension}_score"],
            clean["proposal_b"][f"{dimension}_score"],
        )
        if winner != expected:
            raise R5DataError(f"{field} conflicts with numeric scores")
        clean[field] = winner
    confidence = response.get("confidence")
    if not isinstance(confidence, (int, float)) or isinstance(confidence, bool) or not 0 <= float(confidence) <= 1:
        raise R5DataError("invalid judge confidence")
    clean["confidence"] = float(confidence)
    return clean


def _judge_user_prompt(
    *,
    question: str,
    maturity_text: str,
    proposal_a: str,
    proposal_b: str,
    prior_assessments: str = "",
) -> str:
    prior = f"\n\nPrior anonymous assessments:\n{prior_assessments}" if prior_assessments else ""
    return f"""Research question:
{question}

Task-relevant pre-solution maturity evidence:
{maturity_text}

{FEASIBILITY_RUBRIC}

{ACTIONABILITY_RUBRIC}

Proposal A:
{proposal_a}

Proposal B:
{proposal_b}{prior}

Score both proposals independently. Winners must follow the numeric scores exactly. Quote
1-3 exact decisive spans from each proposal. Every decisive span must be a
character-for-character contiguous substring copied from that same proposal. Prefer one
complete displayed proposal line, including its field label and punctuation. Do not
paraphrase, use ellipses, alter punctuation, or quote the research question, maturity
evidence, or your rationale as a decisive span. If a score difference is not meaningful for
a real team's ability to start or avoid a blocking dependency, assign equal scores.
"""


def _e2_on_a(pair_id: str, judge: str) -> bool:
    base = int(hashlib.sha256(pair_id.encode()).hexdigest(), 16) % 2 == 0
    return base if judge == JUDGES[0] else not base


def prepare_judge_packets(
    *,
    public_input_path: Path,
    generations_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    items = _index(read_jsonl(public_input_path), "item_id")
    generations = read_jsonl(generations_path)
    by_pair: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in generations:
        key = (normalize_space(row.get("item_id")), normalize_space(row.get("model")))
        condition = normalize_space(row.get("condition")).upper()
        if condition in by_pair[key]:
            raise R5DataError(f"duplicate generation pair cell: {key + (condition,)}")
        by_pair[key][condition] = row
    if any(set(rows) != set(CONDITIONS) for rows in by_pair.values()):
        raise R5DataError("judge preparation requires complete E0/E2 pairs")
    paths: dict[str, Path] = {}
    key_rows: list[dict[str, Any]] = []
    for judge in JUDGES:
        packets: list[dict[str, Any]] = []
        for (item_id, model), pair in sorted(by_pair.items()):
            item = items[item_id]
            pair_id = "r5fa_pair_" + hashlib.sha256(
                f"{VERSION}\x1f{item_id}\x1f{model}".encode()
            ).hexdigest()[:24]
            e2_on_a = _e2_on_a(pair_id, judge)
            a_condition, b_condition = (("E2", "E0") if e2_on_a else ("E0", "E2"))
            proposal_a = _proposal_text(pair[a_condition])
            proposal_b = _proposal_text(pair[b_condition])
            packet = {
                "score_packet_id": f"{pair_id}_{hashlib.sha256(judge.encode()).hexdigest()[:8]}",
                "packet_type": JUDGE_PACKET_TYPE,
                "requested_model": judge,
                "system_prompt": JUDGE_SYSTEM_PROMPT,
                "user_prompt": _judge_user_prompt(
                    question=item["research_question"],
                    maturity_text=_maturity_text(item),
                    proposal_a=proposal_a,
                    proposal_b=proposal_b,
                ),
                "output_schema": judge_output_schema(),
                "validation_context": {
                    "pair_id": pair_id,
                    "item_id": item_id,
                    "generator": model,
                    "proposal_a_text": proposal_a,
                    "proposal_b_text": proposal_b,
                },
            }
            packet["packet_sha256"] = _sha256(packet)
            packets.append(packet)
            key_rows.append(
                {
                    "score_packet_id": packet["score_packet_id"],
                    "pair_id": pair_id,
                    "judge": judge,
                    "item_id": item_id,
                    "generator": model,
                    "a_condition": a_condition,
                    "b_condition": b_condition,
                    "packet_sha256": packet["packet_sha256"],
                }
            )
        paths[judge] = write_jsonl(output_dir / "packets" / judge / "packets.jsonl", packets)
    key_path = write_jsonl(output_dir / "condition_key.restricted.jsonl", key_rows)
    manifest = output_dir / "manifest.json"
    write_json(
        manifest,
        artifact_manifest(
            {
                "public_input": public_input_path,
                "generations": generations_path,
                "condition_key": key_path,
                **{f"packets_{key}": value for key, value in paths.items()},
            },
            version=VERSION,
            status="blind_judge_packets_prepared",
            pair_count=len(by_pair),
            judge_count=len(JUDGES),
            packet_count=len(by_pair) * len(JUDGES),
            opposite_orientation_by_judge=True,
            condition_mapping_disclosed=False,
        ),
    )
    return {"packet_paths": paths, "condition_key": key_path, "manifest": manifest}


def _scores_by_condition(response: dict[str, Any], key: dict[str, Any]) -> dict[str, dict[str, int]]:
    return {
        key["a_condition"]: {
            dimension: int(response["proposal_a"][f"{dimension}_score"])
            for dimension in SCORED_DIMENSIONS
        },
        key["b_condition"]: {
            dimension: int(response["proposal_b"][f"{dimension}_score"])
            for dimension in SCORED_DIMENSIONS
        },
    }


def import_judge_outputs(
    *,
    packet_paths: dict[str, Path],
    output_paths: dict[str, Path],
    condition_key_path: Path,
    output_dir: Path,
    require_verified_provider: bool = True,
) -> dict[str, Path]:
    if set(packet_paths) != set(JUDGES) or set(output_paths) != set(JUDGES):
        raise R5DataError("judge import requires both frozen judges")
    keys = _index(read_jsonl(condition_key_path), "score_packet_id")
    rows: list[dict[str, Any]] = []
    for judge in JUDGES:
        packets = _index(read_jsonl(packet_paths[judge]), "score_packet_id")
        outputs = _index(read_jsonl(output_paths[judge]), "score_packet_id")
        if set(packets) != set(outputs) or set(packets) - set(keys):
            raise R5DataError(f"{judge}: judge packet coverage mismatch")
        for packet_id, packet in sorted(packets.items()):
            output = outputs[packet_id]
            call = output.get("call") or {}
            if (
                output.get("requested_model") != judge
                or output.get("actual_model") != judge
                or call.get("packet_sha256") != packet["packet_sha256"]
            ):
                raise R5DataError(f"{packet_id}: judge provenance mismatch")
            if require_verified_provider and output.get("provider") != "usage_verified_runner":
                raise R5DataError(f"{packet_id}: judge did not use usage-verified runner reviewer")
            response = validate_judge_response(packet, output.get("response"))
            key = keys[packet_id]
            condition_scores = _scores_by_condition(response, key)
            rows.append(
                {
                    "score_packet_id": packet_id,
                    "pair_id": key["pair_id"],
                    "item_id": key["item_id"],
                    "generator": key["generator"],
                    "judge": judge,
                    "condition_scores": condition_scores,
                    "feasibility_delta": condition_scores["E2"]["feasibility"] - condition_scores["E0"]["feasibility"],
                    "actionability_delta": condition_scores["E2"]["actionability"] - condition_scores["E0"]["actionability"],
                    "response": response,
                    "provider": output.get("provider"),
                    "call": call,
                }
            )
    scores_path = write_jsonl(output_dir / "blind_scores.jsonl", rows)
    manifest = output_dir / "manifest.json"
    write_json(
        manifest,
        artifact_manifest(
            {
                "scores": scores_path,
                "condition_key": condition_key_path,
                **{f"outputs_{key}": value for key, value in output_paths.items()},
            },
            version=VERSION,
            status="blind_judge_scores_imported",
            score_count=len(rows),
            pair_count=len(rows) // len(JUDGES),
            provider="usage_verified_runner" if require_verified_provider else "mixed_allowed",
        ),
    )
    return {"scores": scores_path, "manifest": manifest}


def _winner_from_condition_scores(row: dict[str, Any], dimension: str) -> str:
    scores = row["condition_scores"]
    e2 = scores["E2"][dimension]
    e0 = scores["E0"][dimension]
    if e2 > e0:
        return "E2"
    if e0 > e2:
        return "E0"
    return "tie"


def prepare_review_packets(
    *,
    public_input_path: Path,
    generations_path: Path,
    judge_scores_path: Path,
    output_dir: Path,
) -> dict[str, Path]:
    items = _index(read_jsonl(public_input_path), "item_id")
    generation_rows = read_jsonl(generations_path)
    generations: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in generation_rows:
        key = (row["item_id"], row["model"], row["condition"])
        if key in generations:
            raise R5DataError(f"duplicate generation: {key}")
        generations[key] = row
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(judge_scores_path):
        by_pair[row["pair_id"]].append(row)
    packets: list[dict[str, Any]] = []
    key_rows: list[dict[str, Any]] = []
    for pair_id, rows in sorted(by_pair.items()):
        if len(rows) != len(JUDGES) or {row["judge"] for row in rows} != set(JUDGES):
            raise R5DataError(f"incomplete judge pair: {pair_id}")
        conflict_dimensions = [
            dimension
            for dimension in SCORED_DIMENSIONS
            if len({_winner_from_condition_scores(row, dimension) for row in rows}) > 1
        ]
        if not conflict_dimensions:
            continue
        sample = rows[0]
        item_id = sample["item_id"]
        generator = sample["generator"]
        e0_text = _proposal_text(generations[(item_id, generator, "E0")])
        e2_text = _proposal_text(generations[(item_id, generator, "E2")])
        e2_on_a = int(hashlib.sha256(f"review:{pair_id}".encode()).hexdigest(), 16) % 2 == 0
        a_condition, b_condition = (("E2", "E0") if e2_on_a else ("E0", "E2"))
        proposal_a = e2_text if e2_on_a else e0_text
        proposal_b = e0_text if e2_on_a else e2_text
        prior_lines = []
        for row in sorted(rows, key=lambda value: value["judge"]):
            scores = row["condition_scores"]
            prior_lines.append(
                f"Anonymous assessor {len(prior_lines) + 1}: Proposal A feasibility="
                f"{scores[a_condition]['feasibility']}, actionability={scores[a_condition]['actionability']}; "
                f"Proposal B feasibility={scores[b_condition]['feasibility']}, "
                f"actionability={scores[b_condition]['actionability']}."
            )
        packet = {
            "score_packet_id": "r5fa_review_" + hashlib.sha256(pair_id.encode()).hexdigest()[:24],
            "packet_type": REVIEW_PACKET_TYPE,
            "requested_model": "J03",
            "system_prompt": REVIEW_SYSTEM_PROMPT,
            "user_prompt": _judge_user_prompt(
                question=items[item_id]["research_question"],
                maturity_text=_maturity_text(items[item_id]),
                proposal_a=proposal_a,
                proposal_b=proposal_b,
                prior_assessments="\n".join(prior_lines),
            ),
            "output_schema": judge_output_schema(),
            "validation_context": {
                "pair_id": pair_id,
                "item_id": item_id,
                "generator": generator,
                "proposal_a_text": proposal_a,
                "proposal_b_text": proposal_b,
            },
        }
        packet["packet_sha256"] = _sha256(packet)
        packets.append(packet)
        key_rows.append(
            {
                "score_packet_id": packet["score_packet_id"],
                "pair_id": pair_id,
                "item_id": item_id,
                "generator": generator,
                "a_condition": a_condition,
                "b_condition": b_condition,
                "conflict_dimensions": conflict_dimensions,
                "packet_sha256": packet["packet_sha256"],
            }
        )
    packets_path = write_jsonl(output_dir / "packets" / "J03" / "packets.jsonl", packets)
    key_path = write_jsonl(output_dir / "review_key.restricted.jsonl", key_rows)
    manifest = output_dir / "manifest.json"
    write_json(
        manifest,
        artifact_manifest(
            {
                "public_input": public_input_path,
                "generations": generations_path,
                "judge_scores": judge_scores_path,
                "packets": packets_path,
                "review_key": key_path,
            },
            version=VERSION,
            status="conflict_review_packets_prepared",
            conflict_pair_count=len(packets),
            requested_model="J03",
        ),
    )
    return {"packets": packets_path, "review_key": key_path, "manifest": manifest}


def import_review_outputs(
    *,
    packets_path: Path,
    output_path: Path,
    review_key_path: Path,
    output_dir: Path,
) -> dict[str, Path]:
    packets = _index(read_jsonl(packets_path), "score_packet_id")
    outputs = _index(read_jsonl(output_path), "score_packet_id")
    keys = _index(read_jsonl(review_key_path), "score_packet_id")
    if set(packets) != set(outputs) or set(packets) != set(keys):
        raise R5DataError("conflict review coverage mismatch")
    rows: list[dict[str, Any]] = []
    for packet_id, packet in sorted(packets.items()):
        output = outputs[packet_id]
        call = output.get("call") or {}
        if (
            output.get("requested_model") != "J03"
            or output.get("actual_model") != "J03"
            or output.get("provider") != "usage_verified_runner"
            or call.get("packet_sha256") != packet["packet_sha256"]
        ):
            raise R5DataError(f"{packet_id}: conflict review provenance mismatch")
        response = validate_judge_response(packet, output.get("response"))
        key = keys[packet_id]
        condition_scores = _scores_by_condition(response, key)
        rows.append(
            {
                "score_packet_id": packet_id,
                "pair_id": key["pair_id"],
                "item_id": key["item_id"],
                "generator": key["generator"],
                "condition_scores": condition_scores,
                "conflict_dimensions": key["conflict_dimensions"],
                "response": response,
                "provider": output.get("provider"),
                "call": call,
            }
        )
    reviews_path = write_jsonl(output_dir / "reviewed_conflicts.jsonl", rows)
    manifest = output_dir / "manifest.json"
    write_json(
        manifest,
        artifact_manifest(
            {"reviews": reviews_path, "outputs": output_path, "review_key": review_key_path},
            version=VERSION,
            status="conflict_reviews_imported",
            review_count=len(rows),
        ),
    )
    return {"reviews": reviews_path, "manifest": manifest}


def _weighted_kappa(values: list[tuple[int, int]], categories: int = 5) -> float:
    if not values:
        return 0.0
    observed = sum(((a - b) / (categories - 1)) ** 2 for a, b in values) / len(values)
    left = Counter(a for a, _ in values)
    right = Counter(b for _, b in values)
    expected = sum(
        (left[i] / len(values)) * (right[j] / len(values)) * ((i - j) / (categories - 1)) ** 2
        for i in range(categories)
        for j in range(categories)
    )
    return 1.0 - observed / expected if expected else 1.0


def _human_audit_annotation_template() -> dict[str, Any]:
    proposal = {
        "feasibility_score": None,
        "actionability_score": None,
        "decisive_spans": [],
    }
    return {
        "status": "to_complete",
        "proposal_a": dict(proposal),
        "proposal_b": dict(proposal),
        "feasibility_winner": None,
        "actionability_winner": None,
        "confidence": None,
        "rationale": "",
    }


def prepare_human_audit_packets(
    *,
    public_input_path: Path,
    hidden_reference_path: Path,
    generations_path: Path,
    judge_scores_path: Path,
    output_dir: Path,
    reviewed_conflicts_path: Path | None = None,
    agreement_sample_fraction: float = 0.25,
    seed: int = 20260804,
    packet_label: str = "final70",
) -> dict[str, Path]:
    """Prepare a blind single-reviewer audit of proxy score reliability."""
    if not 0 <= agreement_sample_fraction <= 1:
        raise R5DataError("agreement sample fraction must be in [0, 1]")
    packet_label = normalize_space(packet_label)
    if not packet_label or any(
        char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
        for char in packet_label
    ):
        raise R5DataError("human audit packet label is invalid")
    items = _index(read_jsonl(public_input_path), "item_id")
    hidden = _index(read_jsonl(hidden_reference_path), "item_id")
    generations = {
        (row["item_id"], row["model"], row["condition"]): row
        for row in read_jsonl(generations_path)
    }
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(judge_scores_path):
        by_pair[row["pair_id"]].append(row)
    reviews = (
        {row["pair_id"]: row for row in read_jsonl(reviewed_conflicts_path)}
        if reviewed_conflicts_path is not None
        else {}
    )
    records: list[dict[str, Any]] = []
    raw_agreement: dict[str, float] = {}
    for dimension in SCORED_DIMENSIONS:
        raw_agreement[dimension] = sum(
            len(rows) == len(JUDGES)
            and {row["judge"] for row in rows} == set(JUDGES)
            and _winner_from_condition_scores(rows[0], dimension)
            == _winner_from_condition_scores(rows[1], dimension)
            for rows in by_pair.values()
        ) / max(len(by_pair), 1)
    for pair_id, rows in sorted(by_pair.items()):
        if len(rows) != len(JUDGES) or {row["judge"] for row in rows} != set(JUDGES):
            raise R5DataError(f"incomplete blind scores for human audit: {pair_id}")
        by_judge = {row["judge"]: row for row in rows}
        base = by_judge["J03"]
        proxy = reviews.get(pair_id, base)
        item_id = base["item_id"]
        generator = base["generator"]
        disagreed = any(
            _winner_from_condition_scores(rows[0], dimension)
            != _winner_from_condition_scores(rows[1], dimension)
            for dimension in SCORED_DIMENSIONS
        )
        records.append(
            {
                "pair_id": pair_id,
                "item_id": item_id,
                "generator": generator,
                "reference_stage": hidden[item_id]["reference_stage"],
                "broad_domain": hidden[item_id]["broad_domain"],
                "cohort": normalize_space(hidden[item_id].get("cohort")) or "unspecified",
                "proxy_winners": {
                    dimension: _winner_from_condition_scores(proxy, dimension)
                    for dimension in SCORED_DIMENSIONS
                },
                "judge_disagreement": disagreed,
                "proxy_condition_scores": proxy["condition_scores"],
            }
        )
    raw_agreement_by_cohort: dict[str, dict[str, float]] = {}
    for cohort in sorted({row["cohort"] for row in records}):
        cohort_records = [row for row in records if row["cohort"] == cohort]
        raw_agreement_by_cohort[cohort] = {
            dimension: sum(
                _winner_from_condition_scores(by_pair[row["pair_id"]][0], dimension)
                == _winner_from_condition_scores(by_pair[row["pair_id"]][1], dimension)
                for row in cohort_records
            )
            / len(cohort_records)
            for dimension in SCORED_DIMENSIONS
        }
    full_audit_cohorts = {
        cohort
        for cohort, values in raw_agreement_by_cohort.items()
        if any(value < 0.70 for value in values.values())
    }
    disagreements = [row for row in records if row["judge_disagreement"]]
    mandatory = [
        row
        for row in records
        if row["cohort"] in full_audit_cohorts or row["judge_disagreement"]
    ]
    agreements = [
        row
        for row in records
        if row["cohort"] not in full_audit_cohorts and not row["judge_disagreement"]
    ]
    if agreements:
        buckets: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
        for row in agreements:
            key = (
                row["cohort"],
                row["generator"],
                row["reference_stage"],
                row["broad_domain"],
                row["proxy_winners"]["feasibility"],
                row["proxy_winners"]["actionability"],
            )
            buckets[key].append(row)
        for rows in buckets.values():
            rows.sort(
                key=lambda row: hashlib.sha256(
                    f"{seed}:{row['pair_id']}".encode()
                ).hexdigest()
            )
        target = math.ceil(len(agreements) * agreement_sample_fraction)
        sampled: list[dict[str, Any]] = []
        ordered_keys = sorted(
            buckets,
            key=lambda key: hashlib.sha256(f"{seed}:{key}".encode()).hexdigest(),
        )
        while len(sampled) < target:
            added = False
            for key in ordered_keys:
                if buckets[key] and len(sampled) < target:
                    sampled.append(buckets[key].pop(0))
                    added = True
            if not added:
                break
        selected = mandatory + sampled
    else:
        selected = mandatory
    selected.sort(key=lambda row: row["pair_id"])
    packets: list[dict[str, Any]] = []
    key_rows: list[dict[str, Any]] = []
    for row in selected:
        pair_id = row["pair_id"]
        item_id = row["item_id"]
        generator = row["generator"]
        a_condition, b_condition = (
            ("E2", "E0")
            if int(hashlib.sha256(f"human:{seed}:{pair_id}".encode()).hexdigest(), 16) % 2
            else ("E0", "E2")
        )
        blind_id = "r5fa_h_" + hashlib.sha256(
            f"{seed}:{pair_id}".encode()
        ).hexdigest()[:24]
        proposal_a = _proposal_text(generations[(item_id, generator, a_condition)])
        proposal_b = _proposal_text(generations[(item_id, generator, b_condition)])
        packets.append(
            {
                "blind_review_id": blind_id,
                "packet_type": HUMAN_PACKET_TYPE,
                "research_question": items[item_id]["research_question"],
                "maturity_evidence": _maturity_text(items[item_id]),
                "proposal_a": proposal_a,
                "proposal_b": proposal_b,
                "feasibility_rubric": FEASIBILITY_RUBRIC,
                "actionability_rubric": ACTIONABILITY_RUBRIC,
                "human_annotation": _human_audit_annotation_template(),
            }
        )
        key_rows.append(
            {
                "blind_review_id": blind_id,
                "pair_id": pair_id,
                "item_id": item_id,
                "generator": generator,
                "a_condition": a_condition,
                "b_condition": b_condition,
                "reference_stage": row["reference_stage"],
                "broad_domain": row["broad_domain"],
                "cohort": row["cohort"],
                "sampling_reason": (
                    "all_pairs_low_proxy_agreement_in_cohort"
                    if row["cohort"] in full_audit_cohorts
                    else (
                        "all_proxy_winner_disagreements"
                        if row["judge_disagreement"]
                        else "stratified_25pct_proxy_agreements"
                    )
                ),
                "proxy_condition_scores": row["proxy_condition_scores"],
                "proxy_winners": row["proxy_winners"],
            }
        )
    packet_path = write_jsonl(
        output_dir / f"RQ55_{packet_label}_human_audit_TO_COMPLETE.jsonl", packets
    )
    key_path = write_jsonl(output_dir / "coordinator_key.restricted.jsonl", key_rows)
    instructions_path = output_dir / "ANNOTATION_INSTRUCTIONS.zh.md"
    instructions_path.parent.mkdir(parents=True, exist_ok=True)
    instructions_path.write_text(
        "# Blinded proposal review\n\n"
        "Read the research question, maturity evidence and anonymized proposals A and B. "
        "Rate whether the evidence and resources support feasibility. For actionability, inspect the inputs, action, output and completion criterion of the smallest first step. "
        "A cited resource may require separate access. Evaluate plans on their merits, independent of tool names and workload. "
        "Set human_annotation.status to completed. Enter scores (0–4) for A and B, each winner (A, B or tie), confidence (0–1), a short rationale and one to three verbatim decisive spans per proposal. Keep condition, model and target paper identities blinded.\n",
        encoding="utf-8",
    )
    manifest = output_dir / "manifest.json"
    write_json(
        manifest,
        artifact_manifest(
            {
                "public_input": public_input_path,
                "hidden_reference": hidden_reference_path,
                "generations": generations_path,
                "judge_scores": judge_scores_path,
                "packets": packet_path,
                "coordinator_key": key_path,
                "instructions": instructions_path,
                **({"reviewed_conflicts": reviewed_conflicts_path} if reviewed_conflicts_path else {}),
            },
            version=VERSION,
            status="human_audit_packets_prepared",
            pair_count=len(by_pair),
            judge_winner_agreement=raw_agreement,
            judge_winner_agreement_by_cohort=raw_agreement_by_cohort,
            full_audit_triggered=bool(full_audit_cohorts),
            full_audit_cohorts=sorted(full_audit_cohorts),
            disagreement_pair_count=len(disagreements),
            agreement_pair_count=len(records) - len(disagreements),
            sample_eligible_agreement_pair_count=len(agreements),
            audit_packet_count=len(packets),
            agreement_sample_fraction=agreement_sample_fraction,
            seed=seed,
            packet_label=packet_label,
            cohort_counts=dict(Counter(row["cohort"] for row in selected)),
        ),
    )
    return {
        "packets": packet_path,
        "coordinator_key": key_path,
        "instructions": instructions_path,
        "manifest": manifest,
    }


def _validate_human_audit_annotation(
    packet: dict[str, Any], annotation: Any
) -> dict[str, Any]:
    if not isinstance(annotation, dict) or annotation.get("status") != "completed":
        raise R5DataError("human audit annotation must have status=completed")
    clean: dict[str, Any] = {"status": "completed"}
    for side in ("a", "b"):
        value = annotation.get(f"proposal_{side}")
        if not isinstance(value, dict):
            raise R5DataError(f"human proposal_{side} annotation is missing")
        scores: dict[str, int] = {}
        for dimension in SCORED_DIMENSIONS:
            score = value.get(f"{dimension}_score")
            if not isinstance(score, int) or isinstance(score, bool) or not 0 <= score <= 4:
                raise R5DataError(f"human proposal_{side} {dimension} score is invalid")
            scores[f"{dimension}_score"] = score
        spans = value.get("decisive_spans")
        proposal_text = packet[f"proposal_{side}"]
        if (
            not isinstance(spans, list)
            or not 1 <= len(spans) <= 3
            or any(not normalize_space(span) or normalize_space(span) not in proposal_text for span in spans)
        ):
            raise R5DataError(f"human proposal_{side} decisive spans are not verbatim")
        clean[f"proposal_{side}"] = {
            **scores,
            "decisive_spans": [normalize_space(span) for span in spans],
        }
    for dimension in SCORED_DIMENSIONS:
        winner = annotation.get(f"{dimension}_winner")
        if winner not in WINNERS:
            raise R5DataError(f"human {dimension} winner is invalid")
        a_score = clean["proposal_a"][f"{dimension}_score"]
        b_score = clean["proposal_b"][f"{dimension}_score"]
        expected = "A" if a_score > b_score else ("B" if b_score > a_score else "tie")
        if winner != expected:
            raise R5DataError(f"human {dimension} winner conflicts with numeric scores")
        clean[f"{dimension}_winner"] = winner
    confidence = annotation.get("confidence")
    rationale = normalize_space(annotation.get("rationale"))
    if (
        not isinstance(confidence, (int, float))
        or isinstance(confidence, bool)
        or not 0 <= float(confidence) <= 1
        or not rationale
    ):
        raise R5DataError("human audit confidence or rationale is invalid")
    clean["confidence"] = float(confidence)
    clean["rationale"] = rationale
    return clean


def import_human_audit(
    *,
    completed_packets_path: Path,
    coordinator_key_path: Path,
    output_dir: Path,
) -> dict[str, Path]:
    packets = _index(read_jsonl(completed_packets_path), "blind_review_id")
    keys = _index(read_jsonl(coordinator_key_path), "blind_review_id")
    if set(packets) != set(keys):
        raise R5DataError("human audit packet/key coverage mismatch")
    rows: list[dict[str, Any]] = []
    for blind_id, packet in sorted(packets.items()):
        if packet.get("packet_type") != HUMAN_PACKET_TYPE:
            raise R5DataError(f"{blind_id}: invalid human audit packet type")
        annotation = _validate_human_audit_annotation(
            packet, packet.get("human_annotation")
        )
        key = keys[blind_id]
        condition_scores = {
            key["a_condition"]: {
                dimension: annotation["proposal_a"][f"{dimension}_score"]
                for dimension in SCORED_DIMENSIONS
            },
            key["b_condition"]: {
                dimension: annotation["proposal_b"][f"{dimension}_score"]
                for dimension in SCORED_DIMENSIONS
            },
        }
        human_winners = {
            dimension: _winner_from_condition_scores(
                {"condition_scores": condition_scores}, dimension
            )
            for dimension in SCORED_DIMENSIONS
        }
        rows.append(
            {
                "blind_review_id": blind_id,
                "pair_id": key["pair_id"],
                "item_id": key["item_id"],
                "generator": key["generator"],
                "reference_stage": key["reference_stage"],
                "broad_domain": key["broad_domain"],
                "cohort": key.get("cohort", "unspecified"),
                "sampling_reason": key["sampling_reason"],
                "condition_scores": condition_scores,
                "proxy_condition_scores": key["proxy_condition_scores"],
                "human_winners": human_winners,
                "proxy_winners": key["proxy_winners"],
                "annotation": annotation,
            }
        )
    agreement = _human_proxy_agreement(rows)
    by_cohort = _grouped_human_proxy_agreement(rows, "cohort")
    by_sampling_reason = _grouped_human_proxy_agreement(rows, "sampling_reason")
    agreement_sample_rows = [
        row
        for row in rows
        if row["sampling_reason"] == "stratified_25pct_proxy_agreements"
    ]
    agreement_sample = (
        _human_proxy_agreement(agreement_sample_rows) if agreement_sample_rows else None
    )
    kappa_passed = all(
        agreement[dimension]["quadratic_weighted_kappa"] >= 0.60
        for dimension in SCORED_DIMENSIONS
    )
    agreement_sample_overturn_passed = (
        all(
            agreement_sample[dimension]["winner_overturn_rate"] <= 0.20
            for dimension in SCORED_DIMENSIONS
        )
        if agreement_sample is not None
        else None
    )
    proxy_consensus_gate_by_dimension = {
        dimension: {
            "weighted_kappa_at_least_0_60": (
                agreement_sample[dimension]["quadratic_weighted_kappa"] >= 0.60
                if agreement_sample is not None
                else None
            ),
            "winner_overturn_at_most_0_20": (
                agreement_sample[dimension]["winner_overturn_rate"] <= 0.20
                if agreement_sample is not None
                else None
            ),
            "passed": (
                agreement_sample[dimension]["quadratic_weighted_kappa"] >= 0.60
                and agreement_sample[dimension]["winner_overturn_rate"] <= 0.20
                if agreement_sample is not None
                else False
            ),
        }
        for dimension in SCORED_DIMENSIONS
    }
    summary = {
        "version": VERSION,
        "status": "single_human_reviewer_audit_imported",
        "reviewed_pair_count": len(rows),
        "reviewer_count": 1,
        "inter_human_reliability_available": False,
        "agreement": agreement,
        "agreement_by_cohort": by_cohort,
        "agreement_by_sampling_reason": by_sampling_reason,
        "agreement_sample": agreement_sample,
        "validity_gate": {
            "policy": "human_proxy_kappa_at_least_0.60_and_agreement_sample_overturn_at_most_0.20",
            "overall_weighted_kappa_passed": kappa_passed,
            "agreement_sample_available": agreement_sample is not None,
            "agreement_sample_overturn_passed": agreement_sample_overturn_passed,
            "passed": kappa_passed and agreement_sample_overturn_passed is True,
            "proxy_consensus_retention_by_dimension": proxy_consensus_gate_by_dimension,
        },
    }
    rows_path = write_jsonl(output_dir / "human_audit_scores.jsonl", rows)
    summary_path = write_json(output_dir / "summary.json", summary)
    manifest = output_dir / "manifest.json"
    write_json(
        manifest,
        artifact_manifest(
            {
                "completed_packets": completed_packets_path,
                "coordinator_key": coordinator_key_path,
                "human_scores": rows_path,
                "summary": summary_path,
            },
            version=VERSION,
            status="single_human_reviewer_audit_imported",
        ),
    )
    return {"human_scores": rows_path, "summary": summary_path, "manifest": manifest}


def _human_proxy_agreement(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    if not rows:
        raise R5DataError("human-proxy agreement requires at least one row")
    result: dict[str, dict[str, Any]] = {}
    for dimension in SCORED_DIMENSIONS:
        score_pairs: list[tuple[int, int]] = []
        winner_matches = 0
        for row in rows:
            for condition in CONDITIONS:
                score_pairs.append(
                    (
                        int(row["proxy_condition_scores"][condition][dimension]),
                        int(row["condition_scores"][condition][dimension]),
                    )
                )
            winner_matches += (
                row["proxy_winners"][dimension] == row["human_winners"][dimension]
            )
        winner_raw_agreement = winner_matches / len(rows)
        result[dimension] = {
            "pair_count": len(rows),
            "winner_raw_agreement": winner_raw_agreement,
            "quadratic_weighted_kappa": _weighted_kappa(score_pairs),
            "score_observation_count": len(score_pairs),
            "winner_overturn_rate": 1 - winner_raw_agreement,
        }
    return result


def _grouped_human_proxy_agreement(
    rows: list[dict[str, Any]], field: str
) -> dict[str, dict[str, dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[normalize_space(row.get(field)) or "unknown"].append(row)
    return {
        label: _human_proxy_agreement(group)
        for label, group in sorted(groups.items())
    }


def _effect_summary(rows: list[dict[str, Any]], field: str, seed: int) -> dict[str, Any]:
    values: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        values[row["generator"]].append(float(row[field]))
    return hierarchical_model_item_bootstrap_ci(dict(values), seed=seed)


def _holm_adjust(pvalues: dict[str, float]) -> dict[str, float]:
    ordered = sorted(pvalues.items(), key=lambda item: (item[1], item[0]))
    adjusted: dict[str, float] = {}
    running = 0.0
    count = len(ordered)
    for index, (name, value) in enumerate(ordered):
        running = max(running, min(1.0, float(value) * (count - index)))
        adjusted[name] = running
    return adjusted


def _stratified_summaries(
    rows: list[dict[str, Any]], *, field: str, seed: int
) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[normalize_space(row.get(field)) or "unknown"].append(row)
    return {
        value: {
            dimension: _effect_summary(
                group,
                f"{dimension}_delta",
                seed + 100 * group_index + dimension_index,
            )
            for dimension_index, dimension in enumerate(SCORED_DIMENSIONS)
        }
        for group_index, (value, group) in enumerate(sorted(groups.items()))
    }


def analyze_results(
    *,
    judge_scores_path: Path,
    generations_path: Path,
    hidden_reference_path: Path,
    output_dir: Path,
    reviewed_conflicts_path: Path | None = None,
    human_audit_scores_path: Path | None = None,
    human_audit_summary_path: Path | None = None,
    expected_items: int = 50,
    expected_models: int = 6,
    seed: int = 20260802,
    cohort_label: str = "pilot50",
    claim_status: str = "PILOT_ONLY_NOT_CONFIRMATORY",
) -> dict[str, Path]:
    cohort_label = normalize_space(cohort_label)
    claim_status = normalize_space(claim_status)
    if not cohort_label or not claim_status:
        raise R5DataError("cohort label and claim status are required")
    scores = read_jsonl(judge_scores_path)
    expected = expected_items * expected_models * len(JUDGES)
    if len(scores) != expected:
        raise R5DataError(f"stats require {expected} blind scores, got {len(scores)}")
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in scores:
        by_pair[row["pair_id"]].append(row)
    if len(by_pair) != expected_items * expected_models:
        raise R5DataError("stats pair coverage mismatch")
    generations: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in read_jsonl(generations_path):
        key = (
            normalize_space(row.get("item_id")),
            normalize_space(row.get("model")),
            normalize_space(row.get("condition")).upper(),
        )
        if key in generations:
            raise R5DataError(f"duplicate generation in stats: {key}")
        generations[key] = row
    if len(generations) != expected_items * expected_models * len(CONDITIONS):
        raise R5DataError("stats generation coverage mismatch")
    reference = _index(read_jsonl(hidden_reference_path), "item_id")
    reviews = (
        {row["pair_id"]: row for row in read_jsonl(reviewed_conflicts_path)}
        if reviewed_conflicts_path is not None
        else {}
    )
    human_scores = (
        _index(read_jsonl(human_audit_scores_path), "pair_id")
        if human_audit_scores_path is not None
        else {}
    )
    if (human_audit_scores_path is None) != (human_audit_summary_path is None):
        raise R5DataError("human audit scores and summary must be supplied together")
    human_validity = (
        read_json(human_audit_summary_path)
        if human_audit_summary_path is not None
        else None
    )
    if human_validity is not None and int(human_validity["reviewed_pair_count"]) != len(human_scores):
        raise R5DataError("human audit summary count does not match imported scores")
    unknown_human_pairs = set(human_scores) - set(by_pair)
    if unknown_human_pairs:
        raise R5DataError(
            f"human audit contains {len(unknown_human_pairs)} pairs outside the score panel"
        )
    final_rows: list[dict[str, Any]] = []
    average_rows: list[dict[str, Any]] = []
    agreement: dict[str, Any] = {}
    for dimension in SCORED_DIMENSIONS:
        score_pairs: list[tuple[int, int]] = []
        winner_agreement = 0
        for pair_id, rows in by_pair.items():
            if len(rows) != 2 or {row["judge"] for row in rows} != set(JUDGES):
                raise R5DataError(f"incomplete blind scores for {pair_id}")
            left, right = sorted(rows, key=lambda row: row["judge"])
            for condition in CONDITIONS:
                score_pairs.append(
                    (
                        left["condition_scores"][condition][dimension],
                        right["condition_scores"][condition][dimension],
                    )
                )
            winner_agreement += _winner_from_condition_scores(left, dimension) == _winner_from_condition_scores(right, dimension)
        agreement[dimension] = {
            "winner_raw_agreement": winner_agreement / len(by_pair),
            "quadratic_weighted_kappa": _weighted_kappa(score_pairs),
            "score_observation_count": len(score_pairs),
        }
    blind_by_pair_judge = {(row["pair_id"], row["judge"]): row for row in scores}
    reviewed_dimension_count = 0
    additional_judge_winner_overturn_count = 0
    for pair_id, rows in sorted(by_pair.items()):
        base = blind_by_pair_judge[(pair_id, "J03")]
        review = reviews.get(pair_id)
        proxy_condition_scores = (review or {}).get(
            "condition_scores", base["condition_scores"]
        )
        item_id = base["item_id"]
        generator = base["generator"]
        human = human_scores.get(pair_id)
        if human is not None:
            if human["item_id"] != item_id or human["generator"] != generator:
                raise R5DataError(f"human audit metadata mismatch for {pair_id}")
            condition_scores = human["condition_scores"]
        else:
            condition_scores = proxy_condition_scores
            if human_scores and any(
                _winner_from_condition_scores(row, dimension)
                != _winner_from_condition_scores(rows[0], dimension)
                for row in rows[1:]
                for dimension in SCORED_DIMENSIONS
            ):
                raise R5DataError(
                    f"unaudited pair {pair_id} has a proxy winner disagreement"
                )
        e0_text = _proposal_text(generations[(item_id, generator, "E0")])
        e2_text = _proposal_text(generations[(item_id, generator, "E2")])
        e0_words = len(e0_text.split())
        e2_words = len(e2_text.split())
        relative_length_delta = (e2_words - e0_words) / max(e0_words, 1)
        if relative_length_delta < -0.20:
            length_stratum = "E2_more_than_20pct_shorter"
        elif relative_length_delta > 0.20:
            length_stratum = "E2_more_than_20pct_longer"
        else:
            length_stratum = "within_20pct"
        metadata = {
            "pair_id": pair_id,
            "item_id": item_id,
            "generator": generator,
            "reference_stage": reference[item_id]["reference_stage"],
            "broad_domain": reference[item_id]["broad_domain"],
            "cohort": normalize_space(reference[item_id].get("cohort")) or cohort_label,
            "e0_word_count": e0_words,
            "e2_word_count": e2_words,
            "relative_length_delta": relative_length_delta,
            "length_stratum": length_stratum,
            "e2_evidence_used_count": len(
                generations[(item_id, generator, "E2")]["evidence_used"]
            ),
        }
        row = {
            **metadata,
            "condition_scores": condition_scores,
            "model_proxy_condition_scores": proxy_condition_scores,
            "feasibility_delta": condition_scores["E2"]["feasibility"] - condition_scores["E0"]["feasibility"],
            "actionability_delta": condition_scores["E2"]["actionability"] - condition_scores["E0"]["actionability"],
            "review_override": review is not None,
            "human_override": human is not None,
            "human_sampling_reason": human["sampling_reason"] if human else None,
        }
        final_rows.append(row)
        averaged_scores = {
            condition: {
                dimension: mean(
                    blind_by_pair_judge[(pair_id, judge)]["condition_scores"][condition][dimension]
                    for judge in JUDGES
                )
                for dimension in SCORED_DIMENSIONS
            }
            for condition in CONDITIONS
        }
        average_rows.append(
            {
                **metadata,
                "condition_scores": averaged_scores,
                **{
                    f"{dimension}_delta": averaged_scores["E2"][dimension]
                    - averaged_scores["E0"][dimension]
                    for dimension in SCORED_DIMENSIONS
                },
            }
        )
        if review is not None:
            for dimension in review["conflict_dimensions"]:
                reviewed_dimension_count += 1
                if _winner_from_condition_scores(base, dimension) != _winner_from_condition_scores(review, dimension):
                    additional_judge_winner_overturn_count += 1
    judge_summaries = {
        judge: {
            dimension: _effect_summary(
                [row for row in scores if row["judge"] == judge],
                f"{dimension}_delta",
                seed + 10 * judge_index + dimension_index,
            )
            for dimension_index, dimension in enumerate(SCORED_DIMENSIONS)
        }
        for judge_index, judge in enumerate(JUDGES)
    }
    final_summary = {
        dimension: _effect_summary(final_rows, f"{dimension}_delta", seed + 100 + index)
        for index, dimension in enumerate(SCORED_DIMENSIONS)
    }
    holm_p = _holm_adjust(
        {
            dimension: final_summary[dimension]["two_sided_model_sign_test_p"]
            for dimension in SCORED_DIMENSIONS
        }
    )
    for dimension in SCORED_DIMENSIONS:
        final_summary[dimension]["two_sided_model_sign_test_holm_p"] = holm_p[dimension]
    judge_average_summary = {
        dimension: _effect_summary(
            average_rows, f"{dimension}_delta", seed + 200 + index
        )
        for index, dimension in enumerate(SCORED_DIMENSIONS)
    }
    stratified = {
        "cohort": _stratified_summaries(
            final_rows, field="cohort", seed=seed + 250
        ),
        "reference_stage": _stratified_summaries(
            final_rows, field="reference_stage", seed=seed + 300
        ),
        "broad_domain": _stratified_summaries(
            final_rows, field="broad_domain", seed=seed + 3000
        ),
        "proposal_length": _stratified_summaries(
            final_rows, field="length_stratum", seed=seed + 6000
        ),
    }
    concentration_diagnostics = {
        dimension: {
            "positive_domain_n": sum(
                values[dimension]["mean"] > 0
                for values in stratified["broad_domain"].values()
            ),
            "domain_n": len(stratified["broad_domain"]),
            "positive_length_stratum_n": sum(
                values[dimension]["mean"] > 0
                for values in stratified["proposal_length"].values()
            ),
            "length_stratum_n": len(stratified["proposal_length"]),
        }
        for dimension in SCORED_DIMENSIONS
    }
    e2_generations = [
        row for (item_id, model, condition), row in generations.items() if condition == "E2"
    ]
    fidelity_by_generator: dict[str, dict[str, Any]] = {}
    for generator in sorted({row["model"] for row in e2_generations}):
        model_rows = [row for row in e2_generations if row["model"] == generator]
        used_counts = [len(row["evidence_used"]) for row in model_rows]
        fidelity_by_generator[generator] = {
            "pair_count": len(model_rows),
            "e2_any_dimension_used_rate": sum(value > 0 for value in used_counts)
            / len(used_counts),
            "e2_mean_dimensions_used": mean(used_counts),
        }
    fidelity_by_stage: dict[str, dict[str, Any]] = {}
    for stage in READINESS:
        stage_rows = [
            row
            for row in e2_generations
            if reference[row["item_id"]]["reference_stage"] == stage
        ]
        if not stage_rows:
            continue
        used_counts = [len(row["evidence_used"]) for row in stage_rows]
        fidelity_by_stage[stage] = {
            "pair_count": len(stage_rows),
            "e2_any_dimension_used_rate": sum(value > 0 for value in used_counts)
            / len(used_counts),
            "e2_mean_dimensions_used": mean(used_counts),
        }
    all_used_counts = [len(row["evidence_used"]) for row in e2_generations]
    treatment_fidelity = {
        "e2_pair_count": len(e2_generations),
        "e2_any_dimension_used_rate": sum(value > 0 for value in all_used_counts)
        / len(all_used_counts),
        "e2_mean_dimensions_used": mean(all_used_counts),
        "by_generator": fidelity_by_generator,
        "by_reference_stage": fidelity_by_stage,
    }
    expansion_gate = {
        "technical_score_coverage_passed": len(scores) == expected,
        "winner_agreement_passed": all(
            agreement[dimension]["winner_raw_agreement"] >= 0.70
            for dimension in SCORED_DIMENSIONS
        ),
        "weighted_kappa_passed": all(
            agreement[dimension]["quadratic_weighted_kappa"] >= 0.40
            for dimension in SCORED_DIMENSIONS
        ),
        "positive_mean_deltas": all(final_summary[dimension]["mean"] > 0 for dimension in SCORED_DIMENSIONS),
        "at_least_four_positive_generators": all(
            final_summary[dimension]["positive_model_n"] >= 4
            for dimension in SCORED_DIMENSIONS
        ),
        "judge_direction_consistent": all(
            judge_summaries[judge][dimension]["mean"] > 0
            for judge in JUDGES
            for dimension in SCORED_DIMENSIONS
        ),
        "holm_model_sign_test_passed": all(value <= 0.05 for value in holm_p.values()),
    }
    expansion_gate["exploratory_signal_passed"] = (
        expansion_gate["positive_mean_deltas"]
        and expansion_gate["at_least_four_positive_generators"]
        and expansion_gate["judge_direction_consistent"]
    )
    summary = {
        "version": VERSION,
        "status": (
            f"{cohort_label}_human_override_analysis_complete"
            if human_scores
            else f"{cohort_label}_model_proxy_analysis_complete"
        ),
        "analysis_seed": seed,
        "cohort_label": cohort_label,
        "item_count": expected_items,
        "generator_count": expected_models,
        "pair_count": len(by_pair),
        "blind_score_count": len(scores),
        "reviewed_conflict_count": len(reviews),
        "primary_analysis_source": (
            "single_human_reviewer_override_with_proxy_consensus_for_unaudited_agreements"
            if human_scores
            else "additional_judge_reviewed_final"
        ),
        "judge_summaries": judge_summaries,
        "two_judge_average_sensitivity": judge_average_summary,
        "reviewed_final": final_summary,
        "agreement": agreement,
        "conflict_review_reliability": {
            "reviewed_pair_count": len(reviews),
            "reviewed_dimension_count": reviewed_dimension_count,
            "additional_judge_winner_overturn_count": additional_judge_winner_overturn_count,
            "additional_judge_winner_overturn_rate": (
                additional_judge_winner_overturn_count / reviewed_dimension_count
                if reviewed_dimension_count
                else 0.0
            ),
        },
        "stratified_sensitivity": stratified,
        "concentration_diagnostics": concentration_diagnostics,
        "treatment_fidelity": treatment_fidelity,
        "expansion_gate": expansion_gate,
        "claim_status": claim_status,
        "human_override": {
            "enabled": bool(human_scores),
            "human_reviewed_pair_count": len(human_scores),
            "proxy_consensus_pair_count": len(by_pair) - len(human_scores),
            "human_reviewed_by_cohort": dict(
                sorted(Counter(row["cohort"] for row in human_scores.values()).items())
            ),
            "single_human_reviewer": bool(human_scores),
            "inter_human_reliability_available": False,
            "validity": human_validity,
        },
    }
    details_path = write_jsonl(output_dir / "per_pair_results.jsonl", final_rows)
    summary_path = write_json(output_dir / "summary.json", summary)
    lines = [
        f"# RQ5.5 {cohort_label} Results",
        "",
        f"Status: `[{claim_status}]`",
        "",
        "| Endpoint | E2-E0 | 95% CI | Positive generators |",
        "|---|---:|---:|---:|",
    ]
    for dimension in SCORED_DIMENSIONS:
        row = final_summary[dimension]
        lines.append(
            f"| {dimension} | {row['mean']:.4f} | [{row['ci95_low']:.4f}, {row['ci95_high']:.4f}] | "
            f"{row['positive_model_n']}/{row['model_count']} |"
        )
    if human_scores:
        lines.extend(
            [
                "",
                "Single-reviewer human scores replace reviewed pairs; unaudited pairs retain proxy consensus.",
                "Endpoint claims remain bounded by the imported human-validity diagnostics.",
                "",
            ]
        )
    elif claim_status == "PILOT_ONLY_NOT_CONFIRMATORY":
        lines.extend(["", "The pilot cannot support a confirmatory manuscript claim.", ""])
    else:
        lines.extend(
            [
                "",
                "This is a model-proxy result pending the pre-specified human judge audit.",
                "",
            ]
        )
    tables_path = output_dir / "results_tables.md"
    tables_path.parent.mkdir(parents=True, exist_ok=True)
    tables_path.write_text("\n".join(lines), encoding="utf-8")
    manifest = output_dir / "manifest.json"
    write_json(
        manifest,
        artifact_manifest(
            {
                "judge_scores": judge_scores_path,
                "generations": generations_path,
                "hidden_reference": hidden_reference_path,
                "per_pair_results": details_path,
                "summary": summary_path,
                "results_tables": tables_path,
                **({"reviewed_conflicts": reviewed_conflicts_path} if reviewed_conflicts_path else {}),
                **({"human_audit_scores": human_audit_scores_path} if human_audit_scores_path else {}),
                **({"human_audit_summary": human_audit_summary_path} if human_audit_summary_path else {}),
            },
            version=VERSION,
            status=(
                f"{cohort_label}_human_override_analysis_complete"
                if human_scores
                else f"{cohort_label}_analysis_complete"
            ),
            analysis_seed=seed,
            cohort_label=cohort_label,
            claim_status=claim_status,
        ),
    )
    return {
        "per_pair_results": details_path,
        "summary": summary_path,
        "results_tables": tables_path,
        "manifest": manifest,
    }
