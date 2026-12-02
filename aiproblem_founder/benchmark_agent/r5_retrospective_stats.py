"""Dedicated, denominator-safe RQ5.5 retrospective method-recovery statistics."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from .r5_io import (
    R5DataError,
    artifact_manifest,
    atomic_write_text,
    read_json,
    read_jsonl,
    sha256_file,
    write_json,
    write_jsonl,
)
from .r5_schema import normalize_space
from .r5_stats import hierarchical_model_item_bootstrap_ci


RETROSPECTIVE_STATS_VERSION = "r5-retrospective-stats-v1"
CONTRASTS = (("E2", "E0"), ("E4", "E2"), ("E4", "E0"))
METRICS = (
    "required_contribution_recall",
    "all_contribution_recall",
    "required_hit_rate",
    "full_required_recovery_rate",
    "executability_score",
    "unsupported_dependency_rate",
)
STRATA = ("all", "recall_clean", "strict_time_clean")
RQ55_EVALUATED_MODELS = {
    "M04",
    "M05",
    "M01",
    "M03",
    "M02",
    "M06",
}
RQ55_JUDGES = {"J02", "J01"}


def _index(rows: list[dict[str, Any]], field: str, source: str) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = normalize_space(row.get(field))
        if not key or key in result:
            raise R5DataError(f"{source} has missing or duplicate {field}: {key!r}")
        result[key] = row
    return result


def contribution_metrics(
    contributions: list[dict[str, Any]], covered: dict[str, bool]
) -> dict[str, float | int]:
    if not contributions:
        raise R5DataError("contribution metrics require at least one atomic contribution")
    ids = [normalize_space(row.get("contribution_id")) for row in contributions]
    if any(not value for value in ids) or len(ids) != len(set(ids)) or set(ids) != set(covered):
        raise R5DataError("contribution truth and coverage IDs do not align")
    required_ids = {
        normalize_space(row.get("contribution_id"))
        for row in contributions if row.get("required") is True
    }
    if not required_ids:
        raise R5DataError("required-contribution recall needs at least one required contribution")
    required_covered = sum(covered[contribution_id] for contribution_id in required_ids)
    all_covered = sum(covered.values())
    return {
        "required_contribution_n": len(required_ids),
        "all_contribution_n": len(contributions),
        "required_contribution_recall": required_covered / len(required_ids),
        "all_contribution_recall": all_covered / len(contributions),
        "required_hit_rate": float(required_covered > 0),
        "full_required_recovery_rate": float(required_covered == len(required_ids)),
    }


def _human_overrides(path: Path) -> dict[str, dict[str, bool]]:
    result: dict[str, dict[str, bool]] = {}
    for row in read_jsonl(path):
        generation_id = normalize_space(row.get("generation_id"))
        if not generation_id or generation_id in result:
            raise R5DataError("human overrides have missing or duplicate generation IDs")
        matches = row.get("contribution_matches")
        if not isinstance(matches, list) or not matches:
            raise R5DataError("human override has no contribution matches")
        labels: dict[str, bool] = {}
        for match in matches:
            if not isinstance(match, dict):
                raise R5DataError("human override contribution match must be an object")
            contribution_id = normalize_space(match.get("contribution_id"))
            covered = match.get("covered")
            if not contribution_id or contribution_id in labels or type(covered) is not bool:
                raise R5DataError("human override has an invalid contribution label")
            labels[contribution_id] = covered
        result[generation_id] = labels
    return result


def _resolved_contribution_labels(
    generation_id: str,
    score_rows: list[dict[str, Any]],
    overrides: dict[str, dict[str, bool]],
    override_provenance: str,
) -> tuple[dict[str, bool], str]:
    judge_labels: list[dict[str, bool]] = []
    for row in score_rows:
        recovery = row.get("contribution_recovery") or {}
        matches = recovery.get("matches") if isinstance(recovery, dict) else None
        if not isinstance(matches, list) or not matches:
            raise R5DataError(f"{generation_id}: missing contribution-recovery score")
        labels: dict[str, bool] = {}
        for match in matches:
            contribution_id = normalize_space(match.get("contribution_id"))
            covered = match.get("covered")
            if not contribution_id or contribution_id in labels or type(covered) is not bool:
                raise R5DataError(f"{generation_id}: invalid contribution score")
            labels[contribution_id] = covered
        judge_labels.append(labels)
    if len(judge_labels) != 2 or set(judge_labels[0]) != set(judge_labels[1]):
        raise R5DataError(f"{generation_id}: two aligned contribution judges are required")
    if generation_id in overrides:
        if set(overrides[generation_id]) != set(judge_labels[0]):
            raise R5DataError(f"{generation_id}: override contribution IDs do not align")
        return overrides[generation_id], override_provenance
    if judge_labels[0] != judge_labels[1]:
        raise R5DataError(
            f"{generation_id}: unresolved contribution-judge disagreement; human review required"
        )
    return judge_labels[0], "proxy_consensus"


def _stratum_includes(contamination: dict[str, Any], stratum: str) -> bool:
    if stratum == "all":
        return True
    return contamination.get(stratum) is True


def _paired_deltas(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, int], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        key = (
            normalize_space(row.get("model")),
            normalize_space(row.get("item_id")),
            int(row.get("replicate") or 1),
        )
        condition = normalize_space(row.get("condition")).upper()
        if condition in grouped[key]:
            raise R5DataError(f"duplicate retrospective condition cell: {key} {condition}")
        grouped[key][condition] = row
    output: list[dict[str, Any]] = []
    for stratum in STRATA:
        for (model, item_id, replicate), conditions in sorted(grouped.items()):
            for numerator, denominator in CONTRASTS:
                if numerator not in conditions or denominator not in conditions:
                    continue
                left = conditions[numerator]
                right = conditions[denominator]
                if not _stratum_includes(left["contamination"], stratum):
                    continue
                if not _stratum_includes(right["contamination"], stratum):
                    continue
                for metric in METRICS:
                    output.append({
                        "stratum": stratum,
                        "model": model,
                        "item_id": item_id,
                        "replicate": replicate,
                        "comparison": f"{numerator}_minus_{denominator}",
                        "metric": metric,
                        "numerator_value": left[metric],
                        "denominator_value": right[metric],
                        "delta": float(left[metric]) - float(right[metric]),
                    })
    return output


def _contrast_summary(deltas: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in deltas:
        grouped[(row["stratum"], row["comparison"], row["metric"])][row["model"]].append(
            float(row["delta"])
        )
    summaries: list[dict[str, Any]] = []
    for index, ((stratum, comparison, metric), model_values) in enumerate(sorted(grouped.items())):
        stats = hierarchical_model_item_bootstrap_ci(
            dict(model_values), seed=seed + index, iterations=2000
        )
        summaries.append({
            "stratum": stratum,
            "comparison": comparison,
            "metric": metric,
            **stats,
            "prespecified_primary_metric_and_contrast": (
                comparison == "E2_minus_E0"
                and metric == "required_contribution_recall"
            ),
        })
    return summaries


def _paired_denominators(deltas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = [row for row in deltas if row["metric"] == "required_contribution_recall"]
    output: list[dict[str, Any]] = []
    for stratum in STRATA:
        for numerator, denominator in CONTRASTS:
            comparison = f"{numerator}_minus_{denominator}"
            selected = [
                row for row in rows
                if row["stratum"] == stratum and row["comparison"] == comparison
            ]
            output.append({
                "stratum": stratum,
                "comparison": comparison,
                "pair_count": len(selected),
                "model_count": len({row["model"] for row in selected}),
                "unique_item_count": len({row["item_id"] for row in selected}),
            })
    return output


def _condition_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for stratum in STRATA:
        for condition in ("E0", "E2", "E4"):
            selected = [
                row for row in rows
                if row["condition"] == condition
                and _stratum_includes(row["contamination"], stratum)
            ]
            if not selected:
                continue
            output.append({
                "stratum": stratum,
                "condition": condition,
                "proposal_n": len(selected),
                "unique_item_n": len({row["item_id"] for row in selected}),
                "model_n": len({row["model"] for row in selected}),
                **{metric: mean(float(row[metric]) for row in selected) for metric in METRICS},
            })
    return output


def _model_condition_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    models = sorted({row["model"] for row in rows})
    for stratum in STRATA:
        for model in models:
            for condition in ("E0", "E2", "E4"):
                selected = [
                    row for row in rows
                    if row["model"] == model
                    and row["condition"] == condition
                    and _stratum_includes(row["contamination"], stratum)
                ]
                if not selected:
                    continue
                output.append({
                    "stratum": stratum,
                    "model": model,
                    "condition": condition,
                    "proposal_n": len(selected),
                    "unique_item_n": len({row["item_id"] for row in selected}),
                    "contamination_rate": mean(
                        float(not row["contamination"].get("recall_clean", False))
                        for row in selected
                    ),
                    **{metric: mean(float(row[metric]) for row in selected) for metric in METRICS},
                })
    return output


def _results_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# RQ5.5 Retrospective Method-Recovery Results",
        "",
        f"Analysis stage: `{summary['analysis_stage']}`. Confirmatory claim allowed: "
        f"`{str(summary['confirmatory_claim_allowed']).lower()}`.",
        "",
        "## Paired Denominators",
        "",
        "| Stratum | Comparison | Pairs | Models | Unique items |",
        "|---|---|---:|---:|---:|",
    ]
    for row in summary["paired_denominators"]:
        lines.append(
            f"| {row['stratum']} | {row['comparison']} | {row['pair_count']} | "
            f"{row['model_count']} | {row['unique_item_count']} |"
        )
    lines.extend([
        "",
        "## Condition Metrics",
        "",
        "| Stratum | Condition | Proposals | Items | Required recall | All recall | Required hit | Full required | Executability | Unsupported dependency |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in summary["condition_metrics"]:
        lines.append(
            f"| {row['stratum']} | {row['condition']} | {row['proposal_n']} | {row['unique_item_n']} | "
            f"{row['required_contribution_recall']:.4f} | {row['all_contribution_recall']:.4f} | "
            f"{row['required_hit_rate']:.4f} | {row['full_required_recovery_rate']:.4f} | "
            f"{row['executability_score']:.4f} | {row['unsupported_dependency_rate']:.4f} |"
        )
    lines.extend([
        "",
        "## Table R5-9 | Model by Condition and Contamination Stratum",
        "",
        "| Stratum | Model | Condition | Clean N | Required recall | All recall | Required hit | Full recovery | Contamination rate |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for row in summary["model_condition_metrics"]:
        lines.append(
            f"| {row['stratum']} | {row['model']} | {row['condition']} | {row['unique_item_n']} | "
            f"{row['required_contribution_recall']:.4f} | {row['all_contribution_recall']:.4f} | "
            f"{row['required_hit_rate']:.4f} | {row['full_required_recovery_rate']:.4f} | "
            f"{row['contamination_rate']:.4f} |"
        )
    lines.extend([
        "",
        "## Paired Contrasts",
        "",
        "| Stratum | Comparison | Metric | Models | Pairs | Mean delta | 95% CI | Model sign p |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ])
    for row in summary["contrasts"]:
        lines.append(
            f"| {row['stratum']} | {row['comparison']} | {row['metric']} | {row['model_count']} | "
            f"{row['pair_count']} | {row['mean']:.4f} | [{row['ci95_low']:.4f}, {row['ci95_high']:.4f}] | "
            f"{row['two_sided_model_sign_test_p']:.4f} |"
        )
    lines.extend([
        "",
        "The primary metric is required-contribution recall for E2-E0. E4-E2 is the secondary RAG increment. "
        "Pilot results are feasibility evidence only.",
        "",
    ])
    return "\n".join(lines)


def summarise_retrospective_rq55(
    *,
    generations_path: Path,
    scores_path: Path,
    hidden_outcomes_path: Path,
    contamination_path: Path,
    output_dir: Path,
    human_overrides_path: Path | None = None,
    human_audit_manifest_path: Path | None = None,
    proxy_overrides_path: Path | None = None,
    proxy_audit_manifest_path: Path | None = None,
    analysis_stage: str = "pilot",
    final_selection_manifest_path: Path | None = None,
    expected_models: set[str] | None = None,
    expected_judges: set[str] | None = None,
    required_judges: int = 2,
    seed: int = 20260719,
) -> dict[str, Any]:
    if analysis_stage not in {"pilot", "final"}:
        raise R5DataError("analysis_stage must be pilot or final")
    if required_judges != 2:
        raise R5DataError("RQ5.5 uses exactly two fixed blind judges")
    human_bundle = human_overrides_path is not None or human_audit_manifest_path is not None
    proxy_bundle = proxy_overrides_path is not None or proxy_audit_manifest_path is not None
    if human_bundle == proxy_bundle:
        raise R5DataError(
            "RQ5.5 statistics require exactly one complete human or model-proxy override bundle"
        )
    if human_bundle and (human_overrides_path is None or human_audit_manifest_path is None):
        raise R5DataError("human override rows and manifest must be supplied together")
    if proxy_bundle and (proxy_overrides_path is None or proxy_audit_manifest_path is None):
        raise R5DataError("model-proxy override rows and manifest must be supplied together")
    if analysis_stage == "final" and final_selection_manifest_path is None:
        raise R5DataError("final RQ5.5 statistics require a fresh-selection manifest")

    generations = _index(read_jsonl(generations_path), "generation_id", "generations")
    hidden = _index(read_jsonl(hidden_outcomes_path), "item_id", "hidden outcomes")
    contamination_rows = read_jsonl(contamination_path)
    if any(
        type(row.get("recall_clean")) is not bool
        or type(row.get("strict_time_clean")) is not bool
        for row in contamination_rows
    ):
        raise R5DataError("contamination rows require boolean clean-stratum fields")
    contamination = {
        (normalize_space(row.get("item_id")), normalize_space(row.get("model"))): row
        for row in contamination_rows
    }
    if len(contamination) != len(contamination_rows):
        raise R5DataError("contamination strata have duplicate item/model rows")
    overrides_path = human_overrides_path or proxy_overrides_path
    assert overrides_path is not None
    overrides = _human_overrides(overrides_path)
    unknown_override_ids = sorted(set(overrides) - set(generations))
    if unknown_override_ids:
        raise R5DataError(
            f"contribution overrides reference unknown generations: {unknown_override_ids[:5]}"
        )
    override_provenance = "human_override" if human_bundle else "model_proxy_override"
    score_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(scores_path):
        generation_id = normalize_space(row.get("generation_id"))
        if generation_id not in generations:
            raise R5DataError(f"score references unknown generation {generation_id!r}")
        score_groups[generation_id].append(row)
    expected_contamination_pairs = {
        (normalize_space(row.get("item_id")), normalize_space(row.get("model")))
        for row in generations.values()
    }
    if set(contamination) != expected_contamination_pairs:
        raise R5DataError(
            "contamination item/model denominator does not exactly match generations"
        )
    observed_models = {normalize_space(row.get("model")) for row in generations.values()}
    required_models = expected_models if expected_models is not None else RQ55_EVALUATED_MODELS
    if observed_models != required_models:
        raise R5DataError(
            f"RQ5.5 evaluated-model set mismatch: expected={sorted(required_models)}, "
            f"found={sorted(observed_models)}"
        )
    observed_judges = {
        normalize_space(row.get("judge")) for rows in score_groups.values() for row in rows
    }
    required_judge_set = expected_judges if expected_judges is not None else RQ55_JUDGES
    if observed_judges != required_judge_set:
        raise R5DataError(
            f"RQ5.5 judge set mismatch: expected={sorted(required_judge_set)}, "
            f"found={sorted(observed_judges)}"
        )

    rows: list[dict[str, Any]] = []
    label_provenance_counts: defaultdict[str, int] = defaultdict(int)
    for generation_id, generation in sorted(generations.items()):
        score_rows = score_groups.get(generation_id) or []
        judges = {normalize_space(row.get("judge")) for row in score_rows}
        if len(score_rows) != required_judges or len(judges) != required_judges:
            raise R5DataError(f"{generation_id}: incomplete judge panel")
        item_id = normalize_space(generation.get("item_id"))
        model = normalize_space(generation.get("model"))
        if item_id not in hidden:
            raise R5DataError(f"{generation_id}: hidden contribution truth is missing")
        contamination_row = contamination.get((item_id, model))
        if contamination_row is None:
            raise R5DataError(f"{generation_id}: contamination stratum is missing")
        labels, label_provenance = _resolved_contribution_labels(
            generation_id, score_rows, overrides, override_provenance
        )
        label_provenance_counts[label_provenance] += 1
        metrics = contribution_metrics(hidden[item_id].get("atomic_contributions") or [], labels)
        rows.append({
            "generation_id": generation_id,
            "proposal_id": normalize_space(score_rows[0].get("proposal_id")),
            "item_id": item_id,
            "model": model,
            "condition": normalize_space(generation.get("condition")).upper(),
            "replicate": int(generation.get("replicate") or 1),
            "contribution_label_provenance": label_provenance,
            "executability_score": mean(
                float(row["rubric_total"]) / float(row["rubric_max"]) for row in score_rows
            ),
            "unsupported_dependency_rate": mean(
                float(bool(row["unsupported_dependency"])) for row in score_rows
            ),
            "contamination": {
                key: contamination_row.get(key)
                for key in (
                    "recall_score", "contamination_status", "recall_clean",
                    "strict_time_clean", "documented_cutoff", "cutoff_source",
                )
            },
            **metrics,
        })
    unexpected_conditions = sorted({row["condition"] for row in rows} - {"E0", "E2", "E4"})
    if unexpected_conditions:
        raise R5DataError(f"RQ5.5 statistics found unsupported conditions: {unexpected_conditions}")
    if not {"E0", "E2"} <= {row["condition"] for row in rows}:
        raise R5DataError("RQ5.5 requires E0 and E2; E4 may have a smaller paired denominator")
    cells: dict[tuple[str, str, int], set[str]] = defaultdict(set)
    for row in rows:
        cells[(row["model"], row["item_id"], row["replicate"])].add(row["condition"])
    incomplete_core = [key for key, conditions in cells.items() if not {"E0", "E2"} <= conditions]
    if incomplete_core:
        raise R5DataError(f"RQ5.5 has incomplete E0/E2 model-item cells: {incomplete_core[:5]}")

    audit_manifest_path = human_audit_manifest_path or proxy_audit_manifest_path
    assert audit_manifest_path is not None
    audit_manifest = read_json(audit_manifest_path)
    if not isinstance(audit_manifest, dict) or audit_manifest.get("complete") is not True:
        raise R5DataError("contribution-override manifest is missing or incomplete")
    if human_bundle:
        manifest_override = (audit_manifest.get("artifacts") or {}).get("human_overrides") or {}
        if (
            manifest_override.get("sha256") != sha256_file(overrides_path)
            or int(audit_manifest.get("reviewed_proposal_count") or -1) != len(overrides)
        ):
            raise R5DataError("human-audit manifest does not hash-bind the supplied overrides")
        requires_full = audit_manifest.get("requires_full_human_review") is True
        full_coverage = len(overrides) == len(generations)
        human_gate_passed = not requires_full or full_coverage
        if not human_gate_passed:
            raise R5DataError("human-proxy kappa gate requires full proposal-level human scoring")
    else:
        manifest_override = (audit_manifest.get("artifacts") or {}).get("proxy_overrides") or {}
        if (
            audit_manifest.get("reviewer_kind") != "model_proxy_adjudication"
            or audit_manifest.get("human_review_verified") is not False
            or manifest_override.get("sha256") != sha256_file(overrides_path)
            or int(audit_manifest.get("reviewed_proposal_count") or -1) != len(overrides)
        ):
            raise R5DataError(
                "model-proxy manifest must disclose non-human provenance and hash-bind overrides"
            )
        human_gate_passed = False

    # A pilot has no fresh final-set selection by definition. Reporting this as
    # passed would make a feasibility run look confirmatory in downstream tables.
    selection_gate_passed = False
    final_selection: dict[str, Any] = {}
    if final_selection_manifest_path:
        final_selection = read_json(final_selection_manifest_path)
        selected_record = (final_selection.get("artifacts") or {}).get("fresh_final_candidates") or {}
        selected_path = Path(normalize_space(selected_record.get("path")))
        if (
            not selected_path.exists()
            or selected_record.get("sha256") != sha256_file(selected_path)
        ):
            raise R5DataError("final selection manifest does not hash-bind its selected rows")
        selected_ids = {
            normalize_space(row.get("item_id")) for row in read_jsonl(selected_path)
        }
        generated_ids = {row["item_id"] for row in rows}
        fresh_selection_eligible = final_selection.get("fresh_selection_eligible")
        if type(fresh_selection_eligible) is not bool:
            fresh_selection_eligible = (
                final_selection.get("confirmatory_fresh_set_eligible") is True
            )
        selection_gate_passed = (
            fresh_selection_eligible is True
            and int(final_selection.get("selected_n") or 0) >= 60
            and int(final_selection.get("pilot_family_overlap_count", -1)) == 0
            and int(final_selection.get("pilot_doi_overlap_count", -1)) == 0
            and selected_ids == generated_ids
        )
        if analysis_stage == "final" and not selection_gate_passed:
            raise R5DataError("final selection manifest fails the fresh-set acceptance gate")

    deltas = _paired_deltas(rows)
    contrast_summary = _contrast_summary(deltas, seed)
    paired_denominators = _paired_denominators(deltas)
    condition_summary = _condition_summary(rows)
    model_condition_summary = _model_condition_summary(rows)
    confirmatory_allowed = (
        analysis_stage == "final" and selection_gate_passed and human_gate_passed
    )
    summary = {
        "version": RETROSPECTIVE_STATS_VERSION,
        "analysis_stage": analysis_stage,
        "confirmatory_claim_allowed": confirmatory_allowed,
        "pilot_feasibility_only": analysis_stage == "pilot",
        "primary_metric": "required_contribution_recall",
        "primary_contrast": "E2_minus_E0",
        "secondary_rag_contrast": "E4_minus_E2",
        "generation_count": len(rows),
        "unique_item_count": len({row["item_id"] for row in rows}),
        "models": sorted({row["model"] for row in rows}),
        "conditions": sorted({row["condition"] for row in rows}),
        "label_provenance_counts": dict(label_provenance_counts),
        "contribution_override_kind": (
            "human_review" if human_bundle else "model_proxy_adjudication"
        ),
        "model_proxy_only": not human_bundle,
        "human_proxy_validity_gate_passed": human_gate_passed,
        "fresh_selection_gate_passed": selection_gate_passed,
        "stratum_proposal_counts": {
            stratum: sum(_stratum_includes(row["contamination"], stratum) for row in rows)
            for stratum in STRATA
        },
        "condition_metrics": condition_summary,
        "model_condition_metrics": model_condition_summary,
        "paired_denominators": paired_denominators,
        "contrasts": contrast_summary,
        "claim_boundary": (
            "Recovery of contributions from later successful approaches; not novelty, "
            "future prediction, real-world efficacy, or SOTA competitiveness."
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    per_proposal_path = write_jsonl(output_dir / "per_proposal_metrics.jsonl", rows)
    paired_path = write_jsonl(output_dir / "paired_deltas.jsonl", deltas)
    summary_path = output_dir / "summary.json"
    write_json(summary_path, summary)
    tables_path = atomic_write_text(output_dir / "results_tables.md", _results_markdown(summary))
    paths = {
        "generations": generations_path,
        "scores": scores_path,
        "hidden_outcomes": hidden_outcomes_path,
        "contamination": contamination_path,
        "per_proposal_metrics": per_proposal_path,
        "paired_deltas": paired_path,
        "summary": summary_path,
        "results_tables": tables_path,
    }
    if human_overrides_path:
        paths["human_overrides"] = human_overrides_path
    if human_audit_manifest_path:
        paths["human_audit_manifest"] = human_audit_manifest_path
    if proxy_overrides_path:
        paths["proxy_overrides"] = proxy_overrides_path
    if proxy_audit_manifest_path:
        paths["proxy_audit_manifest"] = proxy_audit_manifest_path
    if final_selection_manifest_path:
        paths["final_selection_manifest"] = final_selection_manifest_path
    manifest = artifact_manifest(
        paths,
        version=RETROSPECTIVE_STATS_VERSION,
        analysis_stage=analysis_stage,
        required_judges=required_judges,
        seed=seed,
        generation_count=len(rows),
        paired_delta_count=len(deltas),
        confirmatory_claim_allowed=confirmatory_allowed,
        pilot_and_final_denominators_separate=True,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest
