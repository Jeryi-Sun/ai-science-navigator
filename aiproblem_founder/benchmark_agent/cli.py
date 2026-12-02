"""CLI for benchmark_agent — collect / evaluate / stats subcommands.

Examples
--------
    # 1) Crawl + extract (slow; do once per dataset)
    python -m aiproblem_founder benchmark collect \
        --days 365 --paper-limit 200 --output-dir runs/benchmark/<run_id>/

    # 2) Evaluate one or more LLMs against the dataset (parallel per model)
    python -m aiproblem_founder benchmark evaluate \
        --dataset runs/benchmark/<run_id>/papers.jsonl \
        --model MODEL_ID_A \
        --model MODEL_ID_B

    # 3) Summarise per-model scores
    python -m aiproblem_founder benchmark stats \
        --input runs/benchmark/<run_id>/eval/<eval_run>/
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


def _cmd_collect(args: argparse.Namespace) -> None:
    from ..shared.settings import ApiSettings
    from .pipeline_collect import run_collect

    settings = ApiSettings.from_env()
    result = run_collect(
        output_dir=Path(args.output_dir) if args.output_dir else None,
        target_papers=args.target_papers,
        days=args.days,
        min_date=args.min_date,
        max_date=args.max_date,
        paper_limit=args.candidate_cap,
        use_llm_filter=not args.no_llm_filter,
        include_tier2=not args.tier1_only,
        intro_max=args.intro_max,
        methods_max=args.methods_max,
        results_max=args.results_max,
        settings=settings,
    )
    counts = result["counts"]
    print(f"\nrun_id : {result['run_id']}")
    print(f"accepted        : {counts['total_accepted']}")
    print(f"  ok            : {counts['ok']}")
    print(f"  partial       : {counts['partial']}")
    print(f"  failed        : {counts['failed']}")
    print(f"candidates seen : {counts['candidates_seen']}")
    print(f"dropped (non-core): {counts['dropped_not_core']}")
    print("\nOutputs:")
    for key, path in result["output_paths"].items():
        print(f"  {key:10s} {path}")


def _cmd_filter(args: argparse.Namespace) -> None:
    from ..shared.settings import ApiSettings
    from .filter_pipeline import run_filter

    settings = ApiSettings.from_env()
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Input not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    result = run_filter(
        input_papers=input_path,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        settings=settings,
    )
    print(f"\ntotal_input : {result['total_input']}")
    print(f"  kept      : {result['kept']}")
    print(f"  dropped   : {result['dropped']}")
    print(f"  errors    : {result['errors']}")
    print("\nVerdict counts:")
    for v, n in sorted(result["verdict_counts"].items(), key=lambda x: -x[1]):
        print(f"  {v:<22s} {n}")
    print("\nOutputs:")
    for key, path in result["output_paths"].items():
        print(f"  {key:10s} {path}")


def _cmd_evaluate(args: argparse.Namespace) -> None:
    from ..shared.net_guard import probe_connectivity
    from ..shared.settings import ApiSettings
    from .pipeline_evaluate import run_evaluate

    settings = ApiSettings.from_env()
    if not probe_connectivity(settings, timeout=5.0):
        print("WARNING: OpenAlex probe failed — proxy/tunnel may be down.", file=sys.stderr)
    if not settings.openrouter_api_key:
        print("ERROR: AIPROBLEM_OPENROUTER_API_KEY is empty. Set it in .env.", file=sys.stderr)
        sys.exit(2)

    if (settings.openrouter_review_model and
            any(settings.openrouter_review_model in m for m in args.model)):
        print(
            f"WARNING: judge model '{settings.openrouter_review_model}' overlaps "
            f"with a model being evaluated — bias risk.",
            file=sys.stderr,
        )

    result = run_evaluate(
        dataset_path=Path(args.dataset),
        models=args.model,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        paper_limit=args.paper_limit,
        concurrency=args.concurrency,
        require_extraction_ok=not args.include_partial,
        settings=settings,
    )
    print(f"\nOutput dir: {result['output_dir']}")
    print("\nPer-model summary (running totals):")
    for model, c in result["counts"].items():
        avg = (c["score_sum"] / c["total"]) if c["total"] else 0
        print(f"  {model:<40}  n={c['total']:>3}  method_avg={avg:.2f}  contam={c['contam']}")


def _cmd_stats(args: argparse.Namespace) -> None:
    from .stats import format_summary, summarise_eval_dir

    eval_dir = Path(args.input)
    if not eval_dir.exists():
        print(f"Eval dir not found: {eval_dir}", file=sys.stderr)
        sys.exit(1)
    summary = summarise_eval_dir(eval_dir)
    if not summary:
        print(f"No *_evaluations.jsonl files found under {eval_dir}", file=sys.stderr)
        sys.exit(1)
    print(format_summary(summary))


def _cmd_rerun_partial(args: argparse.Namespace) -> None:
    from ..shared.settings import ApiSettings
    from .rerun_partial import rerun_partial

    statuses: set[str] = set()
    if args.partial:
        statuses.add("partial")
    if args.failed:
        statuses.add("failed")
    if not statuses:
        statuses = {"partial"}  # default: partial only

    settings = ApiSettings.from_env()
    summary = rerun_partial(
        run_dir=Path(args.input),
        statuses_to_retry=statuses,
        paper_limit=args.paper_limit,
        intro_max=args.intro_max,
        methods_max=args.methods_max,
        results_max=args.results_max,
        settings=settings,
    )
    print()
    for k, v in summary.items():
        print(f"  {k:25s} {v}")


def _print_r5_result(result: dict) -> None:
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


def _cmd_r5_audit(args: argparse.Namespace) -> None:
    from .r5_dataset_audit import write_benchmark_audit

    result = write_benchmark_audit(
        papers_path=Path(args.papers),
        raw_papers_path=Path(args.raw_papers),
        feedback_profile_path=Path(args.feedback_profile) if args.feedback_profile else None,
        summary_path=Path(args.summary) if args.summary else None,
        output_dir=Path(args.output_dir),
    )
    _print_r5_result(result)


def _cmd_r5_build_retrospective_candidates(args: argparse.Namespace) -> None:
    from .r5_dataset_audit import build_retrospective_candidates

    _print_r5_result(build_retrospective_candidates(
        papers_path=Path(args.papers),
        raw_papers_path=Path(args.raw_papers),
        output_path=Path(args.output),
    ))


def _cmd_r5_sample_retrospective(args: argparse.Namespace) -> None:
    from .r5_dataset_audit import sample_retrospective_candidates

    _print_r5_result(sample_retrospective_candidates(
        input_path=Path(args.input),
        output_path=Path(args.output),
        target_n=args.target_n,
        seed=args.seed,
    ))


def _cmd_r5_prepare_retrospective_final_universe(args: argparse.Namespace) -> None:
    from .r5_retrospective_pool import prepare_retrospective_final_universe

    _print_r5_result(prepare_retrospective_final_universe(
        candidates_path=Path(args.candidates),
        pilot_rows_path=Path(args.pilot_rows),
        output_dir=Path(args.output_dir),
    ))


def _cmd_r5_shard_retrospective_final_universe(args: argparse.Namespace) -> None:
    from .r5_retrospective_pool import shard_retrospective_final_universe

    _print_r5_result(shard_retrospective_final_universe(
        universe_path=Path(args.universe),
        output_dir=Path(args.output_dir),
        shard_count=args.shard_count,
    ))


def _cmd_r5_fetch_retrospective_taxonomy(args: argparse.Namespace) -> None:
    from ..shared.settings import ApiSettings
    from .r5_retrospective_pool import fetch_retrospective_openalex_taxonomy

    _print_r5_result(fetch_retrospective_openalex_taxonomy(
        universe_path=Path(args.universe),
        output_dir=Path(args.output_dir),
        settings=ApiSettings.from_env(),
        batch_size=args.batch_size,
    ))


def _cmd_r5_assign_retrospective_families(args: argparse.Namespace) -> None:
    from .r5_retrospective_pool import assign_retrospective_semantic_families

    _print_r5_result(assign_retrospective_semantic_families(
        universe_path=Path(args.universe),
        taxonomy_path=Path(args.taxonomy),
        output_dir=Path(args.output_dir),
        embedding_model=args.embedding_model,
        same_field_threshold=args.same_field_threshold,
        same_topic_threshold=args.same_topic_threshold,
        cross_topic_threshold=args.cross_topic_threshold,
        audit_threshold=args.audit_threshold,
    ))


def _cmd_r5_build_retrospective_final_pool(args: argparse.Namespace) -> None:
    from .r5_retrospective_pool import build_retrospective_final_eligible_pool

    _print_r5_result(build_retrospective_final_eligible_pool(
        reviewed_candidates_path=Path(args.reviewed_candidates),
        validated_evidence_path=Path(args.validated_evidence),
        family_rows_path=Path(args.family_rows),
        output_dir=Path(args.output_dir),
        minimum_outcome_characters=args.minimum_outcome_characters,
    ))


def _cmd_r5_build_retrospective_evidence_queue(args: argparse.Namespace) -> None:
    from .r5_retrospective_pool import build_retrospective_final_evidence_queue

    _print_r5_result(build_retrospective_final_evidence_queue(
        reviewed_candidates_path=Path(args.reviewed_candidates),
        family_rows_path=Path(args.family_rows),
        output_dir=Path(args.output_dir),
        minimum_outcome_characters=args.minimum_outcome_characters,
    ))


def _cmd_r5_validate_retrospective_evidence(args: argparse.Namespace) -> None:
    from .r5_evidence_rebuild import validate_pre_solution_evidence_file

    _print_r5_result(validate_pre_solution_evidence_file(
        candidates_path=Path(args.candidates),
        packets_path=Path(args.packets),
        output_dir=Path(args.output_dir),
    ))


def _cmd_r5_rebuild_retrospective_evidence(args: argparse.Namespace) -> None:
    from ..shared.settings import ApiSettings
    from .r5_evidence_rebuild import rebuild_pre_solution_evidence

    _print_r5_result(rebuild_pre_solution_evidence(
        candidates_path=Path(args.candidates),
        output_dir=Path(args.output_dir),
        model=args.model,
        settings=ApiSettings.from_env(),
        limit=args.limit,
    ))


def _cmd_r5_retrieve_retrospective_source_pools(args: argparse.Namespace) -> None:
    from ..shared.settings import ApiSettings
    from .r5_evidence_rebuild import (
        retrieve_openalex_pre_solution_sources,
        retrieve_pre_solution_source_pools,
        retrieve_semantic_scholar_pre_solution_sources,
    )

    retrievers = {
        "openalex": (
            retrieve_openalex_pre_solution_sources,
            "openalex_polite_pool",
        ),
        "semantic_scholar": (
            retrieve_semantic_scholar_pre_solution_sources,
            "semantic_scholar_academic_graph_bulk_or_keyed_search",
        ),
    }
    retriever, backend = retrievers[args.backend]

    _print_r5_result(retrieve_pre_solution_source_pools(
        candidates_path=Path(args.candidates),
        output_dir=Path(args.output_dir),
        settings=ApiSettings.from_env(),
        question_packets_path=(
            Path(args.question_packets) if args.question_packets else None
        ),
        source_limit=args.source_limit,
        limit=args.limit,
        selection_role=args.selection_role,
        require_ai_core_verified=not args.include_unscreened,
        concurrency=args.concurrency,
        retriever=retriever,
        retrieval_backend=backend,
    ))


def _cmd_r5_merge_retrospective_source_pools(args: argparse.Namespace) -> None:
    from .r5_evidence_rebuild import merge_pre_solution_source_pool_backends

    _print_r5_result(merge_pre_solution_source_pool_backends(
        candidates_path=Path(args.candidates),
        source_pool_paths=[Path(path) for path in args.source_pools],
        source_pool_manifest_paths=[Path(path) for path in args.source_pool_manifest],
        output_dir=Path(args.output_dir),
    ))


def _cmd_r5_freeze_retrospective_source_successes(
    args: argparse.Namespace,
) -> None:
    from .r5_evidence_rebuild import freeze_successful_source_pool_subset

    _print_r5_result(freeze_successful_source_pool_subset(
        candidates_path=Path(args.candidates),
        source_pools_path=Path(args.source_pools),
        errors_path=Path(args.errors),
        source_pool_manifest_path=Path(args.source_pool_manifest),
        output_dir=Path(args.output_dir),
        minimum_successful=args.minimum_successful,
        selection_role=args.selection_role,
    ))


def _cmd_r5_freeze_interrupted_source_checkpoint(
    args: argparse.Namespace,
) -> None:
    from .r5_evidence_rebuild import freeze_interrupted_source_pool_checkpoint

    _print_r5_result(freeze_interrupted_source_pool_checkpoint(
        candidates_path=Path(args.candidates),
        question_packets_path=Path(args.question_packets),
        source_pools_path=Path(args.source_pools),
        output_dir=Path(args.output_dir),
        interruption_reason=args.interruption_reason,
        minimum_successful=args.minimum_successful,
    ))


def _cmd_r5_export_retrospective_evidence_packets(
    args: argparse.Namespace,
) -> None:
    from .r5_evidence_rebuild import export_pre_solution_external_packets

    _print_r5_result(export_pre_solution_external_packets(
        candidates_path=Path(args.candidates),
        source_pools_path=Path(args.source_pools),
        source_pool_manifest_path=Path(args.source_pool_manifest),
        output_dir=Path(args.output_dir),
        model=args.model,
        selection_role=args.selection_role,
    ))


def _cmd_r5_import_retrospective_evidence_outputs(
    args: argparse.Namespace,
) -> None:
    from .r5_evidence_rebuild import import_pre_solution_external_outputs

    _print_r5_result(import_pre_solution_external_outputs(
        candidates_path=Path(args.candidates),
        source_pools_path=Path(args.source_pools),
        packets_path=Path(args.packets),
        packet_manifest_path=Path(args.packet_manifest),
        external_outputs_path=Path(args.external_outputs),
        external_errors_path=(
            Path(args.external_errors) if args.external_errors else None
        ),
        output_dir=Path(args.output_dir),
        model=args.model,
        selection_role=args.selection_role,
    ))


def _cmd_r5_merge_retrospective_evidence(args: argparse.Namespace) -> None:
    from .r5_evidence_rebuild import merge_pre_solution_evidence_rebuilds

    _print_r5_result(merge_pre_solution_evidence_rebuilds(
        candidates_path=Path(args.candidates),
        shard_output_dirs=[Path(path) for path in args.shard_output_dir],
        output_dir=Path(args.output_dir),
    ))


def _cmd_r5_audit_discovery(args: argparse.Namespace) -> None:
    from .r5_dataset_build import audit_discovery_manifest

    _print_r5_result(audit_discovery_manifest(
        Path(args.agent1_runs_manifest), Path(args.output_dir)
    ))


def _cmd_r5_sample_discovery_stability(args: argparse.Namespace) -> None:
    from .r5_dataset_build import sample_discovery_stability_runs

    _print_r5_result(sample_discovery_stability_runs(
        manifest_path=Path(args.agent1_runs_manifest),
        output_path=Path(args.output),
        per_field=args.per_field,
        seed=args.seed,
    ))


def _cmd_r5_evaluate_discovery_stability(args: argparse.Namespace) -> None:
    from .r5_dataset_build import evaluate_discovery_stability

    _print_r5_result(evaluate_discovery_stability(
        sample_path=Path(args.sample),
        fresh_manifest_path=Path(args.fresh_manifest),
        output_dir=Path(args.output_dir),
        low_tractability_difference_max=args.low_tractability_difference_max,
        open_retention_difference_max=args.open_retention_difference_max,
        tractability_jsd_max=args.tractability_jsd_max,
    ))


def _cmd_r5_discover_agent1_runs(args: argparse.Namespace) -> None:
    from .r5_dataset_build import discover_reusable_agent1_runs

    _print_r5_result(discover_reusable_agent1_runs(
        agent1_root=Path(args.agent1_root),
        output_path=Path(args.output),
        topics_index_path=Path(args.topics_index) if args.topics_index else None,
    ))


def _cmd_r5_build_discovery(args: argparse.Namespace) -> None:
    from .r5_dataset_build import build_discovery_pool

    _print_r5_result(build_discovery_pool(
        manifest_path=Path(args.agent1_runs_manifest),
        output_path=Path(args.output),
        min_evidence_gap=args.min_evidence_gap,
        min_tractability=args.min_tractability,
        require_question_form=not args.allow_non_question,
        drop_survey=not args.keep_survey,
        require_reusable_manifest=not args.allow_unverified_manifest,
    ))


def _cmd_r5_build_maturity_candidates(args: argparse.Namespace) -> None:
    from .r5_dataset_build import build_maturity_candidates

    _print_r5_result(build_maturity_candidates(
        discovery_pool_path=Path(args.discovery_pool),
        dossiers_path=Path(args.dossiers),
        ranked_path=Path(args.ranked),
        solved_path=Path(args.solved),
        output_dir=Path(args.output_dir),
    ))


def _cmd_r5_sample_maturity_annotations(args: argparse.Namespace) -> None:
    from .r5_dataset_build import sample_maturity_annotation_queues

    _print_r5_result(sample_maturity_annotation_queues(
        candidates_path=Path(args.candidates),
        output_dir=Path(args.output_dir),
        prevalence_sample_size=args.prevalence_sample_size,
        balanced_candidate_per_machine_class=args.balanced_candidate_per_machine_class,
        pilot_per_machine_class=args.pilot_per_machine_class,
        seed=args.seed,
        require_pre_evidence_roles=not args.allow_legacy_post_evidence_sampling,
    ))


def _cmd_r5_sample_discovery(args: argparse.Namespace) -> None:
    from .r5_dataset_build import sample_discovery_pool

    _print_r5_result(sample_discovery_pool(
        input_path=Path(args.input),
        output_path=Path(args.output),
        target_n=args.target_n,
        seed=args.seed,
    ))


def _cmd_r5_sample_pre_evidence(args: argparse.Namespace) -> None:
    from .r5_dataset_build import sample_pre_evidence_queues

    _print_r5_result(sample_pre_evidence_queues(
        input_path=Path(args.input),
        output_dir=Path(args.output_dir),
        prevalence_sample_size=args.prevalence_sample_size,
        enrichment_per_tractability=args.enrichment_per_tractability,
        pipeline_pilot_per_tractability=args.pipeline_pilot_per_tractability,
        seed=args.seed,
    ))


def _cmd_r5_validate_web_source_cards(args: argparse.Namespace) -> None:
    from .r5_web_evidence import validate_web_source_cards

    result = validate_web_source_cards(
        discovery_pool_path=Path(args.discovery_pool),
        source_cards_path=Path(args.source_cards),
        support_map_path=Path(args.support_map),
    )
    _print_r5_result({"counts": result["counts"]})


def _cmd_r5_slice_web_queue(args: argparse.Namespace) -> None:
    from .r5_web_evidence import slice_web_evidence_queue

    _print_r5_result(slice_web_evidence_queue(
        input_path=Path(args.input),
        start_index=args.start_index,
        end_index=args.end_index,
        output_dir=Path(args.output_dir),
        tranche_id=args.tranche_id,
    ))


def _cmd_r5_merge_web_source_cards(args: argparse.Namespace) -> None:
    from .r5_web_evidence import merge_web_source_card_parts

    _print_r5_result(merge_web_source_card_parts(
        discovery_pool_path=Path(args.discovery_pool),
        source_card_parts=[Path(path) for path in args.source_card_part],
        support_map_parts=[Path(path) for path in args.support_map_part],
        output_dir=Path(args.output_dir),
    ))


def _cmd_r5_merge_web_model_stage(args: argparse.Namespace) -> None:
    from .r5_web_evidence import merge_web_model_stage_parts

    _print_r5_result(merge_web_model_stage_parts(
        discovery_pool_path=Path(args.discovery_pool),
        stage=args.stage,
        part_paths=[Path(path) for path in args.part],
        model_call_parts=[Path(path) for path in args.model_call_part],
        output_dir=Path(args.output_dir),
    ))


def _cmd_r5_merge_agent3(args: argparse.Namespace) -> None:
    from .r5_web_evidence import merge_agent3_ranked_parts

    _print_r5_result(merge_agent3_ranked_parts(
        discovery_pool_path=Path(args.discovery_pool),
        part_paths=[Path(path) for path in args.part],
        output_dir=Path(args.output_dir),
    ))


def _cmd_r5_build_web_dossiers(args: argparse.Namespace) -> None:
    from ..shared.settings import ApiSettings
    from .r5_web_evidence import build_web_dossiers

    _print_r5_result(build_web_dossiers(
        discovery_pool_path=Path(args.discovery_pool),
        source_cards_path=Path(args.source_cards),
        support_map_path=Path(args.support_map),
        output_dir=Path(args.output_dir),
        model=args.model,
        settings=ApiSettings.from_env(),
        limit=args.limit,
    ))


def _cmd_r5_aggregate_maturity_screening(args: argparse.Namespace) -> None:
    from .r5_dataset_build import aggregate_maturity_screening

    _print_r5_result(aggregate_maturity_screening(
        discovery_pool_path=Path(args.discovery_pool),
        part_paths=[Path(path) for path in args.part],
        output_dir=Path(args.output_dir),
        expected_prevalence_n=args.expected_prevalence_n,
        expected_enrichment_n=args.expected_enrichment_n,
    ))


def _cmd_r5_assess_web_solved(args: argparse.Namespace) -> None:
    from ..shared.settings import ApiSettings
    from .r5_web_evidence import assess_web_solved

    _print_r5_result(assess_web_solved(
        discovery_pool_path=Path(args.discovery_pool),
        source_cards_path=Path(args.source_cards),
        support_map_path=Path(args.support_map),
        dossiers_path=Path(args.dossiers),
        output_dir=Path(args.output_dir),
        model=args.model,
        settings=ApiSettings.from_env(),
        limit=args.limit,
    ))


def _cmd_r5_normalize_solved_provenance(args: argparse.Namespace) -> None:
    from .r5_web_evidence import normalize_web_solved_provenance

    _print_r5_result(normalize_web_solved_provenance(
        input_path=Path(args.input),
        output_dir=Path(args.output_dir),
    ))


def _cmd_r5_summarize_web_pilot(args: argparse.Namespace) -> None:
    from .r5_web_evidence import summarize_web_maturity_pilot

    _print_r5_result(summarize_web_maturity_pilot(
        candidates_path=Path(args.candidates),
        source_cards_path=Path(args.source_cards),
        support_map_path=Path(args.support_map),
        output_dir=Path(args.output_dir),
    ))


def _cmd_r5_export_annotation(args: argparse.Namespace) -> None:
    from .r5_annotation import export_annotation_packets

    _print_r5_result(export_annotation_packets(
        candidates_path=Path(args.candidates), output_dir=Path(args.output_dir), seed=args.seed
    ))


def _cmd_r5_export_retrospective_annotation(args: argparse.Namespace) -> None:
    from .r5_annotation import export_retrospective_annotation_packets

    _print_r5_result(export_retrospective_annotation_packets(
        candidates_path=Path(args.candidates),
        validated_evidence_path=Path(args.validated_evidence),
        output_dir=Path(args.output_dir),
        seed=args.seed,
    ))


def _cmd_r5_annotation_agreement(args: argparse.Namespace) -> None:
    from .r5_annotation import annotation_agreement

    _print_r5_result(annotation_agreement(
        Path(args.reviewer_a),
        Path(args.reviewer_b),
        output_path=Path(args.output) if args.output else None,
        source_snapshot_path=(
            Path(args.source_snapshot) if args.source_snapshot else None
        ),
    ))


def _cmd_r5_export_maturity_adjudication(args: argparse.Namespace) -> None:
    from .r5_annotation import export_maturity_adjudication_packet

    _print_r5_result(export_maturity_adjudication_packet(
        reviewer_a_path=Path(args.reviewer_a),
        reviewer_b_path=Path(args.reviewer_b),
        source_snapshot_path=Path(args.source_snapshot),
        output_dir=Path(args.output_dir),
    ))


def _cmd_r5_retrospective_annotation_agreement(args: argparse.Namespace) -> None:
    from .r5_annotation import retrospective_annotation_agreement

    _print_r5_result(retrospective_annotation_agreement(
        Path(args.reviewer_a),
        Path(args.reviewer_b),
        output_path=Path(args.output) if args.output else None,
    ))


def _cmd_r5_export_retrospective_adjudication(args: argparse.Namespace) -> None:
    from .r5_annotation import export_retrospective_adjudication_packet

    _print_r5_result(export_retrospective_adjudication_packet(
        reviewer_a_path=Path(args.reviewer_a),
        reviewer_b_path=Path(args.reviewer_b),
        output_dir=Path(args.output_dir),
    ))


def _cmd_r5_unblind_adjudications(args: argparse.Namespace) -> None:
    from .r5_annotation import unblind_adjudications

    _print_r5_result(unblind_adjudications(
        adjudicated_path=Path(args.adjudicated),
        key_path=Path(args.annotation_key),
        output_path=Path(args.output),
    ))


def _cmd_r5_unblind_retrospective(args: argparse.Namespace) -> None:
    from .r5_annotation import unblind_retrospective_adjudications

    _print_r5_result(unblind_retrospective_adjudications(
        adjudicated_path=Path(args.adjudicated),
        key_path=Path(args.annotation_key),
        output_path=Path(args.output),
    ))


def _cmd_r5_freeze_maturity(args: argparse.Namespace) -> None:
    from .r5_freeze import freeze_maturity_dataset

    _print_r5_result(freeze_maturity_dataset(
        candidates_path=Path(args.candidates),
        annotations_path=Path(args.annotations),
        output_dir=Path(args.output_dir),
        dataset_version=args.dataset_version,
        per_class=args.per_class,
        prevalence_sample_size=args.prevalence_sample_size,
        screening_pool_path=Path(args.screening_pool) if args.screening_pool else None,
        min_domains_per_class=args.min_domains_per_class,
        max_e3_token_ratio_delta=args.max_e3_token_ratio_delta,
        seed=args.seed,
    ))


def _cmd_r5_freeze_retrospective(args: argparse.Namespace) -> None:
    from .r5_freeze import freeze_retrospective_dataset

    _print_r5_result(freeze_retrospective_dataset(
        candidates_path=Path(args.candidates),
        validated_evidence_path=Path(args.validated_evidence),
        annotations_path=Path(args.annotations),
        output_dir=Path(args.output_dir),
        dataset_version=args.dataset_version,
        target_n=args.target_n,
        human_review_manifest_path=Path(args.human_review_manifest),
        seed=args.seed,
    ))


def _cmd_r5_preflight_retrospective_proxies(args: argparse.Namespace) -> None:
    from ..shared.settings import ApiSettings
    from .r5_retrospective_model_proxy import preflight_retrospective_proxy_models

    _print_r5_result(preflight_retrospective_proxy_models(
        models=args.model,
        settings=ApiSettings.from_env(),
        output_path=Path(args.output),
    ))


def _cmd_r5_audit_retrospective_outcomes(args: argparse.Namespace) -> None:
    from .r5_retrospective_model_proxy import audit_retrospective_outcome_coverage

    _print_r5_result(audit_retrospective_outcome_coverage(
        source_path=Path(args.source),
        output_path=Path(args.output),
        expected_items=args.expected_items,
        minimum_evidence_ready=args.minimum_evidence_ready,
        minimum_excerpt_characters=args.minimum_excerpt_characters,
    ))


def _cmd_r5_repair_retrospective_outcomes(args: argparse.Namespace) -> None:
    from .r5_outcome_repair import repair_retrospective_outcomes

    _print_r5_result(repair_retrospective_outcomes(
        papers_path=Path(args.papers),
        raw_papers_path=Path(args.raw_papers),
        source_snapshot_path=Path(args.source_snapshot),
        repair_cards_path=Path(args.repair_cards),
        output_dir=Path(args.output_dir),
        expected_items=args.expected_items,
        minimum_evidence_ready=args.minimum_evidence_ready,
        minimum_excerpt_characters=args.minimum_excerpt_characters,
    ))


def _cmd_r5_repair_retrospective_source(args: argparse.Namespace) -> None:
    from .r5_outcome_repair import repair_retrospective_source_snapshot

    _print_r5_result(repair_retrospective_source_snapshot(
        source_snapshot_path=Path(args.source_snapshot),
        repair_cards_path=Path(args.repair_cards),
        output_dir=Path(args.output_dir),
        expected_items=args.expected_items,
        minimum_evidence_ready=args.minimum_evidence_ready,
        minimum_excerpt_characters=args.minimum_excerpt_characters,
    ))


def _cmd_r5_run_retrospective_proxy(args: argparse.Namespace) -> None:
    from ..shared.settings import ApiSettings
    from .r5_retrospective_model_proxy import run_retrospective_proxy_annotation

    _print_r5_result(run_retrospective_proxy_annotation(
        source_path=Path(args.source),
        output_dir=Path(args.output_dir),
        model=args.model,
        reviewer=args.reviewer,
        settings=ApiSettings.from_env(),
        seed=args.seed,
    ))


def _cmd_r5_export_retrospective_proxy_packets(args: argparse.Namespace) -> None:
    from .r5_retrospective_model_proxy import export_retrospective_proxy_packets

    _print_r5_result(export_retrospective_proxy_packets(
        source_path=Path(args.source),
        coverage_audit_path=Path(args.coverage_audit),
        identity_audit_path=Path(args.identity_audit),
        output_dir=Path(args.output_dir),
        model=args.model,
        reviewer=args.reviewer,
        prompt_profile=args.prompt_profile,
    ))


def _cmd_r5_sanitize_retrospective_proxy_source(args: argparse.Namespace) -> None:
    from .r5_retrospective_prompt_safety import sanitize_retrospective_proxy_source

    _print_r5_result(sanitize_retrospective_proxy_source(
        source_path=Path(args.source),
        output_dir=Path(args.output_dir),
        expected_items=args.expected_items,
    ))


def _cmd_r5_import_retrospective_proxy_outputs(args: argparse.Namespace) -> None:
    from .r5_retrospective_model_proxy import import_external_retrospective_proxy_outputs

    _print_r5_result(import_external_retrospective_proxy_outputs(
        source_path=Path(args.source),
        packets_path=Path(args.packets),
        packet_manifest_path=Path(args.packet_manifest),
        external_outputs_path=Path(args.external_outputs),
        output_dir=Path(args.output_dir),
        model=args.model,
        reviewer=args.reviewer,
    ))


def _cmd_r5_prepare_retrospective_proxy_adjudication(args: argparse.Namespace) -> None:
    from .r5_retrospective_model_proxy import prepare_retrospective_model_proxy_adjudication

    _print_r5_result(prepare_retrospective_model_proxy_adjudication(
        source_path=Path(args.source),
        reviewer_a_path=Path(args.reviewer_a),
        reviewer_b_path=Path(args.reviewer_b),
        reviewer_a_manifest_path=Path(args.reviewer_a_manifest),
        reviewer_b_manifest_path=Path(args.reviewer_b_manifest),
        output_dir=Path(args.output_dir),
    ))


def _cmd_r5_prepare_retrospective_human_draft(args: argparse.Namespace) -> None:
    from .r5_retrospective_model_proxy import (
        prepare_retrospective_human_verified_draft,
    )

    _print_r5_result(prepare_retrospective_human_verified_draft(
        adjudication_dir=Path(args.adjudication_dir),
        output_dir=Path(args.output_dir),
    ))


def _cmd_r5_prepare_retrospective_proxy_reference(args: argparse.Namespace) -> None:
    from .r5_retrospective_model_proxy import (
        prepare_retrospective_llm_drafted_proxy_reference,
    )

    _print_r5_result(prepare_retrospective_llm_drafted_proxy_reference(
        adjudication_dir=Path(args.adjudication_dir),
        key_path=Path(args.annotation_key),
        output_dir=Path(args.output_dir),
        review_policy_amendment_path=Path(args.review_policy_amendment),
        eligible_item_ids_path=(
            Path(args.eligible_item_ids) if args.eligible_item_ids else None
        ),
        review_process_note=args.review_process_note,
    ))


def _cmd_r5_import_retrospective_human_adjudication(args: argparse.Namespace) -> None:
    from .r5_retrospective_model_proxy import import_retrospective_human_adjudication

    _print_r5_result(import_retrospective_human_adjudication(
        adjudication_dir=Path(args.adjudication_dir),
        completed_path=Path(args.completed),
        key_path=Path(args.annotation_key),
        output_dir=Path(args.output_dir),
        reviewer_id=args.reviewer_id,
        reviewer_qualification=args.reviewer_qualification,
        reviewer_kind=args.reviewer_kind,
        review_process_note=args.review_process_note,
        review_policy=args.review_policy,
        fresh_reviewed_item_count=args.fresh_reviewed_item_count,
        carryforward_item_count=args.carryforward_item_count,
        evaluation_gate_eligible=True if args.allow_evaluation_gate else None,
        review_policy_amendment_path=(
            Path(args.review_policy_amendment)
            if args.review_policy_amendment else None
        ),
    ))


def _cmd_r5_build_e4_literature(args: argparse.Namespace) -> None:
    from .r5_e4_literature import build_e4_literature_packets

    _print_r5_result(build_e4_literature_packets(
        dataset_path=Path(args.dataset),
        provenance_path=Path(args.provenance),
        validated_evidence_path=Path(args.validated_evidence),
        hidden_outcomes_path=Path(args.hidden_outcomes),
        source_card_paths=[Path(value) for value in args.source_cards],
        source_protocol_path=Path(args.source_protocol),
        output_dir=Path(args.output_dir),
        min_sources=args.min_sources,
        max_sources=args.max_sources,
    ))


def _cmd_r5_prepare_e4_source_cards(args: argparse.Namespace) -> None:
    from .r5_e4_literature import prepare_e4_source_cards_from_frozen_pools

    _print_r5_result(prepare_e4_source_cards_from_frozen_pools(
        target_candidates_path=Path(args.target_candidates),
        validated_evidence_path=Path(args.validated_evidence),
        source_pools_path=Path(args.source_pools),
        source_pool_manifest_path=Path(args.source_pool_manifest),
        output_dir=Path(args.output_dir),
        min_sources=args.min_sources,
        max_sources=args.max_sources,
    ))


def _cmd_r5_export_e4_selection_packets(args: argparse.Namespace) -> None:
    from .r5_e4_literature import export_e4_selection_packets

    _print_r5_result(export_e4_selection_packets(
        target_candidates_path=Path(args.target_candidates),
        validated_evidence_path=Path(args.validated_evidence),
        source_pools_path=Path(args.source_pools),
        source_pool_manifest_path=Path(args.source_pool_manifest),
        output_dir=Path(args.output_dir),
        model=args.model,
    ))


def _cmd_r5_import_e4_selection_outputs(args: argparse.Namespace) -> None:
    from .r5_e4_literature import import_e4_selection_outputs

    _print_r5_result(import_e4_selection_outputs(
        target_candidates_path=Path(args.target_candidates),
        validated_evidence_path=Path(args.validated_evidence),
        selection_source_pools_path=Path(args.selection_source_pools),
        packets_path=Path(args.packets),
        packet_manifest_path=Path(args.packet_manifest),
        external_outputs_path=Path(args.external_outputs),
        external_errors_path=(
            Path(args.external_errors) if args.external_errors else None
        ),
        output_dir=Path(args.output_dir),
        model=args.model,
    ))


def _cmd_r5_audit_e4_source_cards(args: argparse.Namespace) -> None:
    from .r5_e4_literature import audit_e4_source_cards

    _print_r5_result(audit_e4_source_cards(
        target_candidates_path=Path(args.target_candidates),
        validated_evidence_path=Path(args.validated_evidence),
        source_card_paths=[Path(value) for value in args.source_cards],
        output_path=Path(args.output),
        expected_items=args.expected_items,
        min_sources=args.min_sources,
        max_sources=args.max_sources,
    ))


def _cmd_r5_freeze_common_support(args: argparse.Namespace) -> None:
    from .r5_common_support import freeze_effect_blind_common_support

    _print_r5_result(freeze_effect_blind_common_support(
        dataset_path=Path(args.dataset),
        hidden_outcomes_path=Path(args.hidden_outcomes),
        provenance_path=Path(args.provenance),
        literature_path=Path(args.literature),
        packets_path=Path(args.packets),
        partial_outputs_path=Path(args.partial_outputs),
        technical_errors_path=Path(args.technical_errors),
        partial_manifest_path=Path(args.partial_manifest),
        pilot_root=Path(args.pilot_root),
        output_dir=Path(args.output_dir),
        expected_items=args.expected_items,
        minimum_common_items=args.minimum_common_items,
    ))


def _cmd_r5_finalize_provider_refusal(args: argparse.Namespace) -> None:
    from .r5_common_support import finalize_provider_policy_refusal_partial

    _print_r5_result(finalize_provider_policy_refusal_partial(
        packets_path=Path(args.packets),
        partial_outputs_path=Path(args.partial_outputs),
        technical_errors_path=Path(args.technical_errors),
        output_path=Path(args.output),
    ))


def _cmd_r5_derive_final_common_support(args: argparse.Namespace) -> None:
    from .r5_common_support import derive_final_common_support_selection

    _print_r5_result(derive_final_common_support_selection(
        final_selection_path=Path(args.final_selection),
        final_selection_manifest_path=Path(args.final_selection_manifest),
        common_support_path=Path(args.common_support),
        common_support_manifest_path=Path(args.common_support_manifest),
        output_dir=Path(args.output_dir),
    ))


def _cmd_r5_freeze_common_support_external_scores(
    args: argparse.Namespace,
) -> None:
    from .r5_common_support import freeze_common_support_external_score_outputs

    _print_r5_result(freeze_common_support_external_score_outputs(
        common_packets_path=Path(args.common_packets),
        source_outputs_path=Path(args.source_outputs),
        source_errors_path=Path(args.source_errors),
        requested_model=args.model,
        output_dir=Path(args.output_dir),
    ))


def _cmd_r5_freeze_common_support_generation_run(
    args: argparse.Namespace,
) -> None:
    from .r5_common_support import freeze_common_support_generation_run

    _print_r5_result(freeze_common_support_generation_run(
        generations_path=Path(args.generations),
        item_selection_path=Path(args.item_selection),
        item_selection_manifest_path=Path(args.item_selection_manifest),
        output_dir=Path(args.output_dir),
    ))


def _cmd_r5_retrospective_contamination(args: argparse.Namespace) -> None:
    from ..shared.settings import ApiSettings
    from .r5_retrospective_contamination import run_retrospective_contamination_probe

    _print_r5_result(run_retrospective_contamination_probe(
        generations_path=Path(args.generations),
        provenance_path=Path(args.provenance),
        hidden_outcomes_path=Path(args.hidden_outcomes),
        model_cutoff_registry_path=Path(args.model_cutoff_registry),
        output_dir=Path(args.output_dir),
        judges=args.judge,
        settings=ApiSettings.from_env(),
        seed=args.seed,
    ))


def _cmd_r5_export_contribution_review(args: argparse.Namespace) -> None:
    from .r5_retrospective_audit import export_blind_contribution_review

    _print_r5_result(export_blind_contribution_review(
        generations_path=Path(args.generations),
        scores_path=Path(args.scores),
        hidden_outcomes_path=Path(args.hidden_outcomes),
        output_dir=Path(args.output_dir),
        agreement_sample_fraction=args.agreement_sample_fraction,
        seed=args.seed,
    ))


def _cmd_r5_import_contribution_review(args: argparse.Namespace) -> None:
    from .r5_retrospective_audit import import_blind_contribution_review

    _print_r5_result(import_blind_contribution_review(
        completed_review_path=Path(args.completed_review),
        source_packet_path=Path(args.source_packet),
        hidden_key_path=Path(args.hidden_key),
        output_dir=Path(args.output_dir),
        minimum_kappa=args.minimum_kappa,
    ))


def _cmd_r5_export_contribution_proxy_adjudication(args: argparse.Namespace) -> None:
    from .r5_retrospective_audit import export_proxy_contribution_adjudication

    _print_r5_result(export_proxy_contribution_adjudication(
        generations_path=Path(args.generations),
        scores_path=Path(args.scores),
        hidden_outcomes_path=Path(args.hidden_outcomes),
        output_dir=Path(args.output_dir),
        requested_model=args.model,
    ))


def _cmd_r5_import_contribution_proxy_adjudication(args: argparse.Namespace) -> None:
    from .r5_retrospective_audit import import_proxy_contribution_adjudication

    _print_r5_result(import_proxy_contribution_adjudication(
        packets_path=Path(args.packets),
        selection_key_path=Path(args.selection_key),
        external_outputs_path=Path(args.external_outputs),
        output_dir=Path(args.output_dir),
        requested_model=args.model,
    ))


def _cmd_r5_retrospective_pilot_gate(args: argparse.Namespace) -> None:
    from .r5_retrospective_selection import evaluate_retrospective_pilot_gate

    _print_r5_result(evaluate_retrospective_pilot_gate(
        reviewer_a_path=Path(args.reviewer_a),
        reviewer_b_path=Path(args.reviewer_b),
        reviewer_a_manifest_path=Path(args.reviewer_a_manifest),
        reviewer_b_manifest_path=Path(args.reviewer_b_manifest),
        human_annotations_path=Path(args.human_annotations),
        human_review_manifest_path=Path(args.human_review_manifest),
        e4_literature_path=Path(args.e4_literature),
        contamination_path=Path(args.contamination),
        output_path=Path(args.output),
        common_support_path=(
            Path(args.common_support) if args.common_support else None
        ),
        common_support_manifest_path=(
            Path(args.common_support_manifest)
            if args.common_support_manifest else None
        ),
        expected_pilot_n=args.expected_pilot_n,
        minimum_included=args.minimum_included,
        minimum_kappa=args.minimum_kappa,
        maximum_human_overturn_rate=args.maximum_human_overturn_rate,
        minimum_e4_coverage=args.minimum_e4_coverage,
        minimum_contamination_coverage=args.minimum_contamination_coverage,
    ))


def _cmd_r5_select_retrospective_final(args: argparse.Namespace) -> None:
    from .r5_retrospective_selection import select_fresh_retrospective_final_set

    _print_r5_result(select_fresh_retrospective_final_set(
        candidates_path=Path(args.candidates),
        pilot_rows_path=Path(args.pilot_rows),
        pilot_gate_path=Path(args.pilot_gate),
        output_dir=Path(args.output_dir),
        target_n=args.target_n,
        minimum_n=args.minimum_n,
        seed=args.seed,
    ))


def _cmd_r5_select_pairwise_replication(args: argparse.Namespace) -> None:
    from .r5_pairwise import select_pairwise_replication_set

    _print_r5_result(select_pairwise_replication_set(
        candidates_path=Path(args.candidates),
        current_rows_path=Path(args.current_rows),
        pilot_rows_path=Path(args.pilot_rows),
        output_dir=Path(args.output_dir),
        target_n=args.target_n,
        seed=args.seed,
    ))


def _cmd_r5_replace_pairwise_replication_technical_failures(
    args: argparse.Namespace,
) -> None:
    from .r5_pairwise import replace_pairwise_replication_technical_failures

    _print_r5_result(
        replace_pairwise_replication_technical_failures(
            candidates_path=Path(args.candidates),
            current_rows_path=Path(args.current_rows),
            pilot_rows_path=Path(args.pilot_rows),
            selection_path=Path(args.selection),
            selection_manifest_path=Path(args.selection_manifest),
            generation_packets_path=Path(args.generation_packets),
            technical_errors_paths=[
                Path(path) for path in args.technical_errors
            ],
            output_dir=Path(args.output_dir),
            seed=args.seed,
        )
    )


def _cmd_r5_freeze_pairwise_replication(args: argparse.Namespace) -> None:
    from .r5_pairwise import freeze_pairwise_replication_dataset

    _print_r5_result(freeze_pairwise_replication_dataset(
        selection_path=Path(args.selection),
        selection_manifest_path=Path(args.selection_manifest),
        validated_evidence_path=Path(args.validated_evidence),
        output_dir=Path(args.output_dir),
    ))


def _cmd_r5_prepare_pairwise_packets(args: argparse.Namespace) -> None:
    from .r5_pairwise import prepare_pairwise_packets

    _print_r5_result(prepare_pairwise_packets(
        generations_path=Path(args.generations),
        dataset_path=Path(args.dataset),
        requested_judge=args.judge,
        comparison=args.comparison,
        context_mode=args.context_mode,
        dataset_set=args.dataset_set,
        output_dir=Path(args.output_dir),
        authorization_path=Path(args.authorization),
        literature_path=Path(args.literature) if args.literature else None,
        item_selection_path=(
            Path(args.item_selection) if args.item_selection else None
        ),
        item_selection_manifest_path=(
            Path(args.item_selection_manifest)
            if args.item_selection_manifest
            else None
        ),
    ))


def _cmd_r5_import_pairwise_scores(args: argparse.Namespace) -> None:
    from .r5_pairwise import import_pairwise_scores

    _print_r5_result(import_pairwise_scores(
        packets_path=Path(args.packets),
        condition_key_path=Path(args.condition_key),
        packet_manifest_path=Path(args.packet_manifest),
        external_output_paths=[Path(value) for value in args.external_output],
        external_error_paths=[
            Path(value) for value in (args.external_error or [])
        ],
        output_dir=Path(args.output_dir),
    ))


def _cmd_r5_export_pairwise_human_audit(args: argparse.Namespace) -> None:
    from .r5_pairwise import export_pairwise_human_audit

    _print_r5_result(export_pairwise_human_audit(
        score_paths=[Path(value) for value in args.scores],
        generations_paths=[Path(value) for value in args.generations],
        dataset_paths=[Path(value) for value in args.dataset],
        output_dir=Path(args.output_dir),
        hidden_output_dir=(
            Path(args.hidden_output_dir) if args.hidden_output_dir else None
        ),
        agreement_sample_fraction=args.agreement_sample_fraction,
        seed=args.seed,
    ))


def _cmd_r5_import_pairwise_human_audit(args: argparse.Namespace) -> None:
    from .r5_pairwise import import_pairwise_human_audit

    _print_r5_result(import_pairwise_human_audit(
        completed_review_path=Path(args.completed_review),
        source_packet_path=Path(args.source_packet),
        hidden_key_path=Path(args.hidden_key),
        output_dir=Path(args.output_dir),
        reviewer_qualification=args.reviewer_qualification,
        minimum_kappa=args.minimum_kappa,
        maximum_agreement_overturn_rate=args.maximum_agreement_overturn_rate,
    ))


def _cmd_r5_pairwise_stats(args: argparse.Namespace) -> None:
    from .r5_pairwise_stats import compute_pairwise_statistics

    _print_r5_result(compute_pairwise_statistics(
        score_paths=[Path(value) for value in args.scores],
        contamination_paths=[Path(value) for value in args.contamination],
        human_reviews_path=(
            Path(args.human_reviews) if args.human_reviews else None
        ),
        human_validation_summary_path=(
            Path(args.human_validation_summary)
            if args.human_validation_summary
            else None
        ),
        output_dir=Path(args.output_dir),
        seed=args.seed,
        bootstrap_iterations=args.bootstrap_iterations,
    ))


def _cmd_r5_freeze_retrospective_analysis_selection(
    args: argparse.Namespace,
) -> None:
    from .r5_retrospective_selection import freeze_effect_blind_analysis_selection

    _print_r5_result(freeze_effect_blind_analysis_selection(
        parent_selection_manifest_path=Path(args.parent_selection_manifest),
        freeze_manifest_path=Path(args.freeze_manifest),
        dataset_path=Path(args.dataset),
        e4_literature_path=Path(args.e4_literature),
        output_dir=Path(args.output_dir),
        minimum_n=args.minimum_n,
    ))


def _cmd_r5_review_ai_core(args: argparse.Namespace) -> None:
    from ..shared.settings import ApiSettings
    from .r5_ai_core_review import review_retrospective_candidates

    _print_r5_result(review_retrospective_candidates(
        candidates_path=Path(args.candidates),
        output_dir=Path(args.output_dir),
        model=args.model,
        settings=ApiSettings.from_env(),
        limit=args.limit,
        enable_thinking=False if args.disable_thinking else None,
        thinking_token_budget=args.thinking_token_budget,
        provider_reasoning_enabled=(
            False if args.disable_provider_reasoning else None
        ),
    ))


def _cmd_r5_merge_ai_core(args: argparse.Namespace) -> None:
    from .r5_ai_core_review import merge_retrospective_ai_core_reviews

    _print_r5_result(merge_retrospective_ai_core_reviews(
        universe_path=Path(args.universe),
        review_paths=[Path(path) for path in args.review],
        review_manifest_paths=[Path(path) for path in args.review_manifest],
        output_dir=Path(args.output_dir),
    ))


def _cmd_r5_audit_ai_core_agreement(args: argparse.Namespace) -> None:
    from .r5_ai_core_review import audit_ai_core_cross_model_agreement

    _print_r5_result(audit_ai_core_cross_model_agreement(
        reference_reviews_path=Path(args.reference_reviews),
        candidate_reviews_path=Path(args.candidate_reviews),
        output_dir=Path(args.output_dir),
        expected_overlap=args.expected_overlap,
    ))


def _cmd_r5_build_ai_core_consensus(args: argparse.Namespace) -> None:
    from .r5_ai_core_review import build_ai_core_dual_proxy_consensus

    _print_r5_result(build_ai_core_dual_proxy_consensus(
        reviewer_a_path=Path(args.reviewer_a),
        reviewer_b_path=Path(args.reviewer_b),
        reviewer_a_manifest_path=Path(args.reviewer_a_manifest),
        reviewer_b_manifest_path=Path(args.reviewer_b_manifest),
        output_dir=Path(args.output_dir),
    ))


def _cmd_r5_export_ai_core_packets(args: argparse.Namespace) -> None:
    from .r5_ai_core_review import export_ai_core_external_packets

    _print_r5_result(export_ai_core_external_packets(
        candidates_path=Path(args.candidates),
        output_dir=Path(args.output_dir),
        model=args.model,
    ))


def _cmd_r5_import_ai_core_outputs(args: argparse.Namespace) -> None:
    from .r5_ai_core_review import import_ai_core_external_outputs

    _print_r5_result(import_ai_core_external_outputs(
        candidates_path=Path(args.candidates),
        packets_path=Path(args.packets),
        packet_manifest_path=Path(args.packet_manifest),
        external_outputs_path=Path(args.external_outputs),
        external_errors_path=(
            Path(args.external_errors) if args.external_errors else None
        ),
        output_dir=Path(args.output_dir),
        model=args.model,
    ))


def _named_paths(values: list[str], label: str) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        name, separator, raw_path = value.partition("=")
        name = name.strip()
        raw_path = raw_path.strip()
        if not separator or not name or not raw_path or name in result:
            raise ValueError(f"{label} requires unique NAME=PATH values")
        result[name] = Path(raw_path)
    return result


def _cmd_r5_stage_action_reference_draft(args: argparse.Namespace) -> None:
    from .r5_stage_action import prepare_reference_draft

    _print_r5_result(prepare_reference_draft(
        public_input_path=Path(args.public_input),
        hidden_reference_path=Path(args.hidden_reference),
        output_dir=Path(args.output_dir),
    ))


def _cmd_r5_stage_action_select_smoke(args: argparse.Namespace) -> None:
    from .r5_stage_action import select_stage_balanced_smoke

    _print_r5_result(select_stage_balanced_smoke(
        public_input_path=Path(args.public_input),
        reference_path=Path(args.reference),
        output_dir=Path(args.output_dir),
        per_stage=args.per_stage,
        seed=args.seed,
    ))


def _cmd_r5_stage_action_prepare_generation(args: argparse.Namespace) -> None:
    from .r5_stage_action import prepare_generation_packets

    _print_r5_result(prepare_generation_packets(
        public_input_path=Path(args.public_input),
        output_dir=Path(args.output_dir),
        models=args.model,
    ))


def _cmd_r5_stage_action_import_generation(args: argparse.Namespace) -> None:
    from .r5_stage_action import import_generation_outputs

    _print_r5_result(import_generation_outputs(
        packet_paths=_named_paths(args.packet, "--packet"),
        output_paths=_named_paths(args.external_output, "--external-output"),
        output_dir=Path(args.output_dir),
    ))


def _cmd_r5_stage_action_prepare_judges(args: argparse.Namespace) -> None:
    from .r5_stage_action import prepare_judge_packets

    _print_r5_result(prepare_judge_packets(
        public_input_path=Path(args.public_input),
        generations_path=Path(args.generations),
        output_dir=Path(args.output_dir),
        judges=args.judge,
    ))


def _cmd_r5_stage_action_import_judges(args: argparse.Namespace) -> None:
    from .r5_stage_action import import_judge_outputs

    _print_r5_result(import_judge_outputs(
        packet_paths=_named_paths(args.packet, "--packet"),
        output_paths=_named_paths(args.external_output, "--external-output"),
        condition_key_path=Path(args.condition_key),
        reference_path=Path(args.reference),
        output_dir=Path(args.output_dir),
        require_verified_provider=not args.allow_unverified_provider,
    ))


def _cmd_r5_stage_action_export_human_audit(args: argparse.Namespace) -> None:
    from .r5_stage_action import export_stage_action_human_audit

    _print_r5_result(export_stage_action_human_audit(
        public_input_path=Path(args.public_input),
        generations_path=Path(args.generations),
        judge_scores_path=Path(args.judge_scores),
        output_dir=Path(args.output_dir),
        agreement_fraction=args.agreement_fraction,
        seed=args.seed,
    ))


def _cmd_r5_stage_action_import_human_audit(args: argparse.Namespace) -> None:
    from .r5_stage_action import import_stage_action_human_audit

    _print_r5_result(import_stage_action_human_audit(
        packet_path=Path(args.packet),
        completed_path=Path(args.completed),
        hidden_key_path=Path(args.hidden_key),
        judge_scores_path=Path(args.judge_scores),
        output_dir=Path(args.output_dir),
    ))


def _cmd_r5_generate(args: argparse.Namespace) -> None:
    from ..shared.settings import ApiSettings
    from .r5_generate import generate_proposals

    _print_r5_result(generate_proposals(
        dataset_path=Path(args.dataset),
        output_dir=Path(args.output_dir),
        models=args.model,
        conditions=args.condition,
        settings=ApiSettings.from_env(),
        condition_map_path=Path(args.condition_map) if args.condition_map else None,
        hidden_path=Path(args.hidden) if args.hidden else None,
        provenance_path=Path(args.provenance) if args.provenance else None,
        item_selection_path=Path(args.item_selection) if args.item_selection else None,
        item_selection_manifest_path=(
            Path(args.item_selection_manifest) if args.item_selection_manifest else None
        ),
        literature_path=Path(args.literature) if args.literature else None,
        source_protocol_path=Path(args.source_protocol),
        replicates=args.replicates,
        limit=args.limit,
        task_shard_count=args.task_shard_count,
        task_shard_index=args.task_shard_index,
        seed=args.seed,
        rq55_formal=args.rq55_formal,
        rq55_formal_model_shard=args.rq55_formal_model_shard,
        rq55_pairwise_replication=args.rq55_pairwise_replication,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        disable_thinking=args.disable_thinking,
        use_structured_output=not args.natural_json,
    ))


def _cmd_r5_score(args: argparse.Namespace) -> None:
    from ..shared.settings import ApiSettings
    from .r5_score import score_proposals

    judge_panels = None
    if args.judge_panel:
        judge_panels = {}
        for specification in args.judge_panel:
            model, separator, values = specification.partition("=")
            panel = [value.strip() for value in values.split(",") if value.strip()]
            if not separator or not model.strip() or model.strip() in judge_panels:
                raise ValueError(
                    "--judge-panel must be unique MODEL=JUDGE1,JUDGE2 specifications"
                )
            judge_panels[model.strip()] = panel

    _print_r5_result(score_proposals(
        generations_path=Path(args.generations),
        dataset_path=Path(args.dataset),
        output_dir=Path(args.output_dir),
        judges=args.judge,
        judge_panels=judge_panels,
        settings=ApiSettings.from_env(),
        hidden_outcomes_path=Path(args.hidden_outcomes) if args.hidden_outcomes else None,
        literature_path=Path(args.literature) if args.literature else None,
        source_protocol_path=Path(args.source_protocol),
        limit=args.limit,
        task_shard_count=args.task_shard_count,
        task_shard_index=args.task_shard_index,
        seed=args.seed,
        rq55_formal=args.rq55_formal,
    ))


def _cmd_r5_export_dataset_b_proxy_validity(args: argparse.Namespace) -> None:
    from .r5_dataset_b_proxy_validity import (
        export_dataset_b_proxy_validity_packets,
    )

    _print_r5_result(export_dataset_b_proxy_validity_packets(
        generations_path=Path(args.generations),
        scores_path=Path(args.scores),
        dataset_path=Path(args.dataset),
        output_dir=Path(args.output_dir),
        requested_model=args.model,
        agreement_sample_fraction=args.agreement_sample_fraction,
        seed=args.seed,
    ))


def _cmd_r5_import_dataset_b_proxy_validity(args: argparse.Namespace) -> None:
    from .r5_dataset_b_proxy_validity import (
        import_dataset_b_proxy_validity_outputs,
    )

    _print_r5_result(import_dataset_b_proxy_validity_outputs(
        packets_path=Path(args.packets),
        selection_key_path=Path(args.selection_key),
        external_outputs_path=Path(args.external_outputs),
        generations_path=Path(args.generations),
        scores_path=Path(args.scores),
        output_dir=Path(args.output_dir),
        requested_model=args.model,
    ))


def _cmd_r5_stats(args: argparse.Namespace) -> None:
    from .r5_stats import summarise_r5

    _print_r5_result(summarise_r5(
        generations_path=Path(args.generations),
        scores_path=Path(args.scores),
        output_dir=Path(args.output_dir),
        hidden_labels_path=Path(args.hidden_labels) if args.hidden_labels else None,
        dataset_path=Path(args.dataset) if args.dataset else None,
        dataset_name=args.dataset_name,
        required_judges=args.required_judges,
        seed=args.seed,
    ))


def _cmd_r5_readiness_human_stats(args: argparse.Namespace) -> None:
    from .r5_readiness_human_stats import analyse_human_readiness_calibration

    _print_r5_result(analyse_human_readiness_calibration(
        generations_path=Path(args.generations),
        human_records_path=Path(args.human_records),
        human_manifest_path=Path(args.human_manifest),
        label_key_path=Path(args.label_key),
        proxy_hidden_labels_path=Path(args.proxy_hidden_labels),
        output_dir=Path(args.output_dir),
        seed=args.seed,
    ))


def _cmd_r5_stage_planning_stats(args: argparse.Namespace) -> None:
    from .r5_stage_planning_stats import analyse_stage_aware_planning

    _print_r5_result(analyse_stage_aware_planning(
        complete_scores_path=Path(args.complete_scores),
        reviewer_a_labels_path=Path(args.reviewer_a_labels),
        output_dir=Path(args.output_dir),
        expected_item_count=args.expected_item_count,
        expected_model_count=args.expected_model_count,
        seed=args.seed,
        bootstrap_iterations=args.bootstrap_iterations,
    ))


def _cmd_r5_bottleneck_human_stats(args: argparse.Namespace) -> None:
    from .r5_bottleneck_human_stats import analyse_human_bottleneck_diagnosis

    _print_r5_result(analyse_human_bottleneck_diagnosis(
        generations_path=Path(args.generations),
        human_records_path=Path(args.human_records),
        human_manifest_path=Path(args.human_manifest),
        label_key_path=Path(args.label_key),
        proxy_hidden_labels_path=Path(args.proxy_hidden_labels),
        output_dir=Path(args.output_dir),
        seed=args.seed,
    ))


def _cmd_r5_bottleneck_replication_generate(args: argparse.Namespace) -> None:
    from ..shared.settings import ApiSettings
    from .r5_bottleneck_replication import generate_bottleneck_replication

    _print_r5_result(generate_bottleneck_replication(
        public_dataset_path=Path(args.dataset),
        condition_map_path=Path(args.condition_map),
        human_records_path=Path(args.human_records),
        human_manifest_path=Path(args.human_manifest),
        label_key_path=Path(args.label_key),
        human_labels_path=Path(args.human_labels),
        output_dir=Path(args.output_dir),
        settings=ApiSettings.from_env(),
        mode=args.mode,
        models=args.model,
        workers=args.workers,
        seed=args.seed,
        max_tokens=args.max_tokens,
    ))


def _cmd_r5_bottleneck_replication_stats(args: argparse.Namespace) -> None:
    from .r5_bottleneck_replication import analyse_bottleneck_replication

    _print_r5_result(analyse_bottleneck_replication(
        generations_path=Path(args.generations),
        generation_manifest_path=Path(args.generation_manifest),
        human_labels_path=Path(args.human_labels),
        output_dir=Path(args.output_dir),
        seed=args.seed,
    ))


def _cmd_r5_retrospective_stats(args: argparse.Namespace) -> None:
    from .r5_retrospective_stats import summarise_retrospective_rq55

    _print_r5_result(summarise_retrospective_rq55(
        generations_path=Path(args.generations),
        scores_path=Path(args.scores),
        hidden_outcomes_path=Path(args.hidden_outcomes),
        contamination_path=Path(args.contamination),
        output_dir=Path(args.output_dir),
        human_overrides_path=(Path(args.human_overrides) if args.human_overrides else None),
        human_audit_manifest_path=(
            Path(args.human_audit_manifest) if args.human_audit_manifest else None
        ),
        proxy_overrides_path=(
            Path(args.proxy_overrides) if args.proxy_overrides else None
        ),
        proxy_audit_manifest_path=(
            Path(args.proxy_audit_manifest) if args.proxy_audit_manifest else None
        ),
        analysis_stage=args.analysis_stage,
        final_selection_manifest_path=(
            Path(args.final_selection_manifest) if args.final_selection_manifest else None
        ),
        required_judges=args.required_judges,
        seed=args.seed,
    ))


def _cmd_r5_export(args: argparse.Namespace) -> None:
    from .r5_export import export_r5_results

    _print_r5_result(export_r5_results(
        stats_summary_path=Path(args.stats_summary),
        complete_scores_path=Path(args.complete_scores),
        paired_deltas_path=Path(args.paired_deltas),
        output_dir=Path(args.output_dir),
    ))


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    parser = argparse.ArgumentParser(
        prog="aiproblem_founder benchmark",
        description="Benchmark LLM ability to propose methods for AI-tractable problems "
                    "extracted from recent NCS + top-domain AI papers.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # collect
    c = sub.add_parser("collect", help="Crawl + extract ground-truth dataset")
    c.add_argument("--output-dir", default=None,
                   help="Reuse an existing run dir to RESUME (state.json + papers.jsonl preserved).")
    c.add_argument("--target-papers", type=int, default=1000,
                   help="Stop after this many AI-core papers accepted (default 1000)")
    c.add_argument("--days", type=int, default=365,
                   help="Crawl papers published in the last N days (default 365)")
    c.add_argument("--min-date", default=None,
                   help="Override --days: ISO yyyy-mm-dd lower bound")
    c.add_argument("--max-date", default=None, help="Optional ISO yyyy-mm-dd upper bound")
    c.add_argument("--candidate-cap", type=int, default=None,
                   help="Cap on raw OpenAlex candidates examined (smoke-test only; "
                        "real runs leave this unset and let --target-papers stop us)")
    c.add_argument("--no-llm-filter", action="store_true",
                   help="Skip the is_ai_core_method LLM filter")
    c.add_argument("--tier1-only", action="store_true",
                   help="Only include Tier1 (NCS family) venues; drop Tier2")
    c.add_argument("--intro-max", type=int, default=2500,
                   help="Max chars of Introduction section (default 2500)")
    c.add_argument("--methods-max", type=int, default=4000,
                   help="Max chars of Methods section (default 4000)")
    c.add_argument("--results-max", type=int, default=1500,
                   help="Max chars of Results section (default 1500)")
    c.set_defaults(func=_cmd_collect)

    # filter
    f = sub.add_parser("filter", help="Post-hoc LLM filter on collected papers")
    f.add_argument("--input", required=True,
                   help="Path to papers.jsonl from `collect`")
    f.add_argument("--output-dir", default=None,
                   help="Where to write papers_filtered.jsonl + papers_dropped.jsonl. "
                        "Default: same directory as --input.")
    f.set_defaults(func=_cmd_filter)

    # evaluate
    e = sub.add_parser("evaluate", help="Run three-probe benchmark against one or more models")
    e.add_argument("--dataset", required=True, help="Path to papers.jsonl from `collect`")
    e.add_argument("--model", action="append", required=True,
                   help="OpenRouter model slug; repeat for multi-model benchmarking")
    e.add_argument("--output-dir", default=None)
    e.add_argument("--paper-limit", type=int, default=None,
                   help="Evaluate only the first N papers of the dataset")
    e.add_argument("--concurrency", type=int, default=None,
                   help="Per-model worker count (default: AIPROBLEM_BENCHMARK_CONCURRENCY)")
    e.add_argument("--include-partial", action="store_true",
                   help="Also evaluate papers whose extraction_status != 'ok'")
    e.set_defaults(func=_cmd_evaluate)

    # stats
    s = sub.add_parser("stats", help="Summarise per-model evaluation results")
    s.add_argument("--input", required=True,
                   help="Directory containing *_evaluations.jsonl files")
    s.set_defaults(func=_cmd_stats)

    # rerun-partial
    r = sub.add_parser(
        "rerun-partial",
        help="Re-extract papers whose extraction_status is partial/failed in a run dir",
    )
    r.add_argument("--input", required=True,
                   help="Path to runs/benchmark/<run_id>/ to re-run on (papers.jsonl + raw_papers.jsonl + state.json)")
    r.add_argument("--partial", action="store_true",
                   help="Re-extract status=partial papers (default if neither flag given)")
    r.add_argument("--failed", action="store_true",
                   help="Re-extract status=failed papers")
    r.add_argument("--paper-limit", type=int, default=None,
                   help="Process at most N papers (smoke test)")
    r.add_argument("--intro-max", type=int, default=2500)
    r.add_argument("--methods-max", type=int, default=4000)
    r.add_argument("--results-max", type=int, default=1500)
    r.set_defaults(func=_cmd_rerun_partial)

    # R5 redesigned benchmark: every stage writes an independently auditable artifact.
    r5a = sub.add_parser("r5-audit", help="Audit legacy benchmark inputs for R5 reuse")
    r5a.add_argument("--papers", required=True)
    r5a.add_argument("--raw-papers", required=True)
    r5a.add_argument("--feedback-profile", default=None)
    r5a.add_argument("--summary", default=None)
    r5a.add_argument("--output-dir", required=True)
    r5a.set_defaults(func=_cmd_r5_audit)

    r5rc = sub.add_parser(
        "r5-build-retrospective-candidates",
        help="Deduplicate success papers and create fail-closed Dataset A candidates",
    )
    r5rc.add_argument("--papers", required=True)
    r5rc.add_argument("--raw-papers", required=True)
    r5rc.add_argument("--output", required=True)
    r5rc.set_defaults(func=_cmd_r5_build_retrospective_candidates)

    r5sr = sub.add_parser(
        "r5-sample-retrospective",
        help="Freeze a raw-covered Dataset A review queue before AI-core screening",
    )
    r5sr.add_argument("--input", required=True)
    r5sr.add_argument("--output", required=True)
    r5sr.add_argument("--target-n", type=int, required=True)
    r5sr.add_argument("--seed", type=int, default=20260716)
    r5sr.set_defaults(func=_cmd_r5_sample_retrospective)

    r5fu = sub.add_parser(
        "r5-prepare-retrospective-final-universe",
        help="Freeze every raw-covered Dataset A target and mark pilot identities",
    )
    r5fu.add_argument("--candidates", required=True)
    r5fu.add_argument("--pilot-rows", required=True)
    r5fu.add_argument("--output-dir", required=True)
    r5fu.set_defaults(func=_cmd_r5_prepare_retrospective_final_universe)

    r5fush = sub.add_parser(
        "r5-shard-retrospective-final-universe",
        help="Create deterministic hash shards for bounded final-universe model calls",
    )
    r5fush.add_argument("--universe", required=True)
    r5fush.add_argument("--output-dir", required=True)
    r5fush.add_argument("--shard-count", type=int, default=2)
    r5fush.set_defaults(func=_cmd_r5_shard_retrospective_final_universe)

    r5ft = sub.add_parser(
        "r5-fetch-retrospective-taxonomy",
        help="Fetch exact-ID OpenAlex field/topic metadata for the final universe",
    )
    r5ft.add_argument("--universe", required=True)
    r5ft.add_argument("--output-dir", required=True)
    r5ft.add_argument("--batch-size", type=int, default=50)
    r5ft.set_defaults(func=_cmd_r5_fetch_retrospective_taxonomy)

    r5ff = sub.add_parser(
        "r5-assign-retrospective-families",
        help="Assign global semantic families across pilot and fresh targets",
    )
    r5ff.add_argument("--universe", required=True)
    r5ff.add_argument("--taxonomy", required=True)
    r5ff.add_argument("--output-dir", required=True)
    r5ff.add_argument(
        "--embedding-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    r5ff.add_argument("--same-field-threshold", type=float, default=0.75)
    r5ff.add_argument("--same-topic-threshold", type=float, default=0.82)
    r5ff.add_argument("--cross-topic-threshold", type=float, default=0.90)
    r5ff.add_argument("--audit-threshold", type=float, default=0.75)
    r5ff.set_defaults(func=_cmd_r5_assign_retrospective_families)

    r5fp = sub.add_parser(
        "r5-build-retrospective-final-pool",
        help="Join AI-core, pre-solution evidence and semantic-family final candidates",
    )
    r5fp.add_argument("--reviewed-candidates", required=True)
    r5fp.add_argument("--validated-evidence", required=True)
    r5fp.add_argument("--family-rows", required=True)
    r5fp.add_argument("--output-dir", required=True)
    r5fp.add_argument("--minimum-outcome-characters", type=int, default=500)
    r5fp.set_defaults(func=_cmd_r5_build_retrospective_final_pool)

    r5feq = sub.add_parser(
        "r5-build-retrospective-evidence-queue",
        help="Freeze fresh dual-proxy AI-core candidates that merit evidence retrieval",
    )
    r5feq.add_argument("--reviewed-candidates", required=True)
    r5feq.add_argument("--family-rows", required=True)
    r5feq.add_argument("--output-dir", required=True)
    r5feq.add_argument("--minimum-outcome-characters", type=int, default=500)
    r5feq.set_defaults(func=_cmd_r5_build_retrospective_evidence_queue)

    r5ve = sub.add_parser(
        "r5-validate-retrospective-evidence",
        help="Validate rebuilt pre-solution evidence against item-specific cutoffs",
    )
    r5ve.add_argument("--candidates", required=True)
    r5ve.add_argument("--packets", required=True)
    r5ve.add_argument("--output-dir", required=True)
    r5ve.set_defaults(func=_cmd_r5_validate_retrospective_evidence)

    r5re = sub.add_parser(
        "r5-rebuild-retrospective-evidence",
        help="Retrieve and validate item-specific pre-solution evidence for Dataset A",
    )
    r5re.add_argument("--candidates", required=True)
    r5re.add_argument("--output-dir", required=True)
    r5re.add_argument("--model", required=True)
    r5re.add_argument("--limit", type=int, default=None)
    r5re.set_defaults(func=_cmd_r5_rebuild_retrospective_evidence)

    r5rsp = sub.add_parser(
        "r5-retrieve-retrospective-source-pools",
        help="Freeze item-specific pre-cutoff source pools without model synthesis",
    )
    r5rsp.add_argument("--candidates", required=True)
    r5rsp.add_argument(
        "--question-packets",
        default=None,
        help="Use validated pre-solution research questions instead of candidate seeds",
    )
    r5rsp.add_argument("--output-dir", required=True)
    r5rsp.add_argument("--source-limit", type=int, default=24)
    r5rsp.add_argument("--limit", type=int, default=None)
    r5rsp.add_argument("--selection-role", default=None)
    r5rsp.add_argument("--concurrency", type=int, default=1)
    r5rsp.add_argument(
        "--backend",
        choices=["openalex", "semantic_scholar"],
        default="openalex",
    )
    r5rsp.add_argument(
        "--include-unscreened",
        action="store_true",
        help="Prefetch source pools before AI-core screening; does not grant eligibility",
    )
    r5rsp.set_defaults(func=_cmd_r5_retrieve_retrospective_source_pools)

    r5rsm = sub.add_parser(
        "r5-merge-retrospective-source-pools",
        help="Merge disjoint hash-bound retrieval backends into one complete source pool",
    )
    r5rsm.add_argument("--candidates", required=True)
    r5rsm.add_argument("--source-pools", action="append", required=True)
    r5rsm.add_argument("--source-pool-manifest", action="append", required=True)
    r5rsm.add_argument("--output-dir", required=True)
    r5rsm.set_defaults(func=_cmd_r5_merge_retrospective_source_pools)

    r5rsc = sub.add_parser(
        "r5-freeze-interrupted-source-checkpoint",
        help="Freeze completed source pools after an externally evidenced interruption",
    )
    r5rsc.add_argument("--candidates", required=True)
    r5rsc.add_argument("--question-packets", required=True)
    r5rsc.add_argument("--source-pools", required=True)
    r5rsc.add_argument("--interruption-reason", required=True)
    r5rsc.add_argument("--minimum-successful", type=int, default=60)
    r5rsc.add_argument("--output-dir", required=True)
    r5rsc.set_defaults(func=_cmd_r5_freeze_interrupted_source_checkpoint)

    r5rss = sub.add_parser(
        "r5-freeze-retrospective-source-successes",
        help="Freeze a hash-bound subset after explicit source-retrieval exclusions",
    )
    r5rss.add_argument("--candidates", required=True)
    r5rss.add_argument("--source-pools", required=True)
    r5rss.add_argument("--errors", required=True)
    r5rss.add_argument("--source-pool-manifest", required=True)
    r5rss.add_argument("--output-dir", required=True)
    r5rss.add_argument("--minimum-successful", type=int, default=60)
    r5rss.add_argument("--selection-role", default=None)
    r5rss.set_defaults(func=_cmd_r5_freeze_retrospective_source_successes)

    r5reep = sub.add_parser(
        "r5-export-retrospective-evidence-packets",
        help="Freeze prompt-safe model-specific pre-solution evidence packets",
    )
    r5reep.add_argument("--candidates", required=True)
    r5reep.add_argument("--source-pools", required=True)
    r5reep.add_argument("--source-pool-manifest", required=True)
    r5reep.add_argument("--output-dir", required=True)
    r5reep.add_argument("--model", required=True)
    r5reep.add_argument("--selection-role", default=None)
    r5reep.set_defaults(func=_cmd_r5_export_retrospective_evidence_packets)

    r5reip = sub.add_parser(
        "r5-import-retrospective-evidence-outputs",
        help="Validate and import model-specific pre-solution evidence selections",
    )
    r5reip.add_argument("--candidates", required=True)
    r5reip.add_argument("--source-pools", required=True)
    r5reip.add_argument("--packets", required=True)
    r5reip.add_argument("--packet-manifest", required=True)
    r5reip.add_argument("--external-outputs", required=True)
    r5reip.add_argument("--external-errors", default=None)
    r5reip.add_argument("--output-dir", required=True)
    r5reip.add_argument("--model", required=True)
    r5reip.add_argument("--selection-role", default=None)
    r5reip.set_defaults(func=_cmd_r5_import_retrospective_evidence_outputs)

    r5rem = sub.add_parser(
        "r5-merge-retrospective-evidence",
        help="Strictly merge complete pre-solution evidence rebuild shards",
    )
    r5rem.add_argument("--candidates", required=True)
    r5rem.add_argument("--shard-output-dir", action="append", required=True)
    r5rem.add_argument("--output-dir", required=True)
    r5rem.set_defaults(func=_cmd_r5_merge_retrospective_evidence)

    r5ad = sub.add_parser("r5-audit-discovery-pool", help="Audit Agent-1 runs for broad-pool reuse")
    r5ad.add_argument("--agent1-runs-manifest", required=True)
    r5ad.add_argument("--output-dir", required=True)
    r5ad.set_defaults(func=_cmd_r5_audit_discovery)

    r5ds = sub.add_parser(
        "r5-sample-discovery-stability",
        help="Freeze a broad-field-stratified legacy Agent-1 stability audit sample",
    )
    r5ds.add_argument("--agent1-runs-manifest", required=True)
    r5ds.add_argument("--output", required=True)
    r5ds.add_argument("--per-field", type=int, default=1)
    r5ds.add_argument("--seed", type=int, default=20260716)
    r5ds.set_defaults(func=_cmd_r5_sample_discovery_stability)

    r5dse = sub.add_parser(
        "r5-evaluate-discovery-stability",
        help="Compare the frozen legacy Agent-1 audit sample with fresh broad runs",
    )
    r5dse.add_argument("--sample", required=True)
    r5dse.add_argument("--fresh-manifest", required=True)
    r5dse.add_argument("--output-dir", required=True)
    r5dse.add_argument("--low-tractability-difference-max", type=float, default=0.05)
    r5dse.add_argument("--open-retention-difference-max", type=float, default=0.10)
    r5dse.add_argument("--tractability-jsd-max", type=float, default=0.10)
    r5dse.set_defaults(func=_cmd_r5_evaluate_discovery_stability)

    r5dr = sub.add_parser(
        "r5-discover-agent1-runs",
        help="Build a manifest of full-topic, no-signal-gate, fully LLM-scored Agent-1 runs",
    )
    r5dr.add_argument("--agent1-root", default="runs/agent1")
    r5dr.add_argument("--topics-index", default=None)
    r5dr.add_argument("--output", required=True)
    r5dr.set_defaults(func=_cmd_r5_discover_agent1_runs)

    r5bd = sub.add_parser(
        "r5-build-discovery-pool",
        help="Build an open-problem pool without applying an AI-readiness gate",
    )
    r5bd.add_argument("--agent1-runs-manifest", required=True)
    r5bd.add_argument("--output", required=True)
    r5bd.add_argument("--min-evidence-gap", type=int, default=2)
    r5bd.add_argument("--min-tractability", type=int, default=0)
    r5bd.add_argument("--allow-non-question", action="store_true")
    r5bd.add_argument("--keep-survey", action="store_true")
    r5bd.add_argument("--allow-unverified-manifest", action="store_true")
    r5bd.set_defaults(func=_cmd_r5_build_discovery)

    r5sd = sub.add_parser(
        "r5-sample-discovery-pool",
        help="Sample the broad pool across Agent-1 tractability and broad fields",
    )
    r5sd.add_argument("--input", required=True)
    r5sd.add_argument("--output", required=True)
    r5sd.add_argument("--target-n", type=int, required=True)
    r5sd.add_argument("--seed", type=int, default=20260716)
    r5sd.set_defaults(func=_cmd_r5_sample_discovery)

    r5pe = sub.add_parser(
        "r5-sample-pre-evidence",
        help="Freeze prevalence and enrichment queues before expensive evidence collection",
    )
    r5pe.add_argument("--input", required=True)
    r5pe.add_argument("--output-dir", required=True)
    r5pe.add_argument("--prevalence-sample-size", type=int, default=383)
    r5pe.add_argument("--enrichment-per-tractability", type=int, default=200)
    r5pe.add_argument("--pipeline-pilot-per-tractability", type=int, default=5)
    r5pe.add_argument("--seed", type=int, default=20260716)
    r5pe.set_defaults(func=_cmd_r5_sample_pre_evidence)

    r5wv = sub.add_parser(
        "r5-validate-web-source-cards",
        help="Validate frozen web-evidence evidence against a pre-evidence queue",
    )
    r5wv.add_argument("--discovery-pool", required=True)
    r5wv.add_argument("--source-cards", required=True)
    r5wv.add_argument("--support-map", required=True)
    r5wv.set_defaults(func=_cmd_r5_validate_web_source_cards)

    r5wq = sub.add_parser(
        "r5-slice-web-queue",
        help="Freeze a one-based inclusive queue tranche for parallel web retrieval",
    )
    r5wq.add_argument("--input", required=True)
    r5wq.add_argument("--start-index", type=int, required=True)
    r5wq.add_argument("--end-index", type=int, required=True)
    r5wq.add_argument("--tranche-id", required=True)
    r5wq.add_argument("--output-dir", required=True)
    r5wq.set_defaults(func=_cmd_r5_slice_web_queue)

    r5wm = sub.add_parser(
        "r5-merge-web-source-cards",
        help="Merge parallel web-evidence checkpoints and enforce exact queue coverage",
    )
    r5wm.add_argument("--discovery-pool", required=True)
    r5wm.add_argument("--source-card-part", action="append", required=True)
    r5wm.add_argument("--support-map-part", action="append", required=True)
    r5wm.add_argument("--output-dir", required=True)
    r5wm.set_defaults(func=_cmd_r5_merge_web_source_cards)

    r5wmm = sub.add_parser(
        "r5-merge-web-model-stage",
        help="Merge parallel grounded dossier or solved checkpoints by stable item ID",
    )
    r5wmm.add_argument("--discovery-pool", required=True)
    r5wmm.add_argument("--stage", required=True, choices=["dossier", "solved"])
    r5wmm.add_argument("--part", action="append", required=True)
    r5wmm.add_argument("--model-call-part", action="append", required=True)
    r5wmm.add_argument("--output-dir", required=True)
    r5wmm.set_defaults(func=_cmd_r5_merge_web_model_stage)

    r5wa3 = sub.add_parser(
        "r5-merge-agent3",
        help="Merge stable-ID Agent3 shards and recompute a global rank",
    )
    r5wa3.add_argument("--discovery-pool", required=True)
    r5wa3.add_argument("--part", action="append", required=True)
    r5wa3.add_argument("--output-dir", required=True)
    r5wa3.set_defaults(func=_cmd_r5_merge_agent3)

    r5ams = sub.add_parser(
        "r5-aggregate-maturity-screening",
        help="Merge formal maturity tranches and report prevalence/enrichment roles separately",
    )
    r5ams.add_argument("--discovery-pool", required=True)
    r5ams.add_argument("--part", action="append", required=True)
    r5ams.add_argument("--output-dir", required=True)
    r5ams.add_argument("--expected-prevalence-n", type=int, default=None)
    r5ams.add_argument("--expected-enrichment-n", type=int, default=None)
    r5ams.set_defaults(func=_cmd_r5_aggregate_maturity_screening)

    r5wd = sub.add_parser(
        "r5-build-web-dossiers",
        help="Synthesize source-grounded EvidenceDossiers from frozen web-evidence cards",
    )
    r5wd.add_argument("--discovery-pool", required=True)
    r5wd.add_argument("--source-cards", required=True)
    r5wd.add_argument("--support-map", required=True)
    r5wd.add_argument("--output-dir", required=True)
    r5wd.add_argument("--model", required=True)
    r5wd.add_argument("--limit", type=int, default=None)
    r5wd.set_defaults(func=_cmd_r5_build_web_dossiers)

    r5ws = sub.add_parser(
        "r5-assess-web-solved",
        help="Assess AI solved-level using only frozen web-evidence evidence",
    )
    r5ws.add_argument("--discovery-pool", required=True)
    r5ws.add_argument("--source-cards", required=True)
    r5ws.add_argument("--support-map", required=True)
    r5ws.add_argument("--dossiers", required=True)
    r5ws.add_argument("--output-dir", required=True)
    r5ws.add_argument("--model", required=True)
    r5ws.add_argument("--limit", type=int, default=None)
    r5ws.set_defaults(func=_cmd_r5_assess_web_solved)

    r5nsp = sub.add_parser(
        "r5-normalize-solved-provenance",
        help="Create a non-destructive solved layer with deterministic source-card run IDs",
    )
    r5nsp.add_argument("--input", required=True)
    r5nsp.add_argument("--output-dir", required=True)
    r5nsp.set_defaults(func=_cmd_r5_normalize_solved_provenance)

    r5wp = sub.add_parser(
        "r5-summarize-web-pilot",
        help="Create figure-ready R2 maturity and bottleneck diagnostics for a web pilot",
    )
    r5wp.add_argument("--candidates", required=True)
    r5wp.add_argument("--source-cards", required=True)
    r5wp.add_argument("--support-map", required=True)
    r5wp.add_argument("--output-dir", required=True)
    r5wp.set_defaults(func=_cmd_r5_summarize_web_pilot)

    r5bm = sub.add_parser(
        "r5-build-maturity-candidates",
        help="Join Agent1/2/3/Solved outputs into Dataset B annotation candidates",
    )
    r5bm.add_argument("--discovery-pool", required=True)
    r5bm.add_argument("--dossiers", required=True)
    r5bm.add_argument("--ranked", required=True)
    r5bm.add_argument("--solved", required=True)
    r5bm.add_argument("--output-dir", required=True)
    r5bm.set_defaults(func=_cmd_r5_build_maturity_candidates)

    r5ms = sub.add_parser(
        "r5-sample-maturity-annotations",
        help="Freeze pre-annotation pilot, prevalence, and balanced-candidate queues",
    )
    r5ms.add_argument("--candidates", required=True)
    r5ms.add_argument("--output-dir", required=True)
    r5ms.add_argument("--prevalence-sample-size", type=int, default=383)
    r5ms.add_argument("--balanced-candidate-per-machine-class", type=int, default=80)
    r5ms.add_argument("--pilot-per-machine-class", type=int, default=5)
    r5ms.add_argument("--seed", type=int, default=20260716)
    r5ms.add_argument(
        "--allow-legacy-post-evidence-sampling",
        action="store_true",
        help="Explicit degraded mode for old candidate files without frozen pre-evidence roles",
    )
    r5ms.set_defaults(func=_cmd_r5_sample_maturity_annotations)

    r5ea = sub.add_parser("r5-export-annotation", help="Export two blind Dataset B review packets")
    r5ea.add_argument("--candidates", required=True)
    r5ea.add_argument("--output-dir", required=True)
    r5ea.add_argument("--seed", type=int, default=20260716)
    r5ea.set_defaults(func=_cmd_r5_export_annotation)

    r5era = sub.add_parser(
        "r5-export-retrospective-annotation",
        help="Export blind atomic-contribution review packets for Dataset A",
    )
    r5era.add_argument("--candidates", required=True)
    r5era.add_argument("--validated-evidence", required=True)
    r5era.add_argument("--output-dir", required=True)
    r5era.add_argument("--seed", type=int, default=20260716)
    r5era.set_defaults(func=_cmd_r5_export_retrospective_annotation)

    r5aa = sub.add_parser("r5-annotation-agreement", help="Validate paired reviews and report agreement")
    r5aa.add_argument("--reviewer-a", required=True)
    r5aa.add_argument("--reviewer-b", required=True)
    r5aa.add_argument("--source-snapshot", default=None)
    r5aa.add_argument("--output", default=None)
    r5aa.set_defaults(func=_cmd_r5_annotation_agreement)

    r5madj = sub.add_parser(
        "r5-export-maturity-adjudication",
        help="Export a fail-closed Dataset B adjudication packet",
    )
    r5madj.add_argument("--reviewer-a", required=True)
    r5madj.add_argument("--reviewer-b", required=True)
    r5madj.add_argument("--source-snapshot", required=True)
    r5madj.add_argument("--output-dir", required=True)
    r5madj.set_defaults(func=_cmd_r5_export_maturity_adjudication)

    r5raa = sub.add_parser(
        "r5-retrospective-annotation-agreement",
        help="Validate Dataset A paired contribution reviews and report exact agreement",
    )
    r5raa.add_argument("--reviewer-a", required=True)
    r5raa.add_argument("--reviewer-b", required=True)
    r5raa.add_argument("--output", default=None)
    r5raa.set_defaults(func=_cmd_r5_retrospective_annotation_agreement)

    r5radj = sub.add_parser(
        "r5-export-retrospective-adjudication",
        help="Export an all-item Dataset A pilot adjudication packet",
    )
    r5radj.add_argument("--reviewer-a", required=True)
    r5radj.add_argument("--reviewer-b", required=True)
    r5radj.add_argument("--output-dir", required=True)
    r5radj.set_defaults(func=_cmd_r5_export_retrospective_adjudication)

    r5ua = sub.add_parser("r5-unblind-adjudications", help="Join adjudicated blind labels to stable item IDs")
    r5ua.add_argument("--adjudicated", required=True)
    r5ua.add_argument("--annotation-key", required=True)
    r5ua.add_argument("--output", required=True)
    r5ua.set_defaults(func=_cmd_r5_unblind_adjudications)

    r5ur = sub.add_parser(
        "r5-unblind-retrospective-adjudications",
        help="Validate and unblind Dataset A atomic-contribution adjudications",
    )
    r5ur.add_argument("--adjudicated", required=True)
    r5ur.add_argument("--annotation-key", required=True)
    r5ur.add_argument("--output", required=True)
    r5ur.set_defaults(func=_cmd_r5_unblind_retrospective)

    r5fm = sub.add_parser("r5-freeze-maturity", help="Freeze Dataset B into isolated artifact layers")
    r5fm.add_argument("--candidates", required=True)
    r5fm.add_argument("--annotations", required=True)
    r5fm.add_argument("--output-dir", required=True)
    r5fm.add_argument("--dataset-version", required=True)
    r5fm.add_argument("--per-class", type=int, default=40)
    r5fm.add_argument("--prevalence-sample-size", type=int, required=True)
    r5fm.add_argument("--screening-pool", default=None)
    r5fm.add_argument("--min-domains-per-class", type=int, default=4)
    r5fm.add_argument("--max-e3-token-ratio-delta", type=float, default=0.20)
    r5fm.add_argument("--seed", type=int, default=20260716)
    r5fm.set_defaults(func=_cmd_r5_freeze_maturity)

    r5fr = sub.add_parser("r5-freeze-retrospective", help="Freeze time-safe Dataset A artifacts")
    r5fr.add_argument("--candidates", required=True)
    r5fr.add_argument("--validated-evidence", required=True)
    r5fr.add_argument("--annotations", required=True)
    r5fr.add_argument("--output-dir", required=True)
    r5fr.add_argument("--dataset-version", required=True)
    r5fr.add_argument("--target-n", type=int, default=120)
    r5fr.add_argument("--human-review-manifest", required=True)
    r5fr.add_argument("--seed", type=int, default=20260716)
    r5fr.set_defaults(func=_cmd_r5_freeze_retrospective)

    r5rpf = sub.add_parser(
        "r5-preflight-retrospective-proxies",
        help="Require the two exact RQ5.5 contribution-annotation proxy models",
    )
    r5rpf.add_argument("--model", action="append", required=True)
    r5rpf.add_argument("--output", required=True)
    r5rpf.set_defaults(func=_cmd_r5_preflight_retrospective_proxies)

    r5roc = sub.add_parser(
        "r5-audit-retrospective-outcomes",
        help="Fail before RQ5.5 proxy calls when target methods/results excerpts are insufficient",
    )
    r5roc.add_argument("--source", required=True)
    r5roc.add_argument("--output", required=True)
    r5roc.add_argument("--expected-items", type=int, default=26)
    r5roc.add_argument("--minimum-evidence-ready", type=int, default=20)
    r5roc.add_argument("--minimum-excerpt-characters", type=int, default=80)
    r5roc.set_defaults(func=_cmd_r5_audit_retrospective_outcomes)

    r5ror = sub.add_parser(
        "r5-repair-retrospective-outcomes",
        help="Append source-traceable target methods/results repairs to a new raw artifact",
    )
    r5ror.add_argument("--papers", required=True)
    r5ror.add_argument("--raw-papers", required=True)
    r5ror.add_argument("--source-snapshot", required=True)
    r5ror.add_argument("--repair-cards", required=True)
    r5ror.add_argument("--output-dir", required=True)
    r5ror.add_argument("--expected-items", type=int, default=26)
    r5ror.add_argument("--minimum-evidence-ready", type=int, default=20)
    r5ror.add_argument("--minimum-excerpt-characters", type=int, default=80)
    r5ror.set_defaults(func=_cmd_r5_repair_retrospective_outcomes)

    r5rsr = sub.add_parser(
        "r5-repair-retrospective-source",
        help="Repair the frozen 26-item proxy source from exact-target evidence cards",
    )
    r5rsr.add_argument("--source-snapshot", required=True)
    r5rsr.add_argument("--repair-cards", required=True)
    r5rsr.add_argument("--output-dir", required=True)
    r5rsr.add_argument("--expected-items", type=int, default=26)
    r5rsr.add_argument("--minimum-evidence-ready", type=int, default=20)
    r5rsr.add_argument("--minimum-excerpt-characters", type=int, default=80)
    r5rsr.set_defaults(func=_cmd_r5_repair_retrospective_source)

    r5rpa = sub.add_parser(
        "r5-run-retrospective-proxy-annotation",
        help="Run one exact, resumable RQ5.5 atomic-contribution proxy reviewer",
    )
    r5rpa.add_argument("--source", required=True)
    r5rpa.add_argument("--model", required=True)
    r5rpa.add_argument("--reviewer", required=True, choices=["a", "b"])
    r5rpa.add_argument("--output-dir", required=True)
    r5rpa.add_argument("--seed", type=int, default=20260719)
    r5rpa.set_defaults(func=_cmd_r5_run_retrospective_proxy)

    r5repp = sub.add_parser(
        "r5-export-retrospective-proxy-packets",
        help="Freeze prompt-safe RQ5.5 packets for an exact external proxy reviewer",
    )
    r5repp.add_argument("--source", required=True)
    r5repp.add_argument("--coverage-audit", required=True)
    r5repp.add_argument("--identity-audit", required=True)
    r5repp.add_argument("--model", required=True)
    r5repp.add_argument("--reviewer", required=True, choices=["a", "b"])
    r5repp.add_argument(
        "--prompt-profile",
        choices=["base_v1", "verbatim_span_v2"],
        default="base_v1",
    )
    r5repp.add_argument("--output-dir", required=True)
    r5repp.set_defaults(func=_cmd_r5_export_retrospective_proxy_packets)

    r5rsps = sub.add_parser(
        "r5-sanitize-retrospective-proxy-source",
        help="Remove target DOI/title strings from RQ5.5 proxy-visible source excerpts",
    )
    r5rsps.add_argument("--source", required=True)
    r5rsps.add_argument("--output-dir", required=True)
    r5rsps.add_argument("--expected-items", type=int, default=26)
    r5rsps.set_defaults(func=_cmd_r5_sanitize_retrospective_proxy_source)

    r5ripo = sub.add_parser(
        "r5-import-retrospective-proxy-outputs",
        help="Validate external exact-model RQ5.5 outputs and freeze canonical reviews",
    )
    r5ripo.add_argument("--source", required=True)
    r5ripo.add_argument("--packets", required=True)
    r5ripo.add_argument("--packet-manifest", required=True)
    r5ripo.add_argument("--external-outputs", required=True)
    r5ripo.add_argument("--model", required=True)
    r5ripo.add_argument("--reviewer", required=True, choices=["a", "b"])
    r5ripo.add_argument("--output-dir", required=True)
    r5ripo.set_defaults(func=_cmd_r5_import_retrospective_proxy_outputs)

    r5rpha = sub.add_parser(
        "r5-prepare-retrospective-proxy-adjudication",
        help="Validate exact-model proxy reviews and export the all-item human adjudication packet",
    )
    r5rpha.add_argument("--source", required=True)
    r5rpha.add_argument("--reviewer-a", required=True)
    r5rpha.add_argument("--reviewer-b", required=True)
    r5rpha.add_argument("--reviewer-a-manifest", required=True)
    r5rpha.add_argument("--reviewer-b-manifest", required=True)
    r5rpha.add_argument("--output-dir", required=True)
    r5rpha.set_defaults(func=_cmd_r5_prepare_retrospective_proxy_adjudication)

    r5rphd = sub.add_parser(
        "r5-prepare-retrospective-human-draft",
        help="Prefill the all-item RQ5.5 human packet from reviewer A without claiming review",
    )
    r5rphd.add_argument("--adjudication-dir", required=True)
    r5rphd.add_argument("--output-dir", required=True)
    r5rphd.set_defaults(func=_cmd_r5_prepare_retrospective_human_draft)

    r5rpr = sub.add_parser(
        "r5-prepare-retrospective-proxy-reference",
        help=(
            "Freeze an explicitly non-human LLM-drafted RQ5.5 reference for "
            "model-assisted analysis"
        ),
    )
    r5rpr.add_argument("--adjudication-dir", required=True)
    r5rpr.add_argument("--annotation-key", required=True)
    r5rpr.add_argument("--review-policy-amendment", required=True)
    r5rpr.add_argument("--eligible-item-ids")
    r5rpr.add_argument("--review-process-note", required=True)
    r5rpr.add_argument("--output-dir", required=True)
    r5rpr.set_defaults(func=_cmd_r5_prepare_retrospective_proxy_reference)

    r5riha = sub.add_parser(
        "r5-import-retrospective-human-adjudication",
        help="Validate and freeze an all-item RQ5.5 review with explicit provenance",
    )
    r5riha.add_argument("--adjudication-dir", required=True)
    r5riha.add_argument("--completed", required=True)
    r5riha.add_argument("--annotation-key", required=True)
    r5riha.add_argument("--output-dir", required=True)
    r5riha.add_argument("--reviewer-id", required=True)
    r5riha.add_argument("--reviewer-qualification", required=True)
    r5riha.add_argument(
        "--reviewer-kind",
        choices=["domain_qualified_human", "human_verified_llm_drafted"],
        default="domain_qualified_human",
    )
    r5riha.add_argument("--review-process-note", default="")
    r5riha.add_argument("--review-policy", default="all_26_pilot_items")
    r5riha.add_argument("--fresh-reviewed-item-count", type=int)
    r5riha.add_argument("--carryforward-item-count", type=int, default=0)
    r5riha.add_argument("--allow-evaluation-gate", action="store_true")
    r5riha.add_argument("--review-policy-amendment")
    r5riha.set_defaults(func=_cmd_r5_import_retrospective_human_adjudication)

    r5e4 = sub.add_parser(
        "r5-build-e4-literature",
        help="Freeze 2-5 additional item-specific, pre-cutoff RQ5.5 literature sources",
    )
    r5e4.add_argument("--dataset", required=True)
    r5e4.add_argument("--provenance", required=True)
    r5e4.add_argument("--validated-evidence", required=True)
    r5e4.add_argument("--hidden-outcomes", required=True)
    r5e4.add_argument("--source-cards", action="append", required=True)
    r5e4.add_argument("--source-protocol", required=True)
    r5e4.add_argument("--output-dir", required=True)
    r5e4.add_argument("--min-sources", type=int, default=2)
    r5e4.add_argument("--max-sources", type=int, default=5)
    r5e4.set_defaults(func=_cmd_r5_build_e4_literature)

    r5e4p = sub.add_parser(
        "r5-prepare-e4-source-cards",
        help="Build auditable E4 cards from unused frozen pre-cutoff sources",
    )
    r5e4p.add_argument("--target-candidates", required=True)
    r5e4p.add_argument("--validated-evidence", required=True)
    r5e4p.add_argument("--source-pools", required=True)
    r5e4p.add_argument("--source-pool-manifest", required=True)
    r5e4p.add_argument("--output-dir", required=True)
    r5e4p.add_argument("--min-sources", type=int, default=2)
    r5e4p.add_argument("--max-sources", type=int, default=5)
    r5e4p.set_defaults(func=_cmd_r5_prepare_e4_source_cards)

    r5e4s = sub.add_parser(
        "r5-export-e4-selection-packets",
        help="Freeze blinded E4 literature-relevance packets after E2/target exclusion",
    )
    r5e4s.add_argument("--target-candidates", required=True)
    r5e4s.add_argument("--validated-evidence", required=True)
    r5e4s.add_argument("--source-pools", required=True)
    r5e4s.add_argument("--source-pool-manifest", required=True)
    r5e4s.add_argument("--model", required=True)
    r5e4s.add_argument("--output-dir", required=True)
    r5e4s.set_defaults(func=_cmd_r5_export_e4_selection_packets)

    r5e4i = sub.add_parser(
        "r5-import-e4-selection-outputs",
        help="Validate exact-model E4 relevance selections and build source cards",
    )
    r5e4i.add_argument("--target-candidates", required=True)
    r5e4i.add_argument("--validated-evidence", required=True)
    r5e4i.add_argument("--selection-source-pools", required=True)
    r5e4i.add_argument("--packets", required=True)
    r5e4i.add_argument("--packet-manifest", required=True)
    r5e4i.add_argument("--external-outputs", required=True)
    r5e4i.add_argument("--external-errors", default=None)
    r5e4i.add_argument("--model", required=True)
    r5e4i.add_argument("--output-dir", required=True)
    r5e4i.set_defaults(func=_cmd_r5_import_e4_selection_outputs)

    r5e4a = sub.add_parser(
        "r5-audit-e4-source-cards",
        help="Fail-closed audit of preparatory RQ5.5 E4 cards before human-gated freeze",
    )
    r5e4a.add_argument("--target-candidates", required=True)
    r5e4a.add_argument("--validated-evidence", required=True)
    r5e4a.add_argument("--source-cards", action="append", required=True)
    r5e4a.add_argument("--output", required=True)
    r5e4a.add_argument("--expected-items", type=int, default=26)
    r5e4a.add_argument("--min-sources", type=int, default=2)
    r5e4a.add_argument("--max-sources", type=int, default=5)
    r5e4a.set_defaults(func=_cmd_r5_audit_e4_source_cards)

    r5cs = sub.add_parser(
        "r5-freeze-retrospective-common-support",
        help="Freeze an effect-blind RQ5.5 common support after a provider refusal",
    )
    r5cs.add_argument("--dataset", required=True)
    r5cs.add_argument("--hidden-outcomes", required=True)
    r5cs.add_argument("--provenance", required=True)
    r5cs.add_argument("--literature", required=True)
    r5cs.add_argument("--packets", required=True)
    r5cs.add_argument("--partial-outputs", required=True)
    r5cs.add_argument("--technical-errors", required=True)
    r5cs.add_argument("--partial-manifest", required=True)
    r5cs.add_argument("--pilot-root", required=True)
    r5cs.add_argument("--output-dir", required=True)
    r5cs.add_argument("--expected-items", type=int, default=26)
    r5cs.add_argument("--minimum-common-items", type=int, default=20)
    r5cs.set_defaults(func=_cmd_r5_freeze_common_support)

    r5pr = sub.add_parser(
        "r5-finalize-retrospective-provider-refusal",
        help="Hash-bind an exact-model all-condition reviewer policy refusal",
    )
    r5pr.add_argument("--packets", required=True)
    r5pr.add_argument("--partial-outputs", required=True)
    r5pr.add_argument("--technical-errors", required=True)
    r5pr.add_argument("--output", required=True)
    r5pr.set_defaults(func=_cmd_r5_finalize_provider_refusal)

    r5dcs = sub.add_parser(
        "r5-derive-retrospective-final-common-support",
        help="Derive a quota-valid final selection after one technical refusal",
    )
    r5dcs.add_argument("--final-selection", required=True)
    r5dcs.add_argument("--final-selection-manifest", required=True)
    r5dcs.add_argument("--common-support", required=True)
    r5dcs.add_argument("--common-support-manifest", required=True)
    r5dcs.add_argument("--output-dir", required=True)
    r5dcs.set_defaults(func=_cmd_r5_derive_final_common_support)

    r5css = sub.add_parser(
        "r5-freeze-common-support-external-scores",
        help="Freeze complete external scores on an effect-blind common-support set",
    )
    r5css.add_argument("--common-packets", required=True)
    r5css.add_argument("--source-outputs", required=True)
    r5css.add_argument("--source-errors", required=True)
    r5css.add_argument("--model", required=True)
    r5css.add_argument("--output-dir", required=True)
    r5css.set_defaults(func=_cmd_r5_freeze_common_support_external_scores)

    r5csg = sub.add_parser(
        "r5-freeze-common-support-generation-run",
        help="Freeze one evaluated model's generations on the common-support set",
    )
    r5csg.add_argument("--generations", required=True)
    r5csg.add_argument("--item-selection", required=True)
    r5csg.add_argument("--item-selection-manifest", required=True)
    r5csg.add_argument("--output-dir", required=True)
    r5csg.set_defaults(func=_cmd_r5_freeze_common_support_generation_run)

    r5pg = sub.add_parser(
        "r5-retrospective-pilot-gate",
        help="Evaluate the effect-blind RQ5.5 annotation and E4 quality gate",
    )
    r5pg.add_argument("--reviewer-a", required=True)
    r5pg.add_argument("--reviewer-b", required=True)
    r5pg.add_argument("--reviewer-a-manifest", required=True)
    r5pg.add_argument("--reviewer-b-manifest", required=True)
    r5pg.add_argument("--human-annotations", required=True)
    r5pg.add_argument("--human-review-manifest", required=True)
    r5pg.add_argument("--e4-literature", required=True)
    r5pg.add_argument("--contamination", required=True)
    r5pg.add_argument("--common-support", default=None)
    r5pg.add_argument("--common-support-manifest", default=None)
    r5pg.add_argument("--output", required=True)
    r5pg.add_argument("--expected-pilot-n", type=int, default=26)
    r5pg.add_argument("--minimum-included", type=int, default=20)
    r5pg.add_argument("--minimum-kappa", type=float, default=0.60)
    r5pg.add_argument("--maximum-human-overturn-rate", type=float, default=0.20)
    r5pg.add_argument("--minimum-e4-coverage", type=float, default=0.80)
    r5pg.add_argument("--minimum-contamination-coverage", type=float, default=1.0)
    r5pg.set_defaults(func=_cmd_r5_retrospective_pilot_gate)

    r5fs = sub.add_parser(
        "r5-select-retrospective-final",
        help="Select a fresh, pilot-disjoint RQ5.5 final set after the quality gate",
    )
    r5fs.add_argument("--candidates", required=True)
    r5fs.add_argument("--pilot-rows", required=True)
    r5fs.add_argument("--pilot-gate", required=True)
    r5fs.add_argument("--output-dir", required=True)
    r5fs.add_argument("--target-n", type=int, default=120)
    r5fs.add_argument("--minimum-n", type=int, default=60)
    r5fs.add_argument("--seed", type=int, default=20260719)
    r5fs.set_defaults(func=_cmd_r5_select_retrospective_final)

    r5prs = sub.add_parser(
        "r5-select-pairwise-replication",
        help="Freeze a current/pilot-disjoint 60-item RQ5.5 replication set",
    )
    r5prs.add_argument("--candidates", required=True)
    r5prs.add_argument("--current-rows", required=True)
    r5prs.add_argument("--pilot-rows", required=True)
    r5prs.add_argument("--output-dir", required=True)
    r5prs.add_argument("--target-n", type=int, default=60)
    r5prs.add_argument("--seed", type=int, default=20260731)
    r5prs.set_defaults(func=_cmd_r5_select_pairwise_replication)

    r5prr = sub.add_parser(
        "r5-replace-pairwise-replication-technical-failures",
        help=(
            "Replace whole replication items after repeated effect-blind "
            "provider failures"
        ),
    )
    r5prr.add_argument("--candidates", required=True)
    r5prr.add_argument("--current-rows", required=True)
    r5prr.add_argument("--pilot-rows", required=True)
    r5prr.add_argument("--selection", required=True)
    r5prr.add_argument("--selection-manifest", required=True)
    r5prr.add_argument("--generation-packets", required=True)
    r5prr.add_argument(
        "--technical-errors", action="append", required=True
    )
    r5prr.add_argument("--output-dir", required=True)
    r5prr.add_argument("--seed", type=int, default=20260802)
    r5prr.set_defaults(
        func=_cmd_r5_replace_pairwise_replication_technical_failures
    )

    r5prf = sub.add_parser(
        "r5-freeze-pairwise-replication",
        help="Build prompt-safe E0/E2 public input and restricted replication layers",
    )
    r5prf.add_argument("--selection", required=True)
    r5prf.add_argument("--selection-manifest", required=True)
    r5prf.add_argument("--validated-evidence", required=True)
    r5prf.add_argument("--output-dir", required=True)
    r5prf.set_defaults(func=_cmd_r5_freeze_pairwise_replication)

    r5ppp = sub.add_parser(
        "r5-prepare-pairwise-packets",
        help="Export blinded RQ5.5 pairwise proposal-preference packets",
    )
    r5ppp.add_argument("--generations", required=True)
    r5ppp.add_argument("--dataset", required=True)
    r5ppp.add_argument("--judge", required=True)
    r5ppp.add_argument(
        "--comparison", choices=["E2_vs_E0", "E4_vs_E2"], required=True
    )
    r5ppp.add_argument(
        "--context-mode",
        choices=["evidence_aware", "question_only"],
        required=True,
    )
    r5ppp.add_argument(
        "--dataset-set", choices=["current60", "replication60"], required=True
    )
    r5ppp.add_argument("--authorization", required=True)
    r5ppp.add_argument("--literature", default=None)
    r5ppp.add_argument("--item-selection", default=None)
    r5ppp.add_argument("--item-selection-manifest", default=None)
    r5ppp.add_argument("--output-dir", required=True)
    r5ppp.set_defaults(func=_cmd_r5_prepare_pairwise_packets)

    r5ppi = sub.add_parser(
        "r5-import-pairwise-scores",
        help="Strictly import and deblind one RQ5.5 pairwise judge run",
    )
    r5ppi.add_argument("--packets", required=True)
    r5ppi.add_argument("--condition-key", required=True)
    r5ppi.add_argument("--packet-manifest", required=True)
    r5ppi.add_argument("--external-output", action="append", required=True)
    r5ppi.add_argument(
        "--external-error",
        action="append",
        default=[],
        help=(
            "Strictly accounted technical-failure rows for packets that could "
            "not be scored and must receive a human override."
        ),
    )
    r5ppi.add_argument("--output-dir", required=True)
    r5ppi.set_defaults(func=_cmd_r5_import_pairwise_scores)

    r5pha = sub.add_parser(
        "r5-export-pairwise-human-audit",
        help="Export all primary judge disagreements and a 25% agreement sample",
    )
    r5pha.add_argument("--scores", action="append", required=True)
    r5pha.add_argument("--generations", action="append", required=True)
    r5pha.add_argument("--dataset", action="append", required=True)
    r5pha.add_argument("--output-dir", required=True)
    r5pha.add_argument(
        "--hidden-output-dir",
        default=None,
        help="Coordinator-only directory for the restricted condition key.",
    )
    r5pha.add_argument("--agreement-sample-fraction", type=float, default=0.25)
    r5pha.add_argument("--seed", type=int, default=20260731)
    r5pha.set_defaults(func=_cmd_r5_export_pairwise_human_audit)

    r5phi = sub.add_parser(
        "r5-import-pairwise-human-audit",
        help="Validate one qualified expert review and freeze pair-level overrides",
    )
    r5phi.add_argument("--completed-review", required=True)
    r5phi.add_argument("--source-packet", required=True)
    r5phi.add_argument("--hidden-key", required=True)
    r5phi.add_argument("--reviewer-qualification", required=True)
    r5phi.add_argument("--minimum-kappa", type=float, default=0.60)
    r5phi.add_argument(
        "--maximum-agreement-overturn-rate", type=float, default=0.20
    )
    r5phi.add_argument("--output-dir", required=True)
    r5phi.set_defaults(func=_cmd_r5_import_pairwise_human_audit)

    r5pstats = sub.add_parser(
        "r5-pairwise-stats",
        help="Compute within-pair, hierarchical RQ5.5 proposal-preference results",
    )
    r5pstats.add_argument("--scores", action="append", required=True)
    r5pstats.add_argument("--contamination", action="append", default=[])
    r5pstats.add_argument("--human-reviews", default=None)
    r5pstats.add_argument("--human-validation-summary", default=None)
    r5pstats.add_argument("--output-dir", required=True)
    r5pstats.add_argument("--seed", type=int, default=20260731)
    r5pstats.add_argument("--bootstrap-iterations", type=int, default=5000)
    r5pstats.set_defaults(func=_cmd_r5_pairwise_stats)

    r5fas = sub.add_parser(
        "r5-freeze-retrospective-analysis-selection",
        help="Freeze the effect-blind E4 common subset for model-assisted final analysis",
    )
    r5fas.add_argument("--parent-selection-manifest", required=True)
    r5fas.add_argument("--freeze-manifest", required=True)
    r5fas.add_argument("--dataset", required=True)
    r5fas.add_argument("--e4-literature", required=True)
    r5fas.add_argument("--minimum-n", type=int, default=60)
    r5fas.add_argument("--output-dir", required=True)
    r5fas.set_defaults(func=_cmd_r5_freeze_retrospective_analysis_selection)

    r5ar = sub.add_parser(
        "r5-review-ai-core",
        help="Run fail-closed AI-core review for Dataset A candidates",
    )
    r5ar.add_argument("--candidates", required=True)
    r5ar.add_argument("--output-dir", required=True)
    r5ar.add_argument("--model", required=True)
    r5ar.add_argument("--limit", type=int, default=None)
    r5ar.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Disable reasoning for a local format-specific vLLM endpoint",
    )
    r5ar.add_argument("--thinking-token-budget", type=int, default=None)
    r5ar.add_argument(
        "--disable-provider-reasoning",
        action="store_true",
        help="Send OpenRouter reasoning.enabled=false and omit reasoning output",
    )
    r5ar.set_defaults(func=_cmd_r5_review_ai_core)

    r5arm = sub.add_parser(
        "r5-merge-ai-core",
        help="Strictly merge complete exact-model AI-core review shards",
    )
    r5arm.add_argument("--universe", required=True)
    r5arm.add_argument("--review", action="append", required=True)
    r5arm.add_argument("--review-manifest", action="append", required=True)
    r5arm.add_argument("--output-dir", required=True)
    r5arm.set_defaults(func=_cmd_r5_merge_ai_core)

    r5ara = sub.add_parser(
        "r5-audit-ai-core-agreement",
        help="Compare final AI-core screening with the frozen reviewer pilot subset",
    )
    r5ara.add_argument("--reference-reviews", required=True)
    r5ara.add_argument("--candidate-reviews", required=True)
    r5ara.add_argument("--output-dir", required=True)
    r5ara.add_argument("--expected-overlap", type=int, default=None)
    r5ara.set_defaults(func=_cmd_r5_audit_ai_core_agreement)

    r5ac = sub.add_parser(
        "r5-build-ai-core-consensus",
        help="Build fail-closed unanimous consensus from two AI-core reviewers",
    )
    r5ac.add_argument("--reviewer-a", required=True)
    r5ac.add_argument("--reviewer-b", required=True)
    r5ac.add_argument("--reviewer-a-manifest", required=True)
    r5ac.add_argument("--reviewer-b-manifest", required=True)
    r5ac.add_argument("--output-dir", required=True)
    r5ac.set_defaults(func=_cmd_r5_build_ai_core_consensus)

    r5aep = sub.add_parser(
        "r5-export-ai-core-packets",
        help="Freeze model-specific external AI-core review packets",
    )
    r5aep.add_argument("--candidates", required=True)
    r5aep.add_argument("--output-dir", required=True)
    r5aep.add_argument("--model", required=True)
    r5aep.set_defaults(func=_cmd_r5_export_ai_core_packets)

    r5aip = sub.add_parser(
        "r5-import-ai-core-outputs",
        help="Validate and import model-specific external AI-core outputs",
    )
    r5aip.add_argument("--candidates", required=True)
    r5aip.add_argument("--packets", required=True)
    r5aip.add_argument("--packet-manifest", required=True)
    r5aip.add_argument("--external-outputs", required=True)
    r5aip.add_argument("--external-errors", default=None)
    r5aip.add_argument("--output-dir", required=True)
    r5aip.add_argument("--model", required=True)
    r5aip.set_defaults(func=_cmd_r5_import_ai_core_outputs)

    r5g = sub.add_parser("r5-generate", help="Generate resumable E0-E4 proposals")
    r5g.add_argument("--dataset", required=True, help="Frozen public input JSONL")
    r5g.add_argument("--condition-map", default=None, help="Required for E3")
    r5g.add_argument("--hidden", default=None, help="Optional hidden layer used only for leakage checks")
    r5g.add_argument("--provenance", default=None, help="Optional provenance layer used only for leakage checks")
    r5g.add_argument(
        "--item-selection",
        default=None,
        help="Optional effect-blind RQ5.5 common-support item set",
    )
    r5g.add_argument(
        "--item-selection-manifest",
        default=None,
        help="Manifest that hash-binds --item-selection",
    )
    r5g.add_argument("--literature", default=None, help="Pre-cutoff literature packets required for E4")
    r5g.add_argument("--source-protocol", required=True, help="Frozen R5 source_protocol.yaml")
    r5g.add_argument("--condition", action="append", required=True, choices=sorted(["E0", "E1", "E2", "E3", "E4"]))
    r5g.add_argument("--model", action="append", required=True)
    r5g.add_argument("--output-dir", required=True)
    r5g.add_argument("--replicates", type=int, default=1)
    r5g.add_argument("--limit", type=int, default=None)
    r5g.add_argument("--task-shard-count", type=int, default=1)
    r5g.add_argument("--task-shard-index", type=int, default=0)
    r5g.add_argument("--seed", type=int, default=20260716)
    r5g.add_argument("--temperature", type=float, default=0.0)
    r5g.add_argument("--max-tokens", type=int, default=None)
    r5g.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Disable reasoning mode for local vLLM models that support chat_template_kwargs",
    )
    r5g.add_argument(
        "--natural-json",
        action="store_true",
        help="Do not send provider response_format; still parse and validate the returned JSON strictly",
    )
    r5g.add_argument(
        "--rq55-formal",
        action="store_true",
        help="Enforce the human-gated RQ5.5 six-model E0/E2/E4 protocol and manifest chain",
    )
    r5g.add_argument(
        "--rq55-formal-model-shard",
        action="store_true",
        help="Allow a non-empty subset of the frozen six-model panel for provider-specific shards",
    )
    r5g.add_argument(
        "--rq55-pairwise-replication",
        action="store_true",
        help="Enforce the frozen 60-item RQ5.5 E0/E2 replication protocol",
    )
    r5g.set_defaults(func=_cmd_r5_generate)

    r5sc = sub.add_parser("r5-score", help="Run blinded dual-judge R5 scoring")
    r5sc.add_argument("--generations", required=True)
    r5sc.add_argument("--dataset", required=True)
    r5sc.add_argument("--hidden-outcomes", default=None)
    r5sc.add_argument(
        "--literature",
        default=None,
        help="Optional prompt-safe pre-cutoff literature shown identically for all item conditions",
    )
    r5sc.add_argument("--source-protocol", required=True)
    r5sc.add_argument(
        "--judge", action="append",
        help="Global judge; repeat at least twice and do not combine with --judge-panel",
    )
    r5sc.add_argument(
        "--judge-panel", action="append",
        help="Model-specific panel as MODEL=JUDGE1,JUDGE2; repeat per evaluated model",
    )
    r5sc.add_argument("--output-dir", required=True)
    r5sc.add_argument("--limit", type=int, default=None)
    r5sc.add_argument("--task-shard-count", type=int, default=1)
    r5sc.add_argument("--task-shard-index", type=int, default=0)
    r5sc.add_argument("--seed", type=int, default=20260716)
    r5sc.add_argument(
        "--rq55-formal",
        action="store_true",
        help="Enforce the fixed RQ5.5 generation, literature, freeze, and judge manifests",
    )
    r5sc.set_defaults(func=_cmd_r5_score)

    r5dbve = sub.add_parser(
        "r5-export-dataset-b-proxy-validity",
        help=(
            "Freeze blind third-model packets for all key Dataset B judge "
            "disagreements plus a stratified agreement audit"
        ),
    )
    r5dbve.add_argument("--generations", required=True)
    r5dbve.add_argument("--scores", required=True)
    r5dbve.add_argument("--dataset", required=True)
    r5dbve.add_argument("--model", required=True)
    r5dbve.add_argument("--output-dir", required=True)
    r5dbve.add_argument("--agreement-sample-fraction", type=float, default=0.25)
    r5dbve.add_argument(
        "--seed",
        default="r5-dataset-b-third-model-proxy-validity-20260728-v1",
    )
    r5dbve.set_defaults(func=_cmd_r5_export_dataset_b_proxy_validity)

    r5dbvi = sub.add_parser(
        "r5-import-dataset-b-proxy-validity",
        help="Validate third-model Dataset B reviews and compute proxy sensitivity",
    )
    r5dbvi.add_argument("--packets", required=True)
    r5dbvi.add_argument("--selection-key", required=True)
    r5dbvi.add_argument("--external-outputs", required=True)
    r5dbvi.add_argument("--generations", required=True)
    r5dbvi.add_argument("--scores", required=True)
    r5dbvi.add_argument("--model", required=True)
    r5dbvi.add_argument("--output-dir", required=True)
    r5dbvi.set_defaults(func=_cmd_r5_import_dataset_b_proxy_validity)

    r5cp = sub.add_parser(
        "r5-retrospective-contamination",
        help="Run post-generation closed-book target recall probes for RQ5.5",
    )
    r5cp.add_argument("--generations", required=True)
    r5cp.add_argument("--provenance", required=True)
    r5cp.add_argument("--hidden-outcomes", required=True)
    r5cp.add_argument("--model-cutoff-registry", required=True)
    r5cp.add_argument("--judge", action="append", required=True)
    r5cp.add_argument("--output-dir", required=True)
    r5cp.add_argument("--seed", type=int, default=20260719)
    r5cp.set_defaults(func=_cmd_r5_retrospective_contamination)

    r5hr = sub.add_parser(
        "r5-export-retrospective-contribution-review",
        help="Export all contribution-judge disagreements plus a deterministic agreement audit",
    )
    r5hr.add_argument("--generations", required=True)
    r5hr.add_argument("--scores", required=True)
    r5hr.add_argument("--hidden-outcomes", required=True)
    r5hr.add_argument("--output-dir", required=True)
    r5hr.add_argument("--agreement-sample-fraction", type=float, default=0.25)
    r5hr.add_argument("--seed", type=int, default=20260719)
    r5hr.set_defaults(func=_cmd_r5_export_contribution_review)

    r5hi = sub.add_parser(
        "r5-import-retrospective-contribution-review",
        help="Validate blind human contribution review and freeze proposal-level overrides",
    )
    r5hi.add_argument("--completed-review", required=True)
    r5hi.add_argument("--source-packet", required=True)
    r5hi.add_argument("--hidden-key", required=True)
    r5hi.add_argument("--output-dir", required=True)
    r5hi.add_argument("--minimum-kappa", type=float, default=0.60)
    r5hi.set_defaults(func=_cmd_r5_import_contribution_review)

    r5pae = sub.add_parser(
        "r5-export-retrospective-contribution-proxy-adjudication",
        help="Export blind third-model packets for RQ5.5 contribution disagreements",
    )
    r5pae.add_argument("--generations", required=True)
    r5pae.add_argument("--scores", required=True)
    r5pae.add_argument("--hidden-outcomes", required=True)
    r5pae.add_argument("--model", required=True)
    r5pae.add_argument("--output-dir", required=True)
    r5pae.set_defaults(func=_cmd_r5_export_contribution_proxy_adjudication)

    r5pai = sub.add_parser(
        "r5-import-retrospective-contribution-proxy-adjudication",
        help="Import exact-model RQ5.5 proxy adjudication and freeze disclosed overrides",
    )
    r5pai.add_argument("--packets", required=True)
    r5pai.add_argument("--selection-key", required=True)
    r5pai.add_argument("--external-outputs", required=True)
    r5pai.add_argument("--model", required=True)
    r5pai.add_argument("--output-dir", required=True)
    r5pai.set_defaults(func=_cmd_r5_import_contribution_proxy_adjudication)

    r5st = sub.add_parser("r5-stats", help="Compute paired R5 summaries and bootstrap CIs")
    r5st.add_argument("--generations", required=True)
    r5st.add_argument("--scores", required=True)
    r5st.add_argument("--hidden-labels", default=None)
    r5st.add_argument("--dataset", default=None, help="Optional frozen public dataset for domain-stratified effects")
    r5st.add_argument(
        "--dataset-name",
        default=None,
        help="Explicit analysis label when frozen generation metadata has no dataset_name",
    )
    r5st.add_argument("--output-dir", required=True)
    r5st.add_argument("--required-judges", type=int, default=2)
    r5st.add_argument("--seed", type=int, default=20260716)
    r5st.set_defaults(func=_cmd_r5_stats)

    r5rhs = sub.add_parser(
        "r5-readiness-human-stats",
        help=(
            "Compute corrected top-label calibration and Reviewer A "
            "readiness-label sensitivity for RQ5.2"
        ),
    )
    r5rhs.add_argument("--generations", required=True)
    r5rhs.add_argument("--human-records", required=True)
    r5rhs.add_argument("--human-manifest", required=True)
    r5rhs.add_argument("--label-key", required=True)
    r5rhs.add_argument("--proxy-hidden-labels", required=True)
    r5rhs.add_argument("--output-dir", required=True)
    r5rhs.add_argument("--seed", type=int, default=20260730)
    r5rhs.set_defaults(func=_cmd_r5_readiness_human_stats)

    r5sps = sub.add_parser(
        "r5-stage-planning-stats",
        help=(
            "Analyse RQ5.1/RQ5.4 intervention transitions, reference-stage "
            "effects, and cross-model/domain robustness"
        ),
    )
    r5sps.add_argument("--complete-scores", required=True)
    r5sps.add_argument("--reviewer-a-labels", required=True)
    r5sps.add_argument("--output-dir", required=True)
    r5sps.add_argument("--expected-item-count", type=int, default=72)
    r5sps.add_argument("--expected-model-count", type=int, default=6)
    r5sps.add_argument("--bootstrap-iterations", type=int, default=20_000)
    r5sps.add_argument("--seed", type=int, default=20260808)
    r5sps.set_defaults(func=_cmd_r5_stage_planning_stats)

    r5bhs = sub.add_parser(
        "r5-bottleneck-human-stats",
        help="Compute human-reference paired RQ5.3 bottleneck-diagnosis statistics",
    )
    r5bhs.add_argument("--generations", required=True)
    r5bhs.add_argument("--human-records", required=True)
    r5bhs.add_argument("--human-manifest", required=True)
    r5bhs.add_argument("--label-key", required=True)
    r5bhs.add_argument("--proxy-hidden-labels", required=True)
    r5bhs.add_argument("--output-dir", required=True)
    r5bhs.add_argument("--seed", type=int, default=20260730)
    r5bhs.set_defaults(func=_cmd_r5_bottleneck_human_stats)

    r5brg = sub.add_parser(
        "r5-bottleneck-replication-generate",
        help="Run the RQ5.3 diagnostic-only E0/E2/E3 replication",
    )
    r5brg.add_argument("--dataset", required=True)
    r5brg.add_argument("--condition-map", required=True)
    r5brg.add_argument("--human-records", required=True)
    r5brg.add_argument("--human-manifest", required=True)
    r5brg.add_argument("--label-key", required=True)
    r5brg.add_argument("--human-labels", required=True)
    r5brg.add_argument("--output-dir", required=True)
    r5brg.add_argument("--mode", choices=["smoke", "formal"], required=True)
    r5brg.add_argument("--model", action="append", default=None)
    r5brg.add_argument("--workers", type=int, default=6)
    r5brg.add_argument("--seed", type=int, default=20260730)
    r5brg.add_argument("--max-tokens", type=int, default=5000)
    r5brg.set_defaults(func=_cmd_r5_bottleneck_replication_generate)

    r5brs = sub.add_parser(
        "r5-bottleneck-replication-stats",
        help="Analyse the formal RQ5.3 diagnostic-only replication",
    )
    r5brs.add_argument("--generations", required=True)
    r5brs.add_argument("--generation-manifest", required=True)
    r5brs.add_argument("--human-labels", required=True)
    r5brs.add_argument("--output-dir", required=True)
    r5brs.add_argument("--seed", type=int, default=20260730)
    r5brs.set_defaults(func=_cmd_r5_bottleneck_replication_stats)

    r5rs = sub.add_parser(
        "r5-retrospective-stats",
        help="Compute separate pilot/final RQ5.5 contribution-recovery statistics",
    )
    r5rs.add_argument("--generations", required=True)
    r5rs.add_argument("--scores", required=True)
    r5rs.add_argument("--hidden-outcomes", required=True)
    r5rs.add_argument("--contamination", required=True)
    r5rs.add_argument("--human-overrides", default=None)
    r5rs.add_argument("--human-audit-manifest", default=None)
    r5rs.add_argument("--proxy-overrides", default=None)
    r5rs.add_argument("--proxy-audit-manifest", default=None)
    r5rs.add_argument("--analysis-stage", choices=["pilot", "final"], default="pilot")
    r5rs.add_argument("--final-selection-manifest", default=None)
    r5rs.add_argument("--output-dir", required=True)
    r5rs.add_argument("--required-judges", type=int, default=2)
    r5rs.add_argument("--seed", type=int, default=20260719)
    r5rs.set_defaults(func=_cmd_r5_retrospective_stats)

    r5ex = sub.add_parser("r5-export", help="Export R5 stats to CSV and Markdown tables")
    r5ex.add_argument("--stats-summary", required=True)
    r5ex.add_argument("--complete-scores", required=True)
    r5ex.add_argument("--paired-deltas", required=True)
    r5ex.add_argument("--output-dir", required=True)
    r5ex.set_defaults(func=_cmd_r5_export)

    r5sar = sub.add_parser(
        "r5-stage-action-reference-draft",
        help="Prepare an effect-blind stage/intervention reference draft for expert review",
    )
    r5sar.add_argument("--public-input", required=True)
    r5sar.add_argument("--hidden-reference", required=True)
    r5sar.add_argument("--output-dir", required=True)
    r5sar.set_defaults(func=_cmd_r5_stage_action_reference_draft)

    r5sas = sub.add_parser(
        "r5-stage-action-select-smoke",
        help="Freeze a deterministic stage-balanced technical smoke cohort",
    )
    r5sas.add_argument("--public-input", required=True)
    r5sas.add_argument("--reference", required=True)
    r5sas.add_argument("--output-dir", required=True)
    r5sas.add_argument("--per-stage", type=int, default=4)
    r5sas.add_argument("--seed", type=int, default=20260808)
    r5sas.set_defaults(func=_cmd_r5_stage_action_select_smoke)

    r5sag = sub.add_parser(
        "r5-stage-action-prepare-generation",
        help="Prepare frozen E0/E2 stage-action generation packets",
    )
    r5sag.add_argument("--public-input", required=True)
    r5sag.add_argument("--model", action="append", required=True)
    r5sag.add_argument("--output-dir", required=True)
    r5sag.set_defaults(func=_cmd_r5_stage_action_prepare_generation)

    r5sagi = sub.add_parser(
        "r5-stage-action-import-generation",
        help="Strictly import complete stage-action generation outputs",
    )
    r5sagi.add_argument("--packet", action="append", required=True, help="MODEL=PATH")
    r5sagi.add_argument(
        "--external-output", action="append", required=True, help="MODEL=PATH"
    )
    r5sagi.add_argument("--output-dir", required=True)
    r5sagi.set_defaults(func=_cmd_r5_stage_action_import_generation)

    r5saj = sub.add_parser(
        "r5-stage-action-prepare-judges",
        help="Prepare independent single-proposal stage-action judge packets",
    )
    r5saj.add_argument("--public-input", required=True)
    r5saj.add_argument("--generations", required=True)
    r5saj.add_argument("--judge", action="append", required=True)
    r5saj.add_argument("--output-dir", required=True)
    r5saj.set_defaults(func=_cmd_r5_stage_action_prepare_judges)

    r5saji = sub.add_parser(
        "r5-stage-action-import-judges",
        help="Strictly import and fail-closed score stage-action judge outputs",
    )
    r5saji.add_argument("--packet", action="append", required=True, help="JUDGE=PATH")
    r5saji.add_argument(
        "--external-output", action="append", required=True, help="JUDGE=PATH"
    )
    r5saji.add_argument("--condition-key", required=True)
    r5saji.add_argument("--reference", required=True)
    r5saji.add_argument("--output-dir", required=True)
    r5saji.add_argument("--allow-unverified-provider", action="store_true")
    r5saji.set_defaults(func=_cmd_r5_stage_action_import_judges)

    r5sahe = sub.add_parser(
        "r5-stage-action-export-human-audit",
        help="Export all judge disagreements plus a stratified agreement audit sample",
    )
    r5sahe.add_argument("--public-input", required=True)
    r5sahe.add_argument("--generations", required=True)
    r5sahe.add_argument("--judge-scores", required=True)
    r5sahe.add_argument("--output-dir", required=True)
    r5sahe.add_argument("--agreement-fraction", type=float, default=0.25)
    r5sahe.add_argument("--seed", type=int, default=20260809)
    r5sahe.set_defaults(func=_cmd_r5_stage_action_export_human_audit)

    r5sahi = sub.add_parser(
        "r5-stage-action-import-human-audit",
        help="Strictly import blinded human reviews and apply them over judge consensus",
    )
    r5sahi.add_argument("--packet", required=True)
    r5sahi.add_argument("--completed", required=True)
    r5sahi.add_argument("--hidden-key", required=True)
    r5sahi.add_argument("--judge-scores", required=True)
    r5sahi.add_argument("--output-dir", required=True)
    r5sahi.set_defaults(func=_cmd_r5_stage_action_import_human_audit)

    parsed = parser.parse_args(argv)
    parsed.func(parsed)
