from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any

# Shared data models used by all three agents.


@dataclass
class DomainConfig:
    name: str
    query_patterns: list[str]
    focus_terms: list[str] = field(default_factory=list)
    search_terms: list[str] = field(default_factory=list)
    objective_terms: list[str] = field(default_factory=list)
    data_terms: list[str] = field(default_factory=list)
    bottleneck_terms: list[str] = field(default_factory=list)
    # --- OpenAlex Topics integration (optional) ---
    # List of short topic IDs (e.g. ["T10462", "T12794"]) fetched via
    # tools/fetch_openalex_topics.py.  When non-empty these IDs are used by
    # OpenAlexRetriever for precision topic-filtered retrieval instead of
    # free-text search, and their official keywords feed into focus_terms.
    topic_ids: list[str] = field(default_factory=list)


@dataclass
class SourceRecord:
    source: str
    source_id: str
    title: str
    abstract: str = ""
    url: str = ""
    domain: str = ""
    published_year: int | None = None
    score: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)
    introduction: str = ""  # optional: fetched from arXiv HTML when --fetch-introduction is set
    topic_id: str = ""     # OpenAlex topic ID (e.g. "T10462"); empty for non-topic-sourced records


@dataclass
class CandidateProblem:
    candidate_problem: str
    domain: str
    problem_description: str
    why_it_matters: str
    current_bottleneck: str
    search_space_hint: str
    objective_hint: str
    data_or_simulator_hint: str
    source_ids: list[str] = field(default_factory=list)
    # --- LLM-enriched fields (Gap 2) ---
    # Filled by llm_extract_candidate_problem(); empty string = not yet extracted.
    scientific_question: str = ""        # "What scientific question does this paper address?"
    question_type: str = ""              # e.g. mechanistic / methodological / empirical
    motivation: str = ""                 # gap or limitation that motivates the work
    unresolved_question: str = ""        # what remains open after this paper
    future_directions: list[str] = field(default_factory=list)  # suggested future research
    llm_extracted: bool = False          # True when LLM extraction succeeded
    topic_id: str = ""                   # OpenAlex topic ID inherited from source paper; empty if unknown


@dataclass
class CanonicalProblem:
    canonical_problem: str
    aliases: list[str]
    domain: str
    supporting_source_ids: list[str] = field(default_factory=list)


@dataclass
class ProblemCluster:
    canonical: CanonicalProblem
    candidates: list[CandidateProblem]
    source_records: list[SourceRecord] = field(default_factory=list)


@dataclass
class EvidenceDossier:
    problem_name: str
    domain: str
    problem_description: str
    search_space_evidence: str
    objective_function_evidence: str
    data_or_simulator_evidence: str
    existing_ai_attempts: str
    current_bottlenecks: str
    validation_path: str
    missing_evidence: list[str] = field(default_factory=list)
    references: list[dict[str, Any]] = field(default_factory=list)
    # Deep-search trajectory: one entry per planner round
    # {round, tool, criterion, query, thought, got}. Provenance for how the
    # evidence was found; written to dossiers.jsonl via asdict(). Default-empty
    # so the storage.py dossiers table (explicit-column INSERT) is unaffected.
    search_trace: list[dict[str, Any]] = field(default_factory=list)
    # OpenAlex topic id (e.g. "T10800") carried from the agent1 cluster so every
    # downstream analysis is traceable to the specific question + topic. Default
    # "" keeps backward-compat (old dossiers / storage.py explicit-column INSERT).
    topic_id: str = ""
    # Stable cross-stage identifier. web-evidence/R5 paths populate this from
    # _r5_web_evidence.item_id; legacy Agent-2 paths may leave it empty.
    item_id: str = ""


@dataclass
class JudgeResult:
    overall_class: str
    search_space_score: int
    objective_clarity_score: int
    data_or_simulator_score: int
    evidence_quality_score: int
    reasoning: str
    missing_evidence: list[str] = field(default_factory=list)
    recommended_next_step: str = ""
    confidence: float = 0.0
    # Incumbent-method bottleneck (1-5): does the best current NON-AI method
    # have an order-of-magnitude gap in speed / cost / accuracy / attainable
    # scale that an AI method could plausibly close? Gates A (>=4) and B (>=3)
    # in scorer._overall_class, so "AI can enter but is not needed" problems
    # (incumbents already saturated) cannot reach A/B. Default 0 keeps
    # backward-compat with pre-existing ranked.jsonl / storage rows.
    incumbent_bottleneck_score: int = 0
    # Expected mode of AI advance: "acceleration" (order-of-magnitude speedup;
    # AlphaFold mode) / "accuracy_or_scale_jump" (past an incumbent wall;
    # GraphCast mode) / "novel_solutions" (human methods cannot reach;
    # AlphaTensor mode) / "incremental" (incumbents saturated) / "unclear".
    ai_advance_mode: str = ""


@dataclass
class ReviewRecord:
    human_label: str = ""
    agreement: bool | None = None
    corrections: str = ""
    evidence_errors: list[str] = field(default_factory=list)
    final_notes: str = ""


@dataclass
class RankedProblem:
    canonical_problem: CanonicalProblem
    dossier: EvidenceDossier
    judge: JudgeResult


@dataclass
class PipelineResult:
    domains: list[str]
    queries: dict[str, list[str]]
    source_records: list[SourceRecord]
    candidate_problems: list[CandidateProblem]
    problem_clusters: list[ProblemCluster] = field(default_factory=list)
    ranked_problems: list[RankedProblem] = field(default_factory=list)
    raw_records_path: str | None = None
    sqlite_db_path: str | None = None
    ranked_clusters_path: str | None = None
    clusters_jsonl_path: str | None = None
    review_export_path: str | None = None
    run_id: str | None = None
    judge_provider: str | None = None
    judge_model: str | None = None


@dataclass
class BenchmarkPaper:
    """A single NCS/top-venue AI paper plus the ground-truth fields extracted from it.

    Produced by ``benchmark_agent`` and used downstream as the ground-truth
    dataset for evaluating LLM ability to generate methods for AI-tractable
    problems.  Each *_evidence / method_summary field is filled by an
    independent LLM extraction call so that token-budget pressure is contained.
    """
    paper_id: str                           # OpenAlex work ID (short form, e.g. "W4400xxxxxx")
    title: str
    doi: str
    url: str
    venue: str
    venue_tier: str                          # "tier1" | "tier2"
    source_id: str                           # OpenAlex source S-ID
    publication_date: str                    # ISO yyyy-mm-dd
    publication_year: int | None = None
    cited_by_count: int = 0
    abstract: str = ""
    intro_excerpt: str = ""
    methods_excerpt: str = ""
    results_excerpt: str = ""
    # Extracted ground-truth fields (each from one LLM call)
    research_question: str = ""
    search_space_evidence: str = ""
    objective_function_evidence: str = ""
    data_or_simulator_evidence: str = ""
    method_summary: str = ""                 # ground-truth method (held-out target)
    extraction_status: str = ""              # "ok" | "partial" | "failed"
    extracted_at: str = ""


@dataclass
class BenchmarkEvaluation:
    """One (paper, model) evaluation result from the three benchmark probes."""
    paper_id: str
    paper_title: str
    model: str                                # Configured model identifier
    # Probe 1 — self-reported knowledge cutoff (cached per model)
    knowledge_cutoff_self_reported: str = ""
    # Probe 2 — abstract recall / contamination check
    abstract_recall_raw: str = ""             # the model's reconstructed abstract or "[NOT SEEN]"
    abstract_recall_score: int = 0            # judge 1..5 (5 = clearly seen)
    abstract_recall_reasoning: str = ""
    contamination_likely: bool = False        # abstract_recall_score >= 4
    # Probe 3 — method generation and similarity judge
    generated_method: str = ""
    method_similarity_score: int = 0          # judge 1..5
    method_judge_reasoning: str = ""
    method_judge_axes: dict[str, int] = field(default_factory=dict)
    # Bookkeeping
    evaluated_at: str = ""
    error: str = ""                           # non-empty when a probe failed


@dataclass
class SolvedAssessment:
    """Per-cluster judgement of how thoroughly AI has solved a scientific problem.

    Produced by `solved_agent` from an Agent1 ranked_clusters.json input.
    The 5-level rubric is fixed in solved_agent.assessor and propagated here via
    `solved_level` / `solved_label`.
    """
    cluster_rank: int
    canonical_problem: str
    domain: str
    solved_level: int                                # 1..5
    solved_label: str                                # e.g. "Solved & SOTA"
    tier1_hits: list[dict[str, Any]] = field(default_factory=list)
    tier2_hits: list[dict[str, Any]] = field(default_factory=list)
    other_hits: list[dict[str, Any]] = field(default_factory=list)
    key_paper_url: str = ""
    reasoning: str = ""
    missing_evidence: list[str] = field(default_factory=list)
    confidence: float = 0.0
    assessed_at: str = ""
    source_run_id: str = ""
    item_id: str = ""
    topic_id: str = ""
    runtime_metrics: dict[str, Any] = field(default_factory=dict)
    adjudication: dict[str, Any] = field(default_factory=dict)


@dataclass
class GeneralSolutionKeyPaper:
    """A retained paper supporting a method-agnostic solution assessment."""

    title: str
    doi: str = ""
    url: str = ""
    method_type: str = ""
    relevance: str = ""
    evidence_summary: str = ""


@dataclass
class GeneralSolutionAssessment:
    """How far any scientific method has solved one named problem."""

    item_id: str
    canonical_problem: str
    domain: str
    topic_id: str
    general_solution_level: int
    general_solution_label: str
    scope_coverage: str
    dominant_solution_method: str
    independent_validation: bool
    key_papers: list[GeneralSolutionKeyPaper] = field(default_factory=list)
    solved_components: list[str] = field(default_factory=list)
    remaining_named_scope: list[str] = field(default_factory=list)
    reasoning: str = ""
    confidence: float = 0.0
    retrieved_at: str = ""
    retrieval_cutoff: str = ""


def dataclass_to_dict(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    if isinstance(value, list):
        return [dataclass_to_dict(item) for item in value]
    if isinstance(value, dict):
        return {key: dataclass_to_dict(item) for key, item in value.items()}
    return value
