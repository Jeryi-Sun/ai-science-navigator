"""Legacy fragment-based Agent 2 pipeline (pre-deep-search).

Kept for compatibility with the AlphaEvolve regression test
(`tests/test_alphaevolve_benchmark.py`), which passes in-memory
``ProblemCluster`` objects whose ``source_records`` already contain the
relevant evidence. The new ``pipeline.run_pipeline(input_clusters=...)`` path
drives a deep-search + 3-strict-schema-extraction loop and does not use any of
this code.

This module rolls together what used to be three files:
  - the old ``extractor.py`` (rule + LLM EvidenceFragment extractor)
  - the old ``validator.py`` (ValidationReport)
  - the old ``dossier_builder.py`` (build_dossier_from_fragments)

so the new ``extractor.py`` / ``dossier_builder.py`` can be rewritten without
touching the legacy path.
"""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..shared.models import (
    CandidateProblem,
    CanonicalProblem,
    EvidenceDossier,
    ProblemCluster,
    SourceRecord,
    dataclass_to_dict,
)
from ..shared.settings import ApiSettings
from ..shared.storage import write_jsonl
from ..shared.text import find_first_sentence, normalize_whitespace, shorten
from .query_expansion import expand_queries
from .retrievers import TaggedRecord, build_retriever, retrieve_for_criterion


# ---------------------------------------------------------------------------
# Fragment schema + rule-based extraction (verbatim from old extractor.py)
# ---------------------------------------------------------------------------

@dataclass
class EvidenceFragment:
    source_id: str
    title: str
    url: str
    published_year: int | None
    criterion: str
    evidence_text: str
    metric_name: str = ""
    benchmark_name: str = ""
    dataset_name: str = ""
    dataset_size: str = ""
    availability: str = ""
    dataset_url: str = ""
    confidence: str = "low"
    extra: dict[str, Any] = field(default_factory=dict)


_SEARCH_TERMS = [
    "large", "large-scale", "combinatorial", "high-dimensional", "massive",
    "search space", "exponential", "intractable", "state space", "dimensionality",
    "parameter space", "expensive to evaluate",
]
_OBJECTIVE_TERMS = [
    "accuracy", "auc", "rmse", "f1", "bleu", "rouge", "metric", "benchmark",
    "evaluate", "criterion", "loss", "score", "performance", "leaderboard",
    "predict", "classify", "optimize",
]
_DATA_TERMS = [
    "dataset", "benchmark", "corpus", "simulator", "simulation",
    "huggingface", "papers with code", "open-source", "public data",
    "training data", "samples", "repository", "github", "available",
]
_METRIC_KEYWORDS = [
    "accuracy", "auc", "auroc", "rmse", "mae", "f1", "bleu", "rouge",
    "precision", "recall", "perplexity", "throughput", "latency",
]
_AVAILABILITY_MAP = {
    "public": ["public", "open-source", "open access", "available", "huggingface", "github"],
    "restricted": ["restricted", "upon request", "registration required", "limited access"],
    "proprietary": ["proprietary", "commercial", "not available", "private"],
}


def _find_metric(text: str) -> str:
    lower = text.lower()
    for kw in _METRIC_KEYWORDS:
        if kw in lower:
            return kw
    return ""


def _find_availability(text: str) -> str:
    lower = text.lower()
    for label, keywords in _AVAILABILITY_MAP.items():
        if any(kw in lower for kw in keywords):
            return label
    return ""


def _confidence_from_hit_count(hits: int) -> str:
    if hits >= 3:
        return "high"
    if hits >= 1:
        return "medium"
    return "low"


def _extract_search_space(tagged: TaggedRecord) -> EvidenceFragment | None:
    text = normalize_whitespace(f"{tagged.record.title} {tagged.record.abstract}")
    sentence = find_first_sentence(text, _SEARCH_TERMS)
    if not sentence and not any(t in text.lower() for t in _SEARCH_TERMS):
        return None
    hits = sum(1 for t in _SEARCH_TERMS if t in text.lower())
    return EvidenceFragment(
        source_id=tagged.record.source_id,
        title=tagged.record.title,
        url=tagged.record.url,
        published_year=tagged.record.published_year,
        criterion="search_space",
        evidence_text=shorten(sentence or text, 300),
        confidence=_confidence_from_hit_count(hits),
    )


def _extract_objective(tagged: TaggedRecord) -> EvidenceFragment | None:
    text = normalize_whitespace(f"{tagged.record.title} {tagged.record.abstract}")
    sentence = find_first_sentence(text, _OBJECTIVE_TERMS)
    if not sentence and not any(t in text.lower() for t in _OBJECTIVE_TERMS):
        return None
    hits = sum(1 for t in _OBJECTIVE_TERMS if t in text.lower())
    metric_name = _find_metric(text)
    benchmark_sentence = find_first_sentence(text, ["benchmark", "leaderboard"])
    benchmark_name = shorten(benchmark_sentence, 80) if benchmark_sentence else ""
    return EvidenceFragment(
        source_id=tagged.record.source_id,
        title=tagged.record.title,
        url=tagged.record.url,
        published_year=tagged.record.published_year,
        criterion="objective",
        evidence_text=shorten(sentence or text, 300),
        metric_name=metric_name,
        benchmark_name=benchmark_name,
        confidence=_confidence_from_hit_count(hits),
    )


def _extract_data(tagged: TaggedRecord) -> EvidenceFragment | None:
    text = normalize_whitespace(f"{tagged.record.title} {tagged.record.abstract}")
    sentence = find_first_sentence(text, _DATA_TERMS)
    if not sentence and not any(t in text.lower() for t in _DATA_TERMS):
        return None
    hits = sum(1 for t in _DATA_TERMS if t in text.lower())
    availability = _find_availability(text)
    return EvidenceFragment(
        source_id=tagged.record.source_id,
        title=tagged.record.title,
        url=tagged.record.url,
        published_year=tagged.record.published_year,
        criterion="data",
        evidence_text=shorten(sentence or text, 300),
        availability=availability,
        confidence=_confidence_from_hit_count(hits),
    )


_EXTRACTOR_MAP = {
    "search_space": _extract_search_space,
    "objective": _extract_objective,
    "data": _extract_data,
}


def extract_evidence_fragments(tagged_records: list[TaggedRecord]) -> list[EvidenceFragment]:
    fragments: list[EvidenceFragment] = []
    for tagged in tagged_records:
        extractor = _EXTRACTOR_MAP.get(tagged.criterion)
        if extractor is None:
            continue
        fragment = extractor(tagged)
        if fragment is not None:
            fragments.append(fragment)
    return fragments


_LLM_SYSTEM_PROMPT = (
    "You are a scientific research analyst specialising in AI-solvable problems. "
    "Given a problem description, extract structured evidence for three Hassabis criteria: "
    "(1) large/complex search space, (2) clear objective function, (3) available data or simulator. "
    "Always respond with valid JSON only, no markdown fences."
)

_LLM_USER_TEMPLATE = """\
Problem: {canonical_problem}
Domain: {domain}
Description: {problem_description}
Search space hint: {search_space_hint}
Objective hint: {objective_hint}
Data/simulator hint: {data_or_simulator_hint}

Return a JSON object with exactly these keys:
{{
  "search_space_evidence": "<1-3 sentences describing the large/complex search space for this problem>",
  "objective_evidence": "<1-3 sentences describing a clear, computable objective function>",
  "data_evidence": "<1-3 sentences describing available datasets, benchmarks, or simulators>"
}}
"""


def llm_extract_evidence_fragments(
    cluster: ProblemCluster,
    settings: ApiSettings,
) -> list[EvidenceFragment]:
    api_key = settings.openrouter_api_key
    if not api_key:
        return []
    if not cluster.candidates:
        return []
    rep = cluster.candidates[0]
    user_content = _LLM_USER_TEMPLATE.format(
        canonical_problem=cluster.canonical.canonical_problem,
        domain=cluster.canonical.domain,
        problem_description=shorten(rep.problem_description, 500),
        search_space_hint=shorten(rep.search_space_hint, 300),
        objective_hint=shorten(rep.objective_hint, 300),
        data_or_simulator_hint=shorten(rep.data_or_simulator_hint, 300),
    )
    payload = {
        "model": settings.openrouter_model,
        "thinking": {"type": "disabled"},
        "stream": False,
        "messages": [
            {"role": "system", "content": _LLM_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "temperature": settings.judge_temperature,
        "max_tokens": 800,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    try:
        from ..shared.http_utils import http_post_json
        endpoint = settings.openrouter_endpoint
        raw = http_post_json(endpoint, payload, headers=headers, timeout=settings.llm_timeout_seconds)
        result = json.loads(raw)
        raw_content = result["choices"][0]["message"]["content"]
        stripped = raw_content.strip()
        if stripped.startswith("```"):
            stripped = re.sub(r"^```[a-z]*\n?", "", stripped)
            stripped = re.sub(r"\n?```$", "", stripped.rstrip())
        llm_data = json.loads(stripped)
    except Exception:
        return []
    fragments: list[EvidenceFragment] = []
    source_id = cluster.canonical.canonical_problem
    title = cluster.canonical.canonical_problem
    for criterion, key in (
        ("search_space", "search_space_evidence"),
        ("objective", "objective_evidence"),
        ("data", "data_evidence"),
    ):
        text = llm_data.get(key, "").strip()
        if text:
            fragments.append(EvidenceFragment(
                source_id=f"llm:{source_id}",
                title=title,
                url="",
                published_year=None,
                criterion=criterion,
                evidence_text=text,
                confidence="high",
            ))
    return fragments


# ---------------------------------------------------------------------------
# Validation (verbatim from old validator.py)
# ---------------------------------------------------------------------------

@dataclass
class ValidationReport:
    problem_name: str
    missing_criteria: list[str] = field(default_factory=list)
    conflicting_criteria: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _fragments_for(criterion: str, fragments: list[EvidenceFragment]) -> list[EvidenceFragment]:
    return [f for f in fragments if f.criterion == criterion]


def _check_availability_conflict(data_fragments: list[EvidenceFragment]) -> bool:
    availabilities = {f.availability for f in data_fragments if f.availability}
    return "public" in availabilities and "proprietary" in availabilities


def validate_evidence(
    problem_name: str,
    fragments: list[EvidenceFragment],
) -> ValidationReport:
    report = ValidationReport(problem_name=problem_name)
    for criterion in ("search_space", "objective", "data"):
        group = _fragments_for(criterion, fragments)
        if not group:
            report.missing_criteria.append(criterion)
            report.notes.append(f"No evidence found for criterion '{criterion}'.")
    obj_fragments = _fragments_for("objective", fragments)
    if obj_fragments:
        metrics = {f.metric_name for f in obj_fragments if f.metric_name}
        if len(metrics) > 3:
            report.conflicting_criteria.append("objective")
            report.notes.append(
                f"Multiple conflicting metrics found: {', '.join(sorted(metrics))}."
            )
    data_fragments = _fragments_for("data", fragments)
    if data_fragments and _check_availability_conflict(data_fragments):
        report.conflicting_criteria.append("data")
        report.notes.append(
            "Conflicting data availability: some sources claim 'public' and others 'proprietary'."
        )
    return report


# ---------------------------------------------------------------------------
# Dossier assembly (verbatim from old dossier_builder.py)
# ---------------------------------------------------------------------------

def _best_evidence_text(fragments: list[EvidenceFragment], limit: int = 3) -> str:
    order = {"high": 0, "medium": 1, "low": 2}
    sorted_frags = sorted(fragments, key=lambda f: order.get(f.confidence, 3))
    parts = []
    for frag in sorted_frags[:limit]:
        ref = frag.source_id or frag.title
        parts.append(f"{ref}: {frag.evidence_text}")
    return " ".join(parts)


def _best_metric(fragments: list[EvidenceFragment]) -> str:
    for frag in fragments:
        if frag.metric_name:
            return frag.metric_name
    return ""


def _best_benchmark(fragments: list[EvidenceFragment]) -> str:
    for frag in fragments:
        if frag.benchmark_name:
            return frag.benchmark_name
    return ""


def _best_dataset(fragments: list[EvidenceFragment]) -> str:
    for frag in fragments:
        if frag.dataset_name:
            return frag.dataset_name
    return ""


def _best_availability(fragments: list[EvidenceFragment]) -> str:
    for frag in fragments:
        if frag.availability:
            return frag.availability
    return ""


def build_dossier_from_fragments(
    cluster: ProblemCluster,
    fragments: list[EvidenceFragment],
    validation: ValidationReport,
) -> EvidenceDossier:
    problem_name = cluster.canonical.canonical_problem
    domain = cluster.canonical.domain
    ss_frags = [f for f in fragments if f.criterion == "search_space"]
    obj_frags = [f for f in fragments if f.criterion == "objective"]
    data_frags = [f for f in fragments if f.criterion == "data"]

    problem_description = ""
    if cluster.candidates:
        problem_description = cluster.candidates[0].problem_description
    if not problem_description and cluster.source_records:
        problem_description = normalize_whitespace(cluster.source_records[0].abstract)
    problem_description = shorten(problem_description or problem_name, 260)

    search_space_evidence = shorten(_best_evidence_text(ss_frags), 300) if ss_frags else ""

    obj_text = _best_evidence_text(obj_frags)
    metric = _best_metric(obj_frags)
    benchmark = _best_benchmark(obj_frags)
    if metric and benchmark:
        obj_summary = f"Metric: {metric}. Benchmark: {benchmark}. {obj_text}"
    elif metric:
        obj_summary = f"Metric: {metric}. {obj_text}"
    else:
        obj_summary = obj_text
    objective_function_evidence = shorten(obj_summary, 300)

    data_text = _best_evidence_text(data_frags)
    dataset = _best_dataset(data_frags)
    avail = _best_availability(data_frags)
    if dataset:
        data_summary = f"Dataset: {dataset} ({avail or 'unknown availability'}). {data_text}"
    elif avail:
        data_summary = f"Availability: {avail}. {data_text}"
    else:
        data_summary = data_text
    data_or_simulator_evidence = shorten(data_summary, 300)

    ai_terms = ["machine learning", "deep learning", "neural", "model", "ai", "baseline"]
    ai_evidence = ""
    for record in cluster.source_records[:5]:
        text = normalize_whitespace(f"{record.title} {record.abstract}")
        sentence = find_first_sentence(text, ai_terms)
        if sentence:
            ai_evidence = shorten(sentence, 260)
            break
    if not ai_evidence:
        ai_evidence = "No explicit AI attempt described in retrieved source excerpts."

    bottleneck = ""
    if cluster.candidates:
        bottleneck = cluster.candidates[0].current_bottleneck
    current_bottlenecks = shorten(bottleneck or "Not specified in retrieved sources.", 240)

    if data_or_simulator_evidence and avail in ("public", ""):
        validation_path = "Use the benchmark/dataset for offline evaluation and compare against existing baselines."
    else:
        validation_path = "Collect or build a usable benchmark or simulator before this problem can be rated as a strong AI candidate."

    missing_evidence = list(validation.missing_criteria)
    for item in validation.conflicting_criteria:
        missing_evidence.append(f"CONFLICTING:{item}")

    all_fragments = ss_frags + obj_frags + data_frags
    seen_ids: set[str] = set()
    references = []
    for frag in all_fragments:
        if frag.source_id in seen_ids:
            continue
        seen_ids.add(frag.source_id)
        references.append({
            "source_id": frag.source_id,
            "title": frag.title,
            "url": frag.url,
            "published_year": frag.published_year,
            "relevance": frag.criterion,
            "confidence": frag.confidence,
        })

    return EvidenceDossier(
        problem_name=problem_name,
        domain=domain,
        problem_description=problem_description,
        search_space_evidence=search_space_evidence,
        objective_function_evidence=objective_function_evidence,
        data_or_simulator_evidence=data_or_simulator_evidence,
        existing_ai_attempts=ai_evidence,
        current_bottlenecks=current_bottlenecks,
        validation_path=validation_path,
        missing_evidence=missing_evidence,
        references=references,
    )


# ---------------------------------------------------------------------------
# JSONL → cluster loader (used by tests via `_load_clusters_from_jsonl`)
# ---------------------------------------------------------------------------

def _dict_to_cluster(data: dict[str, Any]) -> ProblemCluster:
    canonical_data = data.get("canonical", {})
    canonical = CanonicalProblem(
        canonical_problem=canonical_data.get("canonical_problem", ""),
        aliases=canonical_data.get("aliases", []),
        domain=canonical_data.get("domain", ""),
        supporting_source_ids=canonical_data.get("supporting_source_ids", []),
    )
    candidates = [
        CandidateProblem(
            candidate_problem=c.get("candidate_problem", ""),
            domain=c.get("domain", ""),
            problem_description=c.get("problem_description", ""),
            why_it_matters=c.get("why_it_matters", ""),
            current_bottleneck=c.get("current_bottleneck", ""),
            search_space_hint=c.get("search_space_hint", ""),
            objective_hint=c.get("objective_hint", ""),
            data_or_simulator_hint=c.get("data_or_simulator_hint", ""),
            source_ids=c.get("source_ids", []),
        )
        for c in data.get("candidates", [])
    ]
    source_records = [
        SourceRecord(
            source=r.get("source", ""),
            source_id=r.get("source_id", ""),
            title=r.get("title", ""),
            abstract=r.get("abstract", ""),
            url=r.get("url", ""),
            domain=r.get("domain", ""),
            published_year=r.get("published_year"),
            score=float(r.get("score", 0.0)),
        )
        for r in data.get("source_records", [])
    ]
    return ProblemCluster(canonical=canonical, candidates=candidates, source_records=source_records)


def load_clusters_from_jsonl(path: str | Path) -> list[ProblemCluster]:
    """Load ProblemCluster objects from an Agent 1 output JSONL file."""
    clusters: list[ProblemCluster] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            if "problem_clusters" in data:
                for cluster_data in data["problem_clusters"]:
                    clusters.append(_dict_to_cluster(cluster_data))
            else:
                clusters.append(_dict_to_cluster(data))
    return clusters


# ---------------------------------------------------------------------------
# Pipeline entry point (legacy)
# ---------------------------------------------------------------------------

@dataclass
class EvidenceCollectionOptions:
    """Tuneable parameters for legacy Agent 2."""
    env_file: str | None = None
    providers: list[str] | None = None
    max_queries_per_criterion: int = 3
    limit_per_query: int = 5
    output_path: str | None = None


def run_legacy_pipeline(
    clusters: list[ProblemCluster] | None = None,
    input_jsonl: str | None = None,
    options: EvidenceCollectionOptions | None = None,
) -> list[EvidenceDossier]:
    """Run the legacy fragment-based Agent 2 pipeline.

    Used by the AlphaEvolve regression test which passes in-memory
    ``ProblemCluster`` objects with ``source_records`` pre-loaded.
    """
    opts = options or EvidenceCollectionOptions()
    settings = ApiSettings.from_env(env_file=opts.env_file)
    retriever = build_retriever(settings, providers=opts.providers)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{timestamp}-{uuid.uuid4().hex[:8]}"
    run_dir = Path("runs") / "agent2" / run_id

    if clusters is None:
        if input_jsonl is None:
            raise ValueError("Either 'clusters' or 'input_jsonl' must be provided.")
        clusters = load_clusters_from_jsonl(input_jsonl)

    dossiers: list[EvidenceDossier] = []

    for cluster in clusters:
        if not cluster.candidates:
            continue
        representative = cluster.candidates[0]
        query_set = expand_queries(
            representative, max_per_criterion=opts.max_queries_per_criterion
        )

        tagged_records = []
        for criterion, query in query_set.all_queries():
            tagged_records.extend(
                retrieve_for_criterion(
                    retriever, [query], criterion,
                    limit_per_query=opts.limit_per_query,
                )
            )

        for record in cluster.source_records:
            for criterion in ("search_space", "objective", "data"):
                tagged_records.append(
                    TaggedRecord(record=record, criterion=criterion, query="pre-loaded")
                )

        fragments = extract_evidence_fragments(tagged_records)
        llm_fragments = llm_extract_evidence_fragments(cluster, settings)
        fragments = fragments + llm_fragments

        validation = validate_evidence(cluster.canonical.canonical_problem, fragments)
        dossier = build_dossier_from_fragments(cluster, fragments, validation)
        dossiers.append(dossier)

    out_path = Path(opts.output_path) if opts.output_path else run_dir / "dossiers.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_path, [dataclass_to_dict(d) for d in dossiers])

    return dossiers
