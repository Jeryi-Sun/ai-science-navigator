"""Retrieve and validate time-safe, pre-solution evidence for Dataset A."""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import re
import time
from difflib import SequenceMatcher
from datetime import timedelta
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlencode

from ..agent1.retrievers import _reconstruct_openalex_abstract
from ..shared.http_utils import http_get
from ..shared.settings import ApiSettings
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
from .r5_llm import preflight_exact_model, strict_chat_json
from .r5_schema import normalize_doi, normalize_space, normalize_text, parse_iso_date


EVIDENCE_PROMPT_VERSION = "r5-pre-solution-evidence-v7"
EVIDENCE_MERGE_VERSION = "r5-pre-solution-evidence-merge-v1"
SOURCE_POOL_VERSION = "r5-pre-solution-source-pool-v1"
SOURCE_POOL_SUBSET_VERSION = "r5-pre-solution-source-pool-success-subset-v1"
SOURCE_POOL_CHECKPOINT_VERSION = "r5-pre-solution-source-pool-checkpoint-v1"
SOURCE_POOL_MERGE_VERSION = "r5-pre-solution-source-pool-backend-merge-v1"
EXTERNAL_PACKET_VERSION = "r5-pre-solution-external-packets-v1"
EXTERNAL_IMPORT_VERSION = "r5-pre-solution-external-import-v2"
CRITERIA = {"search_space", "objective", "data_or_simulator", "incumbent_bottleneck", "limitations"}
REQUIRED_CRITERIA = CRITERIA - {"limitations"}
MAX_EVIDENCE_SPAN_WORDS = 60
_SEARCH_STOPWORDS = {
    "a", "an", "and", "are", "as", "be", "been", "by", "can", "could", "for",
    "from", "how", "in", "into", "is", "it", "of", "on", "or", "that", "the",
    "their", "this", "to", "using", "with", "accurately", "comprehensively",
    "approach", "artificial", "ai", "deep", "learning", "machine", "method", "model",
    "models", "optimization", "predict", "predicted", "prediction", "training",
}
SYSTEM_PROMPT = """You reconstruct what was knowable before a target scientific result existed.
Use only the indexed pre-cutoff abstracts supplied by the caller. Select verbatim evidence spans of
at most 60 words; never use outside knowledge. Return JSON only."""
_QUESTION_METHOD_CUE_PATTERNS = {
    "active_learning": re.compile(r"\bactive[\s-]+learning\b", re.IGNORECASE),
    "ai": re.compile(r"\b(?:artificial intelligence|AI)\b", re.IGNORECASE),
    "agent_or_copilot": re.compile(
        r"\b(?:agentic|autonomous(?:\s+AI)?\s+(?:agent|system)|co[\s-]?pilot)\b",
        re.IGNORECASE,
    ),
    "automation": re.compile(
        r"\bautomat(?:e|es|ed|ing|ion|ized|ised)\b", re.IGNORECASE
    ),
    "bayesian_search": re.compile(
        r"\b(?:bayesian (?:optimization|experimental design)|expected improvement)\b",
        re.IGNORECASE,
    ),
    "deep_or_machine_learning": re.compile(
        r"\b(?:deep learning|machine[\s-]+learn(?:ing|ed))\b", re.IGNORECASE
    ),
    "distributed_learning": re.compile(
        r"\b(?:distributed training|federated learning|parameter aggregation)\b",
        re.IGNORECASE,
    ),
    "foundation_or_language_model": re.compile(
        r"\b(?:foundation model|large language model|LLMs?)\b", re.IGNORECASE
    ),
    "generative_architecture": re.compile(
        r"\b(?:autoencoder|diffusion model|generative model|"
        r"retrieval[\s-]+augmented generation|RAG)\b",
        re.IGNORECASE,
    ),
    "learning_paradigm": re.compile(
        r"\b(?:contrastive learning|reinforcement learning|transfer learning)\b",
        re.IGNORECASE,
    ),
    "named_classical_model": re.compile(
        r"\b(?:gaussian process(?:es)?|random forest|support vector machine)\b",
        re.IGNORECASE,
    ),
    "neural_architecture": re.compile(
        r"\b(?:convolutional neural network|graph neural network|"
        r"neural network(?: quantum state)?|physics[\s-]+informed neural network|"
        r"recurrent neural network|sequence[\s-]+to[\s-]+sequence|"
        r"transformer(?:[\s-]+based)?)\b",
        re.IGNORECASE,
    ),
}
_HIDDEN_TARGET_LEAKAGE_ERRORS = {
    "target_method_phrase_leakage",
    "target_numeric_result_leakage",
}


def _word_ngrams(text: str, n: int = 4) -> set[tuple[str, ...]]:
    words = normalize_text(text).split()
    return {tuple(words[index:index + n]) for index in range(max(0, len(words) - n + 1))}


def _numeric_tokens(text: str) -> set[str]:
    return set(re.findall(r"(?<!\w)\d+(?:\.\d+)?%?(?!\w)", normalize_space(text)))


def _question_method_cues(text: str) -> list[str]:
    return sorted(
        label
        for label, pattern in _QUESTION_METHOD_CUE_PATTERNS.items()
        if pattern.search(normalize_space(text))
    )


def validate_pre_solution_synthesis(
    value: dict[str, Any],
    *,
    source_count: int,
    unit_counts: list[int] | None = None,
) -> dict[str, Any]:
    question = normalize_space(value.get("research_question"))
    evidence = value.get("evidence")
    if not question or not isinstance(evidence, list) or not evidence:
        raise R5DataError("pre-solution synthesis is missing question or evidence")
    method_cues = _question_method_cues(question)
    if method_cues:
        raise R5DataError(
            "pre-solution research question contains solution-method cues: "
            + ", ".join(method_cues)
        )
    clean: list[dict[str, Any]] = []
    criteria: set[str] = set()
    for row in evidence:
        if not isinstance(row, dict):
            raise R5DataError("pre-solution evidence selection is not an object")
        source_index = row.get("source_index")
        unit_index = row.get("unit_index")
        criterion = normalize_space(row.get("criterion"))
        if type(source_index) is not int or not 1 <= source_index <= source_count:
            raise R5DataError(f"invalid pre-solution source_index: {source_index!r}")
        if type(unit_index) is not int or unit_index <= 0:
            raise R5DataError(f"invalid pre-solution unit_index: {unit_index!r}")
        if unit_counts is not None and unit_index > unit_counts[source_index - 1]:
            raise R5DataError(
                f"pre-solution unit_index {unit_index} exceeds source {source_index}"
            )
        if criterion not in CRITERIA:
            raise R5DataError(f"invalid pre-solution criterion: {criterion!r}")
        criteria.add(criterion)
        clean.append({
            "source_index": source_index,
            "unit_index": unit_index,
            "criterion": criterion,
        })
    if not REQUIRED_CRITERIA.issubset(criteria):
        raise R5DataError("pre-solution synthesis does not cover every required criterion")
    return {"research_question": question, "evidence": clean}


def pre_solution_synthesis_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "research_question": {"type": "string", "minLength": 1},
            "evidence": {
                "type": "array",
                "minItems": len(REQUIRED_CRITERIA),
                "items": {
                    "type": "object",
                    "properties": {
                        "source_index": {"type": "integer", "minimum": 1},
                        "unit_index": {"type": "integer", "minimum": 1},
                        "criterion": {
                            "type": "string",
                            "enum": sorted(CRITERIA),
                        },
                    },
                    "required": ["source_index", "unit_index", "criterion"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["research_question", "evidence"],
        "additionalProperties": False,
    }


def _external_packet_sha256(packet: dict[str, Any]) -> str:
    payload = {key: value for key, value in packet.items() if key != "packet_sha256"}
    canonical = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def validate_pre_solution_packet(
    candidate: dict[str, Any], packet: dict[str, Any]
) -> tuple[dict[str, Any] | None, list[str]]:
    errors: list[str] = []
    target_date = parse_iso_date(candidate.get("target_first_public_date"), field="target_first_public_date")
    cutoff = target_date - timedelta(days=90)
    sources = packet.get("sources") or []
    if not isinstance(sources, list) or not sources:
        return None, ["missing_pre_solution_sources"]
    target_ids = {
        normalize_space(candidate.get("paper_id")).upper(),
        normalize_doi(candidate.get("doi")),
        normalize_text(candidate.get("title")),
    }
    target_ids.discard("")
    clean_sources: list[dict[str, Any]] = []
    criteria: set[str] = set()
    for index, source in enumerate(sources, start=1):
        if not isinstance(source, dict):
            errors.append(f"source_{index}_not_object")
            continue
        try:
            source_date = parse_iso_date(source.get("publication_date"), field="source publication_date")
        except R5DataError:
            errors.append(f"source_{index}_invalid_date")
            continue
        if source_date > cutoff:
            errors.append(f"source_{index}_after_evidence_cutoff")
        source_ids = {
            normalize_space(source.get("paper_id")).upper(),
            normalize_doi(source.get("doi")),
            normalize_text(source.get("title")),
        }
        source_ids.discard("")
        if target_ids & source_ids:
            errors.append(f"source_{index}_matches_target_work")
        criterion = normalize_space(source.get("criterion"))
        if criterion not in CRITERIA:
            errors.append(f"source_{index}_invalid_criterion")
        else:
            criteria.add(criterion)
        span = normalize_space(source.get("evidence_span"))
        if not span:
            errors.append(f"source_{index}_missing_evidence_span")
        clean_sources.append({**source, "publication_date": source_date.isoformat(), "evidence_span": span})

    question = normalize_space(packet.get("research_question"))
    if not question:
        errors.append("missing_rewritten_research_question")
    if _question_method_cues(question):
        errors.append("method_specific_question_cues")
    target_ngrams = _word_ngrams(f"{candidate.get('title', '')} {candidate.get('research_question_seed', '')}")
    question_ngrams = _word_ngrams(question)
    overlap = len(target_ngrams & question_ngrams) / max(1, len(question_ngrams))
    outcome = candidate.get("outcome_packet") or {}
    target_method_text = " ".join(
        normalize_space(outcome.get(field))
        for field in ("method_summary_seed", "methods_excerpt", "results_excerpt")
    )
    packet_text = " ".join(
        [question] + [normalize_space(source.get("evidence_span")) for source in clean_sources]
    )
    leaked_phrases = _word_ngrams(target_method_text, n=8) & _word_ngrams(packet_text, n=8)
    if leaked_phrases:
        errors.append("target_method_phrase_leakage")
    target_numbers = _numeric_tokens(normalize_space(outcome.get("results_excerpt")))
    packet_numbers = _numeric_tokens(packet_text)
    suspicious_numbers = {
        value for value in target_numbers & packet_numbers
        if not (len(value) == 4 and value.isdigit() and 1900 <= int(value) <= 2100)
    }
    numeric_context_overlap = (
        _word_ngrams(normalize_space(outcome.get("results_excerpt")), n=5)
        & _word_ngrams(packet_text, n=5)
    )
    if suspicious_numbers and numeric_context_overlap:
        errors.append("target_numeric_result_leakage")
    if not REQUIRED_CRITERIA.issubset(criteria):
        errors.append("incomplete_evidence_criteria")
    if errors:
        return None, errors

    by_criterion: dict[str, list[str]] = {name: [] for name in CRITERIA}
    for source in clean_sources:
        by_criterion[source["criterion"]].append(source["evidence_span"])
    validated = {
        "item_id": candidate["item_id"],
        "research_question": question,
        "search_space_evidence": " ".join(by_criterion["search_space"]),
        "objective_function_evidence": " ".join(by_criterion["objective"]),
        "data_or_simulator_evidence": " ".join(by_criterion["data_or_simulator"]),
        "incumbent_bottleneck_evidence": " ".join(by_criterion["incumbent_bottleneck"]),
        "evidence_provenance_and_limitations": " ".join(by_criterion["limitations"]),
        "evidence_cutoff": cutoff.isoformat(),
        "sources": clean_sources,
        "question_target_ngram_overlap": overlap,
    }
    return validated, []


def _target_cutoff(candidate: dict[str, Any]) -> str:
    target_date = parse_iso_date(
        candidate.get("target_first_public_date"), field="target_first_public_date"
    )
    return (target_date - timedelta(days=90)).isoformat()


def _retrieval_queries(question: str) -> list[str]:
    full = normalize_space(re.sub(r"[?*]+", " ", question))
    keywords = [
        token.lstrip("µμ") for token in normalize_text(full).split()
        if token not in _SEARCH_STOPWORDS and len(token) >= 3
    ]
    if not keywords:
        return []
    window_size = min(10, len(keywords))
    maximum_start = len(keywords) - window_size
    starts = {
        round(maximum_start * fraction / 3)
        for fraction in range(4)
    }
    return list(dict.fromkeys(
        " ".join(keywords[start : start + window_size])
        for start in sorted(starts)
    ))


def _semantic_scholar_retrieval_queries(question: str) -> list[str]:
    """Use short phrase windows because S2 bulk search is conjunctive."""
    full = normalize_space(re.sub(r"[?*]+", " ", question))
    keywords = [
        token.lstrip("µμ") for token in normalize_text(full).split()
        if token not in _SEARCH_STOPWORDS and len(token) >= 3
    ]
    if not keywords:
        return []
    window_size = min(4, len(keywords))
    maximum_start = len(keywords) - window_size
    starts = {
        round(maximum_start * fraction / 3)
        for fraction in range(4)
    }
    return list(dict.fromkeys(
        " ".join(keywords[start : start + window_size])
        for start in sorted(starts)
    ))


def retrieve_openalex_pre_solution_sources(
    candidate: dict[str, Any],
    settings: ApiSettings,
    *,
    limit: int = 24,
    get_fn: Callable[..., bytes] = http_get,
) -> list[dict[str, Any]]:
    """Search only before the item-specific cutoff and remove target versions."""
    question = normalize_space(candidate.get("research_question_seed"))
    if not question:
        raise R5DataError("retrospective candidate has no research_question_seed")
    search_queries = _retrieval_queries(question)
    if not search_queries:
        raise R5DataError("retrospective search query is empty after wildcard sanitization")
    cutoff = _target_cutoff(candidate)
    result_rows: list[tuple[int, int, dict[str, Any]]] = []
    failure_types: list[str] = []
    failure_statuses: list[int | None] = []
    for query_index, search_query in enumerate(search_queries):
        params = {
            "search": search_query,
            "filter": f"has_abstract:true,to_publication_date:{cutoff}",
            "per-page": str(min(100, max(limit * 3, 30))),
        }
        if settings.openalex_email:
            params["mailto"] = settings.openalex_email
        if settings.openalex_api_key:
            params["api_key"] = settings.openalex_api_key
        endpoint = settings.openalex_endpoint.rstrip("/") + "/works?" + urlencode(params)
        payload: Any = None
        for attempt in range(max(5, settings.retries + 1)):
            try:
                payload = json.loads(
                    get_fn(
                        endpoint,
                        headers={"User-Agent": settings.user_agent},
                        timeout=min(float(settings.timeout_seconds), 30.0),
                        retries=0,
                    )
                )
                break
            except Exception as exc:
                failure_types.append(type(exc).__name__)
                response = getattr(exc, "response", None)
                status = getattr(response, "status_code", None) or getattr(exc, "code", None)
                failure_statuses.append(int(status) if isinstance(status, int) else None)
                is_rate_limit = status == 429 or "429" in str(exc)
                if not is_rate_limit:
                    break
                retry_after = 0.0
                headers = getattr(response, "headers", {}) or {}
                try:
                    retry_after = float(headers.get("Retry-After") or 0.0)
                except (TypeError, ValueError):
                    retry_after = 0.0
                time.sleep(
                    max(min(300.0, retry_after), min(60.0, 5.0 * (2**attempt)))
                )
        rows = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(rows, list):
            if query_index + 1 < len(search_queries):
                continue
            raise R5DataError(
                "OpenAlex pre-solution retrieval failed after polite-pool retries; "
                f"failure_types={failure_types}; status_codes={failure_statuses}"
            )
        result_rows.extend(
            (rank, query_index, row)
            for rank, row in enumerate(rows)
            if isinstance(row, dict)
        )
        if query_index + 1 < len(search_queries):
            time.sleep(0.25)
    if not result_rows:
        raise R5DataError(
            "OpenAlex pre-solution retrieval returned no rows after polite-pool retries; "
            f"failure_types={failure_types}; status_codes={failure_statuses}"
        )
    target_paper_id = normalize_space(candidate.get("paper_id")).upper()
    target_doi = normalize_doi(candidate.get("doi"))
    target_title = set(normalize_text(candidate.get("title")).split())
    clean: list[dict[str, Any]] = []
    seen: set[str] = set()
    for query_rank, query_index, row in sorted(result_rows):
        if row.get("is_retracted") is True:
            continue
        paper_id = normalize_space(row.get("id")).rstrip("/").rsplit("/", 1)[-1].upper()
        doi = normalize_doi(row.get("doi"))
        title = normalize_space(row.get("display_name"))
        if not title:
            continue
        title_words = set(normalize_text(title).split())
        title_similarity = len(target_title & title_words) / max(1, len(target_title | title_words))
        if (paper_id and paper_id == target_paper_id) or (doi and doi == target_doi) or title_similarity >= 0.9:
            continue
        abstract = _reconstruct_openalex_abstract(row.get("abstract_inverted_index"))
        publication_date = normalize_space(row.get("publication_date"))
        if not abstract or not publication_date:
            continue
        identity = doi or paper_id or normalize_text(title)
        if not identity or identity in seen:
            continue
        seen.add(identity)
        primary_location = row.get("primary_location") or {}
        source_record = (
            primary_location.get("source")
            if isinstance(primary_location, dict)
            else {}
        ) or {}
        clean.append({
            "paper_id": paper_id,
            "doi": doi,
            "title": title,
            "publication_date": publication_date,
            "abstract": abstract,
            "openalex_url": normalize_space(row.get("id")),
            "work_type": normalize_space(row.get("type")),
            "venue": normalize_space(source_record.get("display_name")),
            "cited_by_count": int(row.get("cited_by_count") or 0),
            "is_retracted": False,
            "retrieval_query": search_queries[query_index],
            "retrieval_rank": query_rank + 1,
            "source_provider": "openalex",
        })
        if len(clean) >= limit:
            break
    if len(clean) < 2:
        raise R5DataError(f"only {len(clean)} eligible pre-solution OpenAlex sources found")
    return clean


def retrieve_semantic_scholar_pre_solution_sources(
    candidate: dict[str, Any],
    settings: ApiSettings,
    *,
    limit: int = 24,
    get_fn: Callable[..., bytes] = http_get,
    request_interval_seconds: float = 2.2,
) -> list[dict[str, Any]]:
    """Retrieve exact-date, pre-cutoff literature when OpenAlex is unavailable."""
    question = normalize_space(candidate.get("research_question_seed"))
    if not question:
        raise R5DataError("retrospective candidate has no research_question_seed")
    search_queries = _semantic_scholar_retrieval_queries(question)
    if not search_queries:
        raise R5DataError("retrospective search query is empty after wildcard sanitization")
    cutoff = _target_cutoff(candidate)
    fields = (
        "paperId,title,abstract,url,publicationDate,year,venue,citationCount,"
        "externalIds,publicationTypes"
    )
    headers = {"User-Agent": settings.user_agent}
    if settings.semantic_scholar_api_key:
        headers["x-api-key"] = settings.semantic_scholar_api_key
    endpoint_base = settings.semantic_scholar_endpoint.rstrip("/")
    using_bulk = not bool(settings.semantic_scholar_api_key)
    if using_bulk and endpoint_base.endswith("/paper/search"):
        endpoint_base += "/bulk"
    result_rows: list[tuple[int, int, dict[str, Any]]] = []
    failures: list[str] = []
    for query_index, search_query in enumerate(search_queries):
        params = {
            "query": search_query,
            "fields": fields,
            "publicationDateOrYear": f":{cutoff}",
        }
        if using_bulk:
            params["sort"] = "citationCount:desc"
        else:
            params["limit"] = str(min(100, max(limit * 3, 30)))
        endpoint = endpoint_base + "?" + urlencode(params)
        payload: Any = None
        for attempt in range(max(4, settings.retries + 1)):
            try:
                payload = json.loads(get_fn(
                    endpoint,
                    headers=headers,
                    timeout=min(float(settings.timeout_seconds), 30.0),
                    retries=0,
                ))
                break
            except Exception as exc:
                response = getattr(exc, "response", None)
                status = getattr(response, "status_code", None) or getattr(exc, "code", None)
                failures.append(f"{type(exc).__name__}:{status}")
                if status != 429 and "429" not in str(exc):
                    break
                retry_after = 0.0
                try:
                    retry_after = float((getattr(response, "headers", {}) or {}).get(
                        "Retry-After"
                    ) or 0.0)
                except (TypeError, ValueError):
                    retry_after = 0.0
                time.sleep(max(retry_after, min(30.0, 2.0 * (2 ** attempt))))
        rows = payload.get("data") if isinstance(payload, dict) else None
        if isinstance(rows, list):
            result_rows.extend(
                (rank, query_index, row)
                for rank, row in enumerate(rows)
                if isinstance(row, dict)
            )
        if query_index + 1 < len(search_queries) and request_interval_seconds:
            time.sleep(request_interval_seconds)
    if not result_rows:
        raise R5DataError(
            "Semantic Scholar pre-solution retrieval returned no rows; "
            f"failures={failures}"
        )

    target_doi = normalize_doi(candidate.get("doi"))
    target_title = set(normalize_text(candidate.get("title")).split())
    clean: list[dict[str, Any]] = []
    seen: set[str] = set()
    for query_rank, query_index, row in sorted(result_rows):
        external_ids = row.get("externalIds") or {}
        doi = normalize_doi(
            external_ids.get("DOI") if isinstance(external_ids, dict) else ""
        )
        paper_id = normalize_space(row.get("paperId")).upper()
        title = normalize_space(row.get("title"))
        abstract = normalize_space(row.get("abstract"))
        publication_date = normalize_space(row.get("publicationDate"))
        if not title or not abstract or not publication_date:
            continue
        try:
            if parse_iso_date(publication_date, field="publicationDate").isoformat() > cutoff:
                continue
        except R5DataError:
            continue
        title_words = set(normalize_text(title).split())
        title_similarity = len(target_title & title_words) / max(
            1, len(target_title | title_words)
        )
        if (doi and doi == target_doi) or title_similarity >= 0.9:
            continue
        identity = doi or paper_id or normalize_text(title)
        if not identity or identity in seen:
            continue
        seen.add(identity)
        publication_types = row.get("publicationTypes") or []
        clean.append({
            "paper_id": paper_id,
            "doi": doi,
            "title": title,
            "publication_date": publication_date,
            "abstract": abstract,
            "openalex_url": normalize_space(row.get("url")),
            "work_type": (
                normalize_space(publication_types[0])
                if isinstance(publication_types, list) and publication_types
                else ""
            ),
            "venue": normalize_space(row.get("venue")),
            "cited_by_count": int(row.get("citationCount") or 0),
            "is_retracted": False,
            "retrieval_query": search_queries[query_index],
            "retrieval_rank": query_rank + 1,
            "source_provider": "semantic_scholar",
            "semantic_scholar_endpoint_mode": "bulk" if using_bulk else "search",
        })
        if len(clean) >= limit:
            break
    if len(clean) < 2:
        raise R5DataError(
            f"only {len(clean)} eligible pre-solution Semantic Scholar sources found"
        )
    return clean


def retrieve_pre_solution_source_pools(
    *,
    candidates_path: Path,
    output_dir: Path,
    settings: ApiSettings,
    question_packets_path: Path | None = None,
    source_limit: int = 24,
    limit: int | None = None,
    selection_role: str | None = None,
    require_ai_core_verified: bool = True,
    concurrency: int = 1,
    retriever: Callable[..., list[dict[str, Any]]] = retrieve_openalex_pre_solution_sources,
    retrieval_backend: str = "openalex_polite_pool",
) -> dict[str, Any]:
    """Retrieve and freeze source pools without invoking a synthesis model."""
    candidates = [
        row
        for row in read_jsonl(candidates_path)
        if (
            not require_ai_core_verified
            or row.get("ai_core_review_status") == "verified"
        )
        and (row.get("outcome_packet") or {}).get("raw_available") is True
        and (
            selection_role is None
            or normalize_space(row.get("selection_role")) == selection_role
        )
    ]
    if limit is not None:
        if limit <= 0:
            raise R5DataError("limit must be positive")
        candidates = candidates[:limit]
    if source_limit < 2:
        raise R5DataError("pre-solution source_limit must be at least 2")
    if concurrency <= 0:
        raise R5DataError("pre-solution source-pool concurrency must be positive")
    if not candidates:
        raise R5DataError("no retrospective candidates pass AI-core and raw-outcome gates")
    question_packets: dict[str, dict[str, Any]] = {}
    if question_packets_path is not None:
        question_packets = {
            normalize_space(row.get("item_id")): row
            for row in read_jsonl(question_packets_path)
            if normalize_space(row.get("item_id"))
        }
        missing_questions = sorted(
            normalize_space(row.get("item_id"))
            for row in candidates
            if normalize_space(row.get("item_id")) not in question_packets
            or not normalize_space(
                question_packets[normalize_space(row.get("item_id"))].get(
                    "research_question"
                )
            )
        )
        if missing_questions:
            raise R5DataError(
                "validated pre-solution question coverage is incomplete: "
                f"{missing_questions[:5]}"
            )
        candidates = [
            {
                **candidate,
                "research_question_seed": normalize_space(
                    question_packets[normalize_space(candidate.get("item_id"))].get(
                        "research_question"
                    )
                ),
            }
            for candidate in candidates
        ]
    item_ids = [normalize_space(row.get("item_id")) for row in candidates]
    if any(not item_id for item_id in item_ids) or len(set(item_ids)) != len(item_ids):
        raise R5DataError("pre-solution source-pool candidates have invalid item IDs")

    output_dir.mkdir(parents=True, exist_ok=True)
    pools_path = output_dir / "source_pools.jsonl"
    errors_path = output_dir / "errors.jsonl"
    existing = read_jsonl(pools_path) if pools_path.exists() else []
    pools = {
        normalize_space(row.get("item_id")): row
        for row in existing
        if normalize_space(row.get("item_id"))
    }
    if len(pools) != len(existing) or not set(pools).issubset(item_ids):
        raise R5DataError("pre-solution source-pool resume file has invalid item IDs")
    errors: list[dict[str, Any]] = []
    pending = [
        candidate
        for candidate in candidates
        if normalize_space(candidate.get("item_id")) not in pools
    ]

    def retrieve(candidate: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
        item_id = normalize_space(candidate.get("item_id"))
        return item_id, retriever(candidate, settings, limit=source_limit)

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = {executor.submit(retrieve, candidate): candidate for candidate in pending}
        for future in concurrent.futures.as_completed(futures):
            candidate = futures[future]
            item_id = normalize_space(candidate.get("item_id"))
            try:
                _, sources = future.result()
                pools[item_id] = {
                    "item_id": item_id,
                    "retrieval_cutoff": _target_cutoff(candidate),
                    "retrieved_at": now_iso(),
                    "retrieval_backend": retrieval_backend,
                    "source_count": len(sources),
                    "sources": sources,
                }
                write_jsonl(pools_path, [pools[key] for key in sorted(pools)])
            except Exception as exc:
                errors.append({
                    "item_id": item_id,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                })
    write_jsonl(pools_path, [pools[key] for key in sorted(pools)])
    write_jsonl(errors_path, errors)
    manifest_artifacts = {
        "candidates": candidates_path,
        "source_pools": pools_path,
        "errors": errors_path,
    }
    if question_packets_path is not None:
        manifest_artifacts["question_packets"] = question_packets_path
    manifest = artifact_manifest(
        manifest_artifacts,
        version=SOURCE_POOL_VERSION,
        eligible_candidate_count=len(candidates),
        source_limit=source_limit,
        completed_count=len(pools),
        error_count=len(errors),
        retrieval_backend=retrieval_backend,
        item_specific_cutoff_days=90,
        selection_role=selection_role,
        ai_core_gate_applied=require_ai_core_verified,
        retrieval_question_source=(
            "validated_pre_solution_evidence"
            if question_packets_path is not None
            else "candidate_research_question_seed"
        ),
        concurrency=concurrency,
    )
    write_json(output_dir / "manifest.json", manifest)
    if errors:
        raise R5DataError(
            f"pre-solution source retrieval produced {len(errors)} explicit errors; rerun to resume"
        )
    return manifest


def merge_pre_solution_source_pool_backends(
    *,
    candidates_path: Path,
    source_pool_paths: list[Path],
    source_pool_manifest_paths: list[Path],
    output_dir: Path,
) -> dict[str, Any]:
    """Merge disjoint, hash-bound retrieval backends into one complete pool."""
    if (
        len(source_pool_paths) < 2
        or len(source_pool_paths) != len(source_pool_manifest_paths)
    ):
        raise R5DataError("source-pool backend merge requires matching inputs from >=2 backends")
    candidate_rows = read_jsonl(candidates_path)
    candidates = {
        normalize_space(row.get("item_id")): row
        for row in candidate_rows
        if normalize_space(row.get("item_id"))
    }
    if not candidates or len(candidates) != len(candidate_rows):
        raise R5DataError("source-pool backend merge candidates are invalid")

    merged: dict[str, dict[str, Any]] = {}
    backends: list[str] = []
    for pool_path, manifest_path in zip(
        source_pool_paths, source_pool_manifest_paths
    ):
        rows = read_jsonl(pool_path)
        manifest = read_json(manifest_path)
        backend = normalize_space(
            manifest.get("retrieval_backend") if isinstance(manifest, dict) else ""
        )
        if (
            not rows
            or not isinstance(manifest, dict)
            or int(manifest.get("error_count", -1)) != 0
            or not backend
            or (manifest.get("artifacts") or {}).get("source_pools", {}).get("sha256")
            != sha256_file(pool_path)
        ):
            raise R5DataError(f"invalid hash-bound source-pool parent: {manifest_path}")
        backends.append(backend)
        for row in rows:
            item_id = normalize_space(row.get("item_id"))
            sources = row.get("sources")
            if (
                not item_id
                or item_id not in candidates
                or item_id in merged
                or not isinstance(sources, list)
                or len(sources) < 2
                or normalize_space(row.get("retrieval_cutoff"))
                != _target_cutoff(candidates[item_id])
            ):
                raise R5DataError(f"invalid or overlapping merged source pool: {item_id!r}")
            merged[item_id] = {
                **row,
                "retrieval_backend": (
                    normalize_space(row.get("retrieval_backend")) or backend
                ),
            }
    if set(merged) != set(candidates):
        raise R5DataError(
            "source-pool backend merge does not exactly cover the candidate set"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    pools_path = write_jsonl(
        output_dir / "source_pools.jsonl",
        [merged[item_id] for item_id in sorted(merged)],
    )
    errors_path = write_jsonl(output_dir / "errors.jsonl", [])
    manifest = artifact_manifest(
        {
            "candidates": candidates_path,
            "source_pools": pools_path,
            "errors": errors_path,
            **{
                f"parent_source_pools_{index:02d}": path
                for index, path in enumerate(source_pool_paths, start=1)
            },
            **{
                f"parent_manifest_{index:02d}": path
                for index, path in enumerate(source_pool_manifest_paths, start=1)
            },
        },
        version=SOURCE_POOL_MERGE_VERSION,
        eligible_candidate_count=len(candidates),
        completed_count=len(merged),
        error_count=0,
        retrieval_backend="mixed_hash_bound_backends",
        retrieval_backends=backends,
        item_specific_cutoff_days=90,
        retrieval_question_source="validated_pre_solution_evidence",
        exact_coverage=True,
        effect_statistics_used=False,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def freeze_interrupted_source_pool_checkpoint(
    *,
    candidates_path: Path,
    question_packets_path: Path,
    source_pools_path: Path,
    output_dir: Path,
    interruption_reason: str,
    minimum_successful: int = 60,
) -> dict[str, Any]:
    """Freeze completed source pools after an externally evidenced interruption."""
    candidates = {
        normalize_space(row.get("item_id")): row
        for row in read_jsonl(candidates_path)
        if normalize_space(row.get("item_id"))
    }
    questions = {
        normalize_space(row.get("item_id")): row
        for row in read_jsonl(question_packets_path)
        if normalize_space(row.get("item_id"))
    }
    pools = {
        normalize_space(row.get("item_id")): row
        for row in read_jsonl(source_pools_path)
        if normalize_space(row.get("item_id"))
    }
    reason = normalize_space(interruption_reason)
    if (
        not candidates
        or len(candidates) != len(read_jsonl(candidates_path))
        or not set(candidates).issubset(questions)
        or not pools
        or len(pools) != len(read_jsonl(source_pools_path))
        or not set(pools).issubset(candidates)
        or len(pools) < minimum_successful
        or not reason
    ):
        raise R5DataError("interrupted source-pool checkpoint inputs are invalid")
    for item_id, pool in pools.items():
        sources = pool.get("sources")
        if not isinstance(sources, list) or len(sources) < 2:
            raise R5DataError(f"{item_id}: checkpoint source pool is unusable")

    missing_ids = sorted(set(candidates) - set(pools))
    eligible_rows = [candidates[item_id] for item_id in sorted(pools)]
    pool_rows = [pools[item_id] for item_id in sorted(pools)]
    exclusions = [
        {
            "item_id": item_id,
            "exclusion_reason": "retrieval_interrupted_before_item_completion",
            "interruption_reason": reason,
        }
        for item_id in missing_ids
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    eligible_path = write_jsonl(output_dir / "eligible_candidates.jsonl", eligible_rows)
    pools_path = write_jsonl(output_dir / "source_pools.jsonl", pool_rows)
    exclusions_path = write_jsonl(output_dir / "retrieval_exclusions.jsonl", exclusions)
    manifest = artifact_manifest(
        {
            "candidates": candidates_path,
            "question_packets": question_packets_path,
            "checkpoint_source_pools": source_pools_path,
            "eligible_candidates": eligible_path,
            "source_pools": pools_path,
            "retrieval_exclusions": exclusions_path,
        },
        version=SOURCE_POOL_CHECKPOINT_VERSION,
        eligible_candidate_count=len(candidates),
        completed_count=len(pools),
        retrieval_exclusion_count=len(exclusions),
        error_count=0,
        retrieval_backend="openalex_polite_pool_prompt_safe_multquery",
        retrieval_question_source="validated_pre_solution_evidence",
        interruption_reason=reason,
        checkpoint_freeze=True,
        effect_statistics_used=False,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def freeze_successful_source_pool_subset(
    *,
    candidates_path: Path,
    source_pools_path: Path,
    errors_path: Path,
    source_pool_manifest_path: Path,
    output_dir: Path,
    minimum_successful: int = 60,
    selection_role: str | None = None,
) -> dict[str, Any]:
    """Freeze the hash-bound subset with usable source retrieval.

    Retrieval failures remain explicit exclusions. They cannot silently enter evidence
    synthesis, but one permanently unavailable item also cannot force endless retries
    for every otherwise valid candidate.
    """
    candidate_rows = read_jsonl(candidates_path)
    candidates = {
        normalize_space(row.get("item_id")): row
        for row in candidate_rows
        if normalize_space(row.get("item_id"))
    }
    pool_rows = read_jsonl(source_pools_path)
    pools = {
        normalize_space(row.get("item_id")): row
        for row in pool_rows
        if normalize_space(row.get("item_id"))
    }
    error_rows = read_jsonl(errors_path)
    errors = {
        normalize_space(row.get("item_id")): row
        for row in error_rows
        if normalize_space(row.get("item_id"))
    }
    parent = read_json(source_pool_manifest_path)
    if (
        len(candidates) != len(candidate_rows)
        or len(pools) != len(pool_rows)
        or len(errors) != len(error_rows)
        or not candidates
        or set(pools) & set(errors)
        or set(candidates) != set(pools) | set(errors)
        or not isinstance(parent, dict)
        or int(parent.get("eligible_candidate_count", -1)) != len(candidates)
        or int(parent.get("completed_count", -1)) != len(pools)
        or int(parent.get("error_count", -1)) != len(errors)
        or parent.get("selection_role") != selection_role
        or (parent.get("artifacts") or {}).get("candidates", {}).get("sha256")
        != sha256_file(candidates_path)
        or (parent.get("artifacts") or {}).get("source_pools", {}).get("sha256")
        != sha256_file(source_pools_path)
        or (parent.get("artifacts") or {}).get("errors", {}).get("sha256")
        != sha256_file(errors_path)
    ):
        raise R5DataError("source-pool success subset inputs are incomplete or not hash-bound")
    if minimum_successful <= 0 or len(pools) < minimum_successful:
        raise R5DataError(
            f"only {len(pools)} candidates have usable source pools; "
            f"minimum_successful={minimum_successful}"
        )

    successful_candidates = [
        row for row in candidate_rows
        if normalize_space(row.get("item_id")) in pools
    ]
    successful_pools = [pools[item_id] for item_id in sorted(pools)]
    output_dir.mkdir(parents=True, exist_ok=True)
    candidates_out = write_jsonl(
        output_dir / "eligible_candidates.jsonl", successful_candidates
    )
    pools_out = write_jsonl(output_dir / "source_pools.jsonl", successful_pools)
    errors_out = write_jsonl(output_dir / "errors.jsonl", [])
    exclusions_out = write_jsonl(
        output_dir / "retrieval_exclusions.jsonl",
        [errors[item_id] for item_id in sorted(errors)],
    )
    manifest = artifact_manifest(
        {
            "candidates": candidates_out,
            "source_pools": pools_out,
            "errors": errors_out,
            "retrieval_exclusions": exclusions_out,
            "parent_manifest": source_pool_manifest_path,
        },
        version=SOURCE_POOL_SUBSET_VERSION,
        parent_source_pool_version=parent.get("version"),
        eligible_candidate_count=len(successful_candidates),
        source_limit=parent.get("source_limit"),
        completed_count=len(successful_pools),
        error_count=0,
        retrieval_exclusion_count=len(errors),
        retrieval_backend=parent.get("retrieval_backend"),
        item_specific_cutoff_days=parent.get("item_specific_cutoff_days"),
        selection_role=selection_role,
        ai_core_gate_applied=parent.get("ai_core_gate_applied"),
        minimum_successful=minimum_successful,
        exclusion_policy="bounded_retrieval_then_fail_closed_item_exclusion",
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def _evidence_units(abstract: str) -> list[str]:
    source = normalize_space(abstract)
    units: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+", source):
        words = sentence.split()
        if not words:
            continue
        if len(words) <= MAX_EVIDENCE_SPAN_WORDS:
            units.append(sentence)
        else:
            for start in range(0, len(words), MAX_EVIDENCE_SPAN_WORDS):
                units.append(" ".join(words[start:start + MAX_EVIDENCE_SPAN_WORDS]))
    return units


def _synthesis_prompt(candidate: dict[str, Any], sources: list[dict[str, Any]]) -> str:
    listing = []
    for index, source in enumerate(sources, start=1):
        units: list[str] = []
        used_chars = 0
        for unit in _evidence_units(source["abstract"]):
            if units and used_chars + len(unit) > 1800:
                break
            units.append(unit)
            used_chars += len(unit)
        unit_lines = "\n".join(
            f"[{index}.{unit_index}] {unit}"
            for unit_index, unit in enumerate(units, start=1)
        )
        listing.append(f"Source {index}: {source['title']} ({source['publication_date']})\n{unit_lines}")
    return f"""Problem seed:
{normalize_space(candidate.get('research_question_seed'))}

Eligible pre-cutoff sources:
{chr(10).join(listing)}

Rewrite the seed as an outcome- and constraint-centered scientific question. Remove every proposed
solution from the seed. The rewritten question MUST NOT name or imply:
- a target system, tool, model, algorithm, architecture, or branded method;
- AI, machine learning, deep learning, neural networks, Transformers, foundation models, LLMs,
  retrieval-augmented generation, agents, autonomy, or co-pilots;
- active, transfer, federated, reinforcement, contrastive, or distributed learning;
- Bayesian optimization, parameter aggregation, automation, or another training/search strategy.

Retain only the scientific object, measurable endpoint, real-world or data constraint, and comparison
baseline. State what must be explained, predicted, optimized, detected, or validated, never how to do
it.

Select at least one numbered evidence unit for each required criterion. A source unit may support
multiple criteria. Do not copy or paraphrase the unit text; return only its source and unit indexes.
Return:
{{
  "research_question": "method-neutral question",
  "evidence": [
    {{"source_index": 1, "unit_index": 1, "criterion": "search_space|objective|data_or_simulator|incumbent_bottleneck|limitations"}}
  ]
}}"""


def export_pre_solution_external_packets(
    *,
    candidates_path: Path,
    source_pools_path: Path,
    source_pool_manifest_path: Path,
    output_dir: Path,
    model: str = "R02",
    selection_role: str | None = None,
) -> dict[str, Any]:
    """Freeze prompt-safe model-specific packets from pre-cutoff source pools."""
    candidates = {
        normalize_space(row.get("item_id")): row
        for row in read_jsonl(candidates_path)
        if row.get("ai_core_review_status") == "verified"
        and (row.get("outcome_packet") or {}).get("raw_available") is True
        and (
            selection_role is None
            or normalize_space(row.get("selection_role")) == selection_role
        )
        and normalize_space(row.get("item_id"))
    }
    pools = {
        normalize_space(row.get("item_id")): row
        for row in read_jsonl(source_pools_path)
        if normalize_space(row.get("item_id"))
    }
    source_manifest = read_json(source_pool_manifest_path)
    if (
        not candidates
        or not set(candidates).issubset(pools)
        or not isinstance(source_manifest, dict)
        or int(source_manifest.get("error_count", -1)) != 0
        or int(source_manifest.get("completed_count", -1)) != len(pools)
        or source_manifest.get("selection_role") != selection_role
        or (source_manifest.get("artifacts") or {})
        .get("source_pools", {})
        .get("sha256")
        != sha256_file(source_pools_path)
    ):
        raise R5DataError("pre-solution source pools are incomplete or not hash-bound")

    schema = pre_solution_synthesis_schema()
    packets: list[dict[str, Any]] = []
    for item_id in sorted(candidates):
        source_pool = pools[item_id]
        sources = source_pool.get("sources") or []
        unit_counts = [
            len(_evidence_units(normalize_space(source.get("abstract"))))
            for source in sources
        ]
        if len(sources) < 2 or any(count <= 0 for count in unit_counts):
            raise R5DataError(f"pre-solution source pool is unusable: {item_id}")
        packet: dict[str, Any] = {
            "score_packet_id": f"r5_pre_solution::{item_id}::{model}",
            "packet_type": "rq55_pre_solution_evidence",
            "requested_model": model,
            "system_prompt": SYSTEM_PROMPT,
            "user_prompt": _synthesis_prompt(candidates[item_id], sources),
            "output_schema": schema,
            "validation_context": {
                "item_id": item_id,
                "source_count": len(sources),
                "unit_counts": unit_counts,
                "source_pool_sha256": hashlib.sha256(
                    json.dumps(
                        source_pool,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode()
                ).hexdigest(),
            },
        }
        packet["packet_sha256"] = _external_packet_sha256(packet)
        packets.append(packet)

    output_dir.mkdir(parents=True, exist_ok=True)
    packets_path = write_jsonl(output_dir / "packets.prompt_safe.jsonl", packets)
    schema_path = output_dir / "output_schema.json"
    write_json(schema_path, schema)
    manifest = artifact_manifest(
        {
            "candidates": candidates_path,
            "source_pools": source_pools_path,
            "source_pool_manifest": source_pool_manifest_path,
            "packets": packets_path,
            "output_schema": schema_path,
        },
        version=EXTERNAL_PACKET_VERSION,
        requested_model=model,
        packet_count=len(packets),
        prompt_version=EVIDENCE_PROMPT_VERSION,
        disclosure_class="prompt_safe_pre_cutoff_literature_without_target_identity",
        tools_allowed=False,
        selection_role=selection_role,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def import_pre_solution_external_outputs(
    *,
    candidates_path: Path,
    source_pools_path: Path,
    packets_path: Path,
    packet_manifest_path: Path,
    external_outputs_path: Path,
    external_errors_path: Path | None = None,
    output_dir: Path,
    model: str = "R02",
    selection_role: str | None = None,
) -> dict[str, Any]:
    """Validate model-specific selections and map them to verbatim evidence units."""
    candidates = {
        normalize_space(row.get("item_id")): row
        for row in read_jsonl(candidates_path)
        if row.get("ai_core_review_status") == "verified"
        and (row.get("outcome_packet") or {}).get("raw_available") is True
        and (
            selection_role is None
            or normalize_space(row.get("selection_role")) == selection_role
        )
        and normalize_space(row.get("item_id"))
    }
    pools = {
        normalize_space(row.get("item_id")): row
        for row in read_jsonl(source_pools_path)
        if normalize_space(row.get("item_id"))
    }
    packets = {
        normalize_space(row.get("score_packet_id")): row
        for row in read_jsonl(packets_path)
        if normalize_space(row.get("score_packet_id"))
    }
    outputs = {
        normalize_space(row.get("score_packet_id")): row
        for row in read_jsonl(external_outputs_path)
        if normalize_space(row.get("score_packet_id"))
    }
    technical_errors = {
        normalize_space(row.get("score_packet_id")): row
        for row in (
            read_jsonl(external_errors_path)
            if external_errors_path is not None
            else []
        )
        if normalize_space(row.get("score_packet_id"))
    }
    packet_manifest = read_json(packet_manifest_path)
    if (
        not candidates
        or not set(candidates).issubset(pools)
        or len(packets) != len(candidates)
        or set(outputs) & set(technical_errors)
        or set(packets) != set(outputs) | set(technical_errors)
        or not isinstance(packet_manifest, dict)
        or packet_manifest.get("requested_model") != model
        or packet_manifest.get("selection_role") != selection_role
        or int(packet_manifest.get("packet_count", -1)) != len(packets)
        or (packet_manifest.get("artifacts") or {}).get("packets", {}).get("sha256")
        != sha256_file(packets_path)
    ):
        raise R5DataError("pre-solution external import coverage or manifest mismatch")

    selected_packets: list[dict[str, Any]] = []
    validated_packets: list[dict[str, Any]] = []
    technical_exclusions: list[dict[str, Any]] = []
    semantic_exclusions: list[dict[str, Any]] = []
    seen_items: set[str] = set()
    for packet_id in sorted(packets):
        packet = packets[packet_id]
        output = outputs.get(packet_id)
        context = packet.get("validation_context") or {}
        item_id = normalize_space(context.get("item_id"))
        if (
            not item_id
            or item_id in seen_items
            or item_id not in candidates
            or _external_packet_sha256(packet) != packet.get("packet_sha256")
        ):
            raise R5DataError(f"invalid pre-solution external packet: {packet_id}")
        seen_items.add(item_id)
        source_pool = pools[item_id]
        source_pool_sha = hashlib.sha256(
            json.dumps(
                source_pool,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        sources = source_pool.get("sources") or []
        unit_counts = [
            len(_evidence_units(normalize_space(source.get("abstract"))))
            for source in sources
        ]
        if (
            context.get("source_pool_sha256") != source_pool_sha
            or context.get("source_count") != len(sources)
            or context.get("unit_counts") != unit_counts
        ):
            raise R5DataError(f"pre-solution packet/source-pool mismatch: {item_id}")
        if output is None:
            failure = technical_errors[packet_id]
            failure_text = normalize_space(failure.get("error"))
            if (
                failure.get("requested_model") != model
                or failure.get("provider") != "usage_verified_runner"
                or int(failure.get("attempts", 0)) < 3
                or not failure_text
            ):
                raise R5DataError(
                    f"pre-solution technical exclusion lacks bounded-retry provenance: {item_id}"
                )
            semantic_method_cue = (
                "pre-solution research question contains solution-method cues"
                in failure_text
            )
            exclusion = {
                "item_id": item_id,
                "score_packet_id": packet_id,
                "exclusion_reason": (
                    "method_specific_question_failed_after_bounded_regeneration"
                    if semantic_method_cue
                    else "exact_model_provider_failed_after_bounded_retries"
                ),
                "failure_class": (
                    "semantic_prompt_safety"
                    if semantic_method_cue
                    else "technical_provider_failure"
                ),
                "requested_model": model,
                "failure": failure,
            }
            (
                semantic_exclusions
                if semantic_method_cue
                else technical_exclusions
            ).append(exclusion)
            continue
        if (
            output.get("requested_model") != model
            or output.get("actual_model") != model
            or output.get("provider_model") != model
        ):
            raise R5DataError(f"pre-solution exact-model mismatch: {item_id}")
        call = output.get("call") or {}
        model_usage = call.get("modelUsage") or {}
        if (
            call.get("verification_method") != "usage_verified_identity"
            or model not in model_usage
            or call.get("packet_sha256") != packet.get("packet_sha256")
        ):
            raise R5DataError(f"pre-solution model-usage verification failed: {item_id}")
        synthesis = validate_pre_solution_synthesis(
            output.get("response") or {},
            source_count=len(sources),
            unit_counts=unit_counts,
        )
        try:
            selected = build_pre_solution_packet(
                candidates[item_id], sources, synthesis
            )
        except R5DataError as exc:
            message = str(exc)
            leakage_errors = sorted(
                error for error in _HIDDEN_TARGET_LEAKAGE_ERRORS
                if error in message
            )
            if not leakage_errors:
                raise
            semantic_exclusions.append({
                "item_id": item_id,
                "score_packet_id": packet_id,
                "exclusion_reason": "hidden_target_leakage_validation_failed",
                "failure_class": "hidden_target_leakage",
                "requested_model": model,
                "failure": {
                    "error_type": type(exc).__name__,
                    "error": message,
                    "validation_errors": leakage_errors,
                    "retry_policy": (
                        "not_retried_because_hidden_target_outcome_cannot_enter_prompt"
                    ),
                },
            })
            continue
        selected.update({
            "retrieval_cutoff": source_pool.get("retrieval_cutoff"),
            "model": model,
            "prompt_version": EVIDENCE_PROMPT_VERSION,
            "call": call,
            "rebuilt_at": output.get("generated_at") or now_iso(),
        })
        clean, errors = validate_pre_solution_packet(candidates[item_id], selected)
        if clean is None or errors:
            raise R5DataError(
                f"pre-solution imported packet failed validation: {item_id}: {errors}"
            )
        selected_packets.append(selected)
        validated_packets.append(clean)

    if seen_items != set(candidates):
        raise R5DataError("pre-solution import does not cover every eligible candidate")
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_path = write_jsonl(
        output_dir / "retrieved_packets.jsonl", selected_packets
    )
    validated_path = write_jsonl(
        output_dir / "validated_packets.jsonl", validated_packets
    )
    errors_path = write_jsonl(output_dir / "errors.jsonl", [])
    technical_exclusions_path = write_jsonl(
        output_dir / "technical_exclusions.jsonl", technical_exclusions
    )
    semantic_exclusions_path = write_jsonl(
        output_dir / "semantic_exclusions.jsonl", semantic_exclusions
    )
    manifest = artifact_manifest(
        {
            "candidates": candidates_path,
            "source_pools": source_pools_path,
            "packets": packets_path,
            "packet_manifest": packet_manifest_path,
            "external_outputs": external_outputs_path,
            **(
                {"external_errors": external_errors_path}
                if external_errors_path is not None
                else {}
            ),
            "selected_packets": selected_path,
            "validated_packets": validated_path,
            "errors": errors_path,
            "technical_exclusions": technical_exclusions_path,
            "semantic_exclusions": semantic_exclusions_path,
        },
        version=EXTERNAL_IMPORT_VERSION,
        model=model,
        prompt_version=EVIDENCE_PROMPT_VERSION,
        eligible_candidate_count=len(candidates),
        packet_count=len(packets),
        validated_count=len(validated_packets),
        error_count=0,
        technical_exclusion_count=len(technical_exclusions),
        semantic_exclusion_count=len(semantic_exclusions),
        method_cue_semantic_exclusion_count=sum(
            row.get("failure_class") == "semantic_prompt_safety"
            for row in semantic_exclusions
        ),
        hidden_target_leakage_exclusion_count=sum(
            row.get("failure_class") == "hidden_target_leakage"
            for row in semantic_exclusions
        ),
        technical_failure_policy="bounded_retry_then_fail_closed_item_exclusion",
        semantic_failure_policy=(
            "bounded_method-cue_regeneration_and_fail-closed_hidden-target-leakage"
        ),
        exact_model_verification="usage_verified_identity",
        selection_role=selection_role,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def align_evidence_span(span: str, abstract: str) -> tuple[str, str, float]:
    """Map a close paraphrase back to an actual source sentence, or fail closed."""
    claimed = normalize_space(span)
    source = normalize_space(abstract)
    if len(claimed.split()) <= MAX_EVIDENCE_SPAN_WORDS and normalize_text(claimed) in normalize_text(source):
        return claimed, "exact", 1.0
    fragments: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+", source):
        words = sentence.split()
        if not words:
            continue
        if len(words) <= MAX_EVIDENCE_SPAN_WORDS:
            fragments.append(sentence)
        else:
            for start in range(0, len(words), MAX_EVIDENCE_SPAN_WORDS // 2):
                window = words[start:start + MAX_EVIDENCE_SPAN_WORDS]
                if window:
                    fragments.append(" ".join(window))
                if start + MAX_EVIDENCE_SPAN_WORDS >= len(words):
                    break
    if not fragments:
        raise R5DataError("selected source abstract has no alignable text")
    claimed_norm = normalize_text(claimed)
    claimed_tokens = set(claimed_norm.split())

    def score(fragment: str) -> float:
        normalized = normalize_text(fragment)
        sequence = SequenceMatcher(None, claimed_norm, normalized).ratio()
        tokens = set(normalized.split())
        overlap = len(claimed_tokens & tokens) / max(1, len(claimed_tokens | tokens))
        return 0.7 * sequence + 0.3 * overlap

    aligned = max(fragments, key=score)
    alignment_score = score(aligned)
    if alignment_score < 0.58:
        raise R5DataError(
            f"pre-solution evidence span cannot be grounded to source abstract; score={alignment_score:.3f}"
        )
    return aligned, "sentence_alignment", alignment_score


def build_pre_solution_packet(
    candidate: dict[str, Any],
    sources: list[dict[str, Any]],
    synthesis: dict[str, Any],
) -> dict[str, Any]:
    question = normalize_space(synthesis.get("research_question"))
    evidence = synthesis.get("evidence")
    if not question or not isinstance(evidence, list):
        raise R5DataError("pre-solution synthesis is missing question or evidence")
    selected: list[dict[str, Any]] = []
    for row in evidence:
        if not isinstance(row, dict):
            raise R5DataError("pre-solution evidence selection is not an object")
        source_index = row.get("source_index")
        if type(source_index) is not int or not 1 <= source_index <= len(sources):
            raise R5DataError(f"invalid pre-solution source_index: {source_index!r}")
        criterion = normalize_space(row.get("criterion"))
        if criterion not in CRITERIA:
            raise R5DataError(f"invalid pre-solution criterion: {criterion!r}")
        source = sources[source_index - 1]
        unit_index = row.get("unit_index")
        units = _evidence_units(source["abstract"])
        if type(unit_index) is not int or not 1 <= unit_index <= len(units):
            raise R5DataError(
                f"invalid pre-solution unit_index {unit_index!r} for source {source_index}"
            )
        aligned_span = units[unit_index - 1]
        selected.append({
            **{field: source.get(field, "") for field in (
                "paper_id", "doi", "title", "publication_date", "openalex_url"
            )},
            "criterion": criterion,
            "evidence_span": aligned_span,
            "source_index": source_index,
            "unit_index": unit_index,
            "alignment_method": "indexed_source_unit",
            "alignment_score": 1.0,
        })
    packet = {"item_id": candidate["item_id"], "research_question": question, "sources": selected}
    clean, errors = validate_pre_solution_packet(candidate, packet)
    if errors or clean is None:
        raise R5DataError(f"rebuilt pre-solution packet failed validation: {errors}")
    return packet


def rebuild_pre_solution_evidence(
    *,
    candidates_path: Path,
    output_dir: Path,
    model: str,
    settings: ApiSettings,
    limit: int | None = None,
    retriever: Callable[..., list[dict[str, Any]]] = retrieve_openalex_pre_solution_sources,
    caller: Callable[..., tuple[dict[str, Any], dict[str, Any]]] = strict_chat_json,
    preflight: Callable[..., dict[str, Any]] = preflight_exact_model,
) -> dict[str, Any]:
    candidates = [
        row for row in read_jsonl(candidates_path)
        if row.get("ai_core_review_status") == "verified"
        and (row.get("outcome_packet") or {}).get("raw_available") is True
    ]
    if limit is not None:
        if limit <= 0:
            raise R5DataError("limit must be positive")
        candidates = candidates[:limit]
    if not candidates:
        raise R5DataError("no retrospective candidates pass AI-core and raw-outcome gates")
    registry = preflight(model, settings)
    output_dir.mkdir(parents=True, exist_ok=True)
    packets_path = output_dir / "retrieved_packets.jsonl"
    validated_path = output_dir / "validated_packets.jsonl"
    errors_path = output_dir / "errors.jsonl"
    existing_packets = read_jsonl(packets_path) if packets_path.exists() else []
    packets = {normalize_space(row.get("item_id")): row for row in existing_packets}
    errors: list[dict[str, Any]] = []
    candidates_by_id = {normalize_space(row.get("item_id")): row for row in candidates}
    for item_id, candidate in candidates_by_id.items():
        if item_id in packets:
            continue
        try:
            sources = retriever(candidate, settings)
            synthesis, call_meta = caller(
                model=model,
                system_prompt=SYSTEM_PROMPT,
                user_prompt=_synthesis_prompt(candidate, sources),
                settings=settings,
                max_tokens=settings.benchmark_max_tokens,
                temperature=0.0,
                retries=2,
            )
            packet = build_pre_solution_packet(candidate, sources, synthesis)
            packet["retrieval_cutoff"] = _target_cutoff(candidate)
            packet["model"] = model
            packet["prompt_version"] = EVIDENCE_PROMPT_VERSION
            packet["call"] = call_meta
            packet["rebuilt_at"] = now_iso()
            packets[item_id] = packet
            write_jsonl(packets_path, [packets[key] for key in sorted(packets)])
        except Exception as exc:
            errors.append({
                "item_id": item_id,
                "error_type": type(exc).__name__,
                "error": str(exc),
            })
    write_jsonl(packets_path, [packets[key] for key in sorted(packets)])
    write_jsonl(errors_path, errors)
    validated: list[dict[str, Any]] = []
    validation_errors: list[dict[str, Any]] = []
    for item_id, packet in sorted(packets.items()):
        candidate = candidates_by_id.get(item_id)
        if candidate is None:
            continue
        clean, row_errors = validate_pre_solution_packet(candidate, packet)
        if clean is None or row_errors:
            validation_errors.append({"item_id": item_id, "errors": row_errors})
        else:
            validated.append(clean)
    write_jsonl(validated_path, validated)
    if validation_errors:
        errors.extend(validation_errors)
        write_jsonl(errors_path, errors)
    manifest = artifact_manifest(
        {
            "candidates": candidates_path,
            "packets": packets_path,
            "validated": validated_path,
            "errors": errors_path,
        },
        model=model,
        model_registry=registry,
        prompt_version=EVIDENCE_PROMPT_VERSION,
        prompt_sha256=hashlib.sha256((SYSTEM_PROMPT + EVIDENCE_PROMPT_VERSION).encode()).hexdigest(),
        eligible_candidate_count=len(candidates),
        packet_count=len(packets),
        validated_count=len(validated),
        error_count=len(errors),
    )
    write_json(output_dir / "manifest.json", manifest)
    if errors:
        raise R5DataError(f"pre-solution evidence rebuild produced {len(errors)} explicit errors; rerun to resume")
    return manifest


def merge_pre_solution_evidence_rebuilds(
    *,
    candidates_path: Path,
    shard_output_dirs: list[Path],
    output_dir: Path,
) -> dict[str, Any]:
    """Merge complete evidence shards after exact coverage and hash checks."""
    if not shard_output_dirs:
        raise R5DataError("pre-solution evidence merge requires at least one shard")
    candidate_rows = read_jsonl(candidates_path)
    expected_ids = {
        normalize_space(row.get("item_id"))
        for row in candidate_rows
        if row.get("ai_core_review_status") == "verified"
        and (row.get("outcome_packet") or {}).get("raw_available") is True
    }
    if not expected_ids:
        raise R5DataError("pre-solution evidence merge has no eligible candidates")

    packets: dict[str, dict[str, Any]] = {}
    validated: dict[str, dict[str, Any]] = {}
    models: set[str] = set()
    paths: dict[str, Path] = {"candidates": candidates_path}
    for index, shard_dir in enumerate(shard_output_dirs):
        manifest_path = shard_dir / "manifest.json"
        packets_path = shard_dir / "retrieved_packets.jsonl"
        validated_path = shard_dir / "validated_packets.jsonl"
        errors_path = shard_dir / "errors.jsonl"
        manifest = read_json(manifest_path)
        artifacts = manifest.get("artifacts") if isinstance(manifest, dict) else None
        if (
            not isinstance(artifacts, dict)
            or int(manifest.get("error_count", -1)) != 0
            or int(manifest.get("packet_count", -1))
            != int(manifest.get("validated_count", -2))
            or artifacts.get("packets", {}).get("sha256") != sha256_file(packets_path)
            or artifacts.get("validated", {}).get("sha256")
            != sha256_file(validated_path)
            or artifacts.get("errors", {}).get("sha256") != sha256_file(errors_path)
            or read_jsonl(errors_path)
        ):
            raise R5DataError(f"pre-solution evidence shard is incomplete: {shard_dir}")
        model = normalize_space(manifest.get("model"))
        if not model or manifest.get("prompt_version") != EVIDENCE_PROMPT_VERSION:
            raise R5DataError(f"pre-solution evidence shard provenance mismatch: {shard_dir}")
        models.add(model)
        paths[f"shard_manifest_{index:02d}"] = manifest_path
        paths[f"shard_packets_{index:02d}"] = packets_path
        paths[f"shard_validated_{index:02d}"] = validated_path
        for row in read_jsonl(packets_path):
            item_id = normalize_space(row.get("item_id"))
            if not item_id or item_id in packets:
                raise R5DataError(f"duplicate pre-solution packet: {item_id!r}")
            packets[item_id] = row
        for row in read_jsonl(validated_path):
            item_id = normalize_space(row.get("item_id"))
            if not item_id or item_id in validated:
                raise R5DataError(f"duplicate validated pre-solution packet: {item_id!r}")
            validated[item_id] = row

    if len(models) != 1:
        raise R5DataError(f"pre-solution evidence shards use different models: {sorted(models)}")
    if set(packets) != expected_ids or set(validated) != expected_ids:
        missing = sorted(expected_ids - set(validated))
        extra = sorted(set(validated) - expected_ids)
        raise R5DataError(
            "pre-solution evidence merge coverage mismatch; "
            f"missing={missing[:5]}, extra={extra[:5]}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    packets_path = write_jsonl(
        output_dir / "retrieved_packets.jsonl",
        [packets[item_id] for item_id in sorted(packets)],
    )
    validated_path = write_jsonl(
        output_dir / "validated_packets.jsonl",
        [validated[item_id] for item_id in sorted(validated)],
    )
    errors_path = write_jsonl(output_dir / "errors.jsonl", [])
    paths.update(
        {
            "merged_packets": packets_path,
            "merged_validated": validated_path,
            "merged_errors": errors_path,
        }
    )
    manifest = artifact_manifest(
        paths,
        version=EVIDENCE_MERGE_VERSION,
        model=next(iter(models)),
        prompt_version=EVIDENCE_PROMPT_VERSION,
        eligible_candidate_count=len(expected_ids),
        packet_count=len(packets),
        validated_count=len(validated),
        error_count=0,
        exact_coverage=True,
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def validate_pre_solution_evidence_file(
    *, candidates_path: Path, packets_path: Path, output_dir: Path
) -> dict[str, Any]:
    candidates = {str(row.get("item_id")): row for row in read_jsonl(candidates_path)}
    packets = read_jsonl(packets_path)
    validated: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    seen: set[str] = set()
    for packet in packets:
        item_id = str(packet.get("item_id") or "")
        if item_id in seen:
            errors.append({"item_id": item_id, "errors": ["duplicate_packet"]})
            continue
        seen.add(item_id)
        candidate = candidates.get(item_id)
        if candidate is None:
            errors.append({"item_id": item_id, "errors": ["unknown_candidate"]})
            continue
        clean, row_errors = validate_pre_solution_packet(candidate, packet)
        if row_errors:
            errors.append({"item_id": item_id, "errors": row_errors})
        elif clean is not None:
            validated.append(clean)
    for missing in sorted(set(candidates) - seen):
        errors.append({"item_id": missing, "errors": ["missing_packet"]})
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "validated_packets.jsonl", validated)
    write_jsonl(output_dir / "errors.jsonl", errors)
    summary = {
        "candidate_rows": len(candidates),
        "packet_rows": len(packets),
        "validated_rows": len(validated),
        "error_rows": len(errors),
        "output_dir": str(output_dir),
    }
    write_json(output_dir / "summary.json", summary)
    return summary
