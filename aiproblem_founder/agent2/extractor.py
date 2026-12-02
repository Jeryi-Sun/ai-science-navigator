"""Four independent strict-schema LLM extractions for Agent 2.

For each cluster we run four separate LLM calls — one per Hassabis criterion
plus the incumbent-method bottleneck dimension:

  - search_space_evidence       — "vast / combinatorial / high-dimensional"
  - objective_function_evidence — "clear, computable success metric"
  - data_or_simulator_evidence  — "public dataset or high-fidelity simulator"
  - current_bottlenecks         — "best current non-AI method + its quantified
                                   speed / cost / accuracy / scale limits"

The bottleneck dimension exists to separate "AI can enter" from "AI is
needed": a problem can satisfy all three Hassabis criteria while incumbent
methods are already saturated (incremental AI leverage only). Agent 3 gates
A/B on this dimension.

Splitting calls keeps each prompt's token budget free for the actual paper
content (top-N abstracts + intros + methods + results from PDF). Mirrors
``benchmark_agent.extractor`` structurally, but is targeted at clusters
rather than single papers.

Falls back gracefully:
  - No OpenRouter key → returns three empty strings + ``extraction_status="failed"``.
  - One of three calls fails → that field is empty, status = "partial".
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from ..shared.http_utils import http_post_json
from ..shared.settings import ApiSettings
from ..shared.stage_heartbeat import write_stage
from ..benchmark_agent.probes import _extract_json_object
from ..solved_agent._llm_retry import call_with_retry
from ..solved_agent.searcher import VenueHit
from .cluster_checkpoint import load_checkpoint, save_checkpoint
from .fulltext import fetch_paper_sections

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Schemas — one per Hassabis criterion
# ---------------------------------------------------------------------------

_SEARCH_SPACE_SCHEMA: dict[str, Any] = {
    "name": "agent2_search_space_extraction",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "search_space_evidence": {"type": "string"},
        },
        "required": ["search_space_evidence"],
    },
}

_OBJECTIVE_SCHEMA: dict[str, Any] = {
    "name": "agent2_objective_extraction",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "objective_function_evidence": {"type": "string"},
        },
        "required": ["objective_function_evidence"],
    },
}

_DATA_SCHEMA: dict[str, Any] = {
    "name": "agent2_data_extraction",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "data_or_simulator_evidence": {"type": "string"},
        },
        "required": ["data_or_simulator_evidence"],
    },
}

_BOTTLENECK_SCHEMA: dict[str, Any] = {
    "name": "agent2_bottleneck_extraction",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "current_bottlenecks": {"type": "string"},
        },
        "required": ["current_bottlenecks"],
    },
}


# ---------------------------------------------------------------------------
# Paper packet (the unit we feed to the LLM)
# ---------------------------------------------------------------------------

def fetch_paper_packets(
    hits: list[VenueHit],
    settings: ApiSettings,
    *,
    use_fulltext: bool = True,
    intro_max: int | None = None,
    methods_max: int | None = None,
    results_max: int | None = None,
    max_workers: int = 5,
    canonical_problem: str = "",
) -> tuple[list[dict[str, Any]], int]:
    """Pull intro/methods/results for each hit; return packet list + fulltext_ok count.

    Each packet has: title, venue, venue_tier, year, url, abstract, intro,
    methods, results. When ``use_fulltext=False`` or PDF fetching fails the
    body fields are empty strings.

    PDF fetching for each hit is independent (different URLs) and dominated by
    network + pymupdf4llm CPU time. We dispatch on a ThreadPoolExecutor so the
    top-N fetches happen concurrently — typically cuts this stage from
    ``N × 3s`` to ``~3-5s`` total.
    """
    from concurrent.futures import ThreadPoolExecutor

    if not hits:
        return [], 0

    # Section char caps default to the (configurable) agent2 settings, raised
    # from the old 2500/4000/1500 — real intros run 2000-5500 chars.
    intro_max = intro_max if intro_max is not None else settings.agent2_intro_max
    methods_max = methods_max if methods_max is not None else settings.agent2_methods_max
    results_max = results_max if results_max is not None else settings.agent2_results_max

    def _build_packet(hit: VenueHit) -> tuple[dict[str, Any], bool]:
        intro = methods = results = ""
        ok = False
        if use_fulltext:
            try:
                sections = fetch_paper_sections(
                    hit,
                    intro_max=intro_max,
                    methods_max=methods_max,
                    results_max=results_max,
                    timeout=settings.agent2_fulltext_timeout_seconds,
                    settings=settings,
                )
                intro = sections.get("intro", "")
                methods = sections.get("methods", "")
                results = sections.get("results", "")
                if intro or methods or results:
                    ok = True
            except Exception as exc:
                logger.debug("fulltext fetch failed for %r: %s",
                             hit.title[:60], exc)
        packet = {
            "title": hit.title,
            "venue": hit.venue,
            "venue_tier": hit.venue_tier,
            "year": hit.year,
            "url": hit.url,
            "source_id": hit.source_id,
            "abstract": hit.abstract,
            "intro": intro,
            "methods": methods,
            "results": results,
        }
        return packet, ok

    # Preserve input order: submit indexed jobs, then sort by index.
    indexed: list[tuple[int, dict[str, Any], bool]] = []
    if use_fulltext:
        write_stage("fulltext_start", canonical_problem,
                    topic_done=0, topic_total=len(hits),
                    detail=f"workers={min(max_workers, len(hits))}")
        workers = min(max_workers, len(hits))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            future_to_idx = {
                pool.submit(_build_packet, hit): i for i, hit in enumerate(hits)
            }
            for future in future_to_idx:
                idx = future_to_idx[future]
                try:
                    packet, ok = future.result()
                except Exception as exc:
                    logger.warning("fulltext worker crashed for hit#%d: %s",
                                   idx, exc)
                    packet, ok = _build_packet_skeleton(hits[idx]), False
                indexed.append((idx, packet, ok))
    else:
        # Skip-fulltext mode: keep behaviour identical to before (sequential
        # cheap construction, no thread pool overhead).
        for i, hit in enumerate(hits):
            packet, ok = _build_packet(hit)
            indexed.append((i, packet, ok))

    indexed.sort(key=lambda x: x[0])
    packets = [t[1] for t in indexed]
    fulltext_ok = sum(1 for _, _, ok in indexed if ok)
    if use_fulltext:
        write_stage("fulltext_done", canonical_problem,
                    topic_done=len(hits), topic_total=len(hits),
                    detail=f"ok={fulltext_ok}/{len(hits)}")
    return packets, fulltext_ok


def _build_packet_skeleton(hit: VenueHit) -> dict[str, Any]:
    """Fallback packet with empty fulltext fields (used on worker failure)."""
    return {
        "title": hit.title,
        "venue": hit.venue,
        "venue_tier": hit.venue_tier,
        "year": hit.year,
        "url": hit.url,
        "source_id": hit.source_id,
        "abstract": hit.abstract,
        "intro": "",
        "methods": "",
        "results": "",
    }


def _format_dataset_block(dataset_hits: list[VenueHit] | None) -> str:
    """Render dataset / data-descriptor hits (Hugging Face datasets, Scientific
    Data papers, ...) collected into the deep-search ``data`` bucket.

    These often never reach the fulltext ``packets`` (a HF dataset has no PDF;
    a data-descriptor paper may not rank into merged_top), yet they are the
    most direct evidence for the Hassabis 'data' criterion. We surface their
    titles + abstracts/descriptions so the data-evidence extractor can cite
    concrete dataset names, scales, and access info. Returns '' when none.
    """
    if not dataset_hits:
        return ""
    chunks: list[str] = []
    for i, h in enumerate(dataset_hits, start=1):
        kind = "DATASET" if h.venue_tier == "dataset" else "DATA-DESCRIPTOR PAPER"
        parts = [
            f"[{kind} {i}] {h.title}",
            f"Source citation: [SRC:{h.source_id}]",
            f"Source: {h.venue} ({h.year or 'n/a'})  URL: {h.url}",
        ]
        if h.abstract:
            parts.append(h.abstract[:900])
        chunks.append("\n".join(parts))
    header = (
        "[CANDIDATE DATASETS / DATA DESCRIPTORS]\n"
        "(retrieved from Hugging Face Datasets and data-descriptor journals — "
        "treat as direct evidence of available data)\n\n"
    )
    return header + "\n\n---\n\n".join(chunks)


def _format_papers_block(packets: list[dict[str, Any]]) -> str:
    chunks: list[str] = []
    for i, p in enumerate(packets, start=1):
        parts = [
            f"[PAPER {i}] {p['title']}",
            f"Source citation: [SRC:{p['source_id']}]",
            f"Venue: {p['venue']} ({p['year'] or 'n/a'})  Tier: {p['venue_tier']}",
        ]
        if p["abstract"]:
            parts.append(f"[ABSTRACT]\n{p['abstract']}")
        if p["intro"]:
            parts.append(f"[INTRODUCTION]\n{p['intro']}")
        if p["methods"]:
            parts.append(f"[METHODS]\n{p['methods']}")
        if p["results"]:
            parts.append(f"[RESULTS]\n{p['results']}")
        chunks.append("\n".join(parts))
    return "\n\n---\n\n".join(chunks)


# ---------------------------------------------------------------------------
# Shared LLM call helper
# ---------------------------------------------------------------------------

def _llm_extract(
    *,
    system_prompt: str,
    user_prompt: str,
    schema: dict[str, Any],
    settings: ApiSettings,
    enable_thinking: bool | None = None,
    thinking_token_budget: int | None = None,
) -> dict[str, Any]:
    """Call OpenRouter once, retrying on transient errors via
    ``solved_agent._llm_retry.call_with_retry``.

    Semantics (after [[feedback_no_silent_fallback]]):
      - No API key → raise ValueError. Caller (extract_*_evidence) catches
        and returns empty string — this is a configuration error, surfaced
        loudly, not a silent degrade.
      - Transient network / 5xx / JSON-decode hiccups → retried by
        call_with_retry; if all retries fail, the exception propagates.
      - HTTP 4xx (other than 429) → propagates immediately (auth, payload
        validation, etc.).
      - JSON parse / shape error on the LLM output → ValueError; caller's
        ``except`` in extract_all_for_cluster turns this into an empty
        evidence string, which the orchestrator counts toward
        ``extraction_status="partial"`` — visible signal, not silent stub.
    """
    if not settings.openrouter_api_key:
        raise ValueError(
            "AIPROBLEM_OPENROUTER_API_KEY missing — agent2 extractor "
            "requires an LLM key, no rule-based fallback is provided."
        )
    payload = {
        "model": settings.openrouter_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": settings.agent2_temperature,
        "max_tokens": settings.agent2_max_tokens,
        "response_format": {"type": "json_schema", "json_schema": schema},
        "stream": False,
    }
    # Reasoning toggle (backend-specific): only send when explicitly DISABLING
    # thinking (e.g. triage selection) — keeps the body clean for providers that
    # don't understand chat_template_kwargs. Thinking-on is the model default.
    if enable_thinking is False:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    # Cap reasoning tokens (vLLM thinking_token_budget). Only meaningful when
    # thinking is ON — skip when explicitly disabled (no <think> block) or unset
    # (≤0). Sending it to a server without --reasoning-config 400s, so this is
    # opt-in via settings and only used with the local vLLM backend.
    elif thinking_token_budget and thinking_token_budget > 0:
        payload["thinking_token_budget"] = int(thinking_token_budget)
    # Reproducible sampling for controlled A/B (vLLM/OpenAI `seed`). 0 = off.
    if getattr(settings, "agent2_seed", 0) and settings.agent2_seed > 0:
        payload["seed"] = int(settings.agent2_seed)
    headers = {
        "Authorization": f"Bearer {settings.openrouter_api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": settings.user_agent,
    }

    schema_name = schema["name"]

    def _one_call() -> dict[str, Any]:
        raw = http_post_json(
            settings.openrouter_endpoint, payload, headers=headers,
            timeout=settings.llm_timeout_seconds,
        )
        resp = json.loads(raw)
        message = (resp.get("choices") or [{}])[0].get("message", {}) or {}
        text = message.get("content")
        # Reasoning models may put the JSON in
        # reasoning_content when content is empty.
        if not (isinstance(text, str) and text.strip()):
            text = message.get("reasoning_content") or ""
        if not text:
            # Treat empty body as a transient hiccup — call_with_retry
            # will retry. If retries exhaust, the ValueError surfaces and
            # caller turns it into empty evidence.
            raise ValueError(
                f"agent2 LLM extraction (schema={schema_name}) returned empty body"
            )
        parsed = _extract_json_object(text)
        if parsed is None:
            raise ValueError(
                f"agent2 LLM extraction (schema={schema_name}) JSON parse failed"
            )
        return parsed

    return call_with_retry(_one_call, label=f"agent2_extract:{schema_name}")


# ---------------------------------------------------------------------------
# Per-criterion extractors
# ---------------------------------------------------------------------------

def _criterion_user_prompt(
    canonical_problem: str,
    domain: str,
    papers_block: str,
    criterion_question: str,
    field_name: str,
) -> str:
    return (
        f"Scientific problem: {canonical_problem}\n"
        f"Domain: {domain}\n\n"
        f"{papers_block}\n\n"
        f"{criterion_question}\n"
        f"Synthesise evidence ACROSS THE PAPERS ABOVE into ONE concise "
        f"paragraph (3-6 sentences). Cite concrete details (sizes, metric "
        f"names, dataset / simulator names, repository URLs) only when the "
        f"papers above explicitly mention them. Do NOT invent details, "
        f"do NOT invoke external knowledge beyond the papers, and do NOT "
        f"hallucinate citations. Cite the 1-2 most relevant supporting sources "
        f"using their exact [SRC:<source_id>] labels after the supported claims; "
        f"use no more than two distinct source labels in this paragraph. "
        f"The papers above were retrieved FOR THIS "
        f"problem: if they are on-topic, give a best-effort grounded "
        f"assessment even when they do not state exact figures — a qualitative "
        f"paragraph is valuable, and say so explicitly when specific numbers "
        f"are not reported. Return an empty string ONLY if the papers are "
        f"entirely unrelated to this problem.\n\n"
        f"Return JSON with a single key '{field_name}'."
    )


def extract_search_space_evidence(
    canonical_problem: str,
    domain: str,
    packets: list[dict[str, Any]],
    settings: ApiSettings,
) -> str:
    system = (
        "You are a scientific reviewer assessing AI tractability. Extract "
        "evidence that the problem has a VAST SEARCH SPACE — combinatorial, "
        "high-dimensional, exponentially many solutions, or otherwise "
        "intractable to brute-force. Be concrete about the size / dimension / "
        "combinatorial structure when the papers describe it; a qualitative "
        "characterisation of why the space is large/combinatorial is still "
        "valuable when the papers give no exact sizes."
    )
    user = _criterion_user_prompt(
        canonical_problem, domain, _format_papers_block(packets),
        criterion_question=(
            "Question: How vast / combinatorial / high-dimensional is the "
            "search space for this problem? What makes brute-force intractable?"
        ),
        field_name="search_space_evidence",
    )
    result = _llm_extract(system_prompt=system, user_prompt=user,
                          schema=_SEARCH_SPACE_SCHEMA, settings=settings,
                          enable_thinking=_thinking_arg(settings.agent2_extract_thinking),
                          thinking_token_budget=settings.agent2_extract_thinking_budget)
    return str(result.get("search_space_evidence") or "").strip()


def extract_objective_evidence(
    canonical_problem: str,
    domain: str,
    packets: list[dict[str, Any]],
    settings: ApiSettings,
) -> str:
    system = (
        "You are a scientific reviewer assessing AI tractability. Extract "
        "evidence that the problem has a CLEAR, COMPUTABLE OBJECTIVE FUNCTION "
        "— a well-defined success metric, loss, or evaluation criterion that "
        "lets AI systems learn from feedback. Cite specific metric names "
        "(AUC, RMSE, accuracy, F1, BLEU, etc.) and benchmark names when "
        "the papers mention them."
    )
    user = _criterion_user_prompt(
        canonical_problem, domain, _format_papers_block(packets),
        criterion_question=(
            "Question: What is the success metric / loss / objective function "
            "used to evaluate solutions? Is it computable end-to-end? Which "
            "benchmarks or leaderboards exist?"
        ),
        field_name="objective_function_evidence",
    )
    result = _llm_extract(system_prompt=system, user_prompt=user,
                          schema=_OBJECTIVE_SCHEMA, settings=settings,
                          enable_thinking=_thinking_arg(settings.agent2_extract_thinking),
                          thinking_token_budget=settings.agent2_extract_thinking_budget)
    return str(result.get("objective_function_evidence") or "").strip()


def extract_data_evidence(
    canonical_problem: str,
    domain: str,
    packets: list[dict[str, Any]],
    settings: ApiSettings,
    *,
    dataset_hits: list[VenueHit] | None = None,
) -> str:
    system = (
        "You are a scientific reviewer assessing AI tractability. Extract "
        "evidence that the problem supplies a LEARNING/SEARCH FEEDBACK SIGNAL "
        "of ANY of three equivalent kinds:\n"
        "  (a) ABUNDANT DATA — public datasets, benchmarks, training corpora;\n"
        "  (b) A HIGH-FIDELITY SIMULATOR — a physics/numerical engine that can "
        "generate training data or online feedback;\n"
        "  (c) AN AUTOMATIC VERIFIER — a mechanical checker that gives exact "
        "feedback on candidate solutions WITHOUT any dataset: proof checkers / "
        "formal-verification systems (Lean, Coq, Isabelle, SAT/SMT solvers), "
        "exact objective evaluation (e.g. checking a tensor decomposition, a "
        "worst-case approximation bound, a counterexample), certificate or "
        "constraint checks, or a test oracle for generated programs. This is "
        "the AlphaTensor / FunSearch / AlphaProof pattern: search-and-verify, "
        "no training data required. For many theoretical / algorithmic / "
        "mathematical problems a verifier is the data-equivalent feedback "
        "signal and should be scored just as strongly as a dataset.\n"
        "Name specific datasets / simulators / verifiers / repositories "
        "(GitHub, HuggingFace, Zenodo, Lean mathlib, etc.) and their "
        "availability (public / restricted / proprietary) when known. If no "
        "ready-made verifier exists, note whether correctness for this problem "
        "is MECHANICALLY CHECKABLE in principle. A [CANDIDATE DATASETS / DATA "
        "DESCRIPTORS] section, when present, lists concrete public datasets "
        "already retrieved — prefer citing those by name when relevant."
    )
    papers_block = _format_papers_block(packets)
    dataset_block = _format_dataset_block(dataset_hits)
    if dataset_block:
        papers_block = (papers_block + "\n\n---\n\n" if papers_block else "") + dataset_block
    user = _criterion_user_prompt(
        canonical_problem, domain, papers_block,
        criterion_question=(
            "Question: What feedback signal lets an AI method learn or search "
            "here — a public dataset / benchmark, a high-fidelity simulator, "
            "OR an automatic verifier (proof checker, exact objective / "
            "certificate check, test oracle)? At what scale, and is it freely "
            "accessible? If none exists ready-made, is correctness mechanically "
            "checkable in principle? If the CANDIDATE DATASETS section lists "
            "relevant datasets, name them and note their access/license."
        ),
        field_name="data_or_simulator_evidence",
    )
    result = _llm_extract(system_prompt=system, user_prompt=user,
                          schema=_DATA_SCHEMA, settings=settings,
                          enable_thinking=_thinking_arg(settings.agent2_extract_thinking),
                          thinking_token_budget=settings.agent2_extract_thinking_budget)
    return str(result.get("data_or_simulator_evidence") or "").strip()


def extract_bottleneck_evidence(
    canonical_problem: str,
    domain: str,
    packets: list[dict[str, Any]],
    settings: ApiSettings,
) -> str:
    system = (
        "You are a scientific reviewer assessing AI tractability. Extract "
        "evidence about the INCUMBENT-METHOD BOTTLENECK: what is the best "
        "CURRENT NON-AI method (experimental, numerical, manual, heuristic) "
        "for this problem, and what are its QUANTIFIED limits — speed, cost, "
        "accuracy, throughput, or attainable scale? The point is to "
        "distinguish problems where incumbent methods are already saturated "
        "(AI would add only incremental gains) from problems with an "
        "order-of-magnitude gap an AI method could plausibly close. If the "
        "papers mention ANY incumbent (non-AI) method, describe its limitations "
        "even if only qualitative; cite concrete numbers (runtime, cost per "
        "sample, error rates, coverage fractions) only when the papers state them."
    )
    user = _criterion_user_prompt(
        canonical_problem, domain, _format_papers_block(packets),
        criterion_question=(
            "Question: What is the best current non-AI method for this "
            "problem, and where does it hit a wall — speed, cost, accuracy, "
            "or attainable scale? Is the gap incremental or "
            "order-of-magnitude? Are incumbent methods already near "
            "saturation?"
        ),
        field_name="current_bottlenecks",
    )
    result = _llm_extract(system_prompt=system, user_prompt=user,
                          schema=_BOTTLENECK_SCHEMA, settings=settings,
                          enable_thinking=_thinking_arg(settings.agent2_extract_thinking),
                          thinking_token_budget=settings.agent2_extract_thinking_budget)
    return str(result.get("current_bottlenecks") or "").strip()


# ---------------------------------------------------------------------------
# Per-dimension evidence routing (triage → fetch → batched extract)
# ---------------------------------------------------------------------------
#
# When ``settings.agent2_evidence_routing`` is on, each of the 4 dimensions
# pulls papers from ITS OWN deep-search bucket (not the shared global top-5):
#   1. triage  — one LLM call ranks the bucket's abstracts, picks top-K;
#   2. fetch   — fulltext for the union of picks (deduped, fetched once);
#   3. extract — the dimension prompt on its picks, batched + merged if the
#                token budget would be exceeded.
# Falls back to top-K-by-order if the triage LLM errors, so a triage hiccup
# never starves a dimension.

_DIM_ORDER = [
    "search_space_evidence",
    "objective_function_evidence",
    "data_or_simulator_evidence",
    "current_bottlenecks",
]

# field -> (deep-search bucket key, human label for the triage prompt)
_DIM_META = {
    "search_space_evidence": (
        "search_space",
        "a VAST SEARCH SPACE — combinatorial / high-dimensional / intractable to brute-force",
    ),
    "objective_function_evidence": (
        "objective",
        "a CLEAR, COMPUTABLE OBJECTIVE FUNCTION — success metric / loss / benchmark",
    ),
    "data_or_simulator_evidence": (
        "data",
        "a LEARNING/SEARCH FEEDBACK SIGNAL — public dataset, high-fidelity simulator, or automatic verifier",
    ),
    "current_bottlenecks": (
        "merged_top",
        "the best CURRENT NON-AI (incumbent) METHOD and its quantified bottleneck",
    ),
}
_DIM_EXTRACT_FN = {
    "search_space_evidence": extract_search_space_evidence,
    "objective_function_evidence": extract_objective_evidence,
    "data_or_simulator_evidence": extract_data_evidence,
    "current_bottlenecks": extract_bottleneck_evidence,
}
_DIM_SCHEMA = {
    "search_space_evidence": _SEARCH_SPACE_SCHEMA,
    "objective_function_evidence": _OBJECTIVE_SCHEMA,
    "data_or_simulator_evidence": _DATA_SCHEMA,
    "current_bottlenecks": _BOTTLENECK_SCHEMA,
}

_TRIAGE_SCHEMA = {
    "name": "agent2_paper_triage",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {"selected": {"type": "array", "items": {"type": "integer"}}},
        "required": ["selected"],
    },
}

_DEFAULT_INPUT_TOKEN_BUDGET = 30000  # ~120k chars; leaves room for reasoning output under a 49152 ctx


def _estimate_tokens(text: str) -> int:
    """Cheap, dependency-free token estimate (~4 chars/token)."""
    return len(text) // 4


def _input_token_budget(settings: ApiSettings) -> int:
    b = int(getattr(settings, "agent2_extract_input_token_budget", 0) or 0)
    return b if b > 0 else _DEFAULT_INPUT_TOKEN_BUDGET


def _hit_key(hit: VenueHit) -> str:
    return (getattr(hit, "source_id", "") or getattr(hit, "url", "")
            or getattr(hit, "title", "")).strip().lower()


def _thinking_arg(thinking_on: bool) -> bool | None:
    """Map a thinking-on flag to the _llm_extract enable_thinking arg: only send
    the kwarg when DISABLING thinking; None = leave the model default (on)."""
    return None if thinking_on else False


def _triage_input_budget(settings: ApiSettings) -> int:
    b = int(getattr(settings, "agent2_triage_input_token_budget", 0) or 0)
    return b if b > 0 else 12000


def _triage_one_call(items: list[tuple[int, str]], label: str,
                     settings: ApiSettings, topk: int) -> list[int]:
    """One triage LLM call over ``items`` = [(global_idx, "title\\nabstract"), ...].
    Returns the selected GLOBAL indices (deduped, in-range, ≤ topk). Triage is a
    pure selection task → thinking off by default (settings.agent2_triage_thinking)."""
    if not items:
        return []
    valid = {gi for gi, _ in items}
    listing = "\n\n".join(f"[{gi}] {body}" for gi, body in items)
    system = (
        "You screen candidate papers for ONE specific evidence dimension of an "
        "AI-tractability review. Pick the papers most likely to contain concrete "
        "evidence for that dimension — prefer on-topic, method-rich, recent work. "
        "Return only their ids."
    )
    user = (
        f"Evidence dimension to gather: {label}\n\n"
        f"Candidate papers (id: title + abstract excerpt):\n{listing}\n\n"
        f"Return JSON {{\"selected\": [ids]}} with the up to {topk} most relevant ids "
        f"(best first). Use ONLY ids shown above; include only ids plausibly relevant "
        f"to THIS dimension; if fewer than {topk} are relevant, return fewer."
    )
    res = _llm_extract(system_prompt=system, user_prompt=user,
                       schema=_TRIAGE_SCHEMA, settings=settings,
                       enable_thinking=_thinking_arg(settings.agent2_triage_thinking),
                       thinking_token_budget=settings.agent2_triage_thinking_budget)
    out: list[int] = []
    seen: set[int] = set()
    for x in (res.get("selected") or []):
        try:
            v = int(x)
        except (TypeError, ValueError):
            continue
        if v in valid and v not in seen:
            seen.add(v)
            out.append(v)
    return out[:topk]


def _llm_triage_papers(label: str, pool: list[VenueHit], settings: ApiSettings,
                       topk: int) -> list[int]:
    """Pick indices (into ``pool``) of the top-K papers most relevant to one
    dimension, from title+abstract. Length-aware: if the listing exceeds the
    triage token budget, split into batches → per-batch select → merge (final
    selection call). Raises on LLM failure (caller falls back to top-K by order)."""
    cap = int(settings.agent2_triage_abstract_chars)
    items = [
        (i, f"{h.title}\n{(getattr(h, 'abstract', '') or '').replace(chr(10), ' ')[:cap]}")
        for i, h in enumerate(pool)
    ]
    budget = _triage_input_budget(settings)
    if _estimate_tokens("\n\n".join(b for _, b in items)) <= budget:
        return _triage_one_call(items, label, settings, topk)
    # Over budget → batch the items, select per batch, then merge.
    batches: list[list[tuple[int, str]]] = []
    cur: list[tuple[int, str]] = []
    cur_tok = 0
    for it in items:
        t = _estimate_tokens(it[1])
        if cur and cur_tok + t > budget:
            batches.append(cur)
            cur, cur_tok = [], 0
        cur.append(it)
        cur_tok += t
    if cur:
        batches.append(cur)
    logger.info("triage %s: %d papers exceed budget → %d batches",
                label, len(items), len(batches))
    merged: list[int] = []
    for b in batches:
        merged.extend(_triage_one_call(b, label, settings, topk))
    if len(merged) <= topk:
        return merged
    # Final selection over the merged candidates.
    body_by_idx = {gi: body for gi, body in items}
    final_items = [(gi, body_by_idx[gi]) for gi in merged if gi in body_by_idx]
    return _triage_one_call(final_items, label, settings, topk)


def _batch_by_budget(packets: list[dict[str, Any]], budget: int) -> list[list[dict[str, Any]]]:
    """Greedily pack packets into batches whose formatted size stays ≤ budget
    tokens. A single oversized packet gets its own batch (truncation handled by
    the model's max_tokens / section caps upstream)."""
    batches: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_tok = 0
    for p in packets:
        ptok = _estimate_tokens(_format_papers_block([p]))
        if cur and cur_tok + ptok > budget:
            batches.append(cur)
            cur, cur_tok = [], 0
        cur.append(p)
        cur_tok += ptok
    if cur:
        batches.append(cur)
    return batches


def _synthesize_dimension(field: str, partials: list[str], canonical_problem: str,
                          domain: str, settings: ApiSettings) -> str:
    """Merge per-batch evidence notes for one dimension into a single paragraph."""
    partials = [p for p in partials if p and p.strip()]
    if not partials:
        return ""
    if len(partials) == 1:
        return partials[0]
    joined = "\n\n".join(f"[Notes {i}]\n{p}" for i, p in enumerate(partials, start=1))
    system = (
        "You merge partial evidence notes — each extracted from a different batch of "
        "papers on the SAME problem and SAME criterion — into ONE coherent paragraph "
        "(3-6 sentences). Do NOT add information beyond the notes; preserve concrete "
        "names / numbers / dataset names; drop redundancy. Preserve exact "
        "[SRC:<source_id>] citations and retain at most the two sources that most "
        "directly support the merged paragraph."
    )
    user = (
        f"Scientific problem: {canonical_problem}\nDomain: {domain}\n\n"
        f"Partial notes to merge:\n{joined}\n\n"
        f"Return JSON with a single key '{field}' containing the merged paragraph."
    )
    res = _llm_extract(system_prompt=system, user_prompt=user,
                       schema=_DIM_SCHEMA[field], settings=settings,
                       enable_thinking=_thinking_arg(settings.agent2_extract_thinking),
                       thinking_token_budget=settings.agent2_extract_thinking_budget)
    return str(res.get(field) or "").strip()


def _extract_with_budget(field: str, canonical_problem: str, domain: str,
                         packets: list[dict[str, Any]], settings: ApiSettings,
                         budget: int, *, dataset_hits: list[VenueHit] | None = None) -> str:
    """Run a dimension's extractor on its packets, batching + merging if the
    formatted input would exceed the token budget."""
    fn = _DIM_EXTRACT_FN[field]

    def _call(pkts: list[dict[str, Any]]) -> str:
        if field == "data_or_simulator_evidence":
            return fn(canonical_problem, domain, pkts, settings, dataset_hits=dataset_hits)
        return fn(canonical_problem, domain, pkts, settings)

    if not packets:
        # data dim can still extract from the dataset block alone; others need papers.
        if field == "data_or_simulator_evidence" and dataset_hits:
            return _call([])
        return ""
    if _estimate_tokens(_format_papers_block(packets)) <= budget:
        return _call(packets)
    batches = _batch_by_budget(packets, budget)
    logger.info("extract %s: %d papers exceed budget → %d batches",
                field, len(packets), len(batches))
    partials: list[str] = []
    for b in batches:
        try:
            partials.append(_call(b))
        except Exception as exc:
            logger.warning("batch extract %s crashed: %s", field, exc)
    return _synthesize_dimension(field, partials, canonical_problem, domain, settings)


def _run_routed(canonical_problem: str, domain: str, settings: ApiSettings,
                buckets: dict[str, Any], use_fulltext: bool,
                results: dict[str, str], flush) -> int:
    """Per-dimension triage → union fetch → batched extract. Fills ``results``
    for pending (empty) dimensions only; returns the fulltext_ok count."""
    from concurrent.futures import ThreadPoolExecutor

    pending = [f for f in _DIM_ORDER if not results.get(f)]
    if not pending:
        return 0
    topk = max(1, int(settings.agent2_triage_topk))
    pool_n = max(topk, int(settings.agent2_triage_pool))
    dataset_hits = [h for h in (buckets.get("data") or [])
                    if getattr(h, "venue_tier", "") == "dataset"]

    # 1. triage (parallel, 1 LLM call per pending dim)
    def _triage(field: str) -> tuple[str, list[VenueHit]]:
        bucket_key, label = _DIM_META[field]
        bucket = list(buckets.get(bucket_key) or [])
        if field == "data_or_simulator_evidence":
            bucket = [h for h in bucket if getattr(h, "venue_tier", "") != "dataset"]
        if not bucket:
            return field, []
        if len(bucket) <= topk:
            return field, bucket
        pool = bucket[:pool_n]
        idxs = _llm_triage_papers(label, pool, settings, topk)
        chosen = [pool[i] for i in idxs] if idxs else []
        if not chosen:
            raise RuntimeError(f"Evidence triage returned no valid papers for {field}; checkpoint retained")
        return field, chosen

    selected: dict[str, list[VenueHit]] = {}
    with ThreadPoolExecutor(max_workers=len(pending)) as pool_ex:
        for fut in [pool_ex.submit(_triage, f) for f in pending]:
            field, chosen = fut.result()
            selected[field] = chosen

    # 2. fetch fulltext for the union of all selected hits (deduped, once)
    union: dict[str, VenueHit] = {}
    for hits in selected.values():
        for h in hits:
            union[_hit_key(h)] = h
    union_hits = list(union.values())
    packets, fulltext_ok = fetch_paper_packets(
        union_hits, settings, use_fulltext=use_fulltext,
        canonical_problem=canonical_problem,
    )
    packet_by_key = {_hit_key(h): p for h, p in zip(union_hits, packets)}

    # 3. extract per dim (parallel; batched+merged inside if over budget)
    budget = _input_token_budget(settings)

    def _extract(field: str) -> tuple[str, str]:
        pkts = [packet_by_key[_hit_key(h)] for h in selected.get(field, [])
                if _hit_key(h) in packet_by_key]
        kw = {"dataset_hits": dataset_hits} if field == "data_or_simulator_evidence" else {}
        try:
            val = _extract_with_budget(field, canonical_problem, domain, pkts,
                                       settings, budget, **kw)
        except Exception as exc:
            logger.warning("extract %s crashed: %s", field, exc)
            val = ""
        return field, val

    with ThreadPoolExecutor(max_workers=len(pending)) as pool_ex:
        for fut in [pool_ex.submit(_extract, f) for f in pending]:
            field, val = fut.result()
            results[field] = val or ""
            flush()
    return fulltext_ok


# ---------------------------------------------------------------------------
# Public orchestrator
# ---------------------------------------------------------------------------

def extract_all_for_cluster(
    canonical_problem: str,
    domain: str,
    packets: list[dict[str, Any]],
    settings: ApiSettings,
    *,
    checkpoint_path: Path | None = None,
    data_hits: list[VenueHit] | None = None,
    buckets: dict[str, Any] | None = None,
    use_fulltext: bool = True,
) -> dict[str, str]:
    """Run the four extractions in parallel, with optional sub-checkpoint.

    When ``settings.agent2_evidence_routing`` is on AND ``buckets`` is given,
    each dimension is routed to its own deep-search bucket (triage → fetch →
    batched extract via ``_run_routed``); the shared ``packets`` arg is then
    ignored and the returned dict carries a ``fulltext_ok`` count. Otherwise
    the legacy shared-``packets`` path runs (all 4 dims read the same packets).

    The three Hassabis-criterion extractions plus the incumbent-bottleneck
    extraction are independent, so we dispatch them concurrently on a small
    thread pool (4 workers). The bottleneck extraction reuses the same
    merged_top paper packets — intro sections are where authors describe the
    limits of current methods, so no extra retrieval round is needed.

    If ``checkpoint_path`` is given, evidence already present in the
    checkpoint snapshot is reused without re-calling the LLM — and each new
    result is flushed back as soon as it completes, so a kill mid-extraction
    only loses the in-flight criterion. (Old 3-key checkpoints resume cleanly:
    the missing ``current_bottlenecks`` key simply stays pending.)

    Returns:
        {
          "search_space_evidence": str,
          "objective_function_evidence": str,
          "data_or_simulator_evidence": str,
          "current_bottlenecks": str,
          "extraction_status": "ok" | "partial" | "failed",
        }
    """
    from concurrent.futures import ThreadPoolExecutor
    from functools import partial

    # Resume from checkpoint if present
    snapshot: dict[str, Any] = {}
    cached: dict[str, str] = {}
    if checkpoint_path is not None:
        loaded = load_checkpoint(checkpoint_path)
        if loaded:
            snapshot = loaded
            cached = (loaded.get("evidence") or {})

    # The data extractor additionally consumes the deep-search ``data`` bucket
    # (Hugging Face datasets + data-descriptor papers) so dataset hits that
    # never reached the fulltext packets still inform the evidence.
    extractors = (
        ("search_space_evidence", extract_search_space_evidence),
        ("objective_function_evidence", extract_objective_evidence),
        ("data_or_simulator_evidence",
         partial(extract_data_evidence, dataset_hits=data_hits)),
        ("current_bottlenecks", extract_bottleneck_evidence),
    )
    results: dict[str, str] = {
        key: (cached.get(key) or "") for key, _ in extractors
    }

    pending = [(key, fn) for key, fn in extractors if not results.get(key)]

    n_dims = len(extractors)
    write_stage("extract_start", canonical_problem,
                topic_done=n_dims - len(pending), topic_total=n_dims,
                detail=f"resume={n_dims - len(pending)}/{n_dims}")

    def _flush() -> None:
        if checkpoint_path is None:
            return
        snapshot["evidence"] = {k: results.get(k, "") for k, _ in extractors}
        save_checkpoint(checkpoint_path, snapshot)

    routed = bool(getattr(settings, "agent2_evidence_routing", False)) and buckets is not None
    fulltext_ok_routed = 0
    if routed:
        fulltext_ok_routed = _run_routed(
            canonical_problem, domain, settings, buckets, use_fulltext,
            results, _flush,
        )
    elif pending:
        with ThreadPoolExecutor(max_workers=len(pending)) as pool:
            future_to_key = {
                pool.submit(fn, canonical_problem, domain, packets, settings): key
                for key, fn in pending
            }
            for future in future_to_key:
                key = future_to_key[future]
                try:
                    results[key] = future.result() or ""
                except Exception as exc:
                    logger.warning("extract %s crashed: %s", key, exc)
                    results[key] = ""
                _flush()

    ss = results.get("search_space_evidence", "")
    obj = results.get("objective_function_evidence", "")
    dat = results.get("data_or_simulator_evidence", "")
    bot = results.get("current_bottlenecks", "")

    filled = sum(1 for v in (ss, obj, dat, bot) if v)
    if filled == n_dims:
        status = "ok"
    elif filled == 0:
        status = "failed"
    else:
        status = "partial"

    write_stage("extract_done", canonical_problem,
                topic_done=filled, topic_total=n_dims,
                detail=f"status={status}")

    out = {
        "search_space_evidence": ss,
        "objective_function_evidence": obj,
        "data_or_simulator_evidence": dat,
        "current_bottlenecks": bot,
        "extraction_status": status,
    }
    if routed:
        out["fulltext_ok"] = fulltext_ok_routed
    return out
