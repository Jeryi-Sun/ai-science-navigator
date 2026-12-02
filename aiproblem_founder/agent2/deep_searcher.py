"""Criterion-aware multi-round deep search for Agent 2.

Drives an agentic LLM loop that collects paper evidence for each of Hassabis's
three criteria separately:

  - search_space  : combinatorial / high-dimensional solution space
  - objective     : clear, computable success metric
  - data          : public dataset or high-fidelity simulator

Control model (2026-06-07 rewrite — see ``PLANNER_FIX_HANDOFF.md``):

  The CRITERION and the allowed TOOL-SET each round are decided **in code**,
  not by the LLM. The LLM's only job is to craft the search ``query`` (plus
  ``dataset_source`` / ``journal_source_id`` when the chosen tool needs them).
  This is the fix for three measured defects: the LLM, left free, picked
  ``search_space`` 3-7x more than ``objective`` / ``data`` (collapsing the
  objective-dimension extraction rate to ~50%), leaned on
  ``openalex_broad_search`` alone, and finished after a median of 2 rounds.

  1. ``_LoopState.pick_criterion()`` picks the round's criterion = the least-
     covered, under-target, not-yet-exhausted one, with a minimum-attempts
     floor (``_MIN_ATTEMPTS_PER_CRITERION``) so a lucky broad hit can't end
     the loop after one round. This guarantees each criterion its fair share.
  2. Each criterion walks a per-criterion **escalation ladder** of tool rungs
     (``broad -> arxiv -> web`` for search_space/objective; ``broad ->
     {dataset_search, journal_search} -> web`` for data). The pointer advances
     when a rung makes no progress (or after 2 uses), so a ``broad_search``
     miss escalates instead of silently looking like a real ``refs=0``.
  3. The tool ladder is a SOFT floor: the LLM may substitute another tool from
     the current rung's allow-set (e.g. data-descriptor ``journal_search``);
     code only overrides when the LLM picks an off-ladder tool or ``finish``.
  4. Stop: the loop ends when every criterion is satisfied-and-attempted-K or
     exhausted (``pick_criterion()`` returns ``None``), or ``max_rounds`` caps
     it. LLM ``finish`` is moot (it's never in an allow-set, so it's
     overridden), which removes the premature-finish defect.
  5. The loop returns three buckets plus a ``merged_top`` list.

Falls back gracefully when no LLM key is available (returns empty buckets so
the caller can fall back to query templates or skip extraction).
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..agent1.retrievers import ArxivRetriever, SemanticScholarRetriever
from ..shared.http_utils import http_get, http_post_json
from ..shared.models import SourceRecord
from ..shared.settings import ApiSettings
from ..shared.stage_heartbeat import write_stage
from ..solved_agent._llm_retry import call_with_retry
from ..solved_agent.searcher import VenueHit, _fetch_candidates
from .dataset_sources import DATASET_SOURCES, run_dataset_search
from ..solved_agent.venues import (
    DATA_VENUE_SOURCE_IDS,
    TIER1_SOURCE_IDS,
    TIER2_SOURCE_IDS,
)
from ..solved_agent.web_searcher import merge_hits, search_via_web
from .cluster_checkpoint import (
    deserialize_buckets,
    load_checkpoint,
    save_checkpoint,
    serialize_buckets,
)

logger = logging.getLogger(__name__)


CRITERIA = ("search_space", "objective", "data")

# Minimum number of search rounds every criterion gets before the loop is
# allowed to drop it (unless its escalation ladder is exhausted first). Without
# this floor a single broad_search that over-fills one criterion would let the
# loop stop after ~3 rounds — re-introducing the premature-convergence defect.
_MIN_ATTEMPTS_PER_CRITERION = 2

# Per-criterion tool escalation ladder. Each rung is a tuple of *allowed* tools
# (the first is the default the planner is told to use). ``_build_ladder``
# filters tools that are unavailable for the current settings and drops empty
# rungs. The pointer advances one rung when a rung makes no progress toward the
# target (or after it's been used twice) so a broad_search miss escalates to
# arxiv -> web instead of looking like a real refs=0. The data ladder keeps
# ``openalex_journal_search`` reachable (data-descriptor journals feed the data
# extractor's [CANDIDATE DATASETS] block directly).
_LADDER_TEMPLATE: dict[str, list[tuple[str, ...]]] = {
    "search_space": [("openalex_broad_search",), ("arxiv_search",), ("web_search",)],
    "objective":    [("openalex_broad_search",), ("arxiv_search",), ("web_search",)],
    "data":         [
        ("openalex_broad_search",),
        ("dataset_search", "openalex_journal_search"),
        ("web_search",),
    ],
}


def _hit_key(h: VenueHit) -> str:
    """Dedup key matching ``merge_hits`` (doi -> url -> title, lowercased).

    Used for per-criterion bucket membership so bucket accounting agrees with
    the global ``merge_hits`` pool — the old code keyed buckets on
    ``source_id`` while the pool dedups on doi/url/title, a latent mismatch.
    """
    return (h.doi or "").lower() or (h.url or "").lower() or (h.title or "").lower()


def _build_ladder(settings: ApiSettings) -> dict[str, list[tuple[str, ...]]]:
    """Materialise the escalation ladder, dropping tools unavailable now.

    - ``web_search`` rung removed when there's no real OpenRouter key (it would
      no-op and waste a round).
    - ``dataset_search`` removed from the data rung when dataset search is off
      (``openalex_journal_search`` stays as the data-descriptor route).
    - any rung that ends up empty is dropped.
    """
    web_ok = bool(settings.web_search_api_key)
    dataset_ok = bool(settings.agent2_use_dataset_search)
    ladder: dict[str, list[tuple[str, ...]]] = {}
    for crit, rungs in _LADDER_TEMPLATE.items():
        built: list[tuple[str, ...]] = []
        for rung in rungs:
            tools = [
                t for t in rung
                if not (t == "web_search" and not web_ok)
                and not (t == "dataset_search" and not dataset_ok)
            ]
            if tools:
                built.append(tuple(tools))
        # Always keep at least the broad rung so a criterion is never born
        # already-exhausted.
        ladder[crit] = built or [("openalex_broad_search",)]
    return ladder


# ---------------------------------------------------------------------------
# Tool spec exposed to the planner LLM
# ---------------------------------------------------------------------------

def _venue_catalog(include_data_venues: bool = True) -> str:
    rows: list[str] = []
    for sid, name in TIER1_SOURCE_IDS.items():
        rows.append(f"  {sid} : {name} (Tier1)")
    for sid, name in TIER2_SOURCE_IDS.items():
        if sid not in TIER1_SOURCE_IDS:
            rows.append(f"  {sid} : {name} (Tier2)")
    if include_data_venues:
        for sid, name in DATA_VENUE_SOURCE_IDS.items():
            rows.append(f"  {sid} : {name} (Data-descriptor journal — use for 'data' criterion)")
    return "\n".join(rows)


_ACTION_SCHEMA: dict[str, Any] = {
    "name": "agent2_deep_search_action",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "thought": {
                "type": "string",
                "description": "Which Hassabis criterion still needs coverage, and what to try next.",
            },
            "tool": {
                "type": "string",
                "enum": [
                    "openalex_broad_search",
                    "openalex_tier_search",
                    "openalex_journal_search",
                    "arxiv_search",
                    "semantic_scholar_search",
                    "dataset_search",
                    "web_search",
                    "finish",
                ],
            },
            "criterion": {
                "type": "string",
                "enum": ["search_space", "objective", "data", "general"],
                "description": "Which Hassabis bucket the hits should fill. 'general' = broad sweep, distributed across buckets.",
            },
            "query": {
                "type": "string",
                "description": "Search query (empty when tool == finish).",
            },
            "journal_source_id": {
                "type": "string",
                "description": "OpenAlex source id like 'S137773608' (regular venue) or 'S2607323502' (Scientific Data, a data-descriptor journal good for the 'data' criterion); required when tool == openalex_journal_search, otherwise empty.",
            },
            "dataset_source": {
                "type": "string",
                "description": "Which dataset repository to query; required when tool == dataset_search, otherwise empty. One of: 'huggingface' (ML datasets, via hf-mirror), 'pdb' (protein/structural biology), 'ncbi' (GenBank sequence data). For cross-domain / non-bio data with no API here, use web_search instead.",
            },
        },
        "required": ["thought", "tool", "criterion", "query", "journal_source_id", "dataset_source"],
    },
}


# ---------------------------------------------------------------------------
# Loop state
# ---------------------------------------------------------------------------

@dataclass
class _LoopState:
    problem_name: str
    target_per_criterion: int
    rounds_used: int = 0
    candidates_per_criterion: dict[str, list[VenueHit]] = field(
        default_factory=lambda: {c: [] for c in CRITERIA}
    )
    all_candidates: list[VenueHit] = field(default_factory=list)
    queries_run: list[dict[str, str]] = field(default_factory=list)
    # --- code-driven control state (set/overridden in run_deep_search) ---
    # Per-criterion tool ladder; defaults to the full template, run_deep_search
    # replaces it with the settings-filtered ``_build_ladder(...)``.
    ladder: dict[str, list[tuple[str, ...]]] = field(
        default_factory=lambda: {c: list(rungs) for c, rungs in _LADDER_TEMPLATE.items()}
    )
    attempts_per_criterion: dict[str, int] = field(
        default_factory=lambda: {c: 0 for c in CRITERIA}
    )
    tool_idx: dict[str, int] = field(  # escalation rung pointer per criterion
        default_factory=lambda: {c: 0 for c in CRITERIA}
    )
    rung_used: dict[str, int] = field(  # uses of the current rung per criterion
        default_factory=lambda: {c: 0 for c in CRITERIA}
    )

    def coverage_lines(self) -> str:
        out = []
        for c in CRITERIA:
            n = len(self.candidates_per_criterion[c])
            marker = "satisfied" if n >= self.target_per_criterion else "STILL NEEDS COVERAGE"
            out.append(f"  {c:<13}: {n}/{self.target_per_criterion}   ← {marker}")
        return "\n".join(out)

    def all_satisfied(self) -> bool:
        return all(
            len(self.candidates_per_criterion[c]) >= self.target_per_criterion
            for c in CRITERIA
        )

    def is_exhausted(self, c: str) -> bool:
        """True when the criterion has walked past the last ladder rung."""
        return self.tool_idx[c] >= len(self.ladder[c])

    def current_rung(self, c: str) -> tuple[str, ...]:
        """The allow-set of tools for the criterion's current rung (clamped)."""
        idx = min(self.tool_idx[c], len(self.ladder[c]) - 1)
        return self.ladder[c][idx]

    def pick_criterion(self) -> str | None:
        """Pick the round's criterion in code (the heart of Fix A).

        Eligible = not exhausted AND (still under target OR below the
        min-attempts floor). Among eligible, prefer the least-covered, then the
        least-attempted (round-robin tie-break), then CRITERIA order. Returns
        ``None`` when nothing is eligible → the loop stops.
        """
        eligible = [
            c for c in CRITERIA
            if not self.is_exhausted(c)
            and (
                len(self.candidates_per_criterion[c]) < self.target_per_criterion
                or self.attempts_per_criterion[c] < _MIN_ATTEMPTS_PER_CRITERION
            )
        ]
        if not eligible:
            return None
        eligible.sort(key=lambda c: (
            len(self.candidates_per_criterion[c]),
            self.attempts_per_criterion[c],
            CRITERIA.index(c),
        ))
        return eligible[0]


# ---------------------------------------------------------------------------
# Planner LLM call
# ---------------------------------------------------------------------------

def _strip_markdown_fence(s: str) -> str:
    s = s.strip()
    if s.startswith("```"):
        first_newline = s.find("\n")
        if first_newline >= 0:
            s = s[first_newline + 1 :]
        if s.rstrip().endswith("```"):
            s = s.rstrip()[: -3].rstrip()
    return s.strip()


def _call_planner_llm(
    state: _LoopState,
    settings: ApiSettings,
    *,
    max_rounds: int,
    forced_criterion: str,
    allowed_tools: tuple[str, ...],
    default_tool: str,
) -> dict[str, Any] | None:
    if not settings.openrouter_api_key:
        return None

    def _candidate_line(h: VenueHit) -> str:
        tier = str(getattr(h, "venue_tier", "") or "other")
        cited_by = getattr(h, "cited_by_count", 0)
        venue = str(getattr(h, "venue", "") or "")
        title = str(getattr(h, "title", "") or "")
        return f"  - [{tier}] {cited_by}c {venue[:30]}: {title[:100]}"

    queries_block = (
        "(none yet)"
        if not state.queries_run
        else "\n".join(
            f"  - r{i + 1} [{q['tool']}/{q['criterion']}] {q['query'][:100]} → {q['got']} new"
            for i, q in enumerate(state.queries_run[-12:])
        )
    )
    cand_block = (
        "(no candidates collected yet)"
        if not state.all_candidates
        else "\n".join(_candidate_line(h) for h in state.all_candidates[:20])
    )

    dataset_tools_block = ""
    dataset_strategy = ""
    if settings.agent2_use_dataset_search:
        dataset_tools_block = (
            "  - dataset_search(query, criterion, dataset_source): search a "
            "public dataset repository for ready-to-use data (set "
            "criterion='data'). A matching dataset is direct evidence that "
            "training/eval data exists. Pick dataset_source by domain: "
            "'huggingface' (ML/NLP/vision datasets), 'pdb' "
            "(protein/structural biology), 'ncbi' (genomic/sequence data). "
            "For cross-domain / non-bio sciences with no repository here, use "
            "web_search to locate the domain's data portal.\n"
        )
        dataset_strategy = (
            " For the 'data' criterion specifically: try dataset_search with "
            "the dataset_source that fits the domain (huggingface for ML, "
            "pdb/ncbi for bio), AND "
            "openalex_journal_search against a data-descriptor journal such as "
            "Scientific Data (S2607323502), Data in Brief (S2481029507), "
            "GigaScience (S2735135405), or Earth System Science Data "
            "(S106909380). If repositories and journals all miss, use "
            "web_search to look for a domain-specific data repository — many "
            "fields (materials, clinical, astronomy) keep data in portals with "
            "no programmatic API. For THEORETICAL / algorithmic / mathematical "
            "problems there may be NO dataset at all — the feedback signal is "
            "an automatic VERIFIER. In that case skip the dataset repositories "
            "and use openalex_broad_search / arxiv_search / web_search for "
            "terms like 'formal verification', 'proof assistant', 'Lean Coq "
            "Isabelle', 'SAT SMT solver', 'exact / certified bound', "
            "'automated theorem proving' — finding such a verifier is just as "
            "strong 'data' evidence as a dataset."
        )

    system_prompt = (
        "You are a research librarian running an agentic multi-round search to "
        "collect evidence for a scientific problem against Demis Hassabis's "
        "three AI-tractability criteria:\n"
        "  1. search_space — combinatorial / high-dimensional solution space\n"
        "  2. objective    — clear, computable success metric or loss\n"
        "  3. data         — a learning/search feedback signal: public dataset "
        "/ benchmark, a high-fidelity simulator, OR an automatic verifier "
        "(proof checker, exact objective / certificate check, test oracle — "
        "the data-equivalent for theoretical / algorithmic problems)\n"
        "The criterion and the tool for THIS round are CHOSEN FOR YOU and given "
        "in the user message — your only job is to craft the best short query "
        "(and dataset_source / journal_source_id when the tool needs them). Echo "
        "back the locked criterion and tool in your JSON; do NOT pick 'finish'.\n\n"
        "Tools:\n"
        "  - openalex_broad_search(query, criterion): relevance search across "
        "ALL of OpenAlex — every venue, no AI/ML filter. THIS IS YOUR DEFAULT "
        "FIRST TOOL and works for every domain (clinical, materials, plasma, "
        "ecology, ...). Use it first for each criterion.\n"
        "  - openalex_tier_search(query, criterion): RESTRICTED to a whitelist "
        "of top AI/ML + Nature/Cell/Science venues AND requires AI/ML "
        "keywords. Only useful for AI-method papers in elite venues; it "
        "returns 0 for most domain-science problems, so DO NOT use it as the "
        "first tool — reach for it only to find high-impact AI work once "
        "broad search shows the topic has an AI angle.\n"
        "  - openalex_journal_search(query, criterion, journal_source_id): "
        "narrow search inside a single venue. Use when you suspect a specific "
        "journal (Nature/Science/NeurIPS/... or a data-descriptor journal) "
        "covers this topic.\n"
        "  - arxiv_search(query, criterion): arXiv preprints — great for "
        "ML/CS/physics/math; weak for clinical/bio/applied fields (not on "
        "arXiv). Good complement to openalex_broad_search.\n"
        "  - semantic_scholar_search(query, criterion): Semantic Scholar "
        "graph. NOTE: heavily rate-limited (no API key) and frequently fails "
        "with HTTP 429 — use SPARINGLY, only when OpenAlex + arXiv both miss.\n"
        f"{dataset_tools_block}"
        "  - web_search(query, criterion): citation-enabled semantic web "
        "search. Expensive (LLM-backed). Use ONLY when the scholar tools "
        "above have failed to find evidence for the current criterion.\n"
        "  - finish: stop the loop.\n\n"
        "QUERY STYLE — CRITICAL: use SHORT keyword queries of 3-6 content "
        "words (the core noun phrase of the problem). OpenAlex/arXiv treat "
        "extra words as soft constraints; long 8-12 word queries that pile up "
        "many specific terms routinely return 0 hits. Start broad and short, "
        "then narrow only if you get too many irrelevant hits.\n\n"
        "Tool escalation across rounds is handled automatically by the search "
        "harness; just craft the strongest short query for the criterion + tool "
        "you are given this round."
        f"{dataset_strategy}\n\n"
        "Return ONLY a single JSON object with keys: thought, tool, criterion, "
        "query, journal_source_id, dataset_source. Do NOT wrap in markdown "
        "fences. journal_source_id must be the empty string \"\" unless tool "
        "== openalex_journal_search. dataset_source must be the empty string "
        "\"\" unless tool == dataset_search (then one of: huggingface, "
        "pdb, ncbi). criterion must be one of: search_space, objective, data, "
        "general."
    )

    allowed_list = ", ".join(allowed_tools)
    directive = (
        "=== THIS ROUND IS LOCKED (decided by the harness, not you) ===\n"
        f"  criterion = {forced_criterion}   (set the 'criterion' field to EXACTLY this)\n"
        f"  tool      = {default_tool}   (use this; you MAY substitute another tool "
        f"ONLY from this round's allow-set: [{allowed_list}])\n"
        f"Craft the strongest SHORT (3-6 content words) query for the "
        f"'{forced_criterion}' criterion of this problem. Do NOT choose 'finish' and "
        "do NOT switch to a criterion or tool outside the locked set above.\n"
        "===============================================================\n\n"
    )

    user_prompt = (
        f"Scientific problem:\n  {state.problem_name}\n\n"
        f"{directive}"
        f"Round budget: {state.rounds_used}/{max_rounds} rounds used.\n\n"
        f"Coverage so far (target N={state.target_per_criterion} per criterion):\n"
        f"{state.coverage_lines()}\n\n"
        f"Recent queries (last 12):\n{queries_block}\n\n"
        f"Top candidates collected so far ({len(state.all_candidates)} total):\n{cand_block}\n\n"
        f"Venue catalog (use S-ids for openalex_journal_search):\n{_venue_catalog()}\n\n"
        "Return a single JSON object describing the next action."
    )

    payload = {
        "model": settings.deep_search_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": settings.agent2_temperature,
        "max_tokens": max(settings.judge_max_tokens, 800),
        "response_format": {"type": "json_schema", "json_schema": _ACTION_SCHEMA},
        "stream": False,
    }
    # Reproducible planner queries for controlled A/B (same seed → same buckets,
    # so a downstream knob like thinking_token_budget is the only variable).
    if getattr(settings, "agent2_seed", 0) and settings.agent2_seed > 0:
        payload["seed"] = int(settings.agent2_seed)
    # Cap the planner's reasoning (vLLM thinking_token_budget; needs the server
    # started with --reasoning-config "{}"). The criterion + tool are locked by
    # the harness, so the planner only needs to emit a short query — long
    # reasoning here is the biggest wasted cost (~54% of per-cluster wall time).
    _planner_budget = getattr(settings, "agent2_planner_thinking_budget", 0)
    if _planner_budget and _planner_budget > 0:
        payload["thinking_token_budget"] = int(_planner_budget)
    headers = {
        "Authorization": f"Bearer {settings.openrouter_api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": settings.user_agent,
    }

    def _one_call() -> dict[str, Any]:
        raw = http_post_json(
            settings.openrouter_endpoint, payload, headers=headers,
            timeout=settings.llm_timeout_seconds,
        )
        if not raw:
            raise ValueError("planner LLM returned empty body")
        resp = json.loads(raw)
        choices = resp.get("choices") or []
        if not choices:
            raise ValueError(f"planner LLM response had no choices: {str(resp)[:200]!r}")
        message = choices[0].get("message", {}) or {}
        content = message.get("content")
        # Reasoning models may put the JSON in
        # reasoning_content when content is empty.
        if not (isinstance(content, str) and content.strip()):
            content = message.get("reasoning_content") or ""
        if not content:
            raise ValueError("planner LLM returned empty content+reasoning")
        stripped = _strip_markdown_fence(content) if isinstance(content, str) else content
        if isinstance(stripped, str):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as je:
                raise ValueError(f"planner LLM JSON parse failed; raw={stripped[:200]!r}") from je
        else:
            parsed = stripped
        if not isinstance(parsed, dict):
            raise ValueError(f"planner LLM returned non-dict: {str(parsed)[:200]!r}")
        return parsed

    try:
        return call_with_retry(_one_call, label="agent2_deep_search_planner")
    except Exception as exc:
        # Planner failure is non-fatal: the run_deep_search loop treats a
        # None action as "stop here" and returns whatever buckets were
        # collected so far. The pipeline-level cluster handler still gets
        # to evaluate whether any evidence was gathered (and surface a
        # zero-evidence cluster as a real "no evidence" signal, not a stub).
        logger.warning(
            "agent2 deep-search planner gave up after retries: %s", exc,
        )
        return None


# ---------------------------------------------------------------------------
# Tool execution
# ---------------------------------------------------------------------------

def _source_record_to_venue_hit(rec: SourceRecord) -> VenueHit:
    """Adapt agent1's SourceRecord shape to solved_agent's VenueHit shape.

    arxiv / semantic_scholar return SourceRecord; the rest of the pipeline
    (merge_hits, fulltext fetcher, dossier_builder.build_references) speaks
    VenueHit. Map missing fields to sane defaults — venue_tier='other',
    cited_by_count from rec.score when present, year and DOI best-effort.
    """
    raw = rec.raw or {}
    doi = ""
    # Semantic Scholar carries DOI in externalIds; arXiv has it occasionally.
    if isinstance(raw, dict):
        ext = raw.get("externalIds") or {}
        if isinstance(ext, dict):
            doi = (ext.get("DOI") or "").lower()
    venue = (raw.get("venue") if isinstance(raw, dict) else "") or rec.source.title()
    # Classify against the tier whitelist when we have something to compare
    # to (S2 sometimes carries the OpenAlex venue name).
    tier = "other"
    if venue:
        # try matching by name fragment
        v_lower = venue.lower()
        for sid, name in {**TIER1_SOURCE_IDS, **TIER2_SOURCE_IDS}.items():
            if name.lower() in v_lower or v_lower in name.lower():
                tier = "tier1" if sid in TIER1_SOURCE_IDS else "tier2"
                break
    return VenueHit(
        title=rec.title,
        url=rec.url or rec.source_id,
        year=rec.published_year,
        venue=venue,
        venue_tier=tier,
        source_id=rec.source_id or rec.url,
        cited_by_count=int(rec.score or 0),
        abstract=rec.abstract,
        doi=doi,
        raw=raw if isinstance(raw, dict) else {},
    )


def _arxiv_search(query: str, settings: ApiSettings, *, limit: int = 25) -> list[VenueHit]:
    """Run arXiv search and adapt records to VenueHit.

    Per-tool transient failures (timeouts, malformed XML, rate-limit) are
    surfaced as zero-hit rounds so the planner can pick a different tool;
    we log with full traceback so a systemic outage shows up in agent2.log.
    Re-raising here would abort the whole cluster on a single hiccup, which
    is too aggressive — the planner is *designed* to handle empty rounds.
    """
    try:
        retriever = ArxivRetriever(settings)
        records = retriever.search(query, limit=limit)
    except Exception:
        logger.exception("arxiv_search failed (query=%r)", query[:80])
        return []
    return [_source_record_to_venue_hit(r) for r in records if r.abstract]


def _semantic_scholar_search(
    query: str, settings: ApiSettings, *, limit: int = 25,
) -> list[VenueHit]:
    """Run Semantic Scholar search and adapt records to VenueHit.

    Same per-tool soft-fail policy as ``_arxiv_search``: log with traceback
    and return empty; planner switches tools rather than abort.
    """
    try:
        retriever = SemanticScholarRetriever(settings)
        records = retriever.search(query, limit=limit)
    except Exception:
        logger.exception("semantic_scholar_search failed (query=%r)", query[:80])
        return []
    return [_source_record_to_venue_hit(r) for r in records if r.abstract]


# Dataset-source adapters (Hugging Face / PDB / NCBI) live in
# ``dataset_sources.py``; the ``dataset_search`` tool dispatches via
# ``run_dataset_search`` against the ``DATASET_SOURCES`` registry.


def _run_tool(
    action: dict[str, Any],
    settings: ApiSettings,
    *,
    min_year: int,
    per_page: int = 25,
) -> list[VenueHit]:
    tool = action.get("tool", "")
    query = (action.get("query") or "").strip()

    if tool == "openalex_broad_search":
        if not query:
            return []
        return _fetch_candidates(
            query, settings, min_year=min_year, per_page=per_page, broad=True,
        )

    if tool == "openalex_tier_search":
        if not query:
            return []
        return _fetch_candidates(
            query, settings, min_year=min_year, per_page=per_page,
        )

    if tool == "openalex_journal_search":
        sid = (action.get("journal_source_id") or "").strip().upper()
        if not query or not sid:
            return []
        known = sid in TIER1_SOURCE_IDS or sid in TIER2_SOURCE_IDS or sid in DATA_VENUE_SOURCE_IDS
        if not known:
            logger.warning("planner asked for unknown source_id %r", sid)
            return []
        return _fetch_candidates(
            query, settings, min_year=min_year, per_page=per_page,
            source_ids=[sid], require_ai_terms=False,
        )

    if tool == "arxiv_search":
        if not query:
            return []
        return _arxiv_search(query, settings, limit=per_page)

    if tool == "semantic_scholar_search":
        if not query:
            return []
        return _semantic_scholar_search(query, settings, limit=per_page)

    if tool == "dataset_search":
        if not query or not settings.agent2_use_dataset_search:
            return []
        source = (action.get("dataset_source") or "huggingface").strip().lower()
        return run_dataset_search(source, query, settings, limit=per_page)

    if tool == "web_search":
        if not query or not settings.web_search_api_key:
            return []
        return search_via_web(query, settings, limit=per_page)

    return []


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def _merged_top(state: _LoopState, n: int) -> list[VenueHit]:
    """Pick the top-N hits to fetch fulltext for, across all criterion buckets.

    RELEVANCE DOMINATES. ``all_candidates`` preserves discovery order
    (``merge_hits`` is stable) and OpenAlex broad search returns hits in
    relevance order, so the pool is already most-relevant-first. We take it AS
    IS — no venue-tier float, no citation re-sort.

    Two earlier orderings actively hurt extraction on broad-domain problems:
      - ``cited_by_count`` sort surfaced famous-but-off-topic papers.
      - floating Tier1/Tier2 to the front surfaced authoritative-but-off-topic
        Nature/Cell/Science papers (e.g. a silicon-photonics roadmap for a
        plasma problem) above the on-topic 'other'-tier papers.
    In both cases the LLM extractor read off-topic papers and correctly
    returned empty evidence. Pure relevance order fixes it. See
    [[project-agent2-deepsearch-tuning]].

    Discovery order stays relevance-dominant under the 2026-06-07 escalation
    rewrite: ``openalex_broad_search`` is rung-0 for every criterion, so the
    early rounds are all broad (relevance-ranked) and land first in
    ``all_candidates``; lower-relevance arxiv/web rungs only run *after* broad
    misses, so they arrive later and don't crowd the top-N.
    """
    return list(state.all_candidates)[:n]


def run_deep_search(
    problem_name: str,
    settings: ApiSettings,
    *,
    max_rounds: int = 10,
    min_year: int = 2018,
    per_round_per_page: int = 25,
    target_per_criterion: int = 3,
    top_n: int = 5,
    checkpoint_path: Path | None = None,
) -> dict[str, list[VenueHit]]:
    """Run the criterion-aware deep search.

    Returns ``{"search_space": [...], "objective": [...], "data": [...],
    "merged_top": [...], "rounds_used": int}``. ``merged_top`` is the top-N
    cross-criterion candidates the caller should fetch full text for.

    If ``checkpoint_path`` is given, the function (1) tries to load a
    previously-flushed ``buckets`` block from there and resume from
    ``rounds_used``; (2) re-flushes the buckets after every successful round
    so a crash mid-cluster can pick up where it left off.

    No LLM key → returns empty buckets and rounds_used=0; caller should fall
    back to a non-LLM path.
    """
    empty = {c: [] for c in CRITERIA} | {"merged_top": [], "rounds_used": 0, "queries_run": []}
    if not problem_name.strip():
        return empty
    if not settings.openrouter_api_key:
        logger.info("agent2 deep-search: no LLM key, returning empty buckets")
        return empty

    state = _LoopState(
        problem_name=problem_name,
        target_per_criterion=target_per_criterion,
    )
    state.ladder = _build_ladder(settings)

    # -- Resume from sub-checkpoint if present --
    snapshot: dict[str, Any] = {}
    if checkpoint_path is not None:
        loaded = load_checkpoint(checkpoint_path)
        if loaded and isinstance(loaded.get("buckets"), dict):
            buckets = deserialize_buckets(loaded["buckets"])
            state.candidates_per_criterion = {
                c: list(buckets[c]) for c in CRITERIA
            }
            # Reconstruct the global candidate pool by merging the three buckets.
            seed: list[VenueHit] = []
            for c in CRITERIA:
                seed.extend(state.candidates_per_criterion[c])
            state.all_candidates = merge_hits(seed)
            state.rounds_used = int(buckets.get("rounds_used") or 0)
            state.queries_run = list(loaded.get("queries_run") or [])
            # Restore code-driven control state (escalation pointers + attempt
            # counts). Persisted explicitly rather than replayed from
            # queries_run, whose 'got' is added_global (the wrong variable) and
            # whose legacy 'general' entries predate code-driven criteria.
            lc = loaded.get("loop_control") or {}
            for c in CRITERIA:
                state.attempts_per_criterion[c] = int((lc.get("attempts") or {}).get(c, 0))
                state.tool_idx[c] = int((lc.get("tool_idx") or {}).get(c, 0))
                state.rung_used[c] = int((lc.get("rung_used") or {}).get(c, 0))
            snapshot = loaded
            if state.rounds_used >= max_rounds:
                logger.info(
                    "deep-search resume: already used %d/%d rounds, skipping planner",
                    state.rounds_used, max_rounds,
                )
                return {
                    "search_space": state.candidates_per_criterion["search_space"],
                    "objective":    state.candidates_per_criterion["objective"],
                    "data":         state.candidates_per_criterion["data"],
                    "merged_top":   _merged_top(state, top_n),
                    "rounds_used":  state.rounds_used,
                    "queries_run":  list(state.queries_run),
                }
            logger.info("deep-search resume from checkpoint: rounds_used=%d, "
                        "candidates=%d", state.rounds_used,
                        len(state.all_candidates))

    def _flush() -> None:
        if checkpoint_path is None:
            return
        snapshot["canonical_problem"] = problem_name
        snapshot["buckets"] = serialize_buckets({
            "search_space": state.candidates_per_criterion["search_space"],
            "objective":    state.candidates_per_criterion["objective"],
            "data":         state.candidates_per_criterion["data"],
            "merged_top":   _merged_top(state, top_n),
            "rounds_used":  state.rounds_used,
        })
        # Persist the planner trajectory so --resume restores it (otherwise a
        # mid-cluster kill would drop the pre-kill query/thought history).
        snapshot["queries_run"] = [dict(q) for q in state.queries_run]
        # Persist code-driven control state so escalation/attempt accounting
        # survives a mid-cluster kill (see the resume block above).
        snapshot["loop_control"] = {
            "tool_idx": dict(state.tool_idx),
            "attempts": dict(state.attempts_per_criterion),
            "rung_used": dict(state.rung_used),
        }
        save_checkpoint(checkpoint_path, snapshot)

    write_stage("deep_search_start", problem_name,
                topic_done=state.rounds_used, topic_total=max_rounds,
                detail=f"target_per_criterion={target_per_criterion}")

    for round_no in range(state.rounds_used + 1, max_rounds + 1):
        # --- Fix A: code picks the criterion (least-covered / under-attempted) ---
        criterion = state.pick_criterion()
        if criterion is None:
            logger.info("  -> all criteria satisfied or exhausted, stopping at round %d", round_no)
            break

        # --- Fix B: code picks the criterion's current escalation rung ---
        rung = state.current_rung(criterion)        # allow-set of tools for this rung
        default_tool = rung[0]

        action = _call_planner_llm(
            state, settings, max_rounds=max_rounds,
            forced_criterion=criterion, allowed_tools=rung, default_tool=default_tool,
        )
        if not action:
            logger.warning("agent2 planner returned no action; stopping at round %d", round_no)
            break

        # The planner only crafts the query (+ dataset_source / journal_source_id).
        # Force the criterion, and override the tool unless the planner picked a
        # valid in-rung substitute. This also neutralises any LLM 'finish'.
        action["criterion"] = criterion
        llm_tool = action.get("tool", "")
        tool = llm_tool if llm_tool in rung else default_tool
        action["tool"] = tool
        query = action.get("query", "")
        thought = action.get("thought", "")
        logger.info(
            "agent2 deep-search r%d/%d  crit=%s  rung=%s  tool=%s  q=%r  thought=%r",
            round_no, max_rounds, criterion, "/".join(rung), tool,
            query[:80], thought[:120],
        )
        write_stage("deep_search_round", problem_name,
                    topic_done=round_no, topic_total=max_rounds,
                    detail=f"{tool}/{criterion}")

        new_hits = _run_tool(
            action, settings, min_year=min_year, per_page=per_round_per_page
        )
        # Merge into the global pool (stable; dedups doi -> url -> title).
        before = len(state.all_candidates)
        state.all_candidates = merge_hits(state.all_candidates, new_hits)
        added_global = len(state.all_candidates) - before

        # Assign genuinely-new hits to the criterion bucket, keyed the SAME way
        # merge_hits dedups (so bucket accounting agrees with the global pool).
        bucket = state.candidates_per_criterion[criterion]
        bucket_keys = {_hit_key(h) for h in bucket}
        delta = 0
        for h in new_hits:
            k = _hit_key(h)
            if k and k not in bucket_keys:
                bucket.append(h)
                bucket_keys.add(k)
                delta += 1

        state.attempts_per_criterion[criterion] += 1
        state.rung_used[criterion] += 1
        state.queries_run.append({
            "round": round_no, "tool": tool, "criterion": criterion,
            "query": query, "thought": thought, "got": added_global,
        })
        logger.info(
            "  -> +%d new global, +%d to %s bucket (total global %d, attempts %d, rung_idx %d)",
            added_global, delta, criterion, len(state.all_candidates),
            state.attempts_per_criterion[criterion], state.tool_idx[criterion],
        )

        # --- Fix B/C: escalate to the next rung when this one stops helping ---
        # No new bucket hits this round, OR the rung has been used twice and the
        # criterion is still under target (handles a tool that dribbles dups).
        # A criterion is only "searched out" once its ladder is fully walked
        # (is_exhausted) — then pick_criterion stops choosing it.
        under_target = len(bucket) < state.target_per_criterion
        if delta == 0 or (state.rung_used[criterion] >= 2 and under_target):
            state.tool_idx[criterion] += 1
            state.rung_used[criterion] = 0

        state.rounds_used = round_no
        _flush()

    write_stage("deep_search_done", problem_name,
                topic_done=state.rounds_used, topic_total=max_rounds,
                detail=f"global={len(state.all_candidates)}")

    return {
        "search_space": state.candidates_per_criterion["search_space"],
        "objective":    state.candidates_per_criterion["objective"],
        "data":         state.candidates_per_criterion["data"],
        "merged_top":   _merged_top(state, top_n),
        "rounds_used":  state.rounds_used,
        "queries_run":  list(state.queries_run),
    }
