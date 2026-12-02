from __future__ import annotations

import os
import shlex
from dataclasses import dataclass
from pathlib import Path


# settings.py lives at aiproblem_founder/shared/settings.py
# → .parent        = aiproblem_founder/shared/
# → .parent.parent = aiproblem_founder/
# → .parent.parent.parent = <project root> (where .env lives)
ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_ENV_FILE = ROOT / ".env"


def _parse_env_line(line: str) -> tuple[str, str] | None:
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    if stripped.startswith("export "):
        stripped = stripped[len("export ") :].strip()
    if "=" not in stripped:
        return None
    key, value = stripped.split("=", 1)
    key = key.strip()
    value = value.strip()
    if not key:
        return None
    try:
        parts = shlex.split(value, comments=False, posix=True)
        value = parts[0] if parts else ""
    except ValueError:
        value = value.strip('"').strip("'")
    return key, value


def load_env_file(path: str | Path | None = None, override: bool = False) -> dict[str, str]:
    env_path = Path(path) if path else DEFAULT_ENV_FILE
    if not env_path.exists():
        return {}

    loaded: dict[str, str] = {}
    for line in env_path.read_text(encoding="utf-8").splitlines():
        parsed = _parse_env_line(line)
        if parsed is None:
            continue
        key, value = parsed
        loaded[key] = value
        if override or key not in os.environ:
            os.environ[key] = value
    return loaded


def _get_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _get_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _get_float(name: str, default: float) -> float:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _get_optional(name: str) -> str | None:
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        return None
    return value.strip()


def _mask_secret(value: str | None) -> str | None:
    if not value:
        return None
    return "********"


@dataclass(frozen=True)
class ApiSettings:
    user_agent: str = "aiproblem-founder/0.1"
    timeout_seconds: float = 20.0
    retries: int = 1
    include_demo_fallback: bool = False
    openalex_endpoint: str = "https://api.openalex.org"
    openalex_email: str | None = None
    openalex_api_key: str | None = None
    openalex_api_key2: str | None = None
    openalex_api_key3: str | None = None
    openalex_api_key4: str | None = None
    openalex_api_key5: str | None = None
    openalex_api_key6: str | None = None
    openalex_api_key7: str | None = None
    arxiv_endpoint: str = "https://export.arxiv.org/api/query"
    semantic_scholar_endpoint: str = "https://api.semanticscholar.org/graph/v1/paper/search"
    semantic_scholar_api_key: str | None = None
    judge_provider: str = "openrouter"
    openrouter_endpoint: str = ""
    openrouter_api_key: str | None = None
    web_search_api_key: str | None = None
    web_search_endpoint: str = ""
    web_search_model: str = ""
    openrouter_model: str = ""
    llm_omit_parameters: str = ""
    openrouter_review_model: str | None = None
    deep_search_model: str = ""
    # Fixed sampling seed for all Solved-Agent LLM calls.  The evidence packet
    # remains the authoritative resume boundary even when a provider is only
    # best-effort deterministic.
    solved_seed: int = 20260807
    openrouter_site_url: str | None = None
    openrouter_app_name: str = "AI Problem Observatory"
    judge_temperature: float = 0.0
    # Some OpenAI-compatible relays/models reject the temperature field even
    # when it is zero. Keep omission explicit and provenance-visible instead
    # of retrying with a silently changed request.
    judge_send_temperature: bool = True
    # Local reasoning-model controls. Hosted providers keep the historical
    # default (thinking enabled); vLLM runs can explicitly disable or cap it.
    judge_thinking: bool = True
    judge_thinking_budget: int = 0
    # Fallback when AIPROBLEM_JUDGE_MAX_TOKENS is unset. Must stay generous:
    # reasoning models burn thousands of hidden reasoning
    # tokens before emitting content — 1200 used to truncate output to empty
    # The default output budget is 12000 tokens.
    judge_max_tokens: int = 12000
    llm_timeout_seconds: float = 60.0
    # benchmark_agent
    benchmark_concurrency: int = 4
    benchmark_max_papers: int = 500
    benchmark_max_tokens: int = 12000
    benchmark_retry_forever: bool = False
    # agent2 (evidence collection — deep-search + 3-criterion extraction)
    # Reasoning models spend a large, variable token
    # budget on hidden reasoning before the final JSON. On a 5-paper fulltext
    # extraction context, 4000 truncates the answer to empty → status=failed
    # dossiers with full buckets. Match the judge's 12000 safe ceiling.
    agent2_max_tokens: int = 12000
    agent2_top_n_papers: int = 5
    agent2_max_rounds: int = 10
    agent2_target_per_criterion: int = 3
    # Sampling temperature for evidence planning and criterion-specific extraction.
    agent2_temperature: float = 0.0
    # agent2 evidence routing (2026-06-10): when True, each of the 4 extraction
    # dimensions reads papers triaged from ITS OWN deep-search criterion bucket
    # (search_space / objective / data / merged_top-for-bottleneck) instead of
    # all sharing the global merged_top top-5. Per dimension: LLM-triage the
    # bucket's abstracts → pick top-K → fetch fulltext for the picks → extract
    # (batched if the token budget is exceeded). False = legacy shared-packets
    # path. See agent2/README.md.
    agent2_evidence_routing: bool = True
    agent2_triage_topk: int = 8          # papers deep-read per dimension
    agent2_triage_pool: int = 40         # bucket papers shown to the triage LLM
    # Input-token budget for one extraction call (chars/4 estimate). 0 = auto
    # (~30000, leaving room for the reasoning output under a 49152 ctx). When a
    # dimension's selected fulltext exceeds this, extraction is batched + merged.
    agent2_extract_input_token_budget: int = 0
    # Per-section fulltext char caps fed to extraction (2026-06-10; raised from
    # the old 2500/4000/1500 — measured real intros are 2000-5500 chars, so 2500
    # truncated 35-54%). Passed by fetch_paper_packets to fetch_paper_sections.
    agent2_intro_max: int = 6000
    agent2_methods_max: int = 8000
    agent2_results_max: int = 3000
    # Hard wall-clock cap for one PDF download+conversion attempt in Agent 2.
    # The download layer has socket timeouts, but pymupdf4llm.to_markdown can
    # spin on pathological PDFs. Keep this finite so one paper cannot stall a
    # whole shard.
    agent2_fulltext_timeout_seconds: float = 90.0
    # If whole-PDF markdown conversion times out, retry only the first N pages,
    # then fall back to native PyMuPDF text for those pages. This preserves
    # introduction/setup evidence without letting long reviews monopolize a
    # worker. Set 0 to disable page-limited fallback.
    agent2_fulltext_fallback_pages: int = 20
    # Persistent cache for successfully extracted fulltext sections. This is a
    # quality-preserving speed knob: cache hits return the same intro/methods/
    # results extracted previously for the same paper and section caps, while
    # all-empty failures are never cached.
    agent2_fulltext_cache_dir: str = "runs/agent2/fulltext_cache"
    # When OpenAlex / retrieval connectivity is temporarily unavailable (429,
    # proxy outage, DNS failure), Agent 2 should usually wait and continue
    # instead of exiting with phase=aborted and requiring manual --resume.
    agent2_auto_recover_network: bool = False
    agent2_recovery_probe_seconds: float = 300.0
    # Portable/distributed workers require claim-to-reference closure. When
    # enabled, extraction cites exact source IDs and persists only 4-8 cited
    # references. Historical runs keep the backward-compatible default off.
    agent2_require_citations: bool = False
    # Abstract chars shown per paper in the triage (paper-selection) prompt.
    agent2_triage_abstract_chars: int = 1200
    # Input-token budget for ONE triage call (chars/4). 0 = auto (~12000). When
    # the triage listing exceeds it, triage is split into batches → per-batch
    # select → merge (final selection call). Mirrors extract batching.
    agent2_triage_input_token_budget: int = 0
    # Reasoning toggles. Triage is a selection task that
    # needs no chain-of-thought → off makes it ~100x cheaper and avoids timeouts;
    # extraction keeps thinking for synthesis quality. Sent as the request's
    # chat_template_kwargs.enable_thinking (ignored by non-reasoning models).
    agent2_triage_thinking: bool = False
    agent2_extract_thinking: bool = True
    # Per-request reasoning-token caps (vLLM `thinking_token_budget`; needs the
    # server launched with `--reasoning-config "{}"`). Caps the <think> block so
    # extraction reasoning can't run away — measured 1465→497 completion tokens
    # at budget 200. 0 = no cap. Only sent when thinking is ON and value > 0;
    # non-vLLM backends don't understand it → keep 0 there.
    agent2_extract_thinking_budget: int = 1024
    agent2_triage_thinking_budget: int = 0
    # Same cap for the deep-search planner's reasoning. The planner's actual job
    # each round is tiny (the criterion + tool are LOCKED by the harness — it only
    # crafts a 3-6 word query), yet uncapped it burns ~88s/call thinking and is
    # ~54% of per-cluster wall time. Capping it is the single biggest speedup.
    agent2_planner_thinking_budget: int = 1024
    # Sampling seed for reproducible LLM calls (vLLM/OpenAI `seed`). 0 = off
    # (non-deterministic). Set >0 for controlled A/B experiments where the only
    # intended variable is another knob (e.g. thinking_token_budget).
    agent2_seed: int = 0
    # agent2 dataset-availability search (Hassabis `data` criterion): when on,
    # the deep-search planner can query Hugging Face Datasets + data-descriptor
    # journals (Scientific Data, Data in Brief, ...) for the `data` bucket.
    agent2_use_dataset_search: bool = True
    # Default to the hf-mirror.com mirror: the dev server has direct egress to
    # the mirror but NOT to huggingface.co (blocked outbound). The mirror also
    # supports HTTP proxies (it 308-redirects back to huggingface.co).
    # Override with AIPROBLEM_HUGGINGFACE_DATASETS_ENDPOINT or HF_ENDPOINT.
    huggingface_datasets_endpoint: str = "https://huggingface.co/api/datasets"
    rcsb_search_endpoint: str = "https://search.rcsb.org/rcsbsearch/v2/query"
    ncbi_eutils_endpoint: str = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

    @classmethod
    def from_env(
        cls,
        env_file: str | Path | None = None,
        override_env_file: bool = False,
        user_agent: str | None = None,
        timeout_seconds: float | None = None,
        retries: int | None = None,
        include_demo_fallback: bool | None = None,
    ) -> "ApiSettings":
        load_env_file(env_file, override=override_env_file)
        return cls(
            user_agent=user_agent or os.environ.get("AIPROBLEM_USER_AGENT", cls.user_agent),
            timeout_seconds=timeout_seconds if timeout_seconds is not None else _get_float("AIPROBLEM_API_TIMEOUT", cls.timeout_seconds),
            retries=retries if retries is not None else _get_int("AIPROBLEM_API_RETRIES", cls.retries),
            include_demo_fallback=(
                include_demo_fallback
                if include_demo_fallback is not None
                else _get_bool("AIPROBLEM_INCLUDE_DEMO_FALLBACK", cls.include_demo_fallback)
            ),
            openalex_endpoint=os.environ.get("AIPROBLEM_OPENALEX_ENDPOINT", cls.openalex_endpoint),
            openalex_email=_get_optional("AIPROBLEM_OPENALEX_EMAIL"),
            openalex_api_key=_get_optional("AIPROBLEM_OPENALEX_API_KEY"),
            openalex_api_key2=_get_optional("AIPROBLEM_OPENALEX_API_KEY2"),
            openalex_api_key3=_get_optional("AIPROBLEM_OPENALEX_API_KEY3"),
            openalex_api_key4=_get_optional("AIPROBLEM_OPENALEX_API_KEY4"),
            openalex_api_key5=_get_optional("AIPROBLEM_OPENALEX_API_KEY5"),
            openalex_api_key6=_get_optional("AIPROBLEM_OPENALEX_API_KEY6"),
            openalex_api_key7=_get_optional("AIPROBLEM_OPENALEX_API_KEY7"),
            arxiv_endpoint=os.environ.get("AIPROBLEM_ARXIV_ENDPOINT", cls.arxiv_endpoint),
            semantic_scholar_endpoint=os.environ.get("AIPROBLEM_SEMANTIC_SCHOLAR_ENDPOINT", cls.semantic_scholar_endpoint),
            semantic_scholar_api_key=_get_optional("AIPROBLEM_SEMANTIC_SCHOLAR_API_KEY"),
            judge_provider=(os.environ.get("AIPROBLEM_JUDGE_PROVIDER", cls.judge_provider).strip().lower() or cls.judge_provider),
            openrouter_endpoint=(os.environ.get("AIPROBLEM_OPENROUTER_ENDPOINT", cls.openrouter_endpoint).strip() or cls.openrouter_endpoint),
            openrouter_api_key=_get_optional("AIPROBLEM_OPENROUTER_API_KEY"),
            web_search_api_key=_get_optional("AIPROBLEM_WEB_SEARCH_API_KEY"),
            web_search_endpoint=os.environ.get("AIPROBLEM_WEB_SEARCH_ENDPOINT", "").strip(),
            web_search_model=os.environ.get("AIPROBLEM_WEB_SEARCH_MODEL", "").strip(),
            openrouter_model=(os.environ.get("AIPROBLEM_OPENROUTER_MODEL", cls.openrouter_model).strip() or cls.openrouter_model),
            openrouter_review_model=_get_optional("AIPROBLEM_OPENROUTER_REVIEW_MODEL"),
            deep_search_model=(os.environ.get("AIPROBLEM_DEEP_SEARCH_MODEL", "").strip() or os.environ.get("AIPROBLEM_OPENROUTER_MODEL", cls.openrouter_model).strip()),
            llm_omit_parameters=os.environ.get("AIPROBLEM_LLM_OMIT_PARAMETERS", ""),
            solved_seed=_get_int("AIPROBLEM_SOLVED_SEED", cls.solved_seed),
            openrouter_site_url=_get_optional("AIPROBLEM_OPENROUTER_SITE_URL"),
            openrouter_app_name=(os.environ.get("AIPROBLEM_OPENROUTER_APP_NAME", cls.openrouter_app_name).strip() or cls.openrouter_app_name),
            judge_temperature=_get_float("AIPROBLEM_JUDGE_TEMPERATURE", cls.judge_temperature),
            judge_send_temperature=_get_bool(
                "AIPROBLEM_JUDGE_SEND_TEMPERATURE", cls.judge_send_temperature
            ),
            judge_thinking=_get_bool("AIPROBLEM_JUDGE_THINKING", cls.judge_thinking),
            judge_thinking_budget=_get_int(
                "AIPROBLEM_JUDGE_THINKING_BUDGET", cls.judge_thinking_budget
            ),
            judge_max_tokens=_get_int("AIPROBLEM_JUDGE_MAX_TOKENS", cls.judge_max_tokens),
            llm_timeout_seconds=_get_float("AIPROBLEM_LLM_TIMEOUT", cls.llm_timeout_seconds),
            benchmark_concurrency=_get_int("AIPROBLEM_BENCHMARK_CONCURRENCY", cls.benchmark_concurrency),
            benchmark_max_papers=_get_int("AIPROBLEM_BENCHMARK_MAX_PAPERS", cls.benchmark_max_papers),
            benchmark_max_tokens=_get_int("AIPROBLEM_BENCHMARK_MAX_TOKENS", cls.benchmark_max_tokens),
            benchmark_retry_forever=_get_bool("AIPROBLEM_BENCHMARK_RETRY_FOREVER", cls.benchmark_retry_forever),
            agent2_max_tokens=_get_int("AIPROBLEM_AGENT2_MAX_TOKENS", cls.agent2_max_tokens),
            agent2_top_n_papers=_get_int("AIPROBLEM_AGENT2_TOP_N", cls.agent2_top_n_papers),
            agent2_max_rounds=_get_int("AIPROBLEM_AGENT2_MAX_ROUNDS", cls.agent2_max_rounds),
            agent2_target_per_criterion=_get_int("AIPROBLEM_AGENT2_TARGET_PER_CRITERION", cls.agent2_target_per_criterion),
            agent2_temperature=_get_float("AIPROBLEM_AGENT2_TEMPERATURE", cls.agent2_temperature),
            agent2_evidence_routing=_get_bool("AIPROBLEM_AGENT2_EVIDENCE_ROUTING", cls.agent2_evidence_routing),
            agent2_triage_topk=_get_int("AIPROBLEM_AGENT2_TRIAGE_TOPK", cls.agent2_triage_topk),
            agent2_triage_pool=_get_int("AIPROBLEM_AGENT2_TRIAGE_POOL", cls.agent2_triage_pool),
            agent2_extract_input_token_budget=_get_int("AIPROBLEM_AGENT2_EXTRACT_INPUT_TOKEN_BUDGET", cls.agent2_extract_input_token_budget),
            agent2_intro_max=_get_int("AIPROBLEM_AGENT2_INTRO_MAX", cls.agent2_intro_max),
            agent2_methods_max=_get_int("AIPROBLEM_AGENT2_METHODS_MAX", cls.agent2_methods_max),
            agent2_results_max=_get_int("AIPROBLEM_AGENT2_RESULTS_MAX", cls.agent2_results_max),
            agent2_fulltext_timeout_seconds=_get_float("AIPROBLEM_AGENT2_FULLTEXT_TIMEOUT", cls.agent2_fulltext_timeout_seconds),
            agent2_fulltext_fallback_pages=_get_int("AIPROBLEM_AGENT2_FULLTEXT_FALLBACK_PAGES", cls.agent2_fulltext_fallback_pages),
            agent2_fulltext_cache_dir=(
                os.environ.get("AIPROBLEM_AGENT2_FULLTEXT_CACHE_DIR", cls.agent2_fulltext_cache_dir).strip()
            ),
            agent2_auto_recover_network=_get_bool("AIPROBLEM_AGENT2_AUTO_RECOVER_NETWORK", cls.agent2_auto_recover_network),
            agent2_recovery_probe_seconds=_get_float("AIPROBLEM_AGENT2_RECOVERY_PROBE_SECONDS", cls.agent2_recovery_probe_seconds),
            agent2_require_citations=_get_bool("AIPROBLEM_AGENT2_REQUIRE_CITATIONS", cls.agent2_require_citations),
            agent2_triage_abstract_chars=_get_int("AIPROBLEM_AGENT2_TRIAGE_ABSTRACT_CHARS", cls.agent2_triage_abstract_chars),
            agent2_triage_input_token_budget=_get_int("AIPROBLEM_AGENT2_TRIAGE_INPUT_TOKEN_BUDGET", cls.agent2_triage_input_token_budget),
            agent2_triage_thinking=_get_bool("AIPROBLEM_AGENT2_TRIAGE_THINKING", cls.agent2_triage_thinking),
            agent2_extract_thinking=_get_bool("AIPROBLEM_AGENT2_EXTRACT_THINKING", cls.agent2_extract_thinking),
            agent2_extract_thinking_budget=_get_int("AIPROBLEM_AGENT2_EXTRACT_THINKING_BUDGET", cls.agent2_extract_thinking_budget),
            agent2_triage_thinking_budget=_get_int("AIPROBLEM_AGENT2_TRIAGE_THINKING_BUDGET", cls.agent2_triage_thinking_budget),
            agent2_planner_thinking_budget=_get_int("AIPROBLEM_AGENT2_PLANNER_THINKING_BUDGET", cls.agent2_planner_thinking_budget),
            agent2_seed=_get_int("AIPROBLEM_AGENT2_SEED", cls.agent2_seed),
            agent2_use_dataset_search=_get_bool("AIPROBLEM_AGENT2_USE_DATASET_SEARCH", cls.agent2_use_dataset_search),
            huggingface_datasets_endpoint=(
                os.environ.get("AIPROBLEM_HUGGINGFACE_DATASETS_ENDPOINT", "").strip()
                or (os.environ["HF_ENDPOINT"].rstrip("/") + "/api/datasets"
                    if os.environ.get("HF_ENDPOINT", "").strip() else "")
                or cls.huggingface_datasets_endpoint
            ),
            rcsb_search_endpoint=(os.environ.get("AIPROBLEM_RCSB_SEARCH_ENDPOINT", cls.rcsb_search_endpoint).strip() or cls.rcsb_search_endpoint),
            ncbi_eutils_endpoint=(os.environ.get("AIPROBLEM_NCBI_EUTILS_ENDPOINT", cls.ncbi_eutils_endpoint).strip() or cls.ncbi_eutils_endpoint),
        )

    def masked_dict(self) -> dict[str, object]:
        from .http_utils import safe_url_identity
        values = {
            "user_agent": self.user_agent,
            "timeout_seconds": self.timeout_seconds,
            "retries": self.retries,
            "include_demo_fallback": self.include_demo_fallback,
            "openalex_endpoint": self.openalex_endpoint,
            "openalex_email": self.openalex_email,
            "openalex_api_key": _mask_secret(self.openalex_api_key),
            "openalex_api_key2": _mask_secret(self.openalex_api_key2),
            "openalex_api_key3": _mask_secret(self.openalex_api_key3),
            "openalex_api_key4": _mask_secret(self.openalex_api_key4),
            "openalex_api_key5": _mask_secret(self.openalex_api_key5),
            "openalex_api_key6": _mask_secret(self.openalex_api_key6),
            "openalex_api_key7": _mask_secret(self.openalex_api_key7),
            "arxiv_endpoint": self.arxiv_endpoint,
            "semantic_scholar_endpoint": self.semantic_scholar_endpoint,
            "semantic_scholar_api_key": _mask_secret(self.semantic_scholar_api_key),
            "judge_provider": self.judge_provider,
            "openrouter_endpoint": self.openrouter_endpoint,
            "openrouter_api_key": _mask_secret(self.openrouter_api_key),
            "web_search_api_key": _mask_secret(self.web_search_api_key),
            "web_search_endpoint": self.web_search_endpoint,
            "web_search_model": self.web_search_model,
            "openrouter_model": self.openrouter_model,
            "llm_omit_parameters": self.llm_omit_parameters,
            "openrouter_review_model": self.openrouter_review_model,
            "deep_search_model": self.deep_search_model,
            "solved_seed": self.solved_seed,
            "openrouter_site_url": self.openrouter_site_url,
            "openrouter_app_name": self.openrouter_app_name,
            "judge_temperature": self.judge_temperature,
            "judge_send_temperature": self.judge_send_temperature,
            "judge_thinking": self.judge_thinking,
            "judge_thinking_budget": self.judge_thinking_budget,
            "judge_max_tokens": self.judge_max_tokens,
            "llm_timeout_seconds": self.llm_timeout_seconds,
            "benchmark_concurrency": self.benchmark_concurrency,
            "benchmark_max_papers": self.benchmark_max_papers,
            "benchmark_max_tokens": self.benchmark_max_tokens,
            "agent2_max_tokens": self.agent2_max_tokens,
            "agent2_top_n_papers": self.agent2_top_n_papers,
            "agent2_max_rounds": self.agent2_max_rounds,
            "agent2_target_per_criterion": self.agent2_target_per_criterion,
            "agent2_auto_recover_network": self.agent2_auto_recover_network,
            "agent2_recovery_probe_seconds": self.agent2_recovery_probe_seconds,
            "agent2_use_dataset_search": self.agent2_use_dataset_search,
            "huggingface_datasets_endpoint": self.huggingface_datasets_endpoint,
            "rcsb_search_endpoint": self.rcsb_search_endpoint,
            "ncbi_eutils_endpoint": self.ncbi_eutils_endpoint,
        }
        for key, value in values.items():
            if value and (key.endswith('_endpoint') or key.endswith('_url')):
                values[key] = safe_url_identity(str(value))
        return values
