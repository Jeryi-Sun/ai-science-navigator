"""LLM-only candidate-problem extraction for Agent 1.

There is exactly one extraction mode: a chat-completions LLM call that
turns each paper into a structured CandidateProblem. The historical
``_rule_based_extract`` fallback has been removed because it silently degraded
output quality (it copied the paper title into ``candidate_problem`` whenever
the LLM was unreachable, polluting downstream clustering and ranking).

If the LLM batch endpoint is unavailable, we **retry at most three times** with exponential
backoff capped at 60 s and emit a ``extract_retry`` stage heartbeat so the
watcher can see the worker is waiting on LLM service recovery. The pipeline
never produces ``llm_extracted=False`` candidates.
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
from pathlib import Path

from ..shared.models import CandidateProblem, DomainConfig, SourceRecord, dataclass_to_dict
from ..shared.settings import ApiSettings
from ..shared.stage_heartbeat import write_stage
from ..shared.text import first_sentence, normalize_whitespace, shorten


class LLMExtractionError(RuntimeError):
    """Raised only when LLM extraction can't be recovered by waiting.

    Currently the single case is a missing OPENROUTER_API_KEY — that's a config
    error, not a transient LLM outage, so we surface it instead of looping.
    """


# ---------------------------------------------------------------------------
# LLM enrichment via OpenRouter
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = (
    "You are a scientific research analyst. "
    "Given a paper's title and abstract, extract structured information "
    "about the scientific problem it addresses. "
    "Always respond with valid JSON only, no markdown fences."
)

_USER_PROMPT_TEMPLATE = """\
Paper title: {title}

Abstract: {abstract}

{intro_section}Please answer the following four questions based on the paper above and return a JSON object with exactly these keys:

{{
  "scientific_question": "<The main scientific question this paper directly addresses, as a complete question sentence>",
  "question_type": "<One of: mechanistic | methodological | empirical | theoretical | applied>",
  "motivation": "<The key gap or limitation in prior work that motivates this paper, 1-2 sentences>",
  "unresolved_question": "<The most important scientific question that remains open after this paper, as a complete question sentence>",
  "future_directions": ["<future research direction 1>", "<future research direction 2>", "<future research direction 3>"]
}}

Domain context: {domain}
"""

_OPENROUTER_SCHEMA = {
    "type": "object",
    "properties": {
        "scientific_question": {"type": "string"},
        "question_type": {"type": "string"},
        "motivation": {"type": "string"},
        "unresolved_question": {"type": "string"},
        "future_directions": {
            "type": "array",
            "items": {"type": "string"},
            "maxItems": 5,
        },
    },
    "required": ["scientific_question", "question_type", "motivation", "unresolved_question", "future_directions"],
    "additionalProperties": False,
}


def _call_openrouter(
    title: str,
    abstract: str,
    domain_name: str,
    settings: ApiSettings,
    introduction: str = "",
) -> dict | None:
    """Single-paper LLM call. Returns parsed JSON dict, or None on failure."""
    intro_section = ""
    if introduction:
        intro_section = f"Introduction (excerpt): {shorten(introduction, 2000)}\n\n"
    payload = {
        "model": settings.openrouter_model,
        "thinking": {"type": "disabled"},
        "stream": False,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": _USER_PROMPT_TEMPLATE.format(
                    title=title,
                    abstract=shorten(abstract, 1200),
                    intro_section=intro_section,
                    domain=domain_name,
                ),
            },
        ],
        "temperature": settings.judge_temperature,
        "max_tokens": settings.judge_max_tokens,
    }
    if not settings.judge_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    headers = {
        "Authorization": f"Bearer {settings.openrouter_api_key}",
        "Content-Type": "application/json",
    }
    try:
        from ..shared.http_utils import http_post_json
        raw = http_post_json(
            settings.openrouter_endpoint,
            payload,
            headers=headers,
            timeout=settings.llm_timeout_seconds,
        )
        result = json.loads(raw)
        raw_content = result["choices"][0]["message"]["content"]
        stripped = raw_content.strip()
        if stripped.startswith("```"):
            stripped = re.sub(r"^```[a-z]*\n?", "", stripped)
            stripped = re.sub(r"\n?```$", "", stripped.rstrip())
        return json.loads(stripped)
    except (urllib.error.URLError, KeyError, json.JSONDecodeError, IndexError, Exception) as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None) or getattr(exc, "code", None)
        if isinstance(status, int) and 400 <= status < 500 and status != 429:
            raise RuntimeError(f"LLM HTTP {status}; fix configuration before retrying") from None
        if getattr(exc, "error_code", None) == "exact_model_mismatch":
            raise
        return None


# ── Batched LLM extraction ────────────────────────────────────────────────────
_BATCH_SYSTEM_PROMPT = (
    "You are a scientific research analyst. "
    "You will receive several papers (numbered #1, #2, …). For each paper, "
    "extract structured information about the scientific problem it addresses. "
    "Always respond with valid JSON only, no markdown fences. "
    "Return a single JSON array; element i corresponds to paper #i+1. "
    "The array length MUST equal the number of papers given."
)

_BATCH_USER_PROMPT_HEADER = """\
Domain context: {domain}

For each of the {n} papers below, return a JSON object with exactly these keys:

{{
  "scientific_question": "<The main scientific question this paper directly addresses, as a complete question sentence>",
  "question_type": "<One of: mechanistic | methodological | empirical | theoretical | applied>",
  "motivation": "<The key gap or limitation in prior work that motivates this paper, 1-2 sentences>",
  "unresolved_question": "<The most important scientific question that remains open after this paper, as a complete question sentence>",
  "future_directions": ["<future research direction 1>", "<future research direction 2>", "<future research direction 3>"]
}}

Return a JSON array of exactly {n} such objects, in the same order as the papers below.

"""


def _format_batch_paper(idx: int, record: SourceRecord) -> str:
    intro = ""
    if record.introduction:
        intro = f"Introduction (excerpt): {shorten(record.introduction, 1500)}\n"
    return (
        f"--- Paper #{idx} ---\n"
        f"Title: {record.title}\n"
        f"Abstract: {shorten(record.abstract, 1000)}\n"
        f"{intro}"
    )


def _call_openrouter_batch(
    records: list[SourceRecord],
    domain_name: str,
    settings: ApiSettings,
) -> list[dict | None] | None:
    """One LLM call for a batch of papers.

    Returns a list aligned with *records*: each element is the parsed dict or
    None for that slot. Returns None for the entire batch on network failures.
    """
    if not records:
        return []
    user_content = _BATCH_USER_PROMPT_HEADER.format(domain=domain_name, n=len(records))
    user_content += "\n".join(_format_batch_paper(i + 1, r) for i, r in enumerate(records))

    payload = {
        "model": settings.openrouter_model,
        "thinking": {"type": "disabled"},
        "stream": False,
        "messages": [
            {"role": "system", "content": _BATCH_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "temperature": settings.judge_temperature,
        "max_tokens": settings.judge_max_tokens,
    }
    if not settings.judge_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    headers = {
        "Authorization": f"Bearer {settings.openrouter_api_key}",
        "Content-Type": "application/json",
    }
    try:
        from ..shared.http_utils import http_post_json
        raw = http_post_json(
            settings.openrouter_endpoint,
            payload,
            headers=headers,
            timeout=settings.llm_timeout_seconds,
        )
        result = json.loads(raw)
        raw_content = result["choices"][0]["message"]["content"].strip()
        if raw_content.startswith("```"):
            raw_content = re.sub(r"^```[a-z]*\n?", "", raw_content)
            raw_content = re.sub(r"\n?```$", "", raw_content.rstrip())
        parsed = json.loads(raw_content)
        if isinstance(parsed, dict) and "results" in parsed:
            parsed = parsed["results"]
        if not isinstance(parsed, list):
            return None
        out: list[dict | None] = []
        for i in range(len(records)):
            if i < len(parsed) and isinstance(parsed[i], dict):
                out.append(parsed[i])
            else:
                out.append(None)
        return out
    except (urllib.error.URLError, KeyError, json.JSONDecodeError, IndexError, Exception) as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None) or getattr(exc, "code", None)
        if isinstance(status, int) and 400 <= status < 500 and status != 429:
            raise RuntimeError(f"LLM HTTP {status}; fix configuration before retrying") from None
        if getattr(exc, "error_code", None) == "exact_model_mismatch":
            raise
        return None


def _call_openrouter_batch_retry_forever(
    records: list[SourceRecord],
    domain_name: str,
    settings: ApiSettings,
    *,
    subfield_name: str = "",
) -> list[dict | None]:
    """Retry the batch endpoint at most three times (exp backoff capped 60 s)."""
    attempt = 0
    while True:
        out = _call_openrouter_batch(records, domain_name, settings)
        if out is not None:
            if attempt > 0:
                print(f"[extract] batch recovered after {attempt} retries")
            return out
        attempt += 1
        if attempt >= 3:
            raise RuntimeError("LLM extraction/scoring failed after 3 attempts; no fallback result was written")
        # Conservative retry — most retries hit a 429 (per-key 30 req/min OR
        # 100w token/min). Stretching sleep keeps our own 3-worker fleet from
        # self-triggering the limit. Sequence: 1, 2, 4, 8, 16, 30, 30, 30, ...
        # 30s stable state ≈ 2 req/min/worker × 3 workers = 6/min (well under 30).
        sleep_s = min(30, 2 ** (attempt - 1))
        write_stage(
            "extract_retry", subfield_name, attempt, -1,
            detail=f"batch failed, sleep={sleep_s}s n_papers={len(records)}",
        )
        print(f"[extract] LLM batch retry {attempt} after sleep={sleep_s}s (n={len(records)})")
        time.sleep(sleep_s)


def _call_openrouter_single_retry_forever(
    record: SourceRecord,
    domain: DomainConfig,
    settings: ApiSettings,
    *,
    subfield_name: str = "",
) -> dict:
    """Retry single-paper endpoint until we get a usable JSON with non-empty
    scientific_question. Used to repair slots that the batch call left as None
    or that returned an empty scientific_question."""
    attempt = 0
    while True:
        out = _call_openrouter(
            title=record.title,
            abstract=record.abstract,
            domain_name=domain.name,
            settings=settings,
            introduction=record.introduction or "",
        )
        if out is not None and (out.get("scientific_question") or "").strip():
            if attempt > 0:
                print(f"[extract] single recovered after {attempt} retries")
            return out
        attempt += 1
        if attempt >= 3:
            raise RuntimeError("LLM extraction/scoring failed after 3 attempts; no fallback result was written")
        # Conservative retry — most retries hit a 429 (per-key 30 req/min OR
        # 100w token/min). Stretching sleep keeps our own 3-worker fleet from
        # self-triggering the limit. Sequence: 1, 2, 4, 8, 16, 30, 30, 30, ...
        # 30s stable state ≈ 2 req/min/worker × 3 workers = 6/min (well under 30).
        sleep_s = min(30, 2 ** (attempt - 1))
        write_stage(
            "extract_retry", subfield_name, attempt, -1,
            detail=f"single slot failed, sleep={sleep_s}s sid={record.source_id or record.title[:40]}",
        )
        print(f"[extract] LLM single retry {attempt} after sleep={sleep_s}s")
        time.sleep(sleep_s)


def _build_candidate_from_llm(
    record: SourceRecord,
    domain: DomainConfig,
    llm: dict,
) -> CandidateProblem | None:
    """Materialize a CandidateProblem from an LLM result. Returns None when the
    LLM gave us back a structurally valid dict but with an empty
    scientific_question — caller should treat as "slot still failed" and retry.
    """
    scientific_q = (llm.get("scientific_question") or "").strip()
    if not scientific_q:
        return None
    abstract = normalize_whitespace(record.abstract)
    return CandidateProblem(
        candidate_problem=scientific_q,
        domain=domain.name,
        problem_description=shorten(abstract, 260),
        why_it_matters=first_sentence(abstract) or "",
        current_bottleneck="",
        search_space_hint="",
        objective_hint="",
        data_or_simulator_hint="",
        source_ids=[record.source_id or record.url or record.title],
        topic_id=record.topic_id,
        scientific_question=scientific_q,
        question_type=str(llm.get("question_type", "")),
        motivation=str(llm.get("motivation", "")),
        unresolved_question=str(llm.get("unresolved_question", "")),
        future_directions=list(llm.get("future_directions", []) or []),
        llm_extracted=True,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_candidate_problems(
    records: list[SourceRecord],
    domain: DomainConfig,
    settings: ApiSettings | None = None,
    checkpoint_path: Path | None = None,
    batch_size: int = 6,
    subfield_name: str = "",
) -> list[CandidateProblem]:
    """Extract CandidateProblem objects for the given records using LLM only.

    A missing OPENROUTER_API_KEY raises LLMExtractionError immediately. All
    transient LLM failures are retried forever with exponential backoff so the
    caller is guaranteed every returned CandidateProblem has llm_extracted=True
    and a non-empty scientific_question.
    """
    if settings is None:
        settings = ApiSettings.from_env()
    if not settings.openrouter_api_key:
        raise LLMExtractionError(
            "OPENROUTER_API_KEY missing; LLM extraction is mandatory after rule fallback was removed"
        )

    # Load existing checkpoint results indexed by source_id
    done_by_source_id: dict[str, CandidateProblem] = {}
    if checkpoint_path is not None and checkpoint_path.exists():
        with checkpoint_path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                    cp = CandidateProblem(**{k: v for k, v in d.items() if k in CandidateProblem.__dataclass_fields__})
                    if not cp.llm_extracted:
                        # Legacy rule-fallback entry; ignore so we re-extract via LLM.
                        continue
                    for sid in cp.source_ids:
                        done_by_source_id[sid] = cp
                except Exception:
                    pass

    def _write_checkpoint(cp: CandidateProblem) -> None:
        if checkpoint_path is None:
            return
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        with checkpoint_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(dataclass_to_dict(cp), ensure_ascii=False) + "\n")

    # Restrict cached candidates to only those whose source_id is present in
    # the current records list. Without this filter, checkpoint entries from
    # previous broader runs would inflate the candidate set far beyond what
    # the current parameters would produce.
    current_record_keys: set[str] = set()
    for rec in records:
        rk = rec.source_id or rec.url or rec.title
        if rk:
            current_record_keys.add(rk)

    candidates: list[CandidateProblem] = []
    seen_in_checkpoint: set[str] = set()
    for sid, cp in done_by_source_id.items():
        if sid in current_record_keys:
            if id(cp) not in {id(c) for c in candidates}:
                candidates.append(cp)
            seen_in_checkpoint.add(sid)

    # Filter to records that still need processing
    pending: list[SourceRecord] = []
    for record in records:
        record_key = record.source_id or record.url or record.title
        if record_key in seen_in_checkpoint:
            continue
        pending.append(record)

    if not pending:
        return candidates

    total_target = len(records)
    n_batches = (len(pending) + batch_size - 1) // batch_size
    for batch_idx, batch_start in enumerate(range(0, len(pending), batch_size)):
        batch = pending[batch_start: batch_start + batch_size]
        llm_results = _call_openrouter_batch_retry_forever(
            batch, domain.name, settings, subfield_name=subfield_name,
        )

        for record, llm_result in zip(batch, llm_results):
            # Build candidate; if slot was None or empty scientific_question,
            # repair via per-paper bounded retry.
            candidate: CandidateProblem | None = None
            if llm_result is not None:
                candidate = _build_candidate_from_llm(record, domain, llm_result)
            if candidate is None:
                repaired = _call_openrouter_single_retry_forever(
                    record, domain, settings, subfield_name=subfield_name,
                )
                candidate = _build_candidate_from_llm(record, domain, repaired)
                if candidate is None:
                    # Shouldn't happen — retry_forever only returns dicts with
                    # non-empty scientific_question. Belt-and-suspenders: loop again.
                    while candidate is None:
                        repaired = _call_openrouter_single_retry_forever(
                            record, domain, settings, subfield_name=subfield_name,
                        )
                        candidate = _build_candidate_from_llm(record, domain, repaired)

            candidates.append(candidate)
            _write_checkpoint(candidate)
            seen_in_checkpoint.add(record.source_id or record.url or record.title)

        write_stage(
            "extract_batch", domain.name, len(candidates), total_target,
            detail=f"batch={batch_idx + 1}/{n_batches}",
        )

    return candidates
