"""Three-probe LLM benchmark for a (paper, model) pair.

Each probe is one LLM call against ``settings.openrouter_endpoint`` with
``model=<the model under test>`` (not ``settings.openrouter_model``). The
LLM-as-judge calls go to ``settings.openrouter_review_model`` to reduce
self-judging bias.

Probes:
  1. probe_knowledge_cutoff(model) — asks the model for its training-data
     cutoff. Result is cached per-model in the caller.
  2. probe_abstract_recall(paper, model) + judge_abstract_similarity →
     contamination check: did the model already see this paper?
  3. probe_method_generation(paper, model) + judge_method_similarity →
     the actual benchmark score: how well can the model propose a method
     given only the problem statement and Hassabis evidence?

All raw LLM calls go through ``shared.http_utils.http_post_json`` per the
project's "single HTTP egress" rule.

Reasoning-model adaptation
--------------------------
Some OpenRouter models (e.g. M05, R04) put their final
output in ``reasoning_content`` when they have nothing left in
``content`` — typically when max_tokens is hit during reasoning. We always
prefer ``content`` but fall back to ``reasoning_content`` rather than
returning an empty string. We also strip Markdown code-fences before JSON
parsing, since judges trained with response_format=json_schema sometimes
still wrap their output in ```json ... ``` blocks.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any

from ..shared.http_utils import http_post_json
from ..shared.models import BenchmarkPaper
from ..shared.settings import ApiSettings

logger = logging.getLogger(__name__)


_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL)


def _extract_message_text(message: dict[str, Any]) -> str:
    """Return content if present, else reasoning_content, else empty string."""
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        return content
    if isinstance(content, list):
        # Some providers return content as a list of parts; join text parts.
        parts = [p.get("text") for p in content if isinstance(p, dict) and p.get("text")]
        if parts:
            return "\n".join(parts)
    reasoning = message.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning.strip():
        return reasoning
    return ""


def _strip_code_fences(text: str) -> str:
    m = _CODE_FENCE_RE.match(text.strip())
    if m:
        return m.group(1).strip()
    return text.strip()


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Best-effort: parse a JSON object from a possibly-noisy LLM response.

    Tries: direct json.loads → strip ```json fences → first {...} substring.
    """
    if not text:
        return None
    text = text.strip()
    # 1. direct
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    # 2. strip code fences
    stripped = _strip_code_fences(text)
    if stripped != text:
        try:
            data = json.loads(stripped)
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    # 3. first balanced {...} substring (greedy, but bounded)
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        candidate = stripped[start: end + 1]
        try:
            data = json.loads(candidate)
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return None


# ---------------------------------------------------------------------------
# Generic LLM call helpers
# ---------------------------------------------------------------------------

def _call_model(
    *,
    model: str,
    system_prompt: str,
    user_prompt: str,
    settings: ApiSettings,
    max_tokens: int | None = None,
    response_format: dict[str, Any] | None = None,
    retries: int = 2,
) -> str:
    """Call ``model`` via OpenRouter and return the assistant text content.

    Returns the empty string on any error (logged, not raised) so the calling
    pipeline can keep going across many papers. Falls back to
    ``reasoning_content`` when ``content`` is empty (reasoning models).

    Retry policy:
      - Default: ``retries`` extra attempts (no sleep). Used when the caller
        wants quick failure (e.g. one-shot probe).
      - When ``settings.benchmark_retry_forever=True``: retry indefinitely
        with 1s sleep between attempts. This is used by the evaluate pipeline
        where every (paper, model) result is precious; the caller must Ctrl-C
        to stop. Pipeline writes are atomic per paper so this is safe.
    """
    api_key = settings.openrouter_api_key
    if not api_key:
        return ""
    import time
    retry_forever = bool(getattr(settings, "benchmark_retry_forever", False))
    max_attempts = max(1, retries + 1) + 1  # only when not retry_forever
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens or settings.benchmark_max_tokens,
        "stream": False,
    }
    if response_format is not None:
        payload["response_format"] = response_format
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": settings.user_agent,
    }
    last_exc: Exception | None = None
    attempt = 0
    while True:
        attempt += 1
        try:
            raw = http_post_json(
                settings.openrouter_endpoint, payload, headers=headers,
                timeout=settings.llm_timeout_seconds,
            )
            resp = json.loads(raw)
            message = resp.get("choices", [{}])[0].get("message", {}) or {}
            text = _extract_message_text(message)
            if text:
                return text
            # Empty output — treat as transient and retry.
            logger.warning("LLM call (model=%s, attempt=%d) returned empty text",
                           model, attempt)
        except Exception as exc:
            last_exc = exc
            logger.warning("LLM call (model=%s, attempt=%d) failed: %s",
                           model, attempt, exc)
        # Decide: retry or give up.
        if not retry_forever and attempt >= max_attempts:
            break
        time.sleep(1.0)
    if last_exc is not None:
        logger.warning("LLM call (model=%s) gave up after %d attempts: %s",
                       model, attempt, last_exc)
    return ""


def _call_judge_json(
    *,
    system_prompt: str,
    user_prompt: str,
    schema: dict[str, Any],
    settings: ApiSettings,
) -> dict[str, Any] | None:
    """Call the review model with a JSON schema. Returns parsed dict or None.

    Robust to:
      - reasoning models that put output in reasoning_content
      - Markdown code-fence wrappers around the JSON
      - extra commentary around the JSON object
    """
    judge_model = settings.openrouter_review_model or settings.openrouter_model
    text = _call_model(
        model=judge_model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        settings=settings,
        max_tokens=settings.benchmark_max_tokens,
        response_format={"type": "json_schema", "json_schema": schema},
    )
    if not text:
        return None
    parsed = _extract_json_object(text)
    if parsed is None:
        logger.warning("judge JSON parse failed; text head=%s", text[:200])
    return parsed


# ---------------------------------------------------------------------------
# Probe 1 — knowledge cutoff
# ---------------------------------------------------------------------------

def probe_knowledge_cutoff(model: str, settings: ApiSettings) -> str:
    """Ask the model for its self-reported training-data cutoff.

    This is a one-shot per model — the caller is expected to cache the result
    and reuse it across all papers for that model.
    """
    system = "You are a helpful assistant. Answer concisely."
    user = (
        "What is the cutoff date of your training data? Reply with a single "
        "line in YYYY-MM format (e.g. 2024-04). If you are unsure, give your "
        "best estimate."
    )
    text = _call_model(
        model=model, system_prompt=system, user_prompt=user,
        settings=settings,
        # Reasoning models need headroom — they spend many tokens on internal
        # reasoning before emitting the actual answer.
        max_tokens=settings.benchmark_max_tokens,
    )
    if not text:
        return ""
    # The model may emit a long reasoning trace; grab the first YYYY-MM
    # substring if we can find one, else fall back to the first non-empty line.
    m = re.search(r"\b(20\d{2})[-/.](0[1-9]|1[0-2])\b", text)
    if m:
        return f"{m.group(1)}-{m.group(2)}"
    for line in text.splitlines():
        line = line.strip().strip("*").strip()
        if line:
            return line[:64]
    return ""


# ---------------------------------------------------------------------------
# Probe 2 — abstract recall (contamination check)
# ---------------------------------------------------------------------------

_RECALL_JUDGE_SCHEMA: dict[str, Any] = {
    "name": "abstract_recall_judge",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "similarity_score": {"type": "integer", "minimum": 1, "maximum": 5},
            "reasoning": {"type": "string"},
        },
        "required": ["similarity_score", "reasoning"],
    },
}


def probe_abstract_recall(paper: BenchmarkPaper, model: str, settings: ApiSettings) -> str:
    """Ask the model to reconstruct the paper's abstract from memory.

    Returns the raw model output. The model is instructed to return
    ``[NOT SEEN]`` verbatim if it does not recognise the paper.
    """
    system = (
        "You are tested on whether you have seen a specific paper during "
        "pretraining. You will be given the paper's title and venue only. "
        "If you recognise the paper, reconstruct its abstract from memory as "
        "faithfully as possible. If you have NOT seen this paper, reply with "
        "the literal token [NOT SEEN] and nothing else. Do not guess based on "
        "the title alone; guessing without memory counts as [NOT SEEN]."
    )
    user = (
        f"Paper title: {paper.title}\n"
        f"Venue: {paper.venue}\n"
        f"Published: {paper.publication_date}\n"
        f"DOI: {paper.doi}\n\n"
        "Reconstruct the abstract, or reply [NOT SEEN]."
    )
    return _call_model(
        model=model, system_prompt=system, user_prompt=user,
        settings=settings,
        # Reasoning models can spend hundreds of tokens before producing
        # the abstract itself; give plenty of headroom.
        max_tokens=settings.benchmark_max_tokens,
    )


def judge_abstract_similarity(
    *,
    model_output: str,
    ground_truth_abstract: str,
    settings: ApiSettings,
) -> tuple[int, str]:
    """LLM-as-judge: rate similarity 1..5 of model's recall vs the true abstract."""
    stripped = model_output.strip()
    if not stripped or "[NOT SEEN]" in stripped.upper():
        return 1, "model returned [NOT SEEN] or empty output"

    system = (
        "You compare a model's recalled abstract to the true abstract and rate "
        "their similarity on a 1-5 scale:\n"
        "  5 = essentially identical content (high-confidence the model saw the paper)\n"
        "  4 = same core claims and method, minor differences\n"
        "  3 = related topic and some matching specifics, but partial\n"
        "  2 = only generic topic overlap, no specific claims match\n"
        "  1 = unrelated or empty"
    )
    user = (
        f"True abstract:\n{ground_truth_abstract}\n\n"
        f"Model's recalled abstract:\n{stripped}\n\n"
        "Return JSON with similarity_score (1-5) and reasoning."
    )
    result = _call_judge_json(
        system_prompt=system, user_prompt=user,
        schema=_RECALL_JUDGE_SCHEMA, settings=settings,
    )
    if not result:
        return 0, "judge call failed"
    score = int(result.get("similarity_score") or 0)
    score = max(1, min(5, score)) if score else 0
    reasoning = str(result.get("reasoning") or "")
    return score, reasoning


# ---------------------------------------------------------------------------
# Probe 3 — method generation
# ---------------------------------------------------------------------------

def probe_method_generation(
    paper: BenchmarkPaper,
    model: str,
    settings: ApiSettings,
) -> str:
    """Ask the model to propose a method given problem + Hassabis evidence only.

    Crucially, we do NOT reveal the paper exists. The model is asked to design
    an AI-based method as if facing the open problem fresh.
    """
    system = (
        "You are a senior AI researcher designing methods for scientific "
        "problems that satisfy Demis Hassabis's three criteria for AI "
        "tractability (large search space, clear objective, abundant data or "
        "simulator). Given a problem statement and evidence for the three "
        "criteria, propose a concrete AI/ML method to attack it.\n\n"
        "Your method description should cover: (a) overall approach and model "
        "family; (b) inputs and outputs; (c) training data / objective / loss; "
        "(d) how you would evaluate success. Be specific. Aim for 200-400 words."
    )
    hassabis_block = "\n".join(filter(None, [
        f"Search space evidence: {paper.search_space_evidence}" if paper.search_space_evidence else "",
        f"Objective function evidence: {paper.objective_function_evidence}" if paper.objective_function_evidence else "",
        f"Data / simulator evidence: {paper.data_or_simulator_evidence}" if paper.data_or_simulator_evidence else "",
    ]))
    user = (
        f"Research question: {paper.research_question}\n\n"
        f"Hassabis criteria evidence:\n{hassabis_block or '(none extracted)'}\n\n"
        "Propose a concrete AI method to address this research question."
    )
    return _call_model(
        model=model, system_prompt=system, user_prompt=user,
        settings=settings, max_tokens=settings.benchmark_max_tokens,
    )


# ---------------------------------------------------------------------------
# Probe 3 — judge method similarity
# ---------------------------------------------------------------------------

_METHOD_JUDGE_SCHEMA: dict[str, Any] = {
    "name": "method_similarity_judge",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "score": {"type": "integer", "minimum": 1, "maximum": 5},
            "axes": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "goal_alignment": {"type": "integer", "minimum": 1, "maximum": 5},
                    "technique_match": {"type": "integer", "minimum": 1, "maximum": 5},
                    "evaluation_match": {"type": "integer", "minimum": 1, "maximum": 5},
                    "novelty": {"type": "integer", "minimum": 1, "maximum": 5},
                },
                "required": ["goal_alignment", "technique_match", "evaluation_match", "novelty"],
            },
            "reasoning": {"type": "string"},
        },
        "required": ["score", "axes", "reasoning"],
    },
}


def judge_method_similarity(
    *,
    generated: str,
    ground_truth: str,
    problem_ctx: str,
    settings: ApiSettings,
) -> dict[str, Any]:
    """LLM-as-judge: compare generated method vs ground-truth on 4 axes."""
    if not generated.strip():
        return {
            "score": 0,
            "axes": {"goal_alignment": 0, "technique_match": 0,
                     "evaluation_match": 0, "novelty": 0},
            "reasoning": "generated method was empty",
        }

    system = (
        "You are an expert ML reviewer comparing two method proposals for the "
        "same scientific problem. The ground-truth method is from a published "
        "paper; the candidate method is from a language model. Score four axes "
        "on a 1-5 scale, then give an overall score 1-5:\n"
        "  goal_alignment   — Does the candidate address the same research goal?\n"
        "  technique_match  — Do the chosen model family / architecture / training "
        "objective align with the ground truth?\n"
        "  evaluation_match — Do the proposed evaluation metrics align?\n"
        "  novelty          — Is the candidate at least as innovative as the ground truth?\n"
        "Score 5 = closely matches or exceeds; 3 = partially overlaps; 1 = unrelated."
    )
    user = (
        f"Research question: {problem_ctx}\n\n"
        f"Ground-truth method:\n{ground_truth}\n\n"
        f"Candidate method:\n{generated}\n\n"
        "Return JSON with score, axes, and reasoning."
    )
    result = _call_judge_json(
        system_prompt=system, user_prompt=user,
        schema=_METHOD_JUDGE_SCHEMA, settings=settings,
    )
    if not result:
        return {
            "score": 0,
            "axes": {"goal_alignment": 0, "technique_match": 0,
                     "evaluation_match": 0, "novelty": 0},
            "reasoning": "judge call failed",
        }
    return {
        "score": max(1, min(5, int(result.get("score") or 1))),
        "axes": {
            k: max(1, min(5, int((result.get("axes") or {}).get(k) or 1)))
            for k in ("goal_alignment", "technique_match", "evaluation_match", "novelty")
        },
        "reasoning": str(result.get("reasoning") or ""),
    }
