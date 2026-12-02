"""Per-dimension scorer for Agent 3.

Scores an EvidenceDossier on five dimensions:

* the three Hassabis criteria (search space / objective clarity /
  data-or-simulator) — "can AI methods enter?";
* incumbent-method bottleneck — "is AI *needed*?": does the best current
  non-AI method have an order-of-magnitude gap in speed / cost / accuracy /
  attainable scale that an AI method could plausibly close;
* evidence quality (meta-dimension).

``overall_class`` (A/B/C/D) is ALWAYS derived deterministically from the five
scores via ``_overall_class`` — the LLM judge provides dimension scores and
reasoning, never the class itself. This keeps the classification rule
auditable and identical across backends. The bottleneck dimension gates A
(>=4) and B (>=3), so problems whose incumbents are already saturated
("incremental" AI leverage) cannot reach A/B.

Two backends are supported:

* ``rules``  — fast, deterministic, no external API needed (explicit
  ``judge_provider="rules"`` only — never an automatic fallback).
* ``openrouter`` — LLM Judge via the OpenRouter-compatible API.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any

from ..shared.models import EvidenceDossier, JudgeResult
from ..shared.settings import ApiSettings
from ..shared.text import extract_trailing_json


SCORING_PROMPT_VERSION = "agent3-l1-prompt-v1-20260801"
SCORING_RUBRIC_VERSION = "agent3-five-dimension-abcd-v1-frozen"


@dataclass(frozen=True)
class ScoringMetadata:
    requested_model: str
    returned_model: str
    attempts: int
    latency_seconds: float


@dataclass(frozen=True)
class ScoringOutcome:
    judge: JudgeResult
    metadata: ScoringMetadata


# ---------------------------------------------------------------------------
# Term lists for rule-based scoring
# ---------------------------------------------------------------------------

_SEARCH_TERMS = [
    "large", "large-scale", "combinatorial", "high-dimensional", "massive",
    "search space", "uncertain", "hard", "exponential", "intractable",
]
_OBJECTIVE_TERMS = [
    "predict", "classify", "optimize", "design", "discover", "infer",
    "recommend", "control", "plan", "objective", "metric", "benchmark",
    "accuracy", "auc", "rmse", "f1", "bleu",
]
_DATA_TERMS = [
    "dataset", "benchmark", "simulator", "simulation", "cohort", "assay",
    "trial", "logs", "trajectory", "data", "corpus", "repository",
    # Verifier-type feedback signals (data-equivalent for theory/algorithmic
    # problems): proof checkers, formal verification, exact objective checks.
    "verifier", "verification", "proof", "solver", "formal", "certificate",
    "oracle", "checker", "theorem prover", "decidable", "checkable",
]
_INCUMBENT_GAP_TERMS = [
    "orders of magnitude", "order of magnitude", "prohibitive", "expensive",
    "costly", "months", "years", "slow", "labor-intensive", "labour-intensive",
    "manual", "low throughput", "low-throughput", "infeasible", "intractable",
    "cannot scale", "does not scale", "plateau", "saturat", "bottleneck",
    "limited accuracy", "wall-clock", "cpu-hours", "gpu-hours",
]

# Valid values for JudgeResult.ai_advance_mode (see shared/models.py).
_AI_ADVANCE_MODES = {
    "acceleration", "accuracy_or_scale_jump", "novel_solutions",
    "incremental", "unclear",
}

# OpenRouter JSON schema for structured output. NOTE: no ``overall_class``
# here — the class is derived deterministically from the five scores via
# ``_overall_class`` so the rule stays auditable (the LLM only scores).
_OPENROUTER_SCHEMA: dict[str, Any] = {
    "name": "judge_result",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "search_space_score": {"type": "integer", "minimum": 1, "maximum": 5},
            "objective_clarity_score": {"type": "integer", "minimum": 1, "maximum": 5},
            "data_or_simulator_score": {"type": "integer", "minimum": 1, "maximum": 5},
            "incumbent_bottleneck_score": {"type": "integer", "minimum": 1, "maximum": 5},
            "evidence_quality_score": {"type": "integer", "minimum": 1, "maximum": 5},
            "ai_advance_mode": {
                "type": "string",
                "enum": sorted(_AI_ADVANCE_MODES),
            },
            "reasoning": {"type": "string"},
            "missing_evidence": {"type": "array", "items": {"type": "string"}},
            "recommended_next_step": {"type": "string"},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        },
        "required": [
            "search_space_score", "objective_clarity_score",
            "data_or_simulator_score", "incumbent_bottleneck_score",
            "evidence_quality_score", "ai_advance_mode",
            "reasoning", "missing_evidence", "recommended_next_step", "confidence",
        ],
    },
}


# ---------------------------------------------------------------------------
# Rule-based scoring helpers
# ---------------------------------------------------------------------------

def _score_evidence_text(text: str, terms: list[str]) -> int:
    if not text:
        return 1
    hits = sum(1 for term in terms if term.lower() in text.lower())
    if hits >= 3:
        return 5
    if hits == 2:
        return 4
    if hits == 1:
        return 3
    if len(text.strip()) > 40:
        return 2
    return 1


def _evidence_quality_score(dossier: EvidenceDossier) -> int:
    score = 1
    real_missing = [m for m in dossier.missing_evidence if not m.startswith("CONFLICTING:")]
    conflicting = [m for m in dossier.missing_evidence if m.startswith("CONFLICTING:")]
    ref_count = len(dossier.references)
    if ref_count >= 1:
        score += 1
    if ref_count >= 3:
        score += 1
    if ref_count >= 5:
        score += 1
    if not real_missing:
        score += 1
    if conflicting:
        score -= 1
    if len(real_missing) > 1:
        score -= 1
    return max(1, min(5, score))


def _overall_class(search: int, objective: int, data: int, quality: int,
                   bottleneck: int) -> str:
    """Deterministic A/B/C/D rule — the single source of truth for BOTH
    backends (the LLM judge never emits a class directly).

    The ``bottleneck`` gate (A: >=4, B: >=3) encodes "AI is needed", not just
    "AI can enter": problems whose incumbent non-AI methods are already
    saturated cap out at C even with perfect Hassabis scores.
    """
    scores = [search, objective, data]
    if min(scores) >= 4 and quality >= 4 and bottleneck >= 4:
        return "A"
    if (sum(s >= 4 for s in scores) >= 2 and min(scores) >= 3
            and quality >= 3 and bottleneck >= 3):
        return "B"
    if max(scores) >= 3 and quality >= 2:
        return "C"
    return "D"


def _recommended_next_step(dossier: EvidenceDossier) -> str:
    real_missing = [m for m in dossier.missing_evidence if not m.startswith("CONFLICTING:")]
    if "data" in real_missing or "data_or_simulator" in real_missing:
        return ("Find or build a feedback signal — a dataset / benchmark, a "
                "simulator, or an automatic verifier (mechanise the "
                "correctness check).")
    if "objective" in real_missing or "objective_function" in real_missing:
        return "Tighten the objective definition so success is measurable."
    if "search_space" in real_missing:
        return "Clarify the search space and decision variables."
    if "incumbent_bottleneck" in real_missing:
        return ("Identify the best current non-AI method and quantify its "
                "speed / cost / accuracy / scale limits.")
    return "Proceed to human review and ranking."


def _rule_based_judge(dossier: EvidenceDossier) -> JudgeResult:
    ss = _score_evidence_text(dossier.search_space_evidence, _SEARCH_TERMS)
    obj = _score_evidence_text(dossier.objective_function_evidence, _OBJECTIVE_TERMS)
    data = _score_evidence_text(dossier.data_or_simulator_evidence, _DATA_TERMS)
    bottleneck = _score_evidence_text(dossier.current_bottlenecks, _INCUMBENT_GAP_TERMS)
    quality = _evidence_quality_score(dossier)
    overall = _overall_class(ss, obj, data, quality, bottleneck)

    reasoning_parts = [
        f"search_space={ss}",
        f"objective={obj}",
        f"data/simulator={data}",
        f"incumbent_bottleneck={bottleneck}",
        f"evidence_quality={quality}",
    ]
    real_missing = [m for m in dossier.missing_evidence if not m.startswith("CONFLICTING:")]
    if real_missing:
        reasoning_parts.append(f"missing={', '.join(real_missing)}")
    else:
        reasoning_parts.append("no major evidence gaps")

    confidence_map = {"A": 0.88, "B": 0.70, "C": 0.45, "D": 0.20}
    confidence = confidence_map[overall]
    confidence = min(0.99, max(0.05, confidence + (quality - 3) * 0.04))

    return JudgeResult(
        overall_class=overall,
        search_space_score=ss,
        objective_clarity_score=obj,
        data_or_simulator_score=data,
        evidence_quality_score=quality,
        reasoning="; ".join(reasoning_parts),
        missing_evidence=list(dossier.missing_evidence),
        recommended_next_step=_recommended_next_step(dossier),
        confidence=round(confidence, 2),
        incumbent_bottleneck_score=bottleneck,
        # Keyword rules cannot reliably classify the mode of AI advance.
        ai_advance_mode="unclear",
    )


# ---------------------------------------------------------------------------
# LLM Judge (OpenAI-compatible endpoint, configured service)
# ---------------------------------------------------------------------------

def _build_headers(settings: ApiSettings) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {settings.openrouter_api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": settings.user_agent,
    }


def _build_payload(settings: ApiSettings, dossier: EvidenceDossier) -> dict[str, Any]:
    dossier_json = json.dumps(asdict(dossier), ensure_ascii=False)
    system_prompt = (
        "You are a conservative research judge for the AI Problem Observatory. "
        "Use ONLY the provided evidence dossier.\n\n"
        "Operational definition: a problem is AI-tractable when (a) the three "
        "structural criteria hold — vast search space, clear computable "
        "objective, and a usable feedback signal (abundant data, a "
        "high-fidelity simulator, OR an automatic verifier) — AND (b) the "
        "best CURRENT NON-AI method has an order-of-magnitude gap in speed, "
        "cost, accuracy, or attainable scale that an AI method could "
        "plausibly close. (a) measures whether AI can enter; (b) measures "
        "whether AI is needed.\n\n"
        "Score five dimensions, each 1-5:\n"
        "- search_space_score: vast / combinatorial / high-dimensional?\n"
        "- objective_clarity_score: clear, computable success metric?\n"
        "- data_or_simulator_score: is there a feedback signal to learn or "
        "search against — a public dataset / benchmark, a high-fidelity "
        "simulator, OR an automatic verifier? A mechanical verifier (proof "
        "checker, exact objective / certificate check, test oracle) is the "
        "data-EQUIVALENT for theoretical / algorithmic / mathematical problems "
        "and MUST be scored just as highly as a dataset — do NOT penalise a "
        "problem for lacking a dataset when correctness is mechanically "
        "checkable (the AlphaTensor / FunSearch / AlphaProof / LegoNE "
        "pattern).\n"
        "- incumbent_bottleneck_score: 5 = incumbent non-AI methods hit a "
        "documented order-of-magnitude wall (cost, time, accuracy, scale); "
        "3 = a clear but moderate gap; 1 = incumbents are already near "
        "saturation (AI would add only incremental gains) OR the dossier "
        "(especially current_bottlenecks) gives no usable evidence.\n"
        "- evidence_quality_score: how trustworthy/grounded the dossier is.\n\n"
        "Also classify ai_advance_mode — the expected mode of AI advance:\n"
        "- 'acceleration': incumbents solve it in principle but are orders of "
        "magnitude too slow/expensive (AlphaFold mode).\n"
        "- 'accuracy_or_scale_jump': incumbents hit an accuracy or scale wall "
        "AI could jump past (GraphCast mode).\n"
        "- 'novel_solutions': the space is beyond systematic human/classical "
        "exploration; AI search could find qualitatively new solutions "
        "(AlphaTensor mode).\n"
        "- 'incremental': incumbents are near saturation; AI adds marginal "
        "gains.\n"
        "- 'unclear': the dossier does not support a classification.\n\n"
        "Do NOT output an overall class — it is computed from your scores by "
        "a fixed rule. If evidence is weak, lower the score and confidence "
        "instead of guessing."
    )
    user_prompt = (
        "Return a JSON object matching the schema exactly. "
        "Keep reasoning concise and grounded in the dossier.\n\n"
        f"Evidence dossier:\n{dossier_json}"
    )
    payload = {
        "model": settings.openrouter_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": settings.judge_max_tokens,
        "response_format": {"type": "json_schema", "json_schema": _OPENROUTER_SCHEMA},
        "stream": False,
    }
    if settings.judge_send_temperature:
        payload["temperature"] = settings.judge_temperature
    if not settings.judge_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    elif settings.judge_thinking_budget > 0:
        payload["thinking_token_budget"] = settings.judge_thinking_budget
    return payload


def _post_json(url: str, payload: dict, headers: dict, timeout: float, retries: int) -> dict:
    from ..shared.http_utils import http_post_json
    retryable_codes = {408, 409, 425, 429, 500, 502, 503, 504}
    attempts = max(1, retries + 1)
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            raw = http_post_json(url, payload, headers=headers, timeout=timeout)
            response = json.loads(raw)
            if isinstance(response, dict):
                response.setdefault("_agent3_request_attempts", attempt + 1)
            return response
        except urllib.error.HTTPError as err:
            body_text = err.read().decode("utf-8", errors="ignore")
            if err.code in retryable_codes and attempt + 1 < attempts:
                last_error = RuntimeError(f"HTTP {err.code}: {body_text}")
                time.sleep(min(8.0, 0.5 * (2 ** attempt)))
                continue
            raise RuntimeError(f"LLM API HTTP {err.code}: {body_text}") from err
        except Exception as err:
            last_error = err
            if attempt + 1 < attempts:
                time.sleep(min(8.0, 0.5 * (2 ** attempt)))
    if last_error:
        raise last_error
    raise RuntimeError("LLM API request failed")


def _coerce_result(payload: Any) -> JudgeResult:
    if not isinstance(payload, dict):
        raise ValueError("OpenRouter payload is not a JSON object")

    def _score(name: str) -> int:
        value = payload.get(name)
        if isinstance(value, bool):
            raise ValueError(f"OpenRouter payload has invalid {name}")
        return max(1, min(5, int(value)))

    ss = _score("search_space_score")
    obj = _score("objective_clarity_score")
    data = _score("data_or_simulator_score")
    bottleneck = _score("incumbent_bottleneck_score")
    quality = _score("evidence_quality_score")

    mode = str(payload.get("ai_advance_mode", "")).strip().lower()
    if mode not in _AI_ADVANCE_MODES:
        raise ValueError("OpenRouter payload has invalid ai_advance_mode")

    confidence = max(0.0, min(1.0, float(payload.get("confidence", 0.0))))
    missing = [str(i).strip() for i in payload.get("missing_evidence", []) if str(i).strip()]
    return JudgeResult(
        # Class is derived from scores, never taken from the LLM — keeps the
        # documented A/B/C/D thresholds load-bearing and auditable.
        overall_class=_overall_class(ss, obj, data, quality, bottleneck),
        search_space_score=ss,
        objective_clarity_score=obj,
        data_or_simulator_score=data,
        evidence_quality_score=quality,
        reasoning=str(payload.get("reasoning", "")).strip(),
        missing_evidence=missing,
        recommended_next_step=str(payload.get("recommended_next_step", "")).strip(),
        confidence=round(confidence, 2),
        incumbent_bottleneck_score=bottleneck,
        ai_advance_mode=mode,
    )


def _openrouter_judge_with_metadata(
    dossier: EvidenceDossier, settings: ApiSettings
) -> ScoringOutcome:
    if not settings.openrouter_api_key:
        raise ValueError("LLM API key missing (set AIPROBLEM_OPENROUTER_API_KEY)")
    started = time.monotonic()
    response = _post_json(
        settings.openrouter_endpoint,
        _build_payload(settings, dossier),
        _build_headers(settings),
        timeout=settings.llm_timeout_seconds,
        retries=settings.retries,
    )
    returned_model = str(response.get("model") or "").strip()
    if returned_model != settings.openrouter_model:
        raise ValueError(
            "LLM API returned model "
            f"{returned_model!r} for requested {settings.openrouter_model!r}"
        )
    choices = response.get("choices") or []
    if not choices:
        raise ValueError("LLM API response had no choices")
    content = choices[0].get("message", {}).get("content")
    if isinstance(content, str):
        extracted = extract_trailing_json(content)
        if extracted is None:
            raise ValueError("LLM API response content did not contain a JSON object")
        content = json.loads(extracted)
    return ScoringOutcome(
        judge=_coerce_result(content),
        metadata=ScoringMetadata(
            requested_model=settings.openrouter_model,
            returned_model=returned_model,
            attempts=int(response.get("_agent3_request_attempts") or 1),
            latency_seconds=round(time.monotonic() - started, 6),
        ),
    )


def _openrouter_judge(dossier: EvidenceDossier, settings: ApiSettings) -> JudgeResult:
    return _openrouter_judge_with_metadata(dossier, settings).judge


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def score_dossier(dossier: EvidenceDossier, settings: ApiSettings | None = None) -> JudgeResult:
    """Score a dossier using the configured Judge backend.

    `judge_provider` semantics:
      - ``"openrouter"``: LLM judge ONLY. Transient errors are retried inside
        ``_post_json``; if the LLM ultimately fails or the response is
        malformed, the exception is **re-raised** so the caller (pipeline)
        can decide whether to skip the dossier. We do NOT silently fall back
        to the rule-based judge — that would mix LLM-scored and rule-scored
        results in the same ranked.jsonl and quietly corrupt downstream
        precision/recall numbers (same failure mode as the agent1 "rules
        fallback" incident).
      - ``"rules"``: rule-based judge by design.
    """
    active = settings or ApiSettings.from_env()
    if active.judge_provider == "openrouter":
        return _openrouter_judge(dossier, active)
    return _rule_based_judge(dossier)


def score_dossier_with_metadata(
    dossier: EvidenceDossier, settings: ApiSettings | None = None
) -> ScoringOutcome:
    """Score one dossier and retain auditable request metadata."""
    active = settings or ApiSettings.from_env()
    if active.judge_provider == "openrouter":
        return _openrouter_judge_with_metadata(dossier, active)
    started = time.monotonic()
    judge = _rule_based_judge(dossier)
    return ScoringOutcome(
        judge=judge,
        metadata=ScoringMetadata(
            requested_model="rules",
            returned_model="rules",
            attempts=1,
            latency_seconds=round(time.monotonic() - started, 6),
        ),
    )
