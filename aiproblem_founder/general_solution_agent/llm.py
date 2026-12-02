"""Exact-model structured calls for independent retrieval planning and assessment."""
from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Callable

from ..shared.http_utils import IndeterminatePostError, http_post_json, sanitize_diagnostic
from ..shared.settings import ApiSettings
from ..shared.text import extract_trailing_json
from ..solved_agent._llm_retry import _backoff_for as llm_retry_backoff
from .inputs import IDENTITY_FIELDS


PROMPT_VERSION = "general-solution-v20"
SCHEMA_VERSION = "general-solution-schema-v13"
QUERY_ANCHOR_POLICY = "general-solution-exact-anchor-v5"
logger = logging.getLogger(__name__)

RETRIEVAL_INTENTS = (
    "exact_task_solution",
    "core_subproblem_solution",
)

_QUERY_SYSTEM = """You plan an independent, method-agnostic scientific literature search.
Cover experimental, theoretical, computational, engineering, AI, and hybrid methods. Return one
named object for each required intent. Each object contains exactly five concise
`query_terms`; a conventional scientific phrase may contain up to three words. Use no Boolean
operators, search wildcards, prose, or venue/year restrictions. A literal adsorbate-star notation
already present in the named problem is not a search wildcard. Select
compact publication-title vocabulary. Every query term must describe the current named problem
or a direct scientific synonym. Prefer single keywords, using a phrase only for an indivisible
scientific name; do not repeat concepts or paraphrase the entire question in the query terms.
Do not import vocabulary from unrelated topics. The exact-task
terms should include the distinctive subject or material, the task object, and the common
scientific result or solution noun. Preserve both sides of a conflicting objective using their
shortest common terms. Preserve distinctive scientific identifiers from the named problem,
including its alphanumeric terms and uppercase acronyms. Include every supplied
required_exact_anchors entry in the exact-task query. These anchors are derived only from the
named problem. A punctuation-joined scientific identifier can preserve multiple anchor components
while counting as one query term; retain its original punctuation and spacing. Do not concatenate
a number with its unit or an element with its separated ionization state. Do not replace
it with a different scientific entity or state. If a validation error is supplied, correct the
missing identifiers while retaining exactly five query terms for each intent.
The exact-task intent targets
the complete named problem; the core intent targets its essential bottleneck. Do not assume that
the problem is solved or unsolved."""

_ASSESS_SYSTEM = """You are a method-agnostic scientific solution fact checker. Judge only the
current independently retrieved candidate papers and excerpts. Classify every candidate before
assigning a level. Experimental, theoretical, computational, engineering, AI, and hybrid results
are equally eligible. Primary studies must carry Level 4-5; reviews can establish consensus but
cannot alone prove Level 4-5. Adjacent work is not an exact/core solution. A framework, observed
phenomenon, or future proposal is not a demonstrated solution. Full named scope requires every
explicitly named objective, including both sides of a conflicting objective.
Judge functional overlap with the named problem, not whether a paper repeats its wording.
Do not invent a required mechanism, design, or operating condition absent from the named problem.
A credible result on an essential named function can be core_subproblem even when other named
goals remain unsolved; incomplete total scope alone does not make it adjacent. A result on one
side of conflicting objectives can support core or narrow progress according to its importance,
but never full_named_scope. Adjacent work does not directly solve the task or an essential named
function. Before Level 1, check whether any primary study provides credible core progress,
including by a different eligible method than initially envisaged.
For an explanatory, mechanistic, or either/or question, a validated result on one named mechanism,
condition, or side of the comparison can be core progress. A study need not settle the entire
debate to count as a direct attempt or partial result. Do not classify it as adjacent solely
because it does not phrase its conclusion as an answer to the full question.
An abstract of a primary study CAN supply result evidence if it reports actual outcomes and
validation; abstract_only is not metadata_only. Reviews can report established methods and
partial results: retain evidence_type=review, and set produced_solution_result=true only when
the supplied review text actually reports such results. A review need not produce an ORIGINAL
result to substantiate Level 2 or 3. Primary studies are required for Levels 4-5, NOT for all
progress levels. Review-only retrieval is not by itself a reason for Untouched.
Independent validation requires actual separate validation or reproduction with primary or
benchmark evidence. An independently authored commentary, review, restatement, or the original
authors' claim is NOT independent validation. Set independent_validation=false for reviews and
commentaries; do not treat their publication as an independent replication experiment.
For every on-topic candidate claimed to produce a solution result, select one or more
support_evidence_ids from that same candidate's supplied evidence_snippets. Metadata-only papers
have no result evidence: set produced_solution_result and independent_validation to false.
Classify their topical relevance from the title, but do not infer success or failure from missing
text. Recovered publisher/database abstracts are abstract_only, never full text. Never invent an ID
or transfer a result, method, evidence ID, or summary between candidate indices.

Rubric: Level 1 Untouched = no credible method directly treats the problem or core subproblem.
Level 2 Initial Attempts = proof of concept, scattered attempts, or narrow ingredients only.
Level 3 Partial Progress = credible partial core results with important scope or validation gaps.
Level 4 Major Progress = validated major progress on the complete task or essential core, with
important scope, robustness, generalization, durability, deployment, or remaining subproblems.
Level 5 Broadly Solved = decisive full-scope solutions, independently validated or reproduced and
established as reliable field practice; a single paper, venue prestige, or author claim is never
enough. State concrete solved components and remaining named scope."""


_QUERY_PAIR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "query_terms": {
            "type": "array", "minItems": 5, "maxItems": 5,
            "items": {"type": "string", "minLength": 1},
        },
    },
    "required": ["query_terms"],
}

_QUERY_SCHEMA: dict[str, Any] = {
    "name": "general_solution_query_plan",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "queries": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "exact_task_solution": _QUERY_PAIR_SCHEMA,
                    "core_subproblem_solution": _QUERY_PAIR_SCHEMA,
                },
                "required": list(RETRIEVAL_INTENTS),
            },
        },
        "required": ["queries"],
    },
}

_CANDIDATE_CLASSIFICATION = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "candidate_index": {"type": "integer", "minimum": 0},
        "relevance": {
            "type": "string",
            "enum": ["exact", "core_subproblem", "narrow_ingredient", "adjacent", "off_topic"],
        },
        "method_type": {
            "type": "string",
            "enum": ["experimental", "theoretical", "computational", "engineering", "AI", "hybrid"],
        },
        "evidence_type": {
            "type": "string",
            "enum": ["primary_study", "review", "benchmark", "commentary"],
        },
        "scope_coverage": {
            "type": "string",
            "enum": ["none", "narrow_ingredient", "core_subproblem", "full_named_scope"],
        },
        "produced_solution_result": {"type": "boolean"},
        "validation_types": {"type": "array", "items": {"type": "string"}},
        "independent_validation": {"type": "boolean"},
        "is_framework_only": {"type": "boolean"},
        "is_phenomenon_only": {"type": "boolean"},
        "is_future_proposal": {"type": "boolean"},
        "support_evidence_ids": {
            "type": "array", "maxItems": 3, "uniqueItems": True,
            "items": {"type": "string", "minLength": 1},
        },
        "evidence_summary": {"type": "string"},
    },
    "required": [
        "candidate_index", "relevance", "method_type", "evidence_type",
        "scope_coverage", "produced_solution_result", "validation_types",
        "independent_validation", "is_framework_only", "is_phenomenon_only",
        "is_future_proposal", "support_evidence_ids", "evidence_summary",
    ],
}

_ASSESS_SCHEMA: dict[str, Any] = {
    "name": "general_solution_assessment",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "candidate_assessments": {"type": "array", "items": _CANDIDATE_CLASSIFICATION},
            "assessment": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "general_solution_level": {"type": "integer", "minimum": 1, "maximum": 5},
                    "scope_coverage": {
                        "type": "string",
                        "enum": ["none", "narrow_ingredient", "core_subproblem", "full_named_scope"],
                    },
                    "dominant_solution_method": {
                        "type": "string",
                        "enum": ["experimental", "theoretical", "computational", "engineering", "AI", "hybrid", "none"],
                    },
                    "independent_validation": {"type": "boolean"},
                    "key_paper_indices": {
                        "type": "array", "maxItems": 5, "items": {"type": "integer", "minimum": 0},
                    },
                    "solved_components": {"type": "array", "items": {"type": "string"}},
                    "remaining_named_scope": {"type": "array", "items": {"type": "string"}},
                    "reasoning": {"type": "string"},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                },
                "required": [
                    "general_solution_level", "scope_coverage", "dominant_solution_method",
                    "independent_validation", "key_paper_indices", "solved_components",
                    "remaining_named_scope", "reasoning", "confidence",
                ],
            },
        },
        "required": ["candidate_assessments", "assessment"],
    },
}


class StructuredOutputError(ValueError):
    """Provider response or model output did not match the required contract."""


class ExactModelMismatchError(RuntimeError):
    """The provider returned a model outside the frozen run contract."""


class LLMAuthenticationError(RuntimeError):
    """Provider authorization failed for the entire configured run."""


class LLMServiceError(RuntimeError):
    """The model request failed; stop dispatching items until the service recovers."""

    def __init__(self, message: str, *, retry_safe: bool = False) -> None:
        super().__init__(message)
        self.retry_safe = retry_safe


_QUESTION_WORDS = {
    "a", "an", "are", "as", "at", "be", "by", "can", "could", "did", "do",
    "does", "for", "from", "how", "in", "is", "of", "on", "should", "the",
    "to", "was", "were", "what", "when", "where", "which", "why", "will",
    "with", "would",
}
_IDENTIFIER_PATTERN = r"[A-Za-z][A-Za-z0-9]*|[0-9]+[A-Za-z]+"


def _required_exact_anchors(canonical_problem: str) -> list[str]:
    """Select at most two high-information identifiers that must survive planning."""

    ranked: list[tuple[int, int, str]] = []
    seen: set[str] = set()
    tokens = re.findall(_IDENTIFIER_PATTERN, canonical_problem)
    for position, token in enumerate(tokens):
        folded = token.casefold()
        if folded in seen or folded in _QUESTION_WORDS:
            continue
        # Lowercase vN release labels are optional query terms, not scientific anchors.
        # Keep uppercase identifiers such as V1 (visual cortex) eligible.
        if re.fullmatch(r"v[0-9]+", token):
            continue
        priority = 0
        if any(char.isdigit() for char in token) and any(char.isalpha() for char in token):
            priority = 3
        elif token.isupper() and 2 <= len(token) <= 12:
            priority = 2
        elif re.fullmatch(r"[A-Z][a-z]", token):
            priority = 1
        if priority:
            seen.add(folded)
            ranked.append((-priority, position, token))
    ranked.sort()
    return [token for _, _, token in ranked[:2]]


def _evidence_snippets(candidate: dict[str, Any], candidate_index: int) -> list[dict[str, str]]:
    """Give each exact supplied evidence sentence an owned, deterministic identifier."""

    snippets: list[dict[str, str]] = []
    for field in ("abstract", "fulltext_excerpt"):
        text = str(candidate.get(field) or "").strip()
        if not text:
            continue
        for part in re.split(r"(?:\r?\n)+|(?<=[.!?])\s+", text):
            normalized = " ".join(part.split()).strip()
            if not normalized:
                continue
            snippets.append({
                "evidence_id": f"c{candidate_index}-e{len(snippets)}",
                "text": normalized,
            })
    return snippets


Transport = Callable[[str, dict, dict[str, str], float], bytes]
Sleeper = Callable[[float], None]


def _safe_identity(identity: dict[str, Any]) -> dict[str, str]:
    value: dict[str, str] = {}
    for field in IDENTITY_FIELDS:
        text = str(identity.get(field) or "").strip()
        if not text:
            raise ValueError(f"{field} is required")
        value[field] = text
    return value


def _response_object(raw: bytes) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        envelope = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise StructuredOutputError("LLM API envelope is not JSON") from exc
    if not isinstance(envelope, dict):
        raise StructuredOutputError("LLM API envelope must be an object")
    choices = envelope.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise StructuredOutputError("LLM API response has no usable choice")
    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise StructuredOutputError("LLM API response has no message")
    parsed: Any = None
    for channel in ("content", "reasoning_content", "reasoning"):
        content = message.get(channel)
        if isinstance(content, dict):
            parsed = content
            break
        if isinstance(content, list):
            content = "".join(
                str(part.get("text") or "") for part in content if isinstance(part, dict)
            )
        if isinstance(content, str) and content.strip():
            try:
                parsed = json.loads(content)
            except json.JSONDecodeError:
                trailing = extract_trailing_json(content)
                if trailing:
                    try:
                        parsed = json.loads(trailing)
                    except json.JSONDecodeError:
                        parsed = None
            if isinstance(parsed, dict):
                break
    if not isinstance(parsed, dict):
        raise StructuredOutputError("LLM response did not contain a JSON object")
    return parsed, envelope


def _http_status(exc: BaseException) -> int | None:
    for value in (
        getattr(getattr(exc, "response", None), "status_code", None),
        getattr(exc, "status_code", None),
        getattr(exc, "code", None),
    ):
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, IndeterminatePostError):
        return False
    if isinstance(exc, (StructuredOutputError, TimeoutError, ConnectionError)):
        return True
    retryable_transport_names = {
        "Timeout", "ReadTimeout", "ConnectTimeout", "ConnectionError",
        "ReadTimeoutError", "ConnectTimeoutError", "ProtocolError",
    }
    if any(
        cls.__name__ in retryable_transport_names
        and cls.__module__.split(".", 1)[0] in {"requests", "urllib3"}
        for cls in type(exc).__mro__
    ):
        return True
    status = _http_status(exc)
    return status in {408, 429} or bool(status and 500 <= status <= 599)


def _validate_query_output(
    value: dict[str, Any], identity: dict[str, str] | None = None,
) -> list[dict[str, str]]:
    queries = value.get("queries")
    if not isinstance(queries, dict) or set(queries) != set(RETRIEVAL_INTENTS):
        raise StructuredOutputError("query plan must contain the two named intent objects")
    normalized: list[dict[str, str]] = []
    for intent in RETRIEVAL_INTENTS:
        row = queries[intent]
        if not isinstance(row, dict):
            raise StructuredOutputError("query plan row must be an object")
        terms = row.get("query_terms")
        if not isinstance(terms, list) or len(terms) != 5:
            raise StructuredOutputError("query_terms must contain exactly five terms")
        words = [str(term or "").strip() for term in terms]
        problem = identity["canonical_problem"] if identity else ""
        # Compact spellings may pass identifier validation but miss the article
        # in OpenAlex (e.g. a number joined to its unit). Restore only literal
        # separated identifiers already present in the named problem.
        separated = re.findall(r"\b([0-9]+)\s+([A-Za-z]+)\b", problem)
        separated += re.findall(r"\b([A-Z][a-z]?)\s+([IVX]+)\b", problem)
        for first, second in separated:
            compact = r"(?<!\w)" + re.escape(first + second) + r"(?!\w)"
            words = [re.sub(compact, first + " " + second, word, flags=re.I) for word in words]
        invalid_terms = [
            {"index": index, "term": word, "word_count": len(word.split())}
            for index, word in enumerate(words) if not word or len(word.split()) > 3
        ]
        if invalid_terms:
            raise StructuredOutputError(
                "query terms must be concise phrases of one to three words; "
                f"intent={intent}; rejected_terms={invalid_terms!r}"
            )
        if any(token.casefold().strip("(),") in {"and", "or", "not"}
               for word in words for token in word.split()):
            raise StructuredOutputError("planned searches cannot contain Boolean operators")
        literal_stars = set(re.findall(r"\b[A-Z][a-z]?\*", problem))
        for word in words:
            without_literals = word
            for literal in literal_stars:
                without_literals = re.sub(r"(?<![A-Za-z])" + re.escape(literal), "", without_literals)
            if "*" in without_literals:
                raise StructuredOutputError("planned searches cannot contain wildcards")
        query = " ".join(words)
        normalized.append({"intent": intent, "query": query})
    if identity is not None:
        required_anchors = _required_exact_anchors(identity["canonical_problem"])
        # Use the same identifier boundaries as the problem, without rewriting the
        # actual search terms: Am(VI) contains Am and VI, but Am(III) does not.
        exact_terms = {
            term.casefold()
            for term in re.findall(_IDENTIFIER_PATTERN, normalized[0]["query"])
        }
        problem = identity["canonical_problem"]
        for token in re.findall(_IDENTIFIER_PATTERN, normalized[0]["query"]):
            # Typed nucleic-acid abbreviations and subtype suffixes retain the
            # full acronym/subtype, never a prefix of a different identifier.
            acronym = re.fullmatch(r"[a-z]+([A-Z]{2,})", token)
            if acronym and token in re.findall(_IDENTIFIER_PATTERN, problem):
                exact_terms.add(acronym.group(1).casefold())
            subtype = re.fullmatch(r"[A-Z]{2,}([0-9]+[A-Z]+)", token)
            if subtype:
                exact_terms.add(subtype.group(1).casefold())
        missing = [anchor for anchor in required_anchors if anchor.casefold() not in exact_terms]
        if missing:
            raise StructuredOutputError(
                "exact-task query dropped a distinctive identifier from the named problem: "
                f"missing={missing!r}; exact_query={normalized[0]['query']!r}"
            )
    return normalized


def _validate_assessment_output(
    value: dict[str, Any], candidates: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    candidate_count = len(candidates)
    classifications = value.get("candidate_assessments")
    proposal = value.get("assessment")
    if not isinstance(classifications, list) or not isinstance(proposal, dict):
        raise StructuredOutputError("assessment output is missing required objects")
    if not all(isinstance(row, dict) for row in classifications):
        raise StructuredOutputError("candidate assessment rows must be objects")
    indices = [row.get("candidate_index") for row in classifications]
    if any(isinstance(index, bool) or not isinstance(index, int) for index in indices):
        raise StructuredOutputError("candidate indices must be integers")
    if sorted(indices) != list(range(candidate_count)) or len(indices) != candidate_count:
        raise StructuredOutputError("candidate assessments must cover every candidate once")
    enum_fields = {
        "relevance": {"exact", "core_subproblem", "narrow_ingredient", "adjacent", "off_topic"},
        "method_type": {"experimental", "theoretical", "computational", "engineering", "AI", "hybrid"},
        "evidence_type": {"primary_study", "review", "benchmark", "commentary"},
        "scope_coverage": {"none", "narrow_ingredient", "core_subproblem", "full_named_scope"},
    }
    for row in classifications:
        for field, allowed in enum_fields.items():
            if row.get(field) not in allowed:
                raise StructuredOutputError(f"candidate assessment has invalid {field}")
        for field in (
            "produced_solution_result", "independent_validation", "is_framework_only",
            "is_phenomenon_only", "is_future_proposal",
        ):
            if not isinstance(row.get(field), bool):
                raise StructuredOutputError(f"candidate assessment has invalid {field}")
        if not isinstance(row.get("validation_types"), list) or not all(
            isinstance(item, str) for item in row["validation_types"]
        ):
            raise StructuredOutputError("candidate assessment has invalid validation_types")
        if not str(row.get("evidence_summary") or "").strip():
            raise StructuredOutputError("candidate assessment lacks evidence_summary")
        candidate = candidates[int(row["candidate_index"])]
        if candidate.get("evidence_status") == "metadata_only" and (
            row["produced_solution_result"] or row["independent_validation"]
        ):
            raise StructuredOutputError("metadata-only candidate cannot establish a result or validation")
        if row["independent_validation"] and row["evidence_type"] in {"review", "commentary"}:
            raise StructuredOutputError("a review or commentary is not independent validation")
        support_ids = row.get("support_evidence_ids")
        if not isinstance(support_ids, list) or not all(
            isinstance(evidence_id, str) and evidence_id for evidence_id in support_ids
        ):
            raise StructuredOutputError("candidate assessment has invalid support_evidence_ids")
        owned_ids = {
            snippet["evidence_id"]
            for snippet in _evidence_snippets(candidate, int(row["candidate_index"]))
        }
        if any(evidence_id not in owned_ids for evidence_id in support_ids):
            raise StructuredOutputError(
                "solution-support evidence ID is not grounded in its candidate evidence"
            )
        requires_support = (
            row["produced_solution_result"]
            and row["relevance"] in {"exact", "core_subproblem", "narrow_ingredient"}
            and candidate.get("evidence_status") != "metadata_only"
        )
        if requires_support and not support_ids:
            raise StructuredOutputError(
                "solution-support evidence ID is not grounded in its candidate evidence"
            )
    level = proposal.get("general_solution_level")
    if isinstance(level, bool) or not isinstance(level, int) or level not in range(1, 6):
        raise StructuredOutputError("assessment has invalid general_solution_level")
    if proposal.get("scope_coverage") not in {
        "none", "narrow_ingredient", "core_subproblem", "full_named_scope",
    }:
        raise StructuredOutputError("assessment has invalid scope_coverage")
    if proposal.get("dominant_solution_method") not in {
        "experimental", "theoretical", "computational", "engineering", "AI", "hybrid", "none",
    }:
        raise StructuredOutputError("assessment has invalid dominant_solution_method")
    if not isinstance(proposal.get("independent_validation"), bool):
        raise StructuredOutputError("assessment has invalid independent_validation")
    key_indices = proposal.get("key_paper_indices")
    if not isinstance(key_indices, list) or any(
        isinstance(index, bool) or not isinstance(index, int)
        or index < 0 or index >= candidate_count for index in key_indices
    ):
        raise StructuredOutputError("assessment has invalid key_paper_indices")
    for field in ("solved_components", "remaining_named_scope"):
        if not isinstance(proposal.get(field), list) or not all(
            isinstance(item, str) for item in proposal[field]
        ):
            raise StructuredOutputError(f"assessment has invalid {field}")
    if not str(proposal.get("reasoning") or "").strip():
        raise StructuredOutputError("assessment lacks reasoning")
    confidence = proposal.get("confidence")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
        raise StructuredOutputError("assessment has invalid confidence")
    return classifications, proposal


class GeneralSolutionLLM:
    def __init__(
        self,
        settings: ApiSettings,
        *,
        transport: Transport | None = None,
        sleep: Sleeper = time.sleep,
    ) -> None:
        if not settings.openrouter_api_key:
            raise ValueError("LLM API key missing")
        if not settings.openrouter_model.strip():
            raise ValueError("LLM model missing")
        self.settings = settings
        self._sleep = sleep
        self._transport = transport or (
            lambda url, payload, headers, timeout: http_post_json(
                url, payload, headers=headers, timeout=timeout
            )
        )

    @property
    def requested_model(self) -> str:
        return self.settings.openrouter_model

    def _call(
        self,
        *,
        messages: list[dict[str, str]],
        schema: dict[str, Any],
        validator: Callable[[dict[str, Any]], Any],
        query_retry_feedback: bool = False,
        max_tokens: int | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        payload: dict[str, Any] = {
            "model": self.settings.openrouter_model,
            "messages": messages,
            "max_tokens": self.settings.judge_max_tokens if max_tokens is None else max_tokens,
            "response_format": {"type": "json_schema", "json_schema": schema},
            "stream": False,
        }
        if self.settings.judge_send_temperature:
            payload["temperature"] = self.settings.judge_temperature
        if not self.settings.judge_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        elif self.settings.judge_thinking_budget > 0:
            payload["thinking_token_budget"] = self.settings.judge_thinking_budget
        headers = {
            "Authorization": f"Bearer {self.settings.openrouter_api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": self.settings.user_agent,
        }
        started = time.monotonic()
        last_error: BaseException | None = None
        for attempt in range(1, max(1, self.settings.retries + 1) + 1):
            transport_pending = True
            try:
                raw = self._transport(
                    self.settings.openrouter_endpoint,
                    payload,
                    headers,
                    self.settings.llm_timeout_seconds,
                )
                transport_pending = False
                value, envelope = _response_object(raw)
                returned_model = str(envelope.get("model") or "").strip()
                if returned_model != self.settings.openrouter_model:
                    raise ExactModelMismatchError(
                        f"exact model mismatch: requested {self.settings.openrouter_model!r}, "
                        f"returned {returned_model!r}"
                    )
                validated = validator(value)
                metadata = {
                    "requested_model": self.settings.openrouter_model,
                    "returned_model": returned_model,
                    "prompt_version": PROMPT_VERSION,
                    "schema_version": SCHEMA_VERSION,
                    "attempts": attempt,
                    "elapsed_seconds": round(time.monotonic() - started, 6),
                    "usage": envelope.get("usage") if isinstance(envelope.get("usage"), dict) else {},
                }
                return validated, metadata
            except BaseException as exc:
                last_error = exc
                if _http_status(exc) in {401, 403}:
                    raise LLMAuthenticationError(f"LLM API authorization failed (HTTP {_http_status(exc)})") from exc
                if not _retryable(exc) or attempt > self.settings.retries:
                    # Only errors from the LLM transport are service-wide. Schema
                    # validation stays item-local; PDF transport never enters here.
                    if transport_pending and isinstance(exc, Exception) and not isinstance(exc, MemoryError):
                        raise LLMServiceError(
                            f"LLM request failed after {attempt} attempt(s): "
                            f"{type(exc).__name__}: {sanitize_diagnostic(exc)}",
                            retry_safe=_retryable(exc),
                        ) from exc
                    raise
                if query_retry_feedback and isinstance(exc, StructuredOutputError):
                    # Query repair only: never feed previous assessment judgments
                    # into a new assessment or turn a rejected query into a fallback.
                    payload["messages"] = [*messages, {
                        "role": "user",
                        "content": json.dumps({
                            "query_validation_error": str(exc),
                            "instruction": (
                                "Return a corrected complete query plan satisfying the original "
                                "schema and all required_exact_anchors. Do not change the problem."
                            ),
                        }, ensure_ascii=False),
                    }]
                wait = llm_retry_backoff(attempt - 1)
                logger.warning(
                    "%s: %s; retry #%d after %.1fs",
                    schema["name"], type(exc).__name__, attempt, wait,
                )
                self._sleep(wait)
        raise last_error or RuntimeError("LLM call failed")

    def probe(self) -> dict[str, Any]:
        """Small exact-model health call, separate from scientific evidence."""
        def validate(value: dict[str, Any]) -> None:
            if value != {"ready": True}:
                raise StructuredOutputError("model health probe did not confirm readiness")

        _, metadata = self._call(
            messages=[{"role": "user", "content": 'Return only JSON: {"ready": true}'}],
            schema={
                "name": "general_solution_service_probe", "strict": True,
                "schema": {"type": "object", "additionalProperties": False,
                           "properties": {"ready": {"type": "boolean"}}, "required": ["ready"]},
            },
            validator=validate, max_tokens=32,
        )
        return metadata

    def plan_queries(
        self,
        identity: dict[str, Any],
        retrieval_cutoff: str,
    ) -> tuple[list[dict[str, str]], dict[str, Any]]:
        safe_identity = _safe_identity(identity)
        packet = {
            "problem": safe_identity,
            "retrieval_cutoff": str(retrieval_cutoff),
            "required_intents": list(RETRIEVAL_INTENTS),
            "required_exact_anchors": _required_exact_anchors(safe_identity["canonical_problem"]),
        }
        queries, metadata = self._call(
            messages=[
                {"role": "system", "content": _QUERY_SYSTEM},
                {"role": "user", "content": json.dumps(packet, ensure_ascii=False)},
            ],
            schema=_QUERY_SCHEMA,
            validator=lambda value: _validate_query_output(value, safe_identity),
            query_retry_feedback=True,
        )
        return queries, metadata

    def assess_candidates(
        self,
        identity: dict[str, Any],
        candidates: list[dict[str, Any]],
        retrieval_cutoff: str,
    ) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
        visible_fields = (
            "title", "doi", "url", "year", "venue", "evidence_status",
            "retrieval_intents", "cited_by_count", "abstract_provenance", "evidence_unavailable",
        )
        visible_candidates = [
            {"candidate_index": index, **{
                field: candidate.get(field) for field in visible_fields
            }, "evidence_snippets": _evidence_snippets(candidate, index)}
            for index, candidate in enumerate(candidates)
        ]
        packet = {
            "problem": _safe_identity(identity),
            "retrieval_cutoff": str(retrieval_cutoff),
            "candidates": visible_candidates,
        }
        validated, metadata = self._call(
            messages=[
                {"role": "system", "content": _ASSESS_SYSTEM},
                {"role": "user", "content": json.dumps(packet, ensure_ascii=False)},
            ],
            schema=_ASSESS_SCHEMA,
            validator=lambda value: _validate_assessment_output(value, candidates),
        )
        classifications, proposal = validated
        by_index = {int(row["candidate_index"]): row for row in classifications}
        screened: list[dict[str, Any]] = []
        for index, candidate in enumerate(candidates):
            classification = by_index[index]
            merged = dict(candidate)
            merged.update({key: value for key, value in classification.items() if key != "candidate_index"})
            snippet_by_id = {
                snippet["evidence_id"]: snippet["text"]
                for snippet in _evidence_snippets(candidate, index)
            }
            merged["support_excerpt"] = " ".join(
                snippet_by_id[evidence_id]
                for evidence_id in classification["support_evidence_ids"]
            )
            screened.append(merged)
        return screened, proposal, metadata
