from __future__ import annotations

import re
from difflib import SequenceMatcher

# Shared text utilities: normalisation, sentence splitting, similarity.


_WHITESPACE = re.compile(r"\s+")
_NON_WORD = re.compile(r"[^a-z0-9\s-]+")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def normalize_whitespace(text: str) -> str:
    if not text:
        return ""
    return _WHITESPACE.sub(" ", text).strip()


def strip_markdown_fence(s: str) -> str:
    """Remove ```json ... ``` or ``` ... ``` wrappers from an LLM response.

    Some chat models still return JSON wrapped in a markdown
    code fence even when ``response_format=json_schema`` is set. This helper is
    a no-op for already-clean JSON strings.
    """
    if not isinstance(s, str):
        return s
    s = s.strip()
    if s.startswith("```"):
        first_newline = s.find("\n")
        if first_newline >= 0:
            s = s[first_newline + 1 :]
        if s.rstrip().endswith("```"):
            s = s.rstrip()[: -3].rstrip()
    return s.strip()


def extract_trailing_json(s: str) -> str | None:
    """Best-effort extraction of a JSON object embedded in free-form text.

    Some models reply with prose followed by a JSON block at the end (or wrapped
    in ```json fences). Returns the JSON substring (without fences) when a
    plausible candidate is found, else None.

    Strategy:
      1. If the whole string parses as JSON after fence-stripping → return it.
      2. Look for the last ```json ... ``` (or ``` ... ```) fence.
      3. Look for the last balanced ``{ ... }`` block by scanning right-to-left.
    """
    import json as _json
    import re as _re

    if not isinstance(s, str) or not s.strip():
        return None

    candidate = strip_markdown_fence(s)
    try:
        _json.loads(candidate)
        return candidate
    except _json.JSONDecodeError:
        pass

    # Last fenced block
    matches = list(_re.finditer(r"```(?:json)?\s*([\s\S]+?)```", s, _re.IGNORECASE))
    for m in reversed(matches):
        block = m.group(1).strip()
        try:
            _json.loads(block)
            return block
        except _json.JSONDecodeError:
            continue

    # Last balanced { ... } — naive scan tolerating nested braces in strings.
    last_close = s.rfind("}")
    while last_close != -1:
        depth = 0
        for i in range(last_close, -1, -1):
            c = s[i]
            if c == "}":
                depth += 1
            elif c == "{":
                depth -= 1
                if depth == 0:
                    block = s[i: last_close + 1]
                    try:
                        _json.loads(block)
                        return block
                    except _json.JSONDecodeError:
                        break
        last_close = s.rfind("}", 0, last_close)

    return None


def normalize_phrase(text: str) -> str:
    cleaned = text.lower().replace("/", " ")
    cleaned = _NON_WORD.sub(" ", cleaned)
    cleaned = normalize_whitespace(cleaned)
    for prefix in ("a ", "an ", "the ", "novel ", "new ", "towards ", "toward "):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
            break
    return cleaned


def contains_any(text: str, terms: list[str]) -> bool:
    lowered = text.lower()
    return any(term.lower() in lowered for term in terms)


def find_first_sentence(text: str, terms: list[str]) -> str:
    sentences = [sentence.strip() for sentence in _SENTENCE_SPLIT.split(normalize_whitespace(text)) if sentence.strip()]
    lowered_terms = [term.lower() for term in terms]
    for sentence in sentences:
        lowered = sentence.lower()
        if any(term in lowered for term in lowered_terms):
            return sentence
    return ""


def first_sentence(text: str) -> str:
    sentences = [sentence.strip() for sentence in _SENTENCE_SPLIT.split(normalize_whitespace(text)) if sentence.strip()]
    return sentences[0] if sentences else ""


def shorten(text: str, limit: int = 220) -> str:
    cleaned = normalize_whitespace(text)
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 1)].rstrip() + "…"


def similarity(left: str, right: str) -> float:
    return SequenceMatcher(None, normalize_phrase(left), normalize_phrase(right)).ratio()

