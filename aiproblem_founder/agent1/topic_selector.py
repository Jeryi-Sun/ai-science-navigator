"""Hot-topic selector for large subfields.

When a subfield contains more than ``threshold`` topics, this module picks
the top ``count`` "hot" topics — those with both high AI-tractability potential
and real-world attention — using a single LLM call. Falls back to
``works_count``-desc selection on any LLM failure so the pipeline never blocks.

Used by agent1.pipeline:run_pipeline before constructing DomainConfig.
"""
from __future__ import annotations

import json
import urllib.error
from typing import Any

from ..shared.settings import ApiSettings


_SYSTEM = (
    "You are a research strategist selecting which OpenAlex topics within a "
    "scientific subfield are most worth investing AI-driven scientific problem "
    "discovery in. Score each candidate topic on TWO axes:\n"
    "  (1) AI-tractability — does this topic have a vast search space, clear "
    "objectives, and abundant data or simulators? (Demis Hassabis criteria for "
    "AI solvability)\n"
    "  (2) Real-world attention — is this an active, high-impact research "
    "direction with substantial ongoing work?\n"
    "Pick the top N by combined potential. Return JSON only."
)

_USER_TEMPLATE = """\
Subfield: {subfield_name}

Below are {n_topics} candidate topics. Select the top {target_count} by
combined AI-tractability + real-world attention. Return a JSON object with
field "selected_topic_ids" containing exactly {target_count} topic IDs from
the candidates, ordered best-first.

Candidates:
{topic_block}
"""


def _format_topic_line(topic: dict[str, Any]) -> str:
    """Format one topic for the LLM prompt — name + top 10 keywords + works_count."""
    name = (topic.get("display_name") or "").strip()
    works = int(topic.get("works_count") or 0)
    kws = topic.get("keywords") or []
    kw_str = ", ".join(str(k).strip() for k in kws[:10] if k)
    return (
        f"  {topic['topic_id']}: {name}  [works_count={works:,}]\n"
        f"    Keywords: {kw_str}"
    )


def _fallback_by_works_count(topics: list[dict[str, Any]], target_count: int) -> list[dict[str, Any]]:
    """Rule-only fallback: top-N by works_count descending."""
    return sorted(topics, key=lambda t: -int(t.get("works_count") or 0))[:target_count]


def _call_llm(
    subfield_name: str,
    topics: list[dict[str, Any]],
    target_count: int,
    settings: ApiSettings,
) -> list[str] | None:
    """Single LLM call returning selected topic_id list, or None on any failure."""
    if not settings.openrouter_api_key:
        return None

    topic_block = "\n".join(_format_topic_line(t) for t in topics)
    user_msg = _USER_TEMPLATE.format(
        subfield_name=subfield_name,
        n_topics=len(topics),
        target_count=target_count,
        topic_block=topic_block,
    )

    payload = {
        "model": settings.openrouter_model,
        "stream": False,
        "messages": [
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": user_msg},
        ],
        "temperature": settings.judge_temperature,
        # Output is just a JSON array of N topic IDs — ~10 chars/ID + braces.
        # 50 topics × 10 = 500; leave headroom for reasoning fields if model adds them.
        "max_tokens": max(800, target_count * 15),
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "hot_topic_selection",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "selected_topic_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                        }
                    },
                    "required": ["selected_topic_ids"],
                    "additionalProperties": False,
                },
            },
        },
    }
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
        content = result["choices"][0]["message"]["content"]
        parsed = json.loads(content)
        ids = parsed.get("selected_topic_ids") or []
        if not isinstance(ids, list):
            return None
        return [str(x).strip() for x in ids if x]
    except (urllib.error.URLError, KeyError, json.JSONDecodeError, IndexError, Exception):
        return None


def select_hot_topics(
    topics: list[dict[str, Any]],
    target_count: int,
    settings: ApiSettings,
    subfield_name: str = "",
) -> list[dict[str, Any]]:
    """Return the top ``target_count`` topics, ranked by AI-tractability + attention.

    Parameters
    ----------
    topics:
        Candidate topic dicts (from science_topics_index.json). Must have
        ``topic_id``, ``display_name``, ``keywords``, ``works_count``.
    target_count:
        How many topics to keep. If ``len(topics) <= target_count`` the input
        is returned unchanged.
    settings:
        ApiSettings; the LLM endpoint/model/key come from here.
    subfield_name:
        Just used in the prompt for context.
    """
    if target_count <= 0 or len(topics) <= target_count:
        return list(topics)

    # 1) Try LLM
    selected_ids = _call_llm(subfield_name or "unknown", topics, target_count, settings)
    if selected_ids:
        id_to_topic = {t["topic_id"]: t for t in topics}
        picked: list[dict[str, Any]] = []
        seen: set[str] = set()
        for tid in selected_ids:
            if tid in id_to_topic and tid not in seen:
                seen.add(tid)
                picked.append(id_to_topic[tid])
            if len(picked) >= target_count:
                break
        # If LLM returned a usable subset, accept it
        if len(picked) >= min(target_count, len(topics)) * 0.8:
            # Top up with works_count fallback if LLM under-delivered
            if len(picked) < target_count:
                for t in _fallback_by_works_count(topics, len(topics)):
                    if t["topic_id"] not in seen:
                        picked.append(t)
                        seen.add(t["topic_id"])
                    if len(picked) >= target_count:
                        break
            return picked[:target_count]

    # 2) Fallback: works_count descending
    return _fallback_by_works_count(topics, target_count)
