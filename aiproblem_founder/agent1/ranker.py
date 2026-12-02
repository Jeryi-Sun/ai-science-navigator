"""LLM-only ranker for Agent 1 ProblemClusters.

There is exactly one scoring path: a batched LLM call (default 10 clusters per
batch) that produces a five-dimension score for every cluster. The historical
``_rule_score_cluster`` heuristic fallback has been removed because it silently
degraded ranked output whenever the LLM was unreachable (rule scores cluster
around 0-5 while LLM scores span 5-12, making any mixed result meaningless).

If the LLM is unavailable we **retry at most three times** with exponential backoff capped
at 60 s and emit ``rank_retry`` heartbeats so watchers can see the worker is
waiting. The pipeline never writes ``backend="rules"`` scores.

Scoring dimensions (each 0-3):
  novelty           – Is this problem new / under-explored?
  importance        – Is this problem impactful / high-value?
  tractability      – Are there data / methods to make progress now?
  evidence_gap      – Does existing literature leave this unsolved?
  cross_paper_support – Is it corroborated by multiple papers?

Total score: 0-15.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
from dataclasses import dataclass
from pathlib import Path

from ..shared.models import ProblemCluster
from ..shared.settings import ApiSettings
from ..shared.stage_heartbeat import write_stage
from ..shared.text import shorten


# ---------------------------------------------------------------------------
# Cluster key for ranker checkpoint
# ---------------------------------------------------------------------------

def _cluster_key(cluster: ProblemCluster) -> str:
    """Stable per-cluster fingerprint for ranker checkpoint dedup."""
    canonical = (cluster.canonical.canonical_problem or "").strip().lower()
    sid = (cluster.canonical.supporting_source_ids or [""])[0] if cluster.canonical.supporting_source_ids else ""
    if not sid:
        for c in cluster.candidates:
            if c.source_ids:
                sid = c.source_ids[0]
                break
    return f"{sid}::{canonical}"


# ---------------------------------------------------------------------------
# Topic id → display_name lookup (lazy, cached for the process lifetime)
# ---------------------------------------------------------------------------

_TOPIC_NAME_CACHE: dict[str, str] | None = None


def _topic_display_name(topic_id: str) -> str:
    global _TOPIC_NAME_CACHE
    if not topic_id:
        return ""
    if _TOPIC_NAME_CACHE is None:
        try:
            from ..shared.config import load_science_topics_index
            idx = load_science_topics_index()
            _TOPIC_NAME_CACHE = {
                str(t.get("topic_id", "")).strip(): str(t.get("display_name", "")).strip()
                for t in idx if t.get("topic_id")
            }
        except Exception:
            _TOPIC_NAME_CACHE = {}
    return _TOPIC_NAME_CACHE.get(topic_id, "")


# ---------------------------------------------------------------------------
# Output data structure
# ---------------------------------------------------------------------------

@dataclass
class ProblemScore:
    """Five-dimension score for a ProblemCluster."""
    novelty: int = 0
    importance: int = 0
    tractability: int = 0
    evidence_gap: int = 0
    cross_paper_support: int = 0
    total: int = 0
    reasoning: str = ""
    backend: str = "openrouter"   # "openrouter" or "placeholder" (set by pipeline.skip_rank path)


@dataclass
class RankedCluster:
    rank: int
    cluster: ProblemCluster
    score: ProblemScore


def _clamp(value: int, lo: int = 0, hi: int = 3) -> int:
    return max(lo, min(hi, value))


def _score_from_llm_data(data: dict | None) -> ProblemScore | None:
    """Convert one LLM-returned score dict into a ProblemScore. Returns None
    if the dict is missing or malformed."""
    if not isinstance(data, dict):
        return None
    try:
        n = _clamp(int(data.get("novelty", 0)))
        i = _clamp(int(data.get("importance", 0)))
        t = _clamp(int(data.get("tractability", 0)))
        e = _clamp(int(data.get("evidence_gap", 0)))
        c = _clamp(int(data.get("cross_paper_support", 0)))
    except (TypeError, ValueError):
        return None
    return ProblemScore(
        novelty=n,
        importance=i,
        tractability=t,
        evidence_gap=e,
        cross_paper_support=c,
        total=n + i + t + e + c,
        reasoning=str(data.get("reasoning", "")),
        backend="openrouter",
    )


# ---------------------------------------------------------------------------
# Batched LLM scoring
# ---------------------------------------------------------------------------

_BATCH_SCORE_SYSTEM = (
    "You are a scientific problem evaluator. Given several research problems "
    "(numbered #1, #2, …), score each on five dimensions and respond with "
    "valid JSON only — no markdown. Return a JSON array; element i corresponds "
    "to problem #i+1. The array length MUST equal the number of problems given. "
    "Keep reasoning extremely terse: at most 50 words per problem."
)

_BATCH_SCORE_USER_HEADER = """\
Score each of the {n} problems below on five dimensions from 0 to 3:
  0 = not at all / unknown
  1 = weakly present
  2 = clearly present
  3 = very strongly present

Each element of the JSON array must have the shape:
{{
  "novelty": <0-3>,
  "importance": <0-3>,
  "tractability": <0-3>,
  "evidence_gap": <0-3>,
  "cross_paper_support": <0-3>,
  "reasoning": "<at most 50 words, single sentence preferred>"
}}

Scoring guide:
  novelty           – Is this problem new or under-explored compared to established benchmarks?
  importance        – How impactful would a solution be (scientific, practical, societal)?
  tractability      – Is there a usable feedback signal to make progress — data, a simulator, OR an automatic verifier (proof checker / exact objective check; the data-equivalent for theoretical / algorithmic problems)?
  evidence_gap      – Does the literature confirm this remains unsolved / a real open challenge?
  cross_paper_support – Is this problem corroborated by multiple independent papers?

Return a JSON array of exactly {n} such objects, in the same order as below.
Keep each reasoning under 50 words. Be concise.

"""


def _format_score_cluster(idx: int, cluster: ProblemCluster) -> str:
    descriptions = "\n".join(
        f"  - {shorten(c.problem_description or c.candidate_problem, 200)}"
        for c in cluster.candidates[:5]
    ) or "  - (no description available)"
    return (
        f"--- Problem #{idx} ---\n"
        f"Title: {cluster.canonical.canonical_problem}\n"
        f"Domain: {cluster.canonical.domain}\n"
        f"Candidate descriptions:\n{descriptions}\n"
    )


def _call_openrouter_score_batch(
    clusters: list[ProblemCluster],
    settings: ApiSettings,
) -> list[dict | None] | None:
    """One LLM call for a batch of clusters. Returns list aligned with input
    (each slot is a dict or None for malformed). Returns None for the whole
    batch on network/timeout failure so callers can retry."""
    if not clusters:
        return []

    topic_id = ""
    for c in clusters:
        for cand in c.candidates:
            if cand.topic_id:
                topic_id = cand.topic_id
                break
        if topic_id:
            break

    user_content = _BATCH_SCORE_USER_HEADER.format(n=len(clusters))
    if topic_id:
        topic_name = _topic_display_name(topic_id)
        topic_label = f'"{topic_name}" ({topic_id})' if topic_name else topic_id
        user_content = (
            f"All {len(clusters)} problems below come from the same OpenAlex "
            f"topic {topic_label}. Grade them relative to that topic's research "
            f"landscape.\n\n"
        ) + user_content
    user_content += "\n".join(
        _format_score_cluster(i + 1, c) for i, c in enumerate(clusters)
    )

    payload = {
        "model": settings.openrouter_model,
        "stream": False,
        "messages": [
            {"role": "system", "content": _BATCH_SCORE_SYSTEM},
            {"role": "user", "content": user_content},
        ],
        "max_tokens": settings.judge_max_tokens,
    }
    if not settings.judge_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    elif settings.judge_thinking_budget > 0:
        payload["thinking_token_budget"] = settings.judge_thinking_budget
    if settings.judge_send_temperature:
        payload["temperature"] = settings.judge_temperature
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
        content = result["choices"][0]["message"]["content"].strip()
        if content.startswith("```"):
            content = re.sub(r"^```[a-z]*\n?", "", content)
            content = re.sub(r"\n?```$", "", content.rstrip())
        parsed = json.loads(content)
        if isinstance(parsed, dict) and "results" in parsed:
            parsed = parsed["results"]
        if not isinstance(parsed, list):
            return None
        out: list[dict | None] = []
        for i in range(len(clusters)):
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


def _call_openrouter_score_batch_retry_forever(
    clusters: list[ProblemCluster],
    settings: ApiSettings,
    *,
    subfield_name: str = "",
    topic_id: str = "",
) -> list[dict | None]:
    """Retry the score-batch endpoint at most three times (exp backoff capped 60 s)."""
    attempt = 0
    while True:
        out = _call_openrouter_score_batch(clusters, settings)
        if out is not None:
            if attempt > 0:
                print(f"[ranker] batch recovered after {attempt} retries")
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
            "rank_retry", subfield_name, attempt, -1,
            detail=f"batch failed, topic={topic_id or 'all'}, sleep={sleep_s}s",
        )
        print(f"[ranker] LLM batch retry {attempt} after sleep={sleep_s}s (n={len(clusters)})")
        time.sleep(sleep_s)


def _call_openrouter_score_single_retry_forever(
    cluster: ProblemCluster,
    settings: ApiSettings,
    *,
    subfield_name: str = "",
) -> ProblemScore:
    """Repair a single slot that the batch left as None or malformed.

    Loops forever until the LLM returns a parseable score dict that
    passes the 0-3 clamp check.
    """
    attempt = 0
    while True:
        out = _call_openrouter_score_batch([cluster], settings)
        if out is not None and out and out[0] is not None:
            sc = _score_from_llm_data(out[0])
            if sc is not None:
                if attempt > 0:
                    print(f"[ranker] single recovered after {attempt} retries")
                return sc
        attempt += 1
        if attempt >= 3:
            raise RuntimeError("LLM extraction/scoring failed after 3 attempts; no fallback result was written")
        # Conservative retry — most retries hit a 429 (per-key 30 req/min OR
        # 100w token/min). Stretching sleep keeps our own 3-worker fleet from
        # self-triggering the limit. Sequence: 1, 2, 4, 8, 16, 30, 30, 30, ...
        # 30s stable state ≈ 2 req/min/worker × 3 workers = 6/min (well under 30).
        sleep_s = min(30, 2 ** (attempt - 1))
        write_stage(
            "rank_retry", subfield_name, attempt, -1,
            detail=f"single slot failed, sleep={sleep_s}s",
        )
        print(f"[ranker] LLM single retry {attempt} after sleep={sleep_s}s")
        time.sleep(sleep_s)


def _llm_score_clusters_batched(
    clusters: list[ProblemCluster],
    settings: ApiSettings,
    batch_size: int = 10,
    checkpoint_path: Path | None = None,
    subfield_name: str = "",
) -> list[ProblemScore]:
    """Score every cluster via batched LLM calls with bounded retry semantics.

    Batches are formed strictly within a single OpenAlex topic. A single topic
    with > batch_size clusters is split into multiple batches of up to
    batch_size each.

    If ``checkpoint_path`` is given, each completed batch's scores are
    appended to a JSONL file. On a subsequent call (e.g. after a kill), any
    cluster whose cluster_key is already in the file is restored from there
    and not re-scored.

    Network failures cause infinite retry with exponential backoff (capped
    60 s), so this function only returns once every cluster has been scored
    by the LLM.
    """
    # ── Load existing checkpoint, build {cluster_key: ProblemScore} ──
    cached: dict[str, ProblemScore] = {}
    if checkpoint_path is not None and checkpoint_path.exists():
        try:
            with checkpoint_path.open(encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        d = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    key = d.get("cluster_key")
                    if not key:
                        continue
                    backend = str(d.get("backend", "openrouter"))
                    if backend != "openrouter":
                        # Legacy rules/placeholder entries shouldn't satisfy a
                        # rerun; force re-evaluation.
                        continue
                    try:
                        cached[key] = ProblemScore(
                            novelty=int(d.get("novelty", 0)),
                            importance=int(d.get("importance", 0)),
                            tractability=int(d.get("tractability", 0)),
                            evidence_gap=int(d.get("evidence_gap", 0)),
                            cross_paper_support=int(d.get("cross_paper_support", 0)),
                            total=int(d.get("total", 0)),
                            reasoning=str(d.get("reasoning", "")),
                            backend=backend,
                        )
                    except (TypeError, ValueError):
                        continue
        except OSError:
            pass

    def _append_ckpt(key: str, sc: ProblemScore) -> None:
        if checkpoint_path is None:
            return
        try:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            with checkpoint_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "cluster_key": key,
                    "novelty": sc.novelty,
                    "importance": sc.importance,
                    "tractability": sc.tractability,
                    "evidence_gap": sc.evidence_gap,
                    "cross_paper_support": sc.cross_paper_support,
                    "total": sc.total,
                    "reasoning": sc.reasoning,
                    "backend": sc.backend,
                }, ensure_ascii=False) + "\n")
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass
        except OSError:
            pass

    keys = [_cluster_key(c) for c in clusters]

    from collections import defaultdict as _dd
    indices_by_topic: dict[str, list[int]] = _dd(list)
    for idx, cl in enumerate(clusters):
        tid = ""
        for cand in cl.candidates:
            if cand.topic_id:
                tid = cand.topic_id
                break
        indices_by_topic[tid].append(idx)

    scores: list[ProblemScore | None] = [None] * len(clusters)

    n_cached = 0
    for idx, key in enumerate(keys):
        if key in cached:
            scores[idx] = cached[key]
            n_cached += 1
    if n_cached:
        print(f"[ranker_ckpt] restored {n_cached}/{len(clusters)} scores from checkpoint")

    total = len(clusters)
    n_done = sum(1 for s in scores if s is not None)

    for tid, idxs in indices_by_topic.items():
        pending_idxs = [i for i in idxs if scores[i] is None]
        if not pending_idxs:
            continue
        for start in range(0, len(pending_idxs), batch_size):
            slot = pending_idxs[start: start + batch_size]
            batch = [clusters[i] for i in slot]
            batch_out = _call_openrouter_score_batch_retry_forever(
                batch, settings,
                subfield_name=subfield_name, topic_id=tid,
            )
            for orig_idx, cl, data in zip(slot, batch, batch_out):
                sc = _score_from_llm_data(data)
                if sc is None:
                    # batch slot malformed even after batch succeeded → single retry
                    sc = _call_openrouter_score_single_retry_forever(
                        cl, settings, subfield_name=subfield_name,
                    )
                scores[orig_idx] = sc
                _append_ckpt(keys[orig_idx], sc)
            n_done += len(slot)
            if subfield_name:
                write_stage(
                    "rank_batch", subfield_name, n_done, total,
                    detail=f"topic={tid or 'all'} batch_size={len(slot)}",
                )

    # At this point every slot has been scored by LLM (bounded retry guarantees).
    return [s for s in scores if s is not None]   # type: ignore[list-item]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def score_cluster(
    cluster: ProblemCluster,
    settings: ApiSettings | None = None,
) -> ProblemScore:
    """Score a single ProblemCluster via LLM (retry at most three times on failure)."""
    if settings is None:
        settings = ApiSettings.from_env()
    return _call_openrouter_score_single_retry_forever(cluster, settings)


def rank_clusters(
    clusters: list[ProblemCluster],
    settings: ApiSettings | None = None,
    checkpoint_path: Path | None = None,
    subfield_name: str = "",
) -> list[RankedCluster]:
    """Score and rank all clusters via LLM, highest total score first.

    Network failures cause infinite retry — every returned RankedCluster has
    ``score.backend == "openrouter"``.
    """
    if settings is None:
        settings = ApiSettings.from_env()

    llm_scores = _llm_score_clusters_batched(
        clusters, settings, checkpoint_path=checkpoint_path,
        subfield_name=subfield_name,
    )
    scored: list[tuple[ProblemScore, ProblemCluster]] = list(zip(llm_scores, clusters))

    scored.sort(
        key=lambda t: (t[0].total, t[0].cross_paper_support, t[0].novelty),
        reverse=True,
    )

    return [
        RankedCluster(rank=idx + 1, cluster=cluster, score=score)
        for idx, (score, cluster) in enumerate(scored)
    ]
