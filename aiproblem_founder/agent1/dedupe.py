"""Duplicate-candidate clustering for Agent 1.

Groups CandidateProblem records that describe the same underlying problem
into ProblemCluster objects, using string-similarity with a configurable
threshold, then selects the best canonical label.

An optional second pass (llm_merge_clusters) uses an LLM to catch semantic
near-duplicates that string similarity misses.
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from typing import TYPE_CHECKING

from ..shared.models import CandidateProblem, CanonicalProblem, ProblemCluster, SourceRecord
from ..shared.text import normalize_phrase, similarity

if TYPE_CHECKING:
    from ..shared.settings import ApiSettings


_GENERIC_LABEL_TERMS = {
    "dataset",
    "benchmark",
    "study",
    "analysis",
    "framework",
    "method",
    "approach",
    "simulation",
    "optimization",
    "task",
    "problem",
}


def _label_score(label: str) -> tuple[int, int, int, str]:
    normalized = normalize_phrase(label)
    tokens = [token for token in normalized.split() if token]
    token_count = len(tokens)
    generic_penalty = sum(1 for token in tokens if token in _GENERIC_LABEL_TERMS)
    starts_with_generic = 1 if tokens and tokens[0] in {"for", "to", "of"} else 0
    score = 100
    score -= abs(token_count - 4) * 10
    score -= generic_penalty * 8
    score -= starts_with_generic * 12
    score -= max(0, token_count - 8) * 4
    return score, -generic_penalty, -token_count, label


def _select_canonical_label(labels: list[str]) -> str:
    unique_labels = list(dict.fromkeys(label for label in labels if label.strip()))
    if not unique_labels:
        return ""
    return max(unique_labels, key=_label_score)


def _cluster_state_add(state: dict, candidate: CandidateProblem, label: str, normalized_label: str) -> None:
    """In-place: fold *candidate* into existing cluster *state*."""
    state["candidates"].append(candidate)
    state["labels"].append(label)
    state["domain_counts"].update([candidate.domain])
    state["source_ids"].extend(candidate.source_ids)
    if _label_score(label) > _label_score(state["canonical_label"]):
        state["canonical_label"] = label
        state["normalized_label"] = normalized_label


def _bucket_key(norm: str) -> str:
    """Group similar-prefix labels for O(1) lookup before O(L²) similarity."""
    return norm[:6] if len(norm) >= 6 else norm


def _cluster_within_group(candidates: list[CandidateProblem], threshold: float = 0.78) -> list[dict]:
    """Single-pass clustering of a candidate list using bucket + similarity.

    Returns raw cluster_state dicts (not yet ProblemCluster) so they can be
    merged again in the cross-group pass.
    """
    cluster_states: list[dict] = []
    exact_index: dict[str, dict] = {}
    buckets: dict[str, list[dict]] = defaultdict(list)

    for candidate in candidates:
        label = candidate.candidate_problem.strip()
        if not label:
            continue
        normalized_label = normalize_phrase(label)

        # Fast path: exact normalized match — O(1) hash hit, skip similarity
        best_state = exact_index.get(normalized_label)

        if best_state is None:
            # Slow path: similarity within a small bucket (shared prefix)
            bk = _bucket_key(normalized_label)
            best_sim = 0.0
            for state in buckets.get(bk, ()):
                sim = similarity(label, state["canonical_label"])
                if sim >= threshold and sim >= best_sim:
                    best_sim = sim
                    best_state = state

        if best_state is None:
            new_state = {
                "canonical_label": label,
                "normalized_label": normalized_label,
                "candidates": [candidate],
                "labels": [label],
                "domain_counts": Counter([candidate.domain]),
                "source_ids": list(candidate.source_ids),
            }
            cluster_states.append(new_state)
            exact_index[normalized_label] = new_state
            buckets[_bucket_key(normalized_label)].append(new_state)
        else:
            _cluster_state_add(best_state, candidate, label, normalized_label)

    return cluster_states


def cluster_candidates(candidates: list[CandidateProblem], source_records: list[SourceRecord] | None = None) -> list[ProblemCluster]:
    record_index: dict[str, SourceRecord] = {}
    for record in source_records or []:
        for key in [record.source_id, record.url, record.title]:
            if key:
                record_index[key] = record

    threshold = 0.78

    # ── Per-topic clustering only ───────────────────────────────────────────
    # Assumption: candidates from different OpenAlex topics address different
    # scientific questions (even when wording overlaps), so cross-topic merge
    # produces false positives and quadratic blowup on large subfields. We
    # group strictly by topic_id and run a single intra-group pass.
    #
    # Fallback: candidates without a topic_id (e.g. arXiv/SemanticScholar
    # path) all land in one synthetic group keyed "" so they still cluster
    # against each other (the original behavior for that minority path).
    by_topic: dict[str, list[CandidateProblem]] = defaultdict(list)
    for c in candidates:
        by_topic[c.topic_id or ""].append(c)

    cluster_states: list[dict] = []
    for topic_id, group in by_topic.items():
        cluster_states.extend(_cluster_within_group(group, threshold=threshold))

    # ── Build final ProblemCluster list (unchanged from original) ────────────
    clusters: list[ProblemCluster] = []
    for state in cluster_states:
        canonical_label = _select_canonical_label(state["labels"])
        canonical_normalized = normalize_phrase(canonical_label)
        aliases = sorted({label for label in state["labels"] if normalize_phrase(label) != canonical_normalized})
        dominant_domain = state["domain_counts"].most_common(1)[0][0]
        support_source_ids = sorted({source_id for source_id in state["source_ids"] if source_id})
        related_records: list[SourceRecord] = []
        seen_records: set[str] = set()
        for source_id in support_source_ids:
            record = record_index.get(source_id)
            if record is None:
                continue
            record_key = record.source_id or record.url or record.title
            if record_key in seen_records:
                continue
            seen_records.add(record_key)
            related_records.append(record)

        clusters.append(
            ProblemCluster(
                canonical=CanonicalProblem(
                    canonical_problem=canonical_label,
                    aliases=aliases,
                    domain=dominant_domain,
                    supporting_source_ids=support_source_ids,
                ),
                candidates=list(state["candidates"]),
                source_records=related_records,
            )
        )

    return clusters


# ---------------------------------------------------------------------------
# LLM-assisted second-pass merge (method C)
# ---------------------------------------------------------------------------

_MERGE_SYSTEM_PROMPT = """\
You are a scientific problem deduplication assistant.
You will receive a numbered list of candidate problem pairs.
For each pair, decide if both items describe the *same underlying scientific problem*
(even if worded differently) or *different problems*.

Respond ONLY with a JSON array of objects, one per pair, in the same order:
[{"pair_id": 0, "merge": true/false}, ...]

Criteria for merge=true:
- The core scientific challenge is identical (same disease/system, same bottleneck, same goal)
- Differences are only in phrasing, specificity, or perspective
Criteria for merge=false:
- Different diseases, organisms, or application domains
- Different types of problems (prediction vs. design vs. discovery)
- Only superficial keyword overlap
"""

_MERGE_USER_TEMPLATE = """\
Pairs to evaluate:

{pairs_text}
"""


def _build_pairs_text(pairs: list[tuple[int, int, str, str]]) -> str:
    lines = []
    for pair_id, (i, j, label_i, label_j) in enumerate(pairs):
        lines.append(f"{pair_id}. A: \"{label_i}\"  |  B: \"{label_j}\"")
    return "\n".join(lines)


def _call_llm_merge(
    pairs: list[tuple[int, int, str, str]],
    settings: "ApiSettings",
) -> list[bool]:
    """Call LLM for one batch of pairs. Returns a list of merge decisions (True=merge)."""
    from ..shared.http_utils import http_post_json
    from ..solved_agent._llm_retry import LLMOutputSchemaError, call_with_retry

    pairs_text = _build_pairs_text(pairs)
    payload = {
        "model": settings.openrouter_model,
        "stream": False,
        "messages": [
            {"role": "system", "content": _MERGE_SYSTEM_PROMPT},
            {"role": "user", "content": _MERGE_USER_TEMPLATE.format(pairs_text=pairs_text)},
        ],
        "temperature": 0,
        "max_tokens": max(512, len(pairs) * 20),
    }
    if not settings.judge_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    headers = {
        "Authorization": f"Bearer {settings.openrouter_api_key}",
        "Content-Type": "application/json",
    }

    def request_decisions() -> list[bool]:
        raw = http_post_json(
            settings.openrouter_endpoint,
            payload,
            headers=headers,
            timeout=settings.llm_timeout_seconds,
        )
        result = json.loads(raw)
        content = result["choices"][0]["message"]["content"]
        # Strip markdown code fences if present
        content = content.strip()
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        decisions = json.loads(content.strip())
        if (not isinstance(decisions, list) or len(decisions) != len(pairs)
                or any(not isinstance(d, dict) or type(d.get("pair_id")) is not int
                       or type(d.get("merge")) is not bool for d in decisions)):
            raise LLMOutputSchemaError("Incomplete or malformed merge decisions")
        merge_map = {d["pair_id"]: d["merge"] for d in decisions}
        if set(merge_map) != set(range(len(pairs))):
            raise LLMOutputSchemaError("Merge pair IDs do not match the request")
        return [merge_map[i] for i in range(len(pairs))]

    return call_with_retry(request_decisions, label="agent1 semantic merge")


def _merge_two_clusters(a: ProblemCluster, b: ProblemCluster) -> ProblemCluster:
    """Merge cluster b into cluster a, choosing the better canonical label."""
    all_labels = [a.canonical.canonical_problem] + list(a.canonical.aliases) + \
                 [b.canonical.canonical_problem] + list(b.canonical.aliases)
    canonical_label = _select_canonical_label(all_labels)
    canonical_norm = normalize_phrase(canonical_label)

    aliases = sorted({
        lbl for lbl in all_labels
        if normalize_phrase(lbl) != canonical_norm
    })

    combined_source_ids = sorted({
        sid
        for sid in a.canonical.supporting_source_ids + b.canonical.supporting_source_ids
        if sid
    })

    # Dominant domain by candidate count
    domain_counts: Counter = Counter()
    for c in a.candidates + b.candidates:
        domain_counts[c.domain] += 1
    dominant_domain = domain_counts.most_common(1)[0][0]

    # Merge source records (deduplicated by source_id/url/title)
    seen_keys: set[str] = set()
    merged_records: list[SourceRecord] = []
    for rec in a.source_records + b.source_records:
        key = rec.source_id or rec.url or rec.title
        if key not in seen_keys:
            seen_keys.add(key)
            merged_records.append(rec)

    return ProblemCluster(
        canonical=CanonicalProblem(
            canonical_problem=canonical_label,
            aliases=aliases,
            domain=dominant_domain,
            supporting_source_ids=combined_source_ids,
        ),
        candidates=a.candidates + b.candidates,
        source_records=merged_records,
    )


def llm_merge_clusters(
    clusters: list[ProblemCluster],
    settings: "ApiSettings",
    low_threshold: float = 0.45,
    high_threshold: float = 0.77,
    pairs_per_batch: int = 40,
    max_pairs: int = 200,
) -> list[ProblemCluster]:
    """Second-pass LLM merge for semantic near-duplicates.

    Finds cluster pairs **within the same topic** whose string similarity
    falls in [low_threshold, high_threshold) — below the string-clustering
    cutoff but plausibly the same problem — then asks an LLM to decide
    which to merge. Skipping cross-topic pairs avoids quadratic blowup and
    matches the assumption that different OpenAlex topics address different
    questions.

    Batches pairs (pairs_per_batch per LLM call) to keep token count bounded.
    Skips entirely when total pairs exceed max_pairs.
    """
    if len(clusters) < 2:
        return clusters

    labels = [c.canonical.canonical_problem for c in clusters]

    # Per-cluster topic_id from the first candidate (cluster_candidates groups
    # by topic_id, so all candidates in one cluster share the same topic).
    cluster_topic_ids: list[str] = []
    for c in clusters:
        tid = ""
        for cand in c.candidates:
            if cand.topic_id:
                tid = cand.topic_id
                break
        cluster_topic_ids.append(tid)

    # Group cluster indices by topic_id; pairs only formed within a group
    from collections import defaultdict as _dd
    indices_by_topic: dict[str, list[int]] = _dd(list)
    for idx, tid in enumerate(cluster_topic_ids):
        indices_by_topic[tid].append(idx)

    candidate_pairs: list[tuple[int, int, str, str]] = []
    for tid, idxs in indices_by_topic.items():
        if len(idxs) < 2:
            continue
        for ii in range(len(idxs)):
            for jj in range(ii + 1, len(idxs)):
                i, j = idxs[ii], idxs[jj]
                sim = similarity(labels[i], labels[j])
                if low_threshold <= sim < high_threshold:
                    candidate_pairs.append((i, j, labels[i], labels[j]))

    if not candidate_pairs:
        return clusters

    if len(candidate_pairs) > max_pairs:
        print(
            f"[dedupe] LLM merge skipped: {len(candidate_pairs)} candidate pairs "
            f"exceeds safety limit of {max_pairs}."
        )
        return clusters

    # Batch LLM calls
    n_batches = math.ceil(len(candidate_pairs) / pairs_per_batch)
    print(
        f"[dedupe] LLM merge: {len(candidate_pairs)} candidate pairs "
        f"→ {n_batches} batch(es) of up to {pairs_per_batch}"
    )

    merge_decisions: list[bool] = []
    for batch_start in range(0, len(candidate_pairs), pairs_per_batch):
        batch = candidate_pairs[batch_start: batch_start + pairs_per_batch]
        merge_decisions.extend(_call_llm_merge(batch, settings))

    # Apply merges: process in order, track which cluster indices are still alive
    # Use a union-find-style approach: map original index → surviving cluster index
    parent = list(range(len(clusters)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for (i, j, _, _), should_merge in zip(candidate_pairs, merge_decisions):
        if should_merge:
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[rj] = ri  # merge j into i

    # Build merged cluster list
    root_to_members: dict[int, list[int]] = {}
    for idx in range(len(clusters)):
        root = find(idx)
        root_to_members.setdefault(root, []).append(idx)

    merged_clusters: list[ProblemCluster] = []
    for root, members in root_to_members.items():
        if len(members) == 1:
            merged_clusters.append(clusters[members[0]])
        else:
            combined = clusters[members[0]]
            for m in members[1:]:
                combined = _merge_two_clusters(combined, clusters[m])
            merged_clusters.append(combined)

    n_merged = len(clusters) - len(merged_clusters)
    print(f"[dedupe] LLM merge: {n_merged} cluster(s) merged → {len(merged_clusters)} total")
    return merged_clusters
