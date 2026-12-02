"""scripts/filter_ranked_clusters.py

Filter a ranked_clusters.json produced by Agent1 down to clusters that look
"AI-tractable + still open" — so Agent2/3/solved_agent can all consume the
same subset, and the solved-agent verdict becomes a fair ground-truth check
on Agent2/3's predictions.

Self-contained: only stdlib (json / argparse / pathlib / re / sys). No
imports from the aiproblem_founder package.

Default filter logic:
  - SAFETY GATE: every cluster in the file must already have an LLM score
    (`score.backend == "openrouter"`). If ANY cluster is missing a score or
    still on the "rules" backend, the file is assumed to be mid-run and the
    script refuses to filter. Use --include-rules to bypass.
  - tractability >= 2  (LLM-rated "clearly there is data/methods to proceed")
  - evidence_gap >= 2  (LLM-rated "literature confirms this is still open")
  - total >= --min-total  (0-15 sum of all five dimensions; default 0 = off)

Optional --question-form-only further drops clusters whose canonical_problem
isn't phrased as a research question (must start with What/How/Why/Can/...).
This screens out review-paper titles and result statements that Agent1's
extractor sometimes passes through verbatim.

Output: <input_dir>/ranked_clusters.filtered.json   (same schema, list subset)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


def _load(path: Path) -> list[dict]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "clusters" in raw:
        raw = raw["clusters"]
    if not isinstance(raw, list):
        raise SystemExit(f"input is not a list (or {{'clusters': [...]}}): {path}")
    return raw


def _has_llm_score(cluster: dict) -> bool:
    s = cluster.get("score") or {}
    return s.get("backend") == "openrouter"


def _ensure_fully_llm_scored(clusters: list[dict]) -> tuple[int, list[int]]:
    """Return (#openrouter-scored, list of cluster ranks lacking LLM scores).

    A non-empty second element means the input is still mid-run and shouldn't
    be filtered yet.
    """
    missing: list[int] = []
    ok = 0
    for c in clusters:
        if _has_llm_score(c):
            ok += 1
        else:
            missing.append(int(c.get("rank") or 0))
    return ok, missing


def _passes(cluster: dict, *, min_tract: int, min_gap: int, min_total: int) -> bool:
    s = cluster.get("score") or {}
    try:
        if int(s.get("tractability", 0)) < min_tract:
            return False
        if int(s.get("evidence_gap", 0)) < min_gap:
            return False
        if int(s.get("total", 0)) < min_total:
            return False
    except (TypeError, ValueError):
        return False
    return True


# Allowed first words for --question-form-only. Matches case-insensitively,
# tolerates leading whitespace, opening quotes, or markdown emphasis.
_QUESTION_OPENING_RE = re.compile(
    r"^\s*[\"'`*_]*"
    r"(what|how|why|can|could|do|does|did|is|are|was|were|will|would|should|when|where|which|who)"
    r"\b",
    re.IGNORECASE,
)


def _is_question_form(cluster: dict) -> bool:
    problem = (cluster.get("canonical_problem") or "").strip()
    if not problem:
        return False
    return bool(_QUESTION_OPENING_RE.match(problem))


# --drop-survey: canonical_problem phrasings that describe *existing practice*
# or summarise a literature consensus rather than naming an open, not-yet-
# consensus problem. The project goal is to mine *open* gaps, so these are
# dropped. Calibrated against a real audit (2026-06-01): the earlier blanket
# "what are the …" / "what is the role of …" rules were net-harmful — they
# nuked ~3500 legitimate open questions ("what are the mechanisms/drivers/
# causes of X") and almost no real surveys, so they were removed. Requiring
# evidence_gap==3 already excludes most surveys (a consensus topic scores a
# low gap), so this filter only needs to catch the explicit review markers.
#
# (1) explicit review/consensus markers, matched ANYWHERE in the string (so
#     "What are the recent advances in …" is still caught):
_SURVEY_CONTAINS_RE = re.compile(
    r"\b("
    r"a review of|literature review|systematic review|narrative review|"
    r"recent advance|recent progress|recent development|recent trend|"
    r"state of the art|state-of-the-art|"
    r"current state of|current status of|current understanding of|"
    r"what is known about|what do we (currently )?know about|"
    r"unresolved knowledge gap|major (unresolved )?knowledge gap|"
    r"overview of the (literature|field|current)"
    r")\b",
    re.IGNORECASE,
)
# (2) "how are/is/have X applied/used/employed …" — describes existing
#     practice; only meaningful at the start of the question:
_SURVEY_APPLIED_RE = re.compile(
    r"^\s*[\"'`*_]*"
    r"(how are|how is|how have) .{0,70}?\b(applied|used|being used|employed|utiliz)",
    re.IGNORECASE,
)


def _is_survey(cluster: dict) -> bool:
    problem = (cluster.get("canonical_problem") or "")
    return bool(_SURVEY_CONTAINS_RE.search(problem)) or bool(_SURVEY_APPLIED_RE.match(problem))


def _resolve_output(input_path: Path, override: str | None) -> Path:
    if override:
        return Path(override)
    return input_path.with_name("ranked_clusters.filtered.json")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="filter_ranked_clusters",
        description="Filter Agent1 ranked_clusters.json to AI-tractable + still-open clusters.",
    )
    p.add_argument("input", help="Path to runs/agent1/<rid>/ranked_clusters.json")
    p.add_argument("--output", default=None,
                   help="Output path (default: <input_dir>/ranked_clusters.filtered.json)")
    p.add_argument("--min-tractability", type=int, default=2,
                   help="Drop clusters with score.tractability < N (default 2).")
    p.add_argument("--min-evidence-gap", type=int, default=2,
                   help="Drop clusters with score.evidence_gap < N (default 2).")
    p.add_argument("--min-total", type=int, default=0,
                   help="Drop clusters with score.total < N (default 0 = no total gate). "
                        "total is the 0-15 sum of the five dimensions.")
    p.add_argument("--top-n", type=int, default=0,
                   help="After filtering, keep top N by score.total (0 = no cap).")
    p.add_argument("--include-rules", action="store_true",
                   help="Disable the safety gate that refuses partially-scored files; "
                        "also retain clusters whose score.backend != 'openrouter'.")
    p.add_argument("--question-form-only", action="store_true",
                   help="Drop clusters whose canonical_problem doesn't start with "
                        "What/How/Why/Can/Does/Is/Are/... (filters out review-paper "
                        "titles and result statements).")
    p.add_argument("--drop-survey", action="store_true",
                   help="Drop survey/consensus-style questions ('how are X applied', "
                        "'a review of …', 'recent advances in …', 'what is the role of …') "
                        "that describe existing practice rather than an open, "
                        "not-yet-consensus problem.")
    p.add_argument("--verbose", action="store_true",
                   help="Print first 10 dropped clusters with reasons.")
    p.add_argument("--quiet", action="store_true",
                   help="Suppress the one-line summary on stdout.")
    args = p.parse_args(argv)

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"input not found: {input_path}", file=sys.stderr)
        return 1

    clusters = _load(input_path)
    if not clusters:
        print(f"input is empty: {input_path}", file=sys.stderr)
        return 1

    # Safety gate: refuse mid-run files unless --include-rules is set.
    ok_count, missing_ranks = _ensure_fully_llm_scored(clusters)
    if missing_ranks and not args.include_rules:
        print(
            f"refusing to filter: {len(missing_ranks)} / {len(clusters)} clusters "
            "lack an LLM score (backend != 'openrouter') — looks like the Agent1 run "
            "is still in progress.",
            file=sys.stderr,
        )
        sample = ", ".join(str(r) for r in missing_ranks[:10])
        more = f" ... and {len(missing_ranks) - 10} more" if len(missing_ranks) > 10 else ""
        print(f"  ranks missing LLM score: {sample}{more}", file=sys.stderr)
        print("  pass --include-rules to bypass this check.", file=sys.stderr)
        return 2

    kept: list[dict] = []
    dropped: list[tuple[dict, str]] = []
    for c in clusters:
        if not args.include_rules and not _has_llm_score(c):
            dropped.append((c, "missing LLM score"))
            continue
        if not _passes(c,
                       min_tract=args.min_tractability,
                       min_gap=args.min_evidence_gap,
                       min_total=args.min_total):
            s = c.get("score") or {}
            dropped.append((
                c,
                f"tract={s.get('tractability', '?')} gap={s.get('evidence_gap', '?')} "
                f"total={s.get('total', '?')}",
            ))
            continue
        if args.question_form_only and not _is_question_form(c):
            problem = (c.get("canonical_problem") or "").strip()
            first_word = problem.split()[0] if problem else "(empty)"
            dropped.append((c, f"non-question form (starts with '{first_word[:20]}')"))
            continue
        if args.drop_survey and _is_survey(c):
            dropped.append((c, "survey/consensus phrasing"))
            continue
        kept.append(c)

    kept.sort(key=lambda c: -int((c.get("score") or {}).get("total", 0)))
    if args.top_n and args.top_n > 0:
        kept = kept[: args.top_n]

    output_path = _resolve_output(input_path, args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(kept, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    if not args.quiet:
        gate_msg = f"tractability>={args.min_tractability} ∧ evidence_gap>={args.min_evidence_gap}"
        if args.min_total > 0:
            gate_msg += f" ∧ total>={args.min_total}"
        if not args.include_rules:
            gate_msg += " ∧ backend=openrouter"
        if args.question_form_only:
            gate_msg += " ∧ question-form"
        if args.drop_survey:
            gate_msg += " ∧ ¬survey"
        if args.top_n:
            gate_msg += f" ∧ top-{args.top_n}"
        print(f"filtered: {len(kept)} / {len(clusters)} clusters  ({gate_msg})")
        print(f"wrote: {output_path}")

    if args.verbose and dropped:
        print("\nFirst dropped clusters:", file=sys.stderr)
        for c, why in dropped[:10]:
            rank = c.get("rank")
            problem = (c.get("canonical_problem") or "")[:90]
            print(f"  rank={rank:>4}  {why}  | {problem}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
