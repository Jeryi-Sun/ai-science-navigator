"""Multi-model evaluation summary for benchmark_agent."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def summarise_eval_dir(eval_dir: Path) -> dict[str, Any]:
    """Return a per-model summary dict for every *_evaluations.jsonl file in eval_dir."""
    summary: dict[str, Any] = {}
    for path in sorted(eval_dir.glob("*_evaluations.jsonl")):
        items = _load_jsonl(path)
        if not items:
            continue
        model = items[0].get("model") or path.stem.replace("_evaluations", "")
        n = len(items)
        method_scores = [int(it.get("method_similarity_score") or 0) for it in items]
        method_scores_nonzero = [s for s in method_scores if s > 0]
        recall_scores = [int(it.get("abstract_recall_score") or 0) for it in items]
        contam = sum(1 for it in items if it.get("contamination_likely"))
        axes_keys = ("goal_alignment", "technique_match", "evaluation_match", "novelty")
        axes_avg: dict[str, float] = {}
        for k in axes_keys:
            vals = [int((it.get("method_judge_axes") or {}).get(k) or 0) for it in items]
            vals = [v for v in vals if v > 0]
            axes_avg[k] = round(sum(vals) / len(vals), 2) if vals else 0.0
        cutoffs = Counter(it.get("knowledge_cutoff_self_reported", "") for it in items)
        summary[model] = {
            "n": n,
            "method_avg": round(sum(method_scores_nonzero) / len(method_scores_nonzero), 2)
                if method_scores_nonzero else 0.0,
            "method_n_judged": len(method_scores_nonzero),
            "recall_avg": round(sum(s for s in recall_scores if s > 0) /
                                max(1, len([s for s in recall_scores if s > 0])), 2),
            "contamination_rate": round(contam / n, 3) if n else 0.0,
            "axes_avg": axes_avg,
            "knowledge_cutoff": cutoffs.most_common(1)[0][0] if cutoffs else "",
            "errors": sum(1 for it in items if it.get("error")),
        }
    return summary


def format_summary(summary: dict[str, Any]) -> str:
    """Render a single integrated per-model comparison table.

    Columns:
        n               — number of papers evaluated
        method          — average method_similarity_score (1-5, judge total)
        goal/tech/eval/nov — four 1-5 sub-axes of the method judge
        recall          — average abstract_recall_score (1-5; contamination proxy)
        contam          — fraction with contamination_likely=True (score >= 4)
        errors          — papers where the eval pipeline raised
        cutoff          — most common self-reported training-data cutoff (YYYY-MM)
    """
    header = (
        f"{'model':<32}  {'n':>4}  {'method':>6}  {'goal':>4}  {'tech':>4}  "
        f"{'eval':>4}  {'nov':>4}  {'recall':>6}  {'contam':>7}  {'err':>4}  cutoff"
    )
    lines = [header, "-" * len(header)]
    for model in sorted(summary.keys()):
        s = summary[model]
        ax = s.get("axes_avg") or {}
        lines.append(
            f"{model:<32}  {s['n']:>4}  {s['method_avg']:>6.2f}  "
            f"{ax.get('goal_alignment', 0):>4.2f}  "
            f"{ax.get('technique_match', 0):>4.2f}  "
            f"{ax.get('evaluation_match', 0):>4.2f}  "
            f"{ax.get('novelty', 0):>4.2f}  "
            f"{s['recall_avg']:>6.2f}  "
            f"{s['contamination_rate']:>6.1%}  "
            f"{s.get('errors', 0):>4d}  "
            f"{s.get('knowledge_cutoff', '')}"
        )
    lines.append("")
    lines.append(
        "Legend: method=overall judge score (1-5);  goal=goal_alignment;  "
        "tech=technique_match;  eval=evaluation_match;  nov=novelty;  "
        "recall=abstract recall similarity (1-5);  contam=fraction flagged "
        "(recall ≥ 4);  err=papers where eval pipeline errored."
    )
    return "\n".join(lines) + "\n"
