"""Orchestrator for the `evaluate` subcommand.

For each (paper, model) pair runs the three probes and writes the result
to ``<output_dir>/<model_slug>_evaluations.jsonl`` incrementally. Models are
evaluated concurrently using a thread pool (each LLM call is I/O bound).

Knowledge-cutoff probe is run once per model and reused across all papers.

A single judge model (settings.openrouter_review_model) does the abstract-
similarity and method-similarity scoring to keep judging consistent across
models being tested.
"""
from __future__ import annotations

import json
import logging
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from ..shared.models import BenchmarkEvaluation, BenchmarkPaper
from ..shared.settings import ApiSettings
from .probes import (
    judge_abstract_similarity,
    judge_method_similarity,
    probe_abstract_recall,
    probe_knowledge_cutoff,
    probe_method_generation,
)

logger = logging.getLogger(__name__)


def _slug(model: str) -> str:
    return model.replace("/", "_").replace(":", "_")


def _load_papers(path: Path) -> list[BenchmarkPaper]:
    papers: list[BenchmarkPaper] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            papers.append(BenchmarkPaper(**data))
    return papers


def _eval_one_paper(
    *,
    paper: BenchmarkPaper,
    model: str,
    knowledge_cutoff: str,
    settings: ApiSettings,
) -> BenchmarkEvaluation:
    ev = BenchmarkEvaluation(
        paper_id=paper.paper_id,
        paper_title=paper.title,
        model=model,
        knowledge_cutoff_self_reported=knowledge_cutoff,
    )

    # Probe 2: abstract recall
    try:
        recall_raw = probe_abstract_recall(paper, model, settings)
        ev.abstract_recall_raw = recall_raw[:4000]
        score, reasoning = judge_abstract_similarity(
            model_output=recall_raw,
            ground_truth_abstract=paper.abstract,
            settings=settings,
        )
        ev.abstract_recall_score = score
        ev.abstract_recall_reasoning = reasoning
        ev.contamination_likely = score >= 4
    except Exception as exc:
        logger.warning("abstract recall probe failed (%s, %s): %s", model, paper.paper_id, exc)
        ev.error = f"recall_probe_failed: {exc}"

    # Probe 3: method generation + similarity judge
    try:
        generated = probe_method_generation(paper, model, settings)
        ev.generated_method = generated
        judge_out = judge_method_similarity(
            generated=generated,
            ground_truth=paper.method_summary,
            problem_ctx=paper.research_question,
            settings=settings,
        )
        ev.method_similarity_score = int(judge_out.get("score") or 0)
        ev.method_judge_reasoning = str(judge_out.get("reasoning") or "")
        axes = judge_out.get("axes") or {}
        ev.method_judge_axes = {k: int(v) for k, v in axes.items()}
    except Exception as exc:
        logger.warning("method probe failed (%s, %s): %s", model, paper.paper_id, exc)
        ev.error = (ev.error + " | " if ev.error else "") + f"method_probe_failed: {exc}"

    ev.evaluated_at = datetime.now(timezone.utc).isoformat()
    return ev


def _stream_append_jsonl(path: Path, ev: BenchmarkEvaluation) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(ev), ensure_ascii=False) + "\n")


def run_evaluate(
    *,
    dataset_path: Path,
    models: list[str],
    output_dir: Path | None = None,
    paper_limit: int | None = None,
    concurrency: int | None = None,
    require_extraction_ok: bool = True,
    settings: ApiSettings | None = None,
) -> dict:
    if settings is None:
        settings = ApiSettings.from_env()
    if not models:
        raise ValueError("At least one --model must be specified")

    papers = _load_papers(dataset_path)
    if require_extraction_ok:
        papers = [p for p in papers if p.extraction_status == "ok"]
    if paper_limit:
        papers = papers[:paper_limit]
    logger.info("Evaluating %d papers across %d models", len(papers), len(models))

    if output_dir is None:
        # Place eval/ next to the dataset by default.
        output_dir = dataset_path.parent / "eval" / (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:6]
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    workers = concurrency or settings.benchmark_concurrency
    output_paths: dict[str, Path] = {}
    counts: dict[str, dict[str, int]] = {}

    for model in models:
        slug = _slug(model)
        path = output_dir / f"{slug}_evaluations.jsonl"
        output_paths[model] = path
        counts[model] = {"total": 0, "score_sum": 0, "contam": 0}

        # Resume: load any paper_ids already evaluated for this model and
        # skip them. We DO NOT unlink the file -- subsequent runs append.
        done_ids: set[str] = set()
        if path.exists():
            with path.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        ev_data = json.loads(line)
                    except Exception:
                        continue
                    pid = ev_data.get("paper_id") or ""
                    if pid:
                        done_ids.add(pid)
                    # Roll counters forward so summary reflects the full run.
                    counts[model]["total"] += 1
                    counts[model]["score_sum"] += int(
                        ev_data.get("method_similarity_score") or 0
                    )
                    counts[model]["contam"] += int(
                        bool(ev_data.get("contamination_likely"))
                    )

        pending = [p for p in papers if p.paper_id not in done_ids]
        if done_ids:
            logger.info(
                "---- model=%s  resume: %d already done, %d pending ----",
                model, len(done_ids), len(pending),
            )
        else:
            logger.info("---- model=%s  pending=%d ----", model, len(pending))
        if not pending:
            logger.info("  %s already complete", model)
            continue

        cutoff = probe_knowledge_cutoff(model, settings)
        logger.info("  self-reported knowledge cutoff: %s", cutoff)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    _eval_one_paper,
                    paper=p, model=model,
                    knowledge_cutoff=cutoff, settings=settings,
                ): p
                for p in pending
            }
            done_count = len(done_ids)
            total_for_progress = len(papers)
            for i, fut in enumerate(as_completed(futures), 1):
                paper = futures[fut]
                try:
                    ev = fut.result()
                except Exception as exc:
                    logger.warning("paper %s crashed: %s", paper.paper_id, exc)
                    continue
                _stream_append_jsonl(path, ev)
                counts[model]["total"] += 1
                counts[model]["score_sum"] += ev.method_similarity_score
                counts[model]["contam"] += int(ev.contamination_likely)
                logger.info(
                    "  [%d/%d] %s  method=%d  contam=%s",
                    done_count + i, total_for_progress, paper.title[:50],
                    ev.method_similarity_score, ev.contamination_likely,
                )

    return {"output_dir": output_dir, "output_paths": output_paths, "counts": counts}
