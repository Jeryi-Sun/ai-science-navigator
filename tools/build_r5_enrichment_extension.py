#!/usr/bin/env python3
"""Build a deterministic R5 enrichment extension from the frozen broad pool.

The extension is deliberately not a probability sample. It is used only to
increase preliminary A/B coverage for the class-balanced R5 benchmark after
the pre-evidence prevalence sample has already been frozen. Run this script on
Linux in the configured Python 3.10 environment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


DEFAULT_FIELDS = (
    "Biochemistry, Genetics and Molecular Biology",
    "Chemical Engineering",
    "Chemistry",
    "Earth and Planetary Sciences",
    "Energy",
    "Engineering",
    "Environmental Science",
    "Materials Science",
    "Physics and Astronomy",
)

OUTCOME_PATTERN = re.compile(
    r"predict|forecast|optimi|design|detect|classif|segment|reconstruct|"
    r"parameteri|simulat|inverse|routing|schedule|control|accelerat|screen|"
    r"discover|estimate|identify|assemble|generate|representation",
    re.IGNORECASE,
)

# These terms reveal a candidate method family in the question itself. The
# benchmark should ask for a method proposal, not repeat a named method.
METHOD_LEAKAGE_PATTERN = re.compile(
    r"machine learning|deep learning|neural|transformer|\blstm\b|"
    r"gaussian splatting|bayesian optimi|artificial intelligence|\bai\b|"
    r"large language model|\bllm\b|reinforcement learning|genetic algorithm|"
    r"evolutionary algorithm|digital twin|computer vision|natural language processing|"
    r"foundation model|diffusion model|random forest|support vector|xgboost|"
    r"gradient boost|gaussian process|autoencoder|generative adversarial|"
    r"physics-informed|data-driven|\balgorithm\b|\bframework\b|\bmodel\b",
    re.IGNORECASE,
)


class ExtensionError(RuntimeError):
    """Raised when the frozen extension protocol cannot be satisfied."""


def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ExtensionError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ExtensionError(f"{path}:{line_number}: expected a JSON object")
            rows.append(row)
    return rows


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def _stable_id(row: dict[str, Any]) -> str:
    metadata = row.get("_r5") or {}
    return str(metadata.get("stable_problem_id") or row.get("item_id") or "").strip()


def _family_id(row: dict[str, Any]) -> str:
    metadata = row.get("_r5") or {}
    return str(metadata.get("problem_family_id") or row.get("problem_family_id") or "").strip()


def _broad_field(row: dict[str, Any]) -> str:
    metadata = row.get("_r5") or {}
    return str(metadata.get("broad_field") or row.get("broad_field") or "").strip()


def _tractability(row: dict[str, Any]) -> int:
    score = row.get("score") or {}
    metadata = row.get("_r5") or {}
    value = score.get("tractability", metadata.get("agent1_tractability"))
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ExtensionError(f"candidate {_stable_id(row)!r} has invalid tractability {value!r}") from exc


def _question(row: dict[str, Any]) -> str:
    return str(row.get("canonical_problem") or row.get("research_question") or "").strip()


def _excluded_keys(paths: Iterable[Path]) -> tuple[set[str], set[str], int]:
    item_ids: set[str] = set()
    family_ids: set[str] = set()
    target_population_ns: set[int] = set()
    for path in paths:
        for row in _read_jsonl(path):
            item_id = _stable_id(row)
            family_id = _family_id(row)
            if not item_id or not family_id:
                raise ExtensionError(f"excluded queue row has no stable item/family ID: {path}")
            item_ids.add(item_id)
            family_ids.add(family_id)
            pre_evidence = row.get("_r5_pre_evidence") or {}
            target_population_n = int(
                pre_evidence.get("target_population_n_after_pipeline_pilot") or 0
            )
            if target_population_n <= 0:
                raise ExtensionError(
                    f"excluded queue row has no frozen target population: {path}"
                )
            target_population_ns.add(target_population_n)
    if len(target_population_ns) != 1:
        raise ExtensionError(
            "excluded queues do not share one frozen target population: "
            f"{sorted(target_population_ns)}"
        )
    return item_ids, family_ids, next(iter(target_population_ns))


def _manual_exclusion_ids(paths: Iterable[Path] | None) -> set[str]:
    if not paths:
        return set()
    item_ids: set[str] = set()
    for path in paths:
        for row in _read_jsonl(path):
            item_id = str(row.get("item_id") or "").strip()
            if not item_id or item_id in item_ids:
                raise ExtensionError(
                    f"manual leakage audits have missing/duplicate item_id: {item_id!r}"
                )
            if row.get("audit_version") != "r5-question-leakage-v2":
                raise ExtensionError(f"manual leakage audit has invalid version for {item_id}")
            if row.get("severity") not in {"high", "medium"}:
                raise ExtensionError(f"manual leakage audit has invalid severity for {item_id}")
            if row.get("action") != "exclude_primary_method_proposal":
                raise ExtensionError(f"manual leakage audit has invalid action for {item_id}")
            item_ids.add(item_id)
    if not item_ids:
        raise ExtensionError("manual leakage audit is empty")
    return item_ids


def _validate_convergence_audit(path: Path, selected: list[dict[str, Any]]) -> int:
    rows = _read_jsonl(path)
    if not rows:
        raise ExtensionError("question-leakage convergence audit is empty")
    seen: set[str] = set()
    for row in rows:
        if row.get("audit_version") != "r5-question-leakage-convergence-v1":
            raise ExtensionError("question-leakage convergence audit has invalid version")
        item_id = str(row.get("item_id") or "").strip()
        if not item_id or item_id in seen:
            raise ExtensionError(
                f"convergence audit has missing/duplicate item_id: {item_id!r}"
            )
        seen.add(item_id)
        try:
            selection_index = int(row.get("selection_index"))
        except (TypeError, ValueError) as exc:
            raise ExtensionError(
                f"convergence audit has invalid selection_index for {item_id}"
            ) from exc
        if selection_index < 1 or selection_index > len(selected):
            raise ExtensionError(
                f"convergence audit selection_index is out of range for {item_id}"
            )
        selected_id = _stable_id(selected[selection_index - 1])
        if selected_id != item_id:
            raise ExtensionError(
                "convergence audit does not match the frozen queue at position "
                f"{selection_index}: audit={item_id}, queue={selected_id}"
            )
        if row.get("risk") not in {"none", "low"} or row.get("action") != "retain":
            raise ExtensionError(
                f"convergence audit has unresolved method leakage for {item_id}"
            )
    return len(rows)


def _eligible(
    row: dict[str, Any],
    *,
    allowed_fields: set[str],
    allowed_tractabilities: set[int],
    excluded_item_ids: set[str],
    excluded_family_ids: set[str],
    manual_excluded_item_ids: set[str],
    min_total_score: int | None = None,
) -> bool:
    item_id = _stable_id(row)
    family_id = _family_id(row)
    question = _question(row)
    if not item_id or not family_id or not question:
        return False
    if (
        item_id in excluded_item_ids
        or item_id in manual_excluded_item_ids
        or family_id in excluded_family_ids
    ):
        return False
    if _tractability(row) not in allowed_tractabilities:
        return False
    if _broad_field(row) not in allowed_fields:
        return False
    if min_total_score is not None:
        try:
            total_score = int((row.get("score") or {}).get("total"))
        except (TypeError, ValueError):
            return False
        if total_score < min_total_score:
            return False
    if not question.casefold().startswith("how can"):
        return False
    if not OUTCOME_PATTERN.search(question):
        return False
    if METHOD_LEAKAGE_PATTERN.search(question):
        return False
    return True


def _balanced_round_robin(
    rows: list[dict[str, Any]],
    *,
    target_n: int,
    fields: tuple[str, ...],
    tractabilities: tuple[int, ...],
    seed: int,
) -> list[dict[str, Any]]:
    if target_n <= 0:
        raise ExtensionError("target_n must be positive")
    if target_n > len(rows):
        raise ExtensionError(f"requested {target_n} extension items from a frame of {len(rows)}")

    rng = random.Random(seed)
    strata: dict[tuple[str, int], deque[dict[str, Any]]] = {}
    for field in fields:
        for tractability in tractabilities:
            stratum = [
                row
                for row in rows
                if _broad_field(row) == field and _tractability(row) == tractability
            ]
            stratum.sort(key=_stable_id)
            rng.shuffle(stratum)
            strata[(field, tractability)] = deque(stratum)

    # Rotate field first and tractability second. This prevents the large
    # Engineering stratum from dominating the extension while preserving both
    # high-tractability proxy levels in every field where they are available.
    order = [
        (field, tractability) for field in fields for tractability in tractabilities
    ]
    selected: list[dict[str, Any]] = []
    selected_families: set[str] = set()
    while len(selected) < target_n:
        made_progress = False
        for key in order:
            queue = strata[key]
            while queue and _family_id(queue[0]) in selected_families:
                queue.popleft()
            if not queue:
                continue
            row = queue.popleft()
            selected.append(row)
            selected_families.add(_family_id(row))
            made_progress = True
            if len(selected) == target_n:
                break
        if not made_progress:
            raise ExtensionError(
                f"could only select {len(selected)} unique families from {len(rows)} eligible rows"
            )
    return selected


def _repair_preserving_positions(
    *,
    previous_rows: list[dict[str, Any]],
    eligible_rows: list[dict[str, Any]],
    target_n: int,
    seed: int,
    fields: tuple[str, ...],
    tractabilities: tuple[int, ...],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    if len(previous_rows) > target_n:
        raise ExtensionError(
            f"preserved queue has {len(previous_rows)} rows; exceeds target_n={target_n}"
        )
    previous_ids = [_stable_id(row) for row in previous_rows]
    previous_families = [_family_id(row) for row in previous_rows]
    if not all(previous_ids) or len(previous_ids) != len(set(previous_ids)):
        raise ExtensionError("preserved queue has missing or duplicate item IDs")
    if not all(previous_families) or len(previous_families) != len(set(previous_families)):
        raise ExtensionError("preserved queue has missing or duplicate family IDs")

    eligible_by_id = {_stable_id(row): row for row in eligible_rows}
    kept_ids = {item_id for item_id in previous_ids if item_id in eligible_by_id}
    kept_families = set(previous_families)
    replacement_pool: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in eligible_rows:
        if _stable_id(row) in kept_ids or _family_id(row) in kept_families:
            continue
        replacement_pool[(_broad_field(row), _tractability(row))].append(row)
    for key, rows in replacement_pool.items():
        rows.sort(
            key=lambda row: hashlib.sha256(
                f"{seed}:repair:{key[0]}:{key[1]}:{_stable_id(row)}".encode("utf-8")
            ).hexdigest()
        )

    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    selected_families: set[str] = set()
    repairs: list[dict[str, Any]] = []
    ordered_keys = sorted(replacement_pool)
    for index, previous in enumerate(previous_rows, start=1):
        previous_id = _stable_id(previous)
        if previous_id in eligible_by_id:
            row = eligible_by_id[previous_id]
        else:
            key = (_broad_field(previous), _tractability(previous))
            fallback_keys = [
                key,
                *(
                    (key[0], tractability)
                    for tractability in tractabilities
                    if tractability != key[1]
                ),
                *(candidate_key for candidate_key in ordered_keys if candidate_key[1] == key[1]),
                *ordered_keys,
            ]
            candidate_keys: list[tuple[str, int]] = []
            for candidate_key in fallback_keys:
                if candidate_key not in candidate_keys:
                    candidate_keys.append(candidate_key)
            row = None
            replacement_key = None
            for candidate_key in candidate_keys:
                pool = replacement_pool[candidate_key]
                while pool and (
                    _stable_id(pool[0]) in selected_ids
                    or _family_id(pool[0]) in selected_families
                ):
                    pool.pop(0)
                if pool:
                    row = pool.pop(0)
                    replacement_key = candidate_key
                    break
            if row is None or replacement_key is None:
                raise ExtensionError(
                    f"no leakage-safe replacement remains for stratum {key} at position {index}"
                )
            if replacement_key == key:
                fallback = "exact_stratum"
            elif replacement_key[0] == key[0]:
                fallback = "same_field_adjacent_tractability"
            elif replacement_key[1] == key[1]:
                fallback = "same_tractability_adjacent_field"
            else:
                fallback = "global_eligible_frame"
            repairs.append(
                {
                    "selection_index": index,
                    "old_item_id": previous_id,
                    "old_family_id": _family_id(previous),
                    "new_item_id": _stable_id(row),
                    "new_family_id": _family_id(row),
                    "original_stratum": {"broad_field": key[0], "tractability": key[1]},
                    "replacement_stratum": {
                        "broad_field": replacement_key[0],
                        "tractability": replacement_key[1],
                    },
                    "stratum_fallback": fallback,
                    "reason": "target_method_leakage",
                }
            )
        item_id = _stable_id(row)
        family_id = _family_id(row)
        if item_id in selected_ids or family_id in selected_families:
            raise ExtensionError(f"preserved repair produced a duplicate at position {index}")
        selected.append(row)
        selected_ids.add(item_id)
        selected_families.add(family_id)
    append_count = target_n - len(selected)
    if append_count:
        append_pool = [
            row
            for row in eligible_rows
            if _stable_id(row) not in selected_ids
            and _family_id(row) not in selected_families
        ]
        appended = _balanced_round_robin(
            append_pool,
            target_n=append_count,
            fields=fields,
            tractabilities=tractabilities,
            seed=seed + 1,
        )
        for row in appended:
            item_id = _stable_id(row)
            family_id = _family_id(row)
            if item_id in selected_ids or family_id in selected_families:
                raise ExtensionError("preserved extension append produced a duplicate")
            selected.append(row)
            selected_ids.add(item_id)
            selected_families.add(family_id)
    return selected, repairs, append_count


def build_extension(
    *,
    discovery_pool_path: Path,
    exclude_queue_paths: list[Path],
    output_dir: Path,
    target_n: int,
    seed: int,
    round_id: str,
    fields: tuple[str, ...] = DEFAULT_FIELDS,
    tractabilities: tuple[int, ...] = (2, 3),
    combined_base_queue_path: Path | None = None,
    preserve_queue_path: Path | None = None,
    manual_exclusion_paths: list[Path] | None = None,
    convergence_audit_path: Path | None = None,
    min_total_score: int | None = None,
) -> dict[str, Any]:
    discovery_pool = _read_json(discovery_pool_path)
    if not isinstance(discovery_pool, list) or not discovery_pool:
        raise ExtensionError("discovery pool must be a non-empty JSON list")
    excluded_item_ids, excluded_family_ids, target_population_n = _excluded_keys(
        exclude_queue_paths
    )
    manual_excluded_item_ids = _manual_exclusion_ids(manual_exclusion_paths)
    if not tractabilities or any(value not in {2, 3} for value in tractabilities):
        raise ExtensionError("tractabilities must be a non-empty subset of {2, 3}")
    if len(tractabilities) != len(set(tractabilities)):
        raise ExtensionError("tractabilities must not contain duplicates")
    allowed_fields = set(fields)
    allowed_tractabilities = set(tractabilities)
    eligible = [
        row
        for row in discovery_pool
        if isinstance(row, dict)
        and _eligible(
            row,
            allowed_fields=allowed_fields,
            allowed_tractabilities=allowed_tractabilities,
            excluded_item_ids=excluded_item_ids,
            excluded_family_ids=excluded_family_ids,
            manual_excluded_item_ids=manual_excluded_item_ids,
            min_total_score=min_total_score,
        )
    ]
    if preserve_queue_path is None:
        selected = _balanced_round_robin(
            eligible,
            target_n=target_n,
            fields=fields,
            tractabilities=tractabilities,
            seed=seed,
        )
        repairs: list[dict[str, Any]] = []
        append_count = 0
    else:
        selected, repairs, append_count = _repair_preserving_positions(
            previous_rows=_read_jsonl(preserve_queue_path),
            eligible_rows=eligible,
            target_n=target_n,
            seed=seed,
            fields=fields,
            tractabilities=tractabilities,
        )
    convergence_audit_n = (
        _validate_convergence_audit(convergence_audit_path, selected)
        if convergence_audit_path
        else 0
    )

    frame_counts = Counter((_broad_field(row), _tractability(row)) for row in eligible)
    selected_counts = Counter((_broad_field(row), _tractability(row)) for row in selected)
    output_rows: list[dict[str, Any]] = []
    for selection_index, row in enumerate(selected, start=1):
        field = _broad_field(row)
        tractability = _tractability(row)
        output_rows.append(
            {
                **row,
                "_r5_pre_evidence": {
                    "role": "enrichment",
                    "sampling_version": "r5-pre-evidence-extension-v1",
                    "seed": seed,
                    "target_population_n_after_pipeline_pilot": target_population_n,
                    "prevalence_inclusion_probability": 0.0,
                    "enrichment_conditional_probability": 0.0,
                    "enrichment_frame_n_within_stratum": frame_counts[(field, tractability)],
                    "enrichment_sample_n_within_stratum": selected_counts[(field, tractability)],
                    "enrichment_strategy": "targeted_method_agnostic_outcome_frame",
                    "enrichment_round_id": round_id,
                    "selection_index": selection_index,
                    "probability_sample": False,
                },
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    queue_jsonl = output_dir / "extension_evidence_queue.jsonl"
    queue_json = output_dir / "extension_evidence_queue.filtered.json"
    _write_jsonl(queue_jsonl, output_rows)
    _write_json(queue_json, output_rows)
    combined_artifacts: dict[str, Any] = {}
    combined_queue_n: int | None = None
    if combined_base_queue_path is not None:
        base_rows = _read_jsonl(combined_base_queue_path)
        base_item_ids = [_stable_id(row) for row in base_rows]
        base_family_ids = [_family_id(row) for row in base_rows]
        if not all(base_item_ids) or len(base_item_ids) != len(set(base_item_ids)):
            raise ExtensionError("combined base queue has missing or duplicate stable item IDs")
        if not all(base_family_ids) or len(base_family_ids) != len(set(base_family_ids)):
            raise ExtensionError("combined base queue has missing or duplicate family IDs")
        selected_item_ids = {_stable_id(row) for row in output_rows}
        selected_family_ids = {_family_id(row) for row in output_rows}
        if selected_item_ids.intersection(base_item_ids):
            raise ExtensionError("extension item IDs overlap the combined base queue")
        if selected_family_ids.intersection(base_family_ids):
            raise ExtensionError("extension family IDs overlap the combined base queue")
        combined_rows = base_rows + output_rows
        combined_jsonl = output_dir / "combined_evidence_queue.jsonl"
        combined_json = output_dir / "combined_evidence_queue.filtered.json"
        _write_jsonl(combined_jsonl, combined_rows)
        _write_json(combined_json, combined_rows)
        combined_queue_n = len(combined_rows)
        combined_artifacts = {
            "combined_base_queue": {
                "path": str(combined_base_queue_path.resolve()),
                "sha256": _sha256(combined_base_queue_path),
            },
            "combined_evidence_queue": {
                "path": str(combined_jsonl.resolve()),
                "sha256": _sha256(combined_jsonl),
            },
            "combined_agent_input": {
                "path": str(combined_json.resolve()),
                "sha256": _sha256(combined_json),
            },
        }
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sampling_version": "r5-pre-evidence-extension-v1",
        "round_id": round_id,
        "seed": seed,
        "probability_sample": False,
        "permitted_use": "class-balanced benchmark enrichment only",
        "forbidden_use": "maturity or bottleneck prevalence estimation",
        "selection_policy": {
            "allowed_tractability": list(tractabilities),
            "allowed_fields": list(fields),
            "question_prefix": "How can",
            "outcome_pattern": OUTCOME_PATTERN.pattern,
            "method_leakage_exclusion_pattern": METHOD_LEAKAGE_PATTERN.pattern,
            "min_agent1_total_score": min_total_score,
            "field_and_tractability_round_robin": True,
            "family_unique": True,
        },
        "discovery_pool_n": len(discovery_pool),
        "target_population_n_after_pipeline_pilot": target_population_n,
        "excluded_item_n": len(excluded_item_ids),
        "excluded_family_n": len(excluded_family_ids),
        "eligible_frame_n": len(eligible),
        "selected_n": len(output_rows),
        "preserved_queue": str(preserve_queue_path.resolve()) if preserve_queue_path else None,
        "repair_count": len(repairs),
        "append_count": append_count,
        "repairs": repairs,
        "manual_exclusion_n": len(manual_excluded_item_ids),
        "convergence_audit_n": convergence_audit_n,
        "combined_queue_n": combined_queue_n,
        "eligible_frame_counts": {
            f"{field}|{tractability}": frame_counts[(field, tractability)]
            for field in fields
            for tractability in tractabilities
        },
        "selected_counts": {
            f"{field}|{tractability}": selected_counts[(field, tractability)]
            for field in fields
            for tractability in tractabilities
        },
        "artifacts": {
            "discovery_pool": {
                "path": str(discovery_pool_path.resolve()),
                "sha256": _sha256(discovery_pool_path),
            },
            "extension_evidence_queue": {
                "path": str(queue_jsonl.resolve()),
                "sha256": _sha256(queue_jsonl),
            },
            "extension_agent_input": {
                "path": str(queue_json.resolve()),
                "sha256": _sha256(queue_json),
            },
            "excluded_queues": [
                {"path": str(path.resolve()), "sha256": _sha256(path)}
                for path in exclude_queue_paths
            ],
            **(
                {
                    "preserved_queue_input": {
                        "path": str(preserve_queue_path.resolve()),
                        "sha256": _sha256(preserve_queue_path),
                    }
                }
                if preserve_queue_path
                else {}
            ),
            **(
                {
                    "manual_exclusion_audits": [
                        {"path": str(path.resolve()), "sha256": _sha256(path)}
                        for path in manual_exclusion_paths
                    ]
                }
                if manual_exclusion_paths
                else {}
            ),
            **(
                {
                    "question_leakage_convergence_audit": {
                        "path": str(convergence_audit_path.resolve()),
                        "sha256": _sha256(convergence_audit_path),
                    }
                }
                if convergence_audit_path
                else {}
            ),
            **combined_artifacts,
        },
    }
    _write_json(output_dir / "manifest.json", manifest)
    return manifest


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--discovery-pool", type=Path, required=True)
    parser.add_argument(
        "--exclude-queue",
        type=Path,
        action="append",
        required=True,
        help="Previously sampled JSONL queue; repeat to exclude multiple rounds.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--combined-base-queue",
        type=Path,
        default=None,
        help="Optional frozen formal queue to prepend to a duplicate-checked combined queue.",
    )
    parser.add_argument(
        "--preserve-queue",
        type=Path,
        default=None,
        help="Repair a frozen extension in place, retaining valid IDs and positions.",
    )
    parser.add_argument(
        "--manual-exclusion",
        type=Path,
        action="append",
        default=None,
        help="Reviewed r5-question-leakage-v2 JSONL IDs to exclude from selection.",
    )
    parser.add_argument(
        "--convergence-audit",
        type=Path,
        default=None,
        help="Final retained-item audit proving zero unresolved target-method leakage.",
    )
    parser.add_argument("--target-n", type=int, default=550)
    parser.add_argument(
        "--min-total-score",
        type=int,
        default=None,
        help="Optional frozen lower bound on the pre-evidence Agent-1 total score.",
    )
    parser.add_argument(
        "--field",
        choices=DEFAULT_FIELDS,
        action="append",
        default=None,
        help="Allowed broad field; repeat for multiple fields (default: all extension fields).",
    )
    parser.add_argument(
        "--tractability",
        type=int,
        choices=(2, 3),
        action="append",
        default=None,
        help="Allowed Agent-1 tractability proxy; repeat for multiple values (default: 2,3).",
    )
    parser.add_argument("--seed", type=int, default=20260717)
    parser.add_argument("--round-id", default="ab-extension-001")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    manifest = build_extension(
        discovery_pool_path=args.discovery_pool,
        exclude_queue_paths=args.exclude_queue,
        output_dir=args.output_dir,
        target_n=args.target_n,
        seed=args.seed,
        round_id=args.round_id,
        fields=tuple(args.field or DEFAULT_FIELDS),
        tractabilities=tuple(args.tractability or (2, 3)),
        combined_base_queue_path=args.combined_base_queue,
        preserve_queue_path=args.preserve_queue,
        manual_exclusion_paths=args.manual_exclusion,
        convergence_audit_path=args.convergence_audit,
        min_total_score=args.min_total_score,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
