"""Validate native evidence-integration records against their frozen inputs.

Run with explicitly configured frozen inputs. This file checks existing model outputs; it
does not generate explanations, grades, citations, or a published release.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import unquote


HERE = Path(os.environ.get('AIPROBLEM_INTEGRATION_WORK', str(Path(__file__).resolve().parent)))
EXPECTED = 1077
MODEL = "R03"
SCOPES = {"none", "narrow_ingredient", "core_subproblem", "full_named_scope"}
METHODS = {"none", "experimental", "theoretical", "computational", "engineering", "AI", "hybrid"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_lines(path):
    with path.open(encoding="utf-8") as stream:
        for number, raw in enumerate(stream, 1):
            if raw.strip():
                yield number, json.loads(raw)


def reference_key(value):
    value = unquote(str(value or "")).strip().lower().rstrip("/")
    match = re.search(r"10\.\d{4,9}/[^\s?#]+", value)
    if match:
        return "doi:" + match.group(0).rstrip(".,;)")
    return re.sub(r"^https?://", "", value)


def existing_papers(packet):
    """Only publications actually present in the preserved evidence packet."""
    ai, general = packet["ai"], packet["general"]
    papers = []
    for tier in ("tier1_hits", "tier2_hits", "other_hits"):
        papers.extend(("ai", paper) for paper in ai.get(tier, []))
    papers.extend(("general", paper) for paper in general.get("key_papers", []))
    for trace in packet["general_trace"]:
        papers.extend(("general_trace", paper) for paper in trace["event"].get("candidates", []))
    return papers


def paper_index(packet):
    index = {}
    for branch, paper in existing_papers(packet):
        for name in ("doi", "url", "work_id", "id"):
            key = reference_key(paper.get(name))
            if key:
                index.setdefault(key, (branch, paper))
    return index


def valid_strings(value, name, allow_empty=True):
    require(isinstance(value, list) and all(isinstance(v, str) and v.strip() for v in value),
            f"{name}: expected a list of nonempty strings")
    require(allow_empty or bool(value), f"{name}: empty")


def validate_row(row, packet, input_file, input_line):
    key = packet["item_id"]
    require(row.get("item_id") == key, "native/input identity mismatch")
    require(row.get("integration_index") == packet["integration_index"], f"index mismatch: {key}")
    require(row.get("original_general_level") == packet["general"]["general_solution_level"],
            f"original General level changed: {key}")
    require(row.get("ai_level") == packet["ai"]["solved_level"], f"original AI level changed: {key}")
    reconciled = row.get("reconciled_ai_level")
    require(type(reconciled) is int and 1 <= reconciled <= row["ai_level"],
            f"invalid reconciled AI level: {key}")
    correction = row.get("ai_correction_reasoning")
    require(isinstance(correction, str), f"missing AI correction field: {key}")
    valid_strings(row.get("resolved_conflict_notes"), "resolved conflict notes")
    if reconciled != row["ai_level"]:
        require(len(correction.strip()) >= 60 and row["resolved_conflict_notes"],
                f"AI correction lacks an explicit evidence-based reason: {key}")
    else:
        require(not correction.strip(), f"unchanged AI grade has a correction reason: {key}")
    source = row.get("source_input")
    require(source == {"file": input_file, "line": input_line}, f"wrong source location: {key}")
    config = row.get("model_config", {})
    require(config.get("model") == MODEL and config.get("reasoning_effort") == "medium"
            and config.get("execution_source") == "independent record review", f"wrong native model provenance: {key}")
    require("token_usage" in config and config["token_usage"] is None,
            f"unavailable native token usage must remain null: {key}")
    status = row.get("status")
    require(status in {"integrated", "evidence_conflict"}, f"unknown status: {key}")
    level = row.get("integrated_general_level")
    if status == "integrated":
        require(type(level) is int and level == max(row["original_general_level"], reconciled)
                and 1 <= level <= 5,
                f"integrated level does not follow the approved AI floor: {key}")
        require(not row.get("evidence_conflict_notes"), f"integrated row has unresolved conflict: {key}")
        # Scope is retained as evidence metadata, not used to silently reapply
        # a different historical General guard after the approved integration.
    else:
        require(level is None, f"conflict cannot masquerade as an accepted grade: {key}")
        valid_strings(row.get("evidence_conflict_notes"), "conflict notes", allow_empty=False)
    reasoning = row.get("reasoning")
    require(isinstance(reasoning, str) and len(reasoning.strip()) >= 120
            and not re.search(r"\b(TODO|TBD|PLACEHOLDER)\b", reasoning), f"placeholder explanation: {key}")
    require(row.get("scope_coverage") in SCOPES, f"invalid scope: {key}")
    require(row.get("dominant_solution_method") in METHODS, f"invalid method: {key}")
    require(type(row.get("independent_validation")) is bool, f"invalid validation flag: {key}")
    for field in ("solved_components", "remaining_named_scope", "evidence_conflict_notes"):
        valid_strings(row.get(field), field)
    if "source_reliability_flags" in row:
        valid_strings(row["source_reliability_flags"], "source reliability flags", allow_empty=False)
    if status == "integrated":
        require(bool(row["solved_components"]), f"accepted progress has no described component: {key}")
    refs = row.get("supporting_paper_refs")
    valid_strings(refs, "supporting references", allow_empty=False)
    known = paper_index(packet)
    used = set()
    for ref in refs:
        normalized = reference_key(ref)
        require(normalized in known, f"reference absent from frozen packet: {key}: {ref}")
        require(normalized not in used, f"duplicate reference: {key}: {ref}")
        used.add(normalized)


def load_inputs():
    manifest = json.loads((HERE / "inputs/manifest.json").read_text())
    require(manifest["input_count"] == EXPECTED, "wrong input universe")
    inputs = {}
    for path in sorted((HERE / "inputs").glob("batch_*.jsonl")):
        for line, packet in read_lines(path):
            key = packet["item_id"]
            require(key not in inputs, f"duplicate input: {key}")
            require(packet["ai"]["canonical_problem"] == packet["general"]["canonical_problem"]
                    == packet["identity"]["canonical_problem"], f"input question mismatch: {key}")
            require(packet["ai"]["solved_level"] > packet["general"]["general_solution_level"],
                    f"input is not an inversion: {key}")
            inputs[key] = (packet, str(path.relative_to(HERE)), line)
    require(len(inputs) == EXPECTED, "missing frozen inputs")
    require({p[0]["integration_index"] for p in inputs.values()} == set(range(1, EXPECTED + 1)),
            "input index missing or duplicated")
    return manifest, inputs


def validate_outputs(require_complete=False):
    manifest, inputs = load_inputs()
    outputs = {}
    for path in sorted((HERE / "native_outputs").glob("batch_*.jsonl")):
        for line, row in read_lines(path):
            key = row.get("item_id")
            require(key in inputs, f"unexpected output ID at {path}:{line}")
            require(key not in outputs, f"duplicate output ID: {key}")
            packet, file, input_line = inputs[key]
            validate_row(row, packet, file, input_line)
            outputs[key] = row
    counts = Counter(row["status"] for row in outputs.values())
    report = {
        "validation_scope": "identity, source references, schema and completion; not independent scientific adjudication",
        "source_release": manifest["release"],
        "expected": EXPECTED,
        "native_outputs": len(outputs),
        "integrated": counts["integrated"],
        "evidence_conflict": counts["evidence_conflict"],
        "ai_grade_corrections": sum(r["reconciled_ai_level"] != r["ai_level"] for r in outputs.values()),
        "pending_native_processing": EXPECTED - len(outputs),
        "model": MODEL,
        "reasoning_effort": "medium",
        "new_retrieval": False,
        "official_release_modified": False,
        "complete_and_publishable": len(outputs) == EXPECTED and counts["evidence_conflict"] == 0,
        "conflicts": [{"item_id": row["item_id"], "integration_index": row["integration_index"],
                       "notes": row["evidence_conflict_notes"]}
                      for row in outputs.values() if row["status"] == "evidence_conflict"],
    }
    if require_complete:
        require(report["complete_and_publishable"],
                f"publication blocked: {report['pending_native_processing']} unprocessed; {report['evidence_conflict']} conflicts")
    return report, inputs, outputs


def self_test():
    _, inputs = load_inputs()
    candidate = next(row for path in sorted((HERE / "native_outputs").glob("batch_*.jsonl"))
                     for _, row in read_lines(path) if row["status"] == "integrated")
    packet, file, line = inputs[candidate["item_id"]]
    validate_row(candidate, packet, file, line)
    failures = {
        "wrong_identity": lambda r: r.update(item_id="not-a-source-id"),
        "changed_grade": lambda r: r.update(integrated_general_level=1),
        "new_citation": lambda r: r.update(supporting_paper_refs=["https://example.invalid/invented"]),
        "wrong_model": lambda r: r["model_config"].update(model="unrequested-model"),
        "unknown_usage_zero": lambda r: r["model_config"].update(token_usage=0),
        "wrong_line": lambda r: r["source_input"].update(line=0),
        "placeholder": lambda r: r.update(reasoning="TODO"),
        "concealed_conflict": lambda r: r.update(evidence_conflict_notes=["not resolved"]),
        "unexplained_ai_change": lambda r: r.update(reconciled_ai_level=1, ai_correction_reasoning=""),
    }
    for name, mutate in failures.items():
        bad = copy.deepcopy(candidate)
        mutate(bad)
        try:
            validate_row(bad, packet, file, line)
        except ValueError:
            continue
        raise AssertionError(f"negative test did not fail: {name}")
    print(json.dumps({"focused_tests": list(failures), "passed": len(failures) + 1}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--complete", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    report, _, _ = validate_outputs(args.complete)
    (HERE / "validation_progress.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
