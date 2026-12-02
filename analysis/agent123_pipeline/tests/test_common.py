from __future__ import annotations

import json

import pytest

from analysis.agent123_pipeline.common import (
    AnalysisError,
    classify_question_type,
    entity_key,
    iter_jsonl,
    normalize_identity,
    stable_item_id,
    write_csv,
)


def test_question_type_is_strict_and_never_silently_corrected() -> None:
    assert classify_question_type("mechanistic") == ("mechanistic", "mechanistic")
    assert classify_question_type("thechanistic") == ("invalid", "thechanistic")
    assert classify_question_type("") == ("missing", "")


def test_entity_key_keeps_cross_domain_duplicates_separate() -> None:
    question = "What is the role of ARMC5?"
    assert entity_key("Endocrinology", question) != entity_key("Surgery", question)
    assert entity_key("  Surgery ", question) == entity_key("surgery", question)
    assert stable_item_id("Surgery", question).startswith("a3_")


def test_normalize_identity_uses_nfkc_casefold_and_space_collapse() -> None:
    assert normalize_identity(" Ａ  B\nC ") == "a b c"


def test_iter_jsonl_fails_closed_on_non_object(tmp_path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps([1, 2, 3]) + "\n", encoding="utf-8")
    with pytest.raises(AnalysisError, match="expected JSON object"):
        list(iter_jsonl(path))


def test_write_csv_escapes_internal_nul(tmp_path) -> None:
    target = tmp_path / "audit.csv"
    write_csv(target, [{"entity_key": "physics\0problem"}])
    text = target.read_text(encoding="utf-8")
    assert "physics\\0problem" in text
    assert "\0" not in text
