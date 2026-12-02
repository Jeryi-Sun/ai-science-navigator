from __future__ import annotations

import secrets

import pytest


CHAT_TEST_KEY = secrets.token_hex(16)


def _identity() -> dict[str, str]:
    return {
        "item_id": "a3_test",
        "canonical_problem": "Can the complete named scientific problem be solved?",
        "domain": "Test Science",
        "topic_id": "T00001",
    }


def _fulltext_candidate(*, abstract: str = "Available abstract") -> dict:
    return {
        "abstract": abstract,
        "openalex_raw": {
            "best_oa_location": {"pdf_url": "https://papers.example/one.pdf"},
            "primary_location": {"pdf_url": "https://papers.example/two.pdf"},
            "locations": [],
        },
    }


def test_fulltext_transport_failure_is_strict_by_default(monkeypatch) -> None:
    import requests

    from aiproblem_founder.general_solution_agent import fulltext
    from aiproblem_founder.shared.settings import ApiSettings

    monkeypatch.setattr(
        fulltext,
        "_download_pdf",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            requests.exceptions.ConnectTimeout("publisher timed out")
        ),
    )

    with pytest.raises(requests.exceptions.ConnectTimeout):
        fulltext.fetch_current_fulltext(
            _fulltext_candidate(), ApiSettings(retries=0)
        )


def test_explicit_fulltext_transport_degradation_uses_abstract_and_records_trace(
    monkeypatch,
) -> None:
    import requests

    from aiproblem_founder.general_solution_agent import fulltext
    from aiproblem_founder.shared.settings import ApiSettings

    monkeypatch.setattr(
        fulltext,
        "_download_pdf",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            requests.exceptions.ConnectTimeout("publisher timed out")
        ),
    )

    status, excerpt, attempts = fulltext.fetch_current_fulltext(
        _fulltext_candidate(),
        ApiSettings(retries=0),
        allow_abstract_on_fulltext_failure=True,
    )

    assert status == "abstract_only"
    assert excerpt == ""
    assert [row["status"] for row in attempts] == [
        "transport_failed",
        "transport_failed",
        "abstract_only_due_to_fulltext_transport_failure",
    ]
    assert attempts[-1]["failed_pdf_locations"] == 2


def test_explicit_fulltext_transport_degradation_requires_abstract(monkeypatch) -> None:
    import requests

    from aiproblem_founder.general_solution_agent import fulltext
    from aiproblem_founder.shared.settings import ApiSettings

    monkeypatch.setattr(
        fulltext,
        "_download_pdf",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            requests.exceptions.ReadTimeout("publisher timed out")
        ),
    )

    with pytest.raises(requests.exceptions.ReadTimeout):
        fulltext.fetch_current_fulltext(
            _fulltext_candidate(abstract=""),
            ApiSettings(retries=0),
            allow_abstract_on_fulltext_failure=True,
        )


def test_fulltext_fetch_tries_next_location_after_transport_failure(monkeypatch) -> None:
    import requests

    from aiproblem_founder.benchmark_agent import fulltext as benchmark_fulltext
    from aiproblem_founder.general_solution_agent import fulltext
    from aiproblem_founder.shared.settings import ApiSettings

    calls: list[str] = []

    def fake_get(url, **_kwargs):
        calls.append(url)
        if len(calls) == 1:
            raise requests.exceptions.ConnectTimeout("first publisher timed out")
        return b"second PDF"

    monkeypatch.setattr(fulltext, "_download_pdf", fake_get)
    monkeypatch.setattr(
        benchmark_fulltext,
        "_convert_pdf_bytes_to_markdown_with_timeout",
        lambda *_args, **_kwargs: "Validated full-text result",
    )

    status, excerpt, attempts = fulltext.fetch_current_fulltext(
        _fulltext_candidate(), ApiSettings(retries=0), min_fulltext_chars=20
    )

    assert status == "fulltext"
    assert excerpt == "Validated full-text result"
    assert len(calls) == 2
    assert [row["status"] for row in attempts] == ["transport_failed", "fulltext"]


def test_fulltext_prefers_listed_https_equivalent_before_slow_http(monkeypatch) -> None:
    from aiproblem_founder.benchmark_agent import fulltext as benchmark_fulltext
    from aiproblem_founder.general_solution_agent import fulltext
    from aiproblem_founder.shared.settings import ApiSettings

    candidate = _fulltext_candidate()
    candidate["openalex_raw"]["best_oa_location"]["pdf_url"] = "http://arxiv.org/pdf/2405.04216"
    candidate["openalex_raw"]["primary_location"]["pdf_url"] = "https://arxiv.org/pdf/2405.04216"
    visited = []

    def download(url, **_kwargs):
        visited.append(url)
        if url.startswith("http:"):
            raise TimeoutError("slow duplicate HTTP location")
        return b"PDF"

    monkeypatch.setattr(fulltext, "_download_pdf", download)
    monkeypatch.setattr(
        benchmark_fulltext, "_convert_pdf_bytes_to_markdown_with_timeout",
        lambda *_args, **_kwargs: "Verified primary result. " * 30,
    )
    status, _, _ = fulltext.fetch_current_fulltext(candidate, ApiSettings(retries=0))
    assert status == "fulltext"
    assert visited == ["https://arxiv.org/pdf/2405.04216"]


def test_short_publisher_placeholder_is_not_counted_as_fulltext(monkeypatch) -> None:
    from aiproblem_founder.benchmark_agent import fulltext as benchmark_fulltext
    from aiproblem_founder.general_solution_agent import fulltext
    from aiproblem_founder.shared.settings import ApiSettings

    monkeypatch.setattr(fulltext, "_download_pdf", lambda *_args, **_kwargs: b"not a PDF")
    monkeypatch.setattr(
        benchmark_fulltext,
        "_convert_pdf_bytes_to_markdown_with_timeout",
        lambda *_args, **_kwargs: "Loading...",
    )

    status, excerpt, attempts = fulltext.fetch_current_fulltext(
        _fulltext_candidate(), ApiSettings(retries=0)
    )

    assert status == "abstract_only"
    assert excerpt == ""
    assert [row["status"] for row in attempts] == [
        "insufficient_pdf_text", "insufficient_pdf_text",
    ]
    assert all(row["chars"] == 10 for row in attempts)


@pytest.mark.parametrize("allow_degradation", [False, True])
def test_fulltext_download_has_wall_deadline_even_while_bytes_keep_arriving(
    monkeypatch, allow_degradation,
) -> None:
    import multiprocessing
    import threading
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from aiproblem_founder.general_solution_agent.fulltext import fetch_current_fulltext
    from aiproblem_founder.shared.settings import ApiSettings

    stop = threading.Event()
    requested = threading.Event()

    class DripHandler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            requested.set()
            self.send_response(200)
            self.send_header("Content-Length", "100")
            self.end_headers()
            try:
                for _ in range(100):
                    if stop.is_set():
                        break
                    self.wfile.write(b"x")
                    self.wfile.flush()
                    time.sleep(0.025)
            except (BrokenPipeError, ConnectionResetError):
                pass

    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    server = ThreadingHTTPServer(("127.0.0.1", 0), DripHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    before = {child.pid for child in multiprocessing.active_children()}
    candidate = {
        "abstract": "An abstract is available but degradation was not enabled.",
        "openalex_raw": {"primary_location": {
            "pdf_url": f"http://127.0.0.1:{server.server_port}/drip.pdf",
        }},
    }
    started = time.monotonic()
    try:
        settings = ApiSettings(retries=0, agent2_fulltext_timeout_seconds=0.75)
        if allow_degradation:
            status, excerpt, attempts = fetch_current_fulltext(
                candidate, settings, allow_abstract_on_fulltext_failure=True,
            )
            assert (status, excerpt) == ("abstract_only", "")
            assert attempts[0]["error_type"] == "TimeoutError"
            assert attempts[-1]["status"] == "abstract_only_due_to_fulltext_transport_failure"
        else:
            with pytest.raises(TimeoutError, match="wall.*timeout|wall.*deadline"):
                fetch_current_fulltext(candidate, settings)
        assert requested.is_set(), "exercise an active download, not just process startup"
        assert time.monotonic() - started < 2
        assert {child.pid for child in multiprocessing.active_children()} == before
    finally:
        stop.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.mark.parametrize("response_codes", [(500, 200), (404, 404), (500, 500)])
def test_isolated_fulltext_download_preserves_http_retries_and_status(
    monkeypatch, response_codes,
) -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from aiproblem_founder.benchmark_agent import fulltext as benchmark_fulltext
    from aiproblem_founder.general_solution_agent.fulltext import (
        FulltextDownloadError, fetch_current_fulltext,
    )
    from aiproblem_founder.shared.settings import ApiSettings

    received = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            received.append(self.path)
            self.send_response(response_codes[min(len(received) - 1, 1)])
            self.send_header("Content-Length", "8")
            self.end_headers()
            self.wfile.write(b"pdf-data")

    def convert(data, **_kwargs):
        assert data == b"pdf-data"
        return "Validated primary result. " * 30

    monkeypatch.setattr(benchmark_fulltext, "_convert_pdf_bytes_to_markdown_with_timeout", convert)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    candidate = {
        "abstract": "A current abstract",
        "openalex_raw": {"primary_location": {
            "pdf_url": f"http://127.0.0.1:{server.server_port}/paper.pdf",
        }},
    }
    try:
        settings = ApiSettings(retries=1, agent2_fulltext_timeout_seconds=3)
        if response_codes[-1] == 500:
            with pytest.raises(FulltextDownloadError) as caught:
                fetch_current_fulltext(candidate, settings)
            assert caught.value.status_code == 500
            assert caught.value.original_error_type == "HTTPError"
        else:
            status, _, attempts = fetch_current_fulltext(candidate, settings)
            if response_codes[-1] == 200:
                assert status == "fulltext"
                assert attempts[0]["download_seconds"] > 0
            else:
                assert status == "abstract_only"
                assert attempts[0]["http_status"] == 404
                assert attempts[0]["status"] == "http_unavailable"
        assert len(received) == 2
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_successful_empty_retrieval_is_level_one() -> None:
    from aiproblem_founder.general_solution_agent.assessor import assess_from_evidence

    assessment = assess_from_evidence(
        identity=_identity(),
        candidates=[],
        retrieval_success=True,
        retrieval_cutoff="2026-09-04",
        retrieved_at="2026-09-04T00:00:00Z",
    )

    assert assessment.general_solution_level == 1
    assert assessment.general_solution_label == "Untouched"
    assert assessment.scope_coverage == "none"
    assert assessment.dominant_solution_method == "none"
    assert assessment.key_papers == []


def test_exact_primary_experiment_can_support_major_progress_without_ai() -> None:
    from aiproblem_founder.general_solution_agent.assessor import assess_from_evidence

    candidate = {
        "title": "A direct experimental solution",
        "doi": "10.1000/experiment",
        "url": "https://doi.org/10.1000/experiment",
        "method_type": "experimental",
        "relevance": "exact",
        "evidence_type": "primary_study",
        "scope_coverage": "full_named_scope",
        "produced_solution_result": True,
        "validation_types": ["experiment"],
        "independent_validation": False,
        "evidence_status": "fulltext",
        "evidence_summary": "The complete task was achieved and experimentally validated.",
    }
    proposal = {
        "general_solution_level": 4,
        "scope_coverage": "full_named_scope",
        "dominant_solution_method": "experimental",
        "independent_validation": False,
        "key_paper_indices": [0],
        "solved_components": ["complete experimental task"],
        "remaining_named_scope": ["long-term durability"],
        "reasoning": "A direct experiment solves and validates the named task, with durability open.",
        "confidence": 0.9,
    }

    assessment = assess_from_evidence(
        identity=_identity(),
        candidates=[candidate],
        proposal=proposal,
        retrieval_success=True,
        retrieval_cutoff="2026-09-04",
        retrieved_at="2026-09-04T00:00:00Z",
    )

    assert assessment.general_solution_level == 4
    assert assessment.dominant_solution_method == "experimental"
    assert assessment.key_papers[0].doi == "10.1000/experiment"


def test_adjacent_paper_cannot_support_exact_or_core_solution() -> None:
    from aiproblem_founder.general_solution_agent.assessor import assess_from_evidence

    candidate = {
        "title": "An adjacent study",
        "doi": "",
        "url": "https://example.org/adjacent",
        "method_type": "engineering",
        "relevance": "adjacent",
        "evidence_type": "primary_study",
        "scope_coverage": "none",
        "produced_solution_result": True,
        "validation_types": ["experiment"],
        "independent_validation": True,
        "evidence_status": "fulltext",
        "evidence_summary": "The result belongs to a neighboring task.",
    }
    proposal = {
        "general_solution_level": 4,
        "scope_coverage": "core_subproblem",
        "dominant_solution_method": "engineering",
        "independent_validation": True,
        "key_paper_indices": [0],
        "solved_components": ["neighboring task"],
        "remaining_named_scope": [],
        "reasoning": "The adjacent result is strong.",
        "confidence": 0.9,
    }

    assessment = assess_from_evidence(
        identity=_identity(),
        candidates=[candidate],
        proposal=proposal,
        retrieval_success=True,
        retrieval_cutoff="2026-09-04",
        retrieved_at="2026-09-04T00:00:00Z",
    )

    assert assessment.general_solution_level == 1
    assert assessment.scope_coverage == "none"


def test_ai_is_a_valid_general_solution_method() -> None:
    from aiproblem_founder.general_solution_agent.assessor import assess_from_evidence

    candidate = {
        "title": "AI solves the scientific task",
        "doi": "10.1000/ai",
        "url": "https://doi.org/10.1000/ai",
        "method_type": "AI",
        "relevance": "exact",
        "evidence_type": "primary_study",
        "scope_coverage": "core_subproblem",
        "produced_solution_result": True,
        "validation_types": ["benchmark", "experiment"],
        "independent_validation": False,
        "evidence_status": "fulltext",
        "evidence_summary": "The trained model produces and validates the core scientific output.",
    }
    proposal = {
        "general_solution_level": 4,
        "scope_coverage": "core_subproblem",
        "dominant_solution_method": "AI",
        "independent_validation": False,
        "key_paper_indices": [0],
        "solved_components": ["core prediction task"],
        "remaining_named_scope": ["deployment generalization"],
        "reasoning": "AI directly solves a validated core scientific task.",
        "confidence": 0.85,
    }

    assessment = assess_from_evidence(
        identity=_identity(), candidates=[candidate], proposal=proposal,
        retrieval_success=True, retrieval_cutoff="2026-09-04",
        retrieved_at="2026-09-04T00:00:00Z",
    )

    assert assessment.general_solution_level == 4
    assert assessment.dominant_solution_method == "AI"


def test_review_only_evidence_cannot_support_level_four_or_five() -> None:
    from aiproblem_founder.general_solution_agent.assessor import assess_from_evidence

    candidate = {
        "title": "A comprehensive review",
        "doi": "10.1000/review",
        "url": "https://doi.org/10.1000/review",
        "method_type": "hybrid",
        "relevance": "exact",
        "evidence_type": "review",
        "scope_coverage": "full_named_scope",
        "produced_solution_result": True,
        "validation_types": ["review_consensus"],
        "independent_validation": True,
        "evidence_status": "fulltext",
        "evidence_summary": "The review summarizes claimed solutions but is not a primary study.",
    }
    proposal = {
        "general_solution_level": 5,
        "scope_coverage": "full_named_scope",
        "dominant_solution_method": "hybrid",
        "independent_validation": True,
        "key_paper_indices": [0],
        "solved_components": ["reviewed field"],
        "remaining_named_scope": [],
        "reasoning": "The review describes broad progress.",
        "confidence": 0.95,
    }

    assessment = assess_from_evidence(
        identity=_identity(), candidates=[candidate], proposal=proposal,
        retrieval_success=True, retrieval_cutoff="2026-09-04",
        retrieved_at="2026-09-04T00:00:00Z",
    )

    assert assessment.general_solution_level <= 3


@pytest.mark.parametrize("relevance", ["exact", "core_subproblem"])
@pytest.mark.parametrize(
    "candidate_scope, proposed_scope, proposed_level, expected_level",
    [
        ("narrow_ingredient", "narrow_ingredient", 2, 2),
        ("narrow_ingredient", "full_named_scope", 5, 2),
        ("none", "full_named_scope", 5, 2),
        ("core_subproblem", "narrow_ingredient", 2, 2),
        ("core_subproblem", "narrow_ingredient", 5, 2),
        ("core_subproblem", "none", 5, 2),
        ("core_subproblem", "core_subproblem", 2, 3),
        ("core_subproblem", "core_subproblem", 4, 4),
    ],
)
def test_level_guard_requires_core_scope_not_just_core_relevance(
    relevance, candidate_scope, proposed_scope, proposed_level, expected_level,
) -> None:
    from aiproblem_founder.general_solution_agent.assessor import _guarded_level

    candidate = {
        "relevance": relevance,
        "scope_coverage": candidate_scope,
        "evidence_type": "primary_study",
        "produced_solution_result": True,
        "validation_types": ["internal_validation"],
        "independent_validation": False,
        "evidence_status": "abstract_only",
        "is_framework_only": False,
        "is_phenomenon_only": False,
        "is_future_proposal": False,
    }

    level, scope, _, notes = _guarded_level(
        proposed_level, proposed_scope, 0.85, ["Remaining named objectives"],
        [candidate], [candidate],
    )

    assert level == expected_level
    assert scope == (
        candidate_scope if proposed_scope == "full_named_scope" else proposed_scope
    )
    if expected_level <= 2:
        assert not any("rules out Untouched or Initial Attempts" in note for note in notes)


def test_narrow_primary_cannot_supply_primary_support_for_a_core_review() -> None:
    from aiproblem_founder.general_solution_agent.assessor import _guarded_level

    narrow_primary = {
        "relevance": "core_subproblem", "scope_coverage": "narrow_ingredient",
        "evidence_type": "primary_study", "produced_solution_result": True,
        "validation_types": ["experiment"], "independent_validation": False,
        "evidence_status": "fulltext", "is_framework_only": False,
        "is_phenomenon_only": False, "is_future_proposal": False,
    }
    core_review = dict(
        narrow_primary, scope_coverage="core_subproblem", evidence_type="review",
    )

    level, _, _, _ = _guarded_level(
        4, "core_subproblem", 0.85, ["Remaining named objectives"],
        [narrow_primary, core_review], [narrow_primary, core_review],
    )

    assert level == 3


@pytest.mark.parametrize("proposed_level", [1, 4])
def test_solving_one_side_of_conflicting_objectives_is_not_full_named_scope(proposed_level) -> None:
    from aiproblem_founder.general_solution_agent.assessor import assess_from_evidence

    candidate = {
        "title": "External heat blocking only",
        "doi": "10.1000/one-side",
        "url": "https://doi.org/10.1000/one-side",
        "method_type": "experimental",
        "relevance": "core_subproblem",
        "evidence_type": "primary_study",
        "scope_coverage": "core_subproblem",
        "produced_solution_result": True,
        "validation_types": ["experiment"],
        "independent_validation": False,
        "evidence_status": "fulltext",
        "evidence_summary": "It blocks incoming heat but does not dissipate internal heat.",
    }
    proposal = {
        "general_solution_level": proposed_level,
        "scope_coverage": "full_named_scope",
        "dominant_solution_method": "experimental",
        "independent_validation": False,
        "key_paper_indices": [0],
        "solved_components": ["external heat blocking"],
        "remaining_named_scope": ["internal heat dissipation"],
        "reasoning": "One essential side of the conflict is validated.",
        "confidence": 0.85,
    }

    assessment = assess_from_evidence(
        identity=_identity(), candidates=[candidate], proposal=proposal,
        retrieval_success=True, retrieval_cutoff="2026-09-04",
        retrieved_at="2026-09-04T00:00:00Z",
    )

    assert assessment.scope_coverage == "core_subproblem"
    assert 3 <= assessment.general_solution_level < 5


def test_retrieval_failure_raises_instead_of_becoming_level_one() -> None:
    from aiproblem_founder.general_solution_agent.assessor import assess_from_evidence

    with pytest.raises(RuntimeError, match="retrieval did not complete"):
        assess_from_evidence(
            identity=_identity(), candidates=[], retrieval_success=False,
            retrieval_cutoff="2026-09-04", retrieved_at="2026-09-04T00:00:00Z",
        )


def test_gradient_porous_polymer_fixture_is_not_untouched() -> None:
    from aiproblem_founder.general_solution_agent.assessor import assess_from_evidence

    identity = {
        "item_id": "a3_21ad0244746b65b56a95bc61",
        "canonical_problem": (
            "How can a polymeric film be designed to reconcile the conflicting demands "
            "of preventing external heat infiltration and dissipating excess internal heat?"
        ),
        "domain": "Polymers and Plastics",
        "topic_id": "T12628",
    }
    candidate = {
        "title": "Thermal-Rectified Gradient Porous Polymeric Film for Solar-Thermal Regulatory Cooling",
        "doi": "10.1002/adma.202400102",
        "url": "https://doi.org/10.1002/adma.202400102",
        "method_type": "experimental",
        "relevance": "exact",
        "evidence_type": "primary_study",
        "scope_coverage": "core_subproblem",
        "produced_solution_result": True,
        "validation_types": ["experiment"],
        "independent_validation": False,
        "evidence_status": "fulltext",
        "evidence_summary": (
            "A concentration-gradient polymerization creates directional thermal transport "
            "and validates inward insulation and outward heat rejection in enclosures."
        ),
    }
    proposal = {
        "general_solution_level": 4,
        "scope_coverage": "core_subproblem",
        "dominant_solution_method": "experimental",
        "independent_validation": False,
        "key_paper_indices": [0],
        "solved_components": ["directional thermal transport"],
        "remaining_named_scope": ["durability", "broad deployment"],
        "reasoning": "The non-AI primary experiment directly validates the essential core.",
        "confidence": 0.86,
    }

    assessment = assess_from_evidence(
        identity=identity, candidates=[candidate], proposal=proposal,
        retrieval_success=True, retrieval_cutoff="2026-09-04",
        retrieved_at="2026-09-04T00:00:00Z",
    )

    assert assessment.general_solution_level == 4
    assert assessment.dominant_solution_method == "experimental"
    assert assessment.key_papers[0].doi == "10.1002/adma.202400102"


def test_exact_validated_primary_has_lower_bound_and_abstract_confidence_cap() -> None:
    from aiproblem_founder.general_solution_agent.assessor import assess_from_evidence

    candidate = {
        "title": "Validated exact result",
        "doi": "10.1000/exact",
        "url": "https://doi.org/10.1000/exact",
        "relevance": "exact",
        "method_type": "experimental",
        "evidence_type": "primary_study",
        "scope_coverage": "core_subproblem",
        "produced_solution_result": True,
        "validation_types": ["controlled_experiment"],
        "independent_validation": False,
        "evidence_status": "abstract_only",
        "evidence_summary": "A controlled experiment validates the exact core result.",
    }
    proposal = {
        "general_solution_level": 4,
        "scope_coverage": "core_subproblem",
        "dominant_solution_method": "experimental",
        "independent_validation": False,
        "key_paper_indices": [0],
        "solved_components": ["validated core"],
        "remaining_named_scope": ["broader validation"],
        "reasoning": "The primary result is directly relevant.",
        "confidence": 0.95,
    }

    assessment = assess_from_evidence(
        identity=_identity(), candidates=[candidate], proposal=proposal,
        retrieval_success=True, retrieval_cutoff="2026-09-04",
        retrieved_at="2026-09-04T00:00:00Z",
    )

    assert assessment.general_solution_level == 4
    assert assessment.confidence == 0.8

    low_proposal = {**proposal, "general_solution_level": 1, "confidence": 0.8}
    low_assessment = assess_from_evidence(
        identity=_identity(), candidates=[candidate], proposal=low_proposal,
        retrieval_success=True, retrieval_cutoff="2026-09-04",
        retrieved_at="2026-09-04T00:00:00Z",
    )
    assert low_assessment.general_solution_level >= 3


def test_filtered_input_gets_stable_id_and_strips_upstream_labels(tmp_path) -> None:
    import json

    from aiproblem_founder.general_solution_agent.inputs import load_input_records

    source = tmp_path / "full.filtered.json"
    source.write_text(json.dumps({"clusters": [{
        "canonical_problem": "What solves this problem?",
        "domain": "Physics",
        "topic_id": "T42",
        "score": {"total": 25},
        "overall_class": "A",
        "solved_level": 5,
        "gap": "secret-upstream-label",
        "references": [{"title": "must not leak"}],
    }]}), encoding="utf-8")

    loaded = load_input_records(source, expected_count=1)

    assert loaded.source_sha256
    assert len(loaded.records) == 1
    assert set(loaded.records[0]) == {
        "item_id", "canonical_problem", "domain", "topic_id",
    }
    assert loaded.records[0]["item_id"].startswith("a3_")


def test_query_planner_payload_contains_only_allowed_identity_and_cutoff() -> None:
    import json

    from aiproblem_founder.general_solution_agent.llm import GeneralSolutionLLM
    from aiproblem_founder.shared.settings import ApiSettings

    captured: list[dict] = []

    def transport(_url, payload, _headers, _timeout):
        captured.append(payload)
        content = {
            "queries": {
                "exact_task_solution": {
                    "query_terms": ["exact", "task", "scientific", "result", "model"]
                },
                "core_subproblem_solution": {
                    "query_terms": ["core", "task", "scientific", "result", "method"]
                },
            }
        }
        return json.dumps({
            "model": "R01",
            "choices": [{"message": {"content": json.dumps(content)}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }).encode()

    settings = ApiSettings(
        openrouter_endpoint="http://127.0.0.1:1/v1/chat/completions",
        openrouter_api_key=CHAT_TEST_KEY,
        openrouter_model="R01",
        retries=0,
    )
    client = GeneralSolutionLLM(settings, transport=transport)
    dirty_identity = {
        **_identity(),
        "overall_class": "Agent3-secret",
        "solved_level": "Solved-Agent-secret",
        "gap": "gap-secret",
    }

    queries, metadata = client.plan_queries(dirty_identity, "2026-09-04")

    assert len(queries) == 2
    assert queries[0]["query"] == "exact task scientific result model"
    assert metadata["returned_model"] == "R01"
    serialized = json.dumps(captured, ensure_ascii=False)
    assert "Agent3-secret" not in serialized
    assert "Solved-Agent-secret" not in serialized
    assert "gap-secret" not in serialized


def test_query_prompt_does_not_seed_unrelated_scientific_examples() -> None:
    from aiproblem_founder.general_solution_agent.llm import _QUERY_SYSTEM

    # A live Am(VI) smoke query copied "cooling" from an unrelated prompt example.
    # Scientific search vocabulary must come from the current problem instead.
    for example in ("cooling", "Am(VI)", "JWST", "EFISH", "p53", "2p"):
        assert example not in _QUERY_SYSTEM


def test_query_planner_retries_when_exact_query_drops_scientific_anchors() -> None:
    import json

    from aiproblem_founder.general_solution_agent.llm import GeneralSolutionLLM
    from aiproblem_founder.shared.settings import ApiSettings

    calls = 0

    def transport(_url, _payload, _headers, _timeout):
        nonlocal calls
        calls += 1
        exact_terms = (
            ["XPS", "implanted", "argon", "calibration", "reliability"]
            if calls == 1
            else ["Ar", "2p", "XPS", "calibration", "reliability"]
        )
        content = {
            "queries": {
                "exact_task_solution": {"query_terms": exact_terms},
                "core_subproblem_solution": {
                    "query_terms": ["XPS", "insulator", "charging", "binding", "reference"]
                },
            }
        }
        return json.dumps({
            "model": "R01",
            "choices": [{"message": {"content": json.dumps(content)}}],
        }).encode()

    identity = {
        "item_id": "a3_anchor",
        "canonical_problem": (
            "Is the Ar 2p signal of implanted Ar a reliable reference for binding energy "
            "calibration in X-ray photoelectron spectroscopy of insulating samples?"
        ),
        "domain": "Radiation",
        "topic_id": "T11733",
    }
    client = GeneralSolutionLLM(ApiSettings(
        openrouter_endpoint="http://127.0.0.1:1/v1/chat/completions",
        openrouter_api_key=CHAT_TEST_KEY,
        openrouter_model="R01",
        retries=1,
    ), transport=transport, sleep=lambda _seconds: None)

    queries, metadata = client.plan_queries(identity, "2026-09-04")

    assert calls == 2
    assert metadata["attempts"] == 2
    assert queries[0]["query"] == "Ar 2p XPS calibration reliability"


def _americium_identity() -> dict[str, str]:
    return {
        "item_id": "a3_5afc228215b96371e67f6e85",
        "canonical_problem": (
            "How can Am(VI) be stabilized and selectively separated from lanthanides "
            "in aqueous nitric acid media to overcome the rapid reduction of Am(VI) "
            "in traditional separation protocols?"
        ),
        "domain": "Inorganic Chemistry",
        "topic_id": "T10973",
    }


def _americium_query_plan(identifier: str) -> dict:
    return {"queries": {
        "exact_task_solution": {
            "query_terms": [identifier, "stabilization", "lanthanides", "nitric", "separation"],
        },
        "core_subproblem_solution": {
            "query_terms": ["americium", "reduction", "stability", "aqueous", "separation"],
        },
    }}


@pytest.mark.parametrize("identifier", ["Am(VI)", "Am-VI", "[Am(VI)]"])
def test_query_anchor_accepts_compound_identifier_without_rewriting_query(identifier) -> None:
    from aiproblem_founder.general_solution_agent.llm import _validate_query_output

    queries = _validate_query_output(_americium_query_plan(identifier), _americium_identity())

    assert queries[0]["query"] == f"{identifier} stabilization lanthanides nitric separation"
    assert len(queries[0]["query"].split()) == 5


@pytest.mark.parametrize("identifier", ["Am(III)", "Eu(VI)", "AmVIX", "ammonium"])
def test_query_anchor_rejects_wrong_or_missing_compound_components(identifier) -> None:
    from aiproblem_founder.general_solution_agent.llm import (
        StructuredOutputError,
        _validate_query_output,
    )

    with pytest.raises(StructuredOutputError, match="distinctive identifier"):
        _validate_query_output(_americium_query_plan(identifier), _americium_identity())


def test_query_planner_receives_only_identity_derived_required_anchors() -> None:
    import json

    from aiproblem_founder.general_solution_agent.llm import GeneralSolutionLLM
    from aiproblem_founder.shared.settings import ApiSettings

    captured = []

    def transport(_url, payload, _headers, _timeout):
        captured.append(json.loads(json.dumps(payload)))
        # Separate tokens pass both the old and corrected validators.
        value = _americium_query_plan("Am")
        value["queries"]["exact_task_solution"]["query_terms"][1] = "VI"
        return json.dumps({
            "model": "R01",
            "choices": [{"message": {"content": json.dumps(value)}}],
        }).encode()

    client = GeneralSolutionLLM(ApiSettings(
        openrouter_api_key=CHAT_TEST_KEY, openrouter_model="R01", retries=0,
    ), transport=transport)
    client.plan_queries({
        **_americium_identity(),
        "required_exact_anchors": ["UPSTREAM_ANCHOR_SENTINEL"],
        "overall_class": "AGENT3_SENTINEL",
        "solved_level": "SOLVED_SENTINEL",
        "gap": "GAP_SENTINEL",
        "general_solution_level": "OLD_GENERAL_SENTINEL",
    }, "2026-09-04")

    packet = json.loads(captured[0]["messages"][1]["content"])
    assert packet["required_exact_anchors"] == ["VI", "Am"]
    assert set(packet["problem"]) == set(_identity())
    assert set(packet) == {
        "problem", "retrieval_cutoff", "required_intents", "required_exact_anchors",
    }
    assert "SENTINEL" not in json.dumps(captured)


def test_query_planner_retries_with_specific_missing_anchor_feedback() -> None:
    import json

    from aiproblem_founder.general_solution_agent.llm import GeneralSolutionLLM
    from aiproblem_founder.shared.settings import ApiSettings

    captured = []

    def transport(_url, payload, _headers, _timeout):
        captured.append(json.loads(json.dumps(payload)))
        messages = payload["messages"]
        corrected = len(messages) > 2 and "missing" in messages[-1]["content"]
        value = _americium_query_plan("Am(VI)" if corrected else "americium")
        return json.dumps({
            "model": "R01",
            "choices": [{"message": {"content": json.dumps(value)}}],
        }).encode()

    client = GeneralSolutionLLM(ApiSettings(
        openrouter_api_key=CHAT_TEST_KEY, openrouter_model="R01", retries=1,
    ), transport=transport, sleep=lambda _seconds: None)
    queries, metadata = client.plan_queries(_americium_identity(), "2026-09-04")

    assert metadata["attempts"] == len(captured) == 2
    assert len(captured[0]["messages"]) == 2
    assert captured[1]["messages"][:2] == captured[0]["messages"]
    assert "Am" in captured[1]["messages"][-1]["content"]
    assert "VI" in captured[1]["messages"][-1]["content"]
    assert queries[0]["query"].startswith("Am(VI) ")


def test_query_anchor_retries_are_bounded_and_failure_records_missing_components() -> None:
    import json

    from aiproblem_founder.general_solution_agent.llm import (
        GeneralSolutionLLM,
        StructuredOutputError,
    )
    from aiproblem_founder.shared.settings import ApiSettings

    calls = 0

    def transport(_url, _payload, _headers, _timeout):
        nonlocal calls
        calls += 1
        return json.dumps({
            "model": "R01",
            "choices": [{"message": {"content": json.dumps(_americium_query_plan("Am(III)"))}}],
        }).encode()

    client = GeneralSolutionLLM(ApiSettings(
        openrouter_api_key=CHAT_TEST_KEY, openrouter_model="R01", retries=2,
    ), transport=transport, sleep=lambda _seconds: None)
    with pytest.raises(StructuredOutputError, match=r"missing.*VI"):
        client.plan_queries(_americium_identity(), "2026-09-04")
    assert calls == 3


@pytest.mark.parametrize("version", ["v1", "v2", "v1.2"])
def test_query_planner_does_not_require_generic_version_labels(version) -> None:
    import json

    from aiproblem_founder.general_solution_agent.llm import GeneralSolutionLLM
    from aiproblem_founder.shared.settings import ApiSettings

    calls = 0

    def transport(_url, _payload, _headers, _timeout):
        nonlocal calls
        calls += 1
        content = {"queries": {
            "exact_task_solution": {
                "query_terms": ["behaviour", "change", "technique", "taxonomy", "ontology"]
            },
            "core_subproblem_solution": {
                "query_terms": ["behaviour", "technique", "ontology", "definitions", "reliability"]
            },
        }}
        return json.dumps({
            "model": "R01",
            "choices": [{"message": {"content": json.dumps(content)}}],
        }).encode()

    identity = dict(_identity(), canonical_problem=(
        f"How can the Behaviour Change Technique Taxonomy {version} be transformed "
        "into a formal ontology that improves labels, definitions, and reliability "
        "for identifying behavior change techniques?"
    ))
    client = GeneralSolutionLLM(ApiSettings(
        openrouter_endpoint="http://127.0.0.1:1/v1/chat/completions",
        openrouter_api_key=CHAT_TEST_KEY, openrouter_model="R01", retries=1,
    ), transport=transport, sleep=lambda _seconds: None)

    queries, metadata = client.plan_queries(identity, "2026-09-04")

    assert queries[0]["query"] == "behaviour change technique taxonomy ontology"
    assert metadata["attempts"] == calls == 1


@pytest.mark.parametrize("identifier", ["2p", "p53", "JWST", "EFISH", "V1"])
def test_scientific_identifiers_remain_required_alongside_version_labels(identifier) -> None:
    from aiproblem_founder.general_solution_agent.llm import (
        StructuredOutputError,
        _required_exact_anchors,
        _validate_query_output,
    )

    identity = dict(_identity(), canonical_problem=(
        f"How can a model v1 reliably predict the {identifier} response?"
    ))
    value = {"queries": {
        "exact_task_solution": {
            "query_terms": [identifier, "response", "prediction", "model", "validation"]
        },
        "core_subproblem_solution": {
            "query_terms": ["response", "prediction", "model", "reliability", "validation"]
        },
    }}

    assert _required_exact_anchors(identity["canonical_problem"]) == [identifier]
    assert len(_validate_query_output(value, identity)) == 2
    value["queries"]["exact_task_solution"]["query_terms"][0] = "generic"
    with pytest.raises(StructuredOutputError, match="distinctive identifier"):
        _validate_query_output(value, identity)


def test_assessor_prompt_separates_core_progress_from_full_scope() -> None:
    from aiproblem_founder.general_solution_agent.llm import _ASSESS_SYSTEM

    assert "Do not invent a required mechanism" in _ASSESS_SYSTEM
    assert "incomplete total scope alone does not make it adjacent" in _ASSESS_SYSTEM


def test_assessor_payload_excludes_upstream_and_old_solution_labels() -> None:
    import json

    from aiproblem_founder.general_solution_agent.llm import GeneralSolutionLLM
    from aiproblem_founder.shared.settings import ApiSettings

    captured: list[dict] = []

    def transport(_url, payload, _headers, _timeout):
        captured.append(payload)
        content = {
            "candidate_assessments": [{
                "candidate_index": 0, "relevance": "exact",
                "method_type": "experimental", "evidence_type": "primary_study",
                "scope_coverage": "core_subproblem", "produced_solution_result": True,
                "validation_types": ["experiment"], "independent_validation": False,
                "is_framework_only": False, "is_phenomenon_only": False,
                "is_future_proposal": False, "support_evidence_ids": ["c0-e0"],
                "evidence_summary": "Validated result.",
            }],
            "assessment": {
                "general_solution_level": 4, "scope_coverage": "core_subproblem",
                "dominant_solution_method": "experimental", "independent_validation": False,
                "key_paper_indices": [0], "solved_components": ["core"],
                "remaining_named_scope": ["deployment"], "reasoning": "Major progress.",
                "confidence": 0.8,
            },
        }
        return json.dumps({
            "model": "R01", "choices": [{"message": {"content": json.dumps(content)}}],
        }).encode()

    client = GeneralSolutionLLM(ApiSettings(
        openrouter_endpoint="http://127.0.0.1:1/v1/chat/completions",
        openrouter_api_key=CHAT_TEST_KEY, openrouter_model="R01", retries=0,
    ), transport=transport)
    dirty_identity = {
        **_identity(), "overall_class": "A3-SENTINEL", "gap": "GAP-SENTINEL",
    }
    dirty_candidate = {
        "title": "Current paper", "doi": "10.1000/current", "url": "https://example.org",
        "year": 2024, "venue": "Journal", "abstract": "Current abstract",
        "fulltext_excerpt": "Current full text", "evidence_status": "fulltext",
        "retrieval_intents": ["exact_task_solution"], "cited_by_count": 1,
        "solved_level": "SOLVED-SENTINEL", "old_reasoning": "OLD-GENERAL-SENTINEL",
        "openalex_raw": {"gap_route": "RAW-SENTINEL"},
    }

    screened, _, _ = client.assess_candidates(
        dirty_identity, [dirty_candidate], "2026-09-04"
    )

    user_packet = json.loads(captured[0]["messages"][1]["content"])
    assert user_packet["candidates"][0]["candidate_index"] == 0
    assert user_packet["candidates"][0]["evidence_snippets"] == [
        {"evidence_id": "c0-e0", "text": "Current abstract"},
        {"evidence_id": "c0-e1", "text": "Current full text"},
    ]
    assert screened[0]["support_excerpt"] == "Current abstract"

    serialized = json.dumps(captured, ensure_ascii=False)
    for sentinel in (
        "A3-SENTINEL", "GAP-SENTINEL", "SOLVED-SENTINEL",
        "OLD-GENERAL-SENTINEL", "RAW-SENTINEL",
    ):
        assert sentinel not in serialized


def test_assessor_rejects_solution_excerpt_from_another_candidate() -> None:
    from aiproblem_founder.general_solution_agent.llm import (
        StructuredOutputError,
        _validate_assessment_output,
    )

    value = {
        "candidate_assessments": [{
            "candidate_index": 0, "relevance": "exact",
            "method_type": "experimental", "evidence_type": "primary_study",
            "scope_coverage": "core_subproblem", "produced_solution_result": True,
            "validation_types": ["experiment"], "independent_validation": False,
            "is_framework_only": False, "is_phenomenon_only": False,
            "is_future_proposal": False,
            "support_evidence_ids": ["c1-e0"],
            "evidence_summary": "A direct result was validated.",
        }],
        "assessment": {
            "general_solution_level": 4, "scope_coverage": "core_subproblem",
            "dominant_solution_method": "experimental", "independent_validation": False,
            "key_paper_indices": [0], "solved_components": ["core"],
            "remaining_named_scope": ["deployment"], "reasoning": "Major progress.",
            "confidence": 0.8,
        },
    }
    candidates = [{
        "abstract": "This candidate reports its own controlled experimental result.",
        "fulltext_excerpt": "", "evidence_status": "abstract_only",
    }]

    with pytest.raises(StructuredOutputError, match="not grounded"):
        _validate_assessment_output(value, candidates)


def test_assessor_accepts_owned_evidence_id_without_model_recopied_text() -> None:
    from aiproblem_founder.general_solution_agent.llm import _validate_assessment_output

    value = {
        "candidate_assessments": [{
            "candidate_index": 0, "relevance": "exact",
            "method_type": "experimental", "evidence_type": "primary_study",
            "scope_coverage": "core_subproblem", "produced_solution_result": True,
            "validation_types": ["experiment"], "independent_validation": False,
            "is_framework_only": False, "is_phenomenon_only": False,
            "is_future_proposal": False,
            "support_evidence_ids": ["c0-e0"],
            "evidence_summary": "A direct result was validated.",
        }],
        "assessment": {
            "general_solution_level": 4, "scope_coverage": "core_subproblem",
            "dominant_solution_method": "experimental", "independent_validation": False,
            "key_paper_indices": [0], "solved_components": ["core"],
            "remaining_named_scope": ["deployment"], "reasoning": "Major progress.",
            "confidence": 0.8,
        },
    }
    candidates = [{
        "abstract": "The film achieved 4.1°C cooling in Al–Si–N.",
        "fulltext_excerpt": "", "evidence_status": "abstract_only",
    }]

    classifications, proposal = _validate_assessment_output(value, candidates)

    assert classifications[0]["candidate_index"] == 0
    assert proposal["general_solution_level"] == 4


def test_retrieval_covers_two_intents_with_five_each_cutoff_and_deduplicates() -> None:
    from aiproblem_founder.general_solution_agent.retrieval import retrieve_candidates

    class FakeOpenAlex:
        def __init__(self):
            self.calls = []

        def get_json(self, path, params):
            self.calls.append((path, dict(params)))
            return {"results": [{
                "id": "https://openalex.org/W1",
                "display_name": "One primary paper",
                "doi": "https://doi.org/10.1000/one",
                "publication_year": 2024,
                "cited_by_count": 7,
                "relevance_score": 0.9,
                "type": "article",
                "abstract_inverted_index": {"Direct": [0], "result": [1]},
                "primary_location": {
                    "landing_page_url": "https://example.org/one",
                    "pdf_url": None,
                    "source": {"display_name": "Domain Journal", "id": "https://openalex.org/S1"},
                },
                "best_oa_location": None,
                "locations": [],
            }]}

    queries = [
        {"intent": "exact_task_solution", "query": "exact query terms"},
        {"intent": "core_subproblem_solution", "query": "core query terms"},
    ]
    client = FakeOpenAlex()

    packet = retrieve_candidates(
        identity=_identity(), queries=queries, retrieval_cutoff="2026-09-04",
        openalex_client=client, fulltext_fetcher=lambda candidate: (
            "abstract_only", "", [{"status": "no_pdf_url"}]
        ),
    )

    assert packet.retrieval_success is True
    assert len(client.calls) == 2
    assert all(call[1]["per-page"] == "5" for call in client.calls)
    assert all(call[1]["filter"] == "to_publication_date:2026-09-04" for call in client.calls)
    assert all("AI" not in call[1]["filter"] for call in client.calls)
    assert len(packet.candidates) == 1
    assert "openalex_raw" not in packet.candidates[0]
    assert set(packet.candidates[0]["retrieval_intents"]) == {
        "exact_task_solution", "core_subproblem_solution",
    }
    assert {row["query_variant"] for row in packet.search_trace} == {"primary"}


def test_assessment_shortlist_keeps_top_five_per_intent_with_fixed_budget() -> None:
    from aiproblem_founder.general_solution_agent.llm import RETRIEVAL_INTENTS
    from aiproblem_founder.general_solution_agent.pipeline import _assessment_shortlist

    candidates = []
    for intent in RETRIEVAL_INTENTS:
        for rank in range(1, 9):
            candidates.append({
                "title": f"{intent}-{rank}",
                "retrieval_intents": [intent],
                "retrieval_ranks": {intent: rank},
            })

    selected = _assessment_shortlist(candidates)

    assert len(selected) == 10
    for intent in RETRIEVAL_INTENTS:
        assert [row["retrieval_ranks"][intent] for row in selected if intent in row["retrieval_intents"]] == list(range(1, 6))


def test_assessment_shortlist_preserves_rank_five_exact_candidate() -> None:
    from aiproblem_founder.general_solution_agent.pipeline import _assessment_shortlist

    candidates = []
    for intent in ("exact_task_solution", "core_subproblem_solution"):
        for rank in range(1, 11):
            candidates.append({
                "title": f"{intent}-{rank}",
                "doi": "10.1002/adma.202400102" if intent == "exact_task_solution" and rank == 5 else "",
                "retrieval_intents": [intent],
                "retrieval_ranks": {intent: rank},
                "retrieval_query_ranks": {f"{intent}:primary": rank},
            })

    selected = _assessment_shortlist(candidates)

    assert len(selected) == 10
    assert any(row["doi"] == "10.1002/adma.202400102" for row in selected)


def test_compact_exact_query_recalls_gradient_polymer_fixture() -> None:
    from aiproblem_founder.general_solution_agent.retrieval import retrieve_candidates

    class FakeOpenAlex:
        def get_json(self, _path, params):
            if params["search"] != "polymeric film insulation cooling":
                return {"results": []}
            return {"results": [{
                "id": "https://openalex.org/W4393776302",
                "display_name": "Thermal-Rectified Gradient Porous Polymeric Film for Solar-Thermal Regulatory Cooling",
                "doi": "https://doi.org/10.1002/adma.202400102",
                "publication_year": 2024,
                "cited_by_count": 50,
                "relevance_score": 0.99,
                "type": "article",
                "abstract_inverted_index": {"Gradient": [0], "film": [1], "cooling": [2]},
                "primary_location": {"landing_page_url": "https://doi.org/10.1002/adma.202400102"},
            }]}

    queries = [
        {
            "intent": "exact_task_solution",
            "query": "polymeric film insulation cooling",
        },
        {"intent": "core_subproblem_solution", "query": "directional heat transport polymer film"},
    ]
    packet = retrieve_candidates(
        identity=_identity(), queries=queries, retrieval_cutoff="2026-09-04",
        openalex_client=FakeOpenAlex(),
        fulltext_fetcher=lambda _candidate: ("abstract_only", "", []),
    )

    assert any(candidate["doi"] == "10.1002/adma.202400102" for candidate in packet.candidates)
    exact_traces = [row for row in packet.search_trace if row["intent"] == "exact_task_solution"]
    assert [row["query_variant"] for row in exact_traces] == ["primary"]


def test_managed_run_persists_raw_before_assessment(tmp_path) -> None:
    import json

    from aiproblem_founder.general_solution_agent.pipeline import RunOptions, run_general_solution
    from aiproblem_founder.general_solution_agent.retrieval import RetrievalPacket

    source = tmp_path / "input.jsonl"
    source.write_text(json.dumps(_identity()) + "\n", encoding="utf-8")
    output_root = tmp_path / "runs" / "general_solution"
    run_dir = output_root / "unit-run"

    class FakeLLM:
        requested_model = "test-model"

        def plan_queries(self, _identity, _cutoff):
            return ([
                {"intent": "exact_task_solution", "query": "exact"},
                {"intent": "core_subproblem_solution", "query": "core"},
            ], {"returned_model": "test-model"})

        def assess_candidates(self, _identity, candidates, _cutoff):
            raw_rows = [json.loads(line) for line in (
                run_dir / "raw_candidates.jsonl"
            ).read_text(encoding="utf-8").splitlines()]
            assert raw_rows[-1]["stage"] == "retrieved"
            screened = [dict(candidates[0], **{
                "relevance": "exact",
                "method_type": "experimental",
                "evidence_type": "primary_study",
                "scope_coverage": "core_subproblem",
                "produced_solution_result": True,
                "validation_types": ["experiment"],
                "independent_validation": False,
                "is_framework_only": False,
                "is_phenomenon_only": False,
                "is_future_proposal": False,
                "evidence_summary": "A direct validated result.",
            })]
            proposal = {
                "general_solution_level": 4,
                "scope_coverage": "core_subproblem",
                "dominant_solution_method": "experimental",
                "independent_validation": False,
                "key_paper_indices": [0],
                "solved_components": ["core"],
                "remaining_named_scope": ["deployment"],
                "reasoning": "Validated major progress.",
                "confidence": 0.9,
            }
            return screened, proposal, {"returned_model": "test-model"}

    def retrieve(identity, _queries, cutoff):
        return RetrievalPacket(
            identity=identity, retrieval_cutoff=cutoff,
            retrieved_at="2026-09-04T00:00:00Z", retrieval_backend="openalex",
            retrieval_success=True, search_trace=[{"status": "success"}],
            candidates=[{
                "title": "Direct paper", "doi": "10.1000/direct",
                "url": "https://doi.org/10.1000/direct", "year": 2024,
                "venue": "Journal", "cited_by_count": 1, "abstract": "Result",
                "fulltext_excerpt": "Full result", "evidence_status": "fulltext",
                "retrieval_intents": ["exact_task_solution"],
            }],
        )

    result = run_general_solution(
        RunOptions(
            input_path=source, run_id="unit-run", output_root=output_root,
            expected_count=1, retrieval_cutoff="2026-09-04", concurrency=1,
        ),
        llm=FakeLLM(), retrieve=retrieve,
    )

    assert result["status"] == "complete"
    assert (run_dir / "general_solution_assessments.jsonl").is_file()
    assert (run_dir / "general_solution_assessments.csv").is_file()
    assert json.loads((run_dir / "run_manifest.json").read_text())["status"] == "complete"


def test_managed_retrieval_failure_raises_and_marks_run_incomplete(tmp_path) -> None:
    import json

    from aiproblem_founder.general_solution_agent.pipeline import RunOptions, run_general_solution

    source = tmp_path / "input.jsonl"
    source.write_text(json.dumps(_identity()) + "\n", encoding="utf-8")
    output_root = tmp_path / "runs" / "general_solution"

    class FakeLLM:
        requested_model = "test-model"

        def plan_queries(self, _identity, _cutoff):
            return ([
                {"intent": "exact_task_solution", "query": "exact"},
                {"intent": "core_subproblem_solution", "query": "core"},
            ], {"returned_model": "test-model"})

    def failed_retrieval(_identity, _queries, _cutoff):
        raise ConnectionError("OpenAlex unavailable")

    with pytest.raises(ConnectionError, match="OpenAlex unavailable"):
        run_general_solution(
            RunOptions(
                input_path=source, run_id="failed-run", output_root=output_root,
                expected_count=1, retrieval_cutoff="2026-09-04",
            ),
            llm=FakeLLM(), retrieve=failed_retrieval,
        )

    run_dir = output_root / "failed-run"
    assert json.loads((run_dir / "run_manifest.json").read_text())["status"] == "incomplete"
    progress = json.loads((run_dir / "progress.json").read_text())
    assert progress["completed"] == 0
    assert progress["failed"] == 1
    assert (run_dir / "general_solution_assessments.jsonl").read_text() == ""


def test_continue_on_item_error_records_failure_and_finishes_other_items(tmp_path) -> None:
    import json

    from aiproblem_founder.general_solution_agent.pipeline import RunOptions, run_general_solution
    from aiproblem_founder.general_solution_agent.retrieval import RetrievalPacket

    source = tmp_path / "input.jsonl"
    identities = [dict(_identity(), item_id=item_id) for item_id in ("failed", "healthy")]
    source.write_text("".join(json.dumps(row) + "\n" for row in identities), encoding="utf-8")
    output_root = tmp_path / "runs"
    run_dir = output_root / "continue-run"
    calls = []

    class FakeLLM:
        requested_model = "test-model"

        def plan_queries(self, _identity, _cutoff):
            return ([
                {"intent": "exact_task_solution", "query": "exact"},
                {"intent": "core_subproblem_solution", "query": "core"},
            ], {"returned_model": "test-model"})

    def retrieve(identity, _queries, cutoff):
        calls.append(identity["item_id"])
        if identity["item_id"] == "failed":
            raise ConnectionError("fulltext unavailable after retries; no abstract")
        progress = json.loads((run_dir / "progress.json").read_text())
        manifest = json.loads((run_dir / "run_manifest.json").read_text())
        assert progress["failed_items"]["failed"]["error_type"] == "ConnectionError"
        assert progress["status"] == manifest["status"] == "incomplete"
        assert progress["execution_status"] == manifest["execution_status"] == "running"
        assert "finished_at" not in manifest["execution_history"][-1]
        return RetrievalPacket(
            identity=identity, retrieval_cutoff=cutoff,
            retrieved_at="2026-09-04T00:00:00Z", retrieval_backend="openalex",
            retrieval_success=True, search_trace=[{"status": "success"}], candidates=[],
        )

    result = run_general_solution(
        RunOptions(
            input_path=source, run_id="continue-run", output_root=output_root,
            expected_count=2, retrieval_cutoff="2026-09-04",
            continue_on_item_error=True,
        ),
        llm=FakeLLM(), retrieve=retrieve,
    )

    assert calls == ["failed", "healthy"]
    assert result["status"] == "incomplete"
    assert (result["completed"], result["failed"], result["total"]) == (1, 1, 2)
    rows = [json.loads(line) for line in (
        run_dir / "general_solution_assessments.jsonl"
    ).read_text().splitlines()]
    assert [(row["item_id"], row["general_solution_level"]) for row in rows] == [("healthy", 1)]
    progress = json.loads((run_dir / "progress.json").read_text())
    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    assert progress["status"] == manifest["status"] == "incomplete"
    assert progress["execution_status"] == manifest["execution_status"] == "finished"
    assert progress["pending_item_ids"] == ["failed"]
    execution = manifest["execution_history"][-1]
    assert execution["continue_on_item_error"] is True
    assert execution["status"] == "incomplete"
    assert execution["finished_at"]


def test_continue_resume_preserves_failures_and_only_retries_unfinished_items(tmp_path) -> None:
    import json

    from aiproblem_founder.general_solution_agent.pipeline import RunOptions, run_general_solution
    from aiproblem_founder.general_solution_agent.retrieval import RetrievalPacket

    source = tmp_path / "input.jsonl"
    identities = [dict(_identity(), item_id=item_id) for item_id in ("done", "failed", "later")]
    source.write_text("".join(json.dumps(row) + "\n" for row in identities), encoding="utf-8")
    output_root = tmp_path / "runs"
    run_dir = output_root / "resume-errors"
    calls = []
    attempt = 1
    previous_failure = None

    class FakeLLM:
        requested_model = "test-model"

        def plan_queries(self, _identity, _cutoff):
            return ([
                {"intent": "exact_task_solution", "query": "exact"},
                {"intent": "core_subproblem_solution", "query": "core"},
            ], {"returned_model": "test-model"})

    def retrieve(identity, _queries, cutoff):
        calls.append(identity["item_id"])
        if identity["item_id"] == "failed":
            if attempt > 1:
                progress = json.loads((run_dir / "progress.json").read_text())
                manifest = json.loads((run_dir / "run_manifest.json").read_text())
                assert progress["failed_items"]["failed"] == previous_failure
                assert progress["status"] == "incomplete"
                assert progress["execution_status"] == "running"
                assert manifest["execution_history"][-1]["unresolved_failures_at_start"] == {
                    "failed": previous_failure,
                }
            if attempt < 3:
                raise ConnectionError(f"fulltext unavailable, execution {attempt}")
        return RetrievalPacket(
            identity=identity, retrieval_cutoff=cutoff,
            retrieved_at="2026-09-04T00:00:00Z", retrieval_backend="openalex",
            retrieval_success=True, search_trace=[{"status": "success"}], candidates=[],
        )

    base = dict(
        input_path=source, run_id="resume-errors", output_root=output_root,
        expected_count=3, retrieval_cutoff="2026-09-04",
    )
    with pytest.raises(ConnectionError, match="execution 1"):
        run_general_solution(RunOptions(**base), llm=FakeLLM(), retrieve=retrieve)
    assessment_path = run_dir / "general_solution_assessments.jsonl"
    raw_path = run_dir / "raw_candidates.jsonl"
    assessment_prefix, raw_prefix = assessment_path.read_bytes(), raw_path.read_bytes()
    frozen_contract = json.loads((run_dir / "run_manifest.json").read_text())["contract"]

    for attempt in (2, 3):
        previous_failure = json.loads((run_dir / "progress.json").read_text())["failed_items"]["failed"]
        result = run_general_solution(
            RunOptions(**base, resume=True, continue_on_item_error=True),
            llm=FakeLLM(), retrieve=retrieve,
        )
        assert result["completed"] == attempt
        assert result["failed"] == (1 if attempt == 2 else 0)
        assert result["status"] == ("incomplete" if attempt == 2 else "complete")
        assert assessment_path.read_bytes().startswith(assessment_prefix)
        assert raw_path.read_bytes().startswith(raw_prefix)

    assert calls == ["done", "failed", "failed", "later", "failed"]
    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    assert manifest["contract"] == frozen_contract
    assert [entry["continue_on_item_error"] for entry in manifest["execution_history"]] == [False, True, True]
    assert manifest["execution_history"][1]["item_failures"][0]["item_id"] == "failed"
    assert manifest["execution_history"][1]["item_failures"][0]["error"] == "fulltext unavailable, execution 2"
    assert json.loads((run_dir / "progress.json").read_text())["failed_items"] == {}


@pytest.mark.parametrize("failure", [
    "wrong_model", "raw_write", "assessment_write", "llm_auth", "openalex_auth", "openalex_quota",
])
def test_continue_on_item_error_still_stops_for_run_errors(tmp_path, monkeypatch, failure) -> None:
    import json
    from pathlib import Path

    from aiproblem_founder.general_solution_agent.llm import GeneralSolutionLLM
    from aiproblem_founder.general_solution_agent.pipeline import RunOptions, run_general_solution
    from aiproblem_founder.general_solution_agent.retrieval import RetrievalPacket
    from aiproblem_founder.shared.settings import ApiSettings
    from aiproblem_founder.solved_agent.openalex_client import OpenAlexHttpError, OpenAlexQuotaExhausted

    source = tmp_path / "input.jsonl"
    identities = [dict(_identity(), item_id=item_id) for item_id in ("first", "unstarted")]
    source.write_text("".join(json.dumps(row) + "\n" for row in identities), encoding="utf-8")
    output_root = tmp_path / "runs"
    calls = []

    def transport(_url, _payload, _headers, _timeout):
        calls.append("planner")
        if failure == "llm_auth":
            class ApiAuthenticationError(RuntimeError):
                status_code = 401

            raise ApiAuthenticationError("LLM HTTP 401")
        return json.dumps({
            "model": "wrong-model" if failure == "wrong_model" else "test-model",
            "choices": [{"message": {"content": json.dumps({"queries": {
                "exact_task_solution": {"query_terms": ["exact", "task", "scientific", "result", "model"]},
                "core_subproblem_solution": {"query_terms": ["core", "task", "scientific", "result", "method"]},
            }})}}],
        }).encode()

    def retrieve(identity, _queries, cutoff):
        if failure == "openalex_auth":
            raise OpenAlexHttpError(status_code=401)
        if failure == "openalex_quota":
            raise OpenAlexQuotaExhausted(reset_seconds=3600)
        return RetrievalPacket(
            identity=identity, retrieval_cutoff=cutoff,
            retrieved_at="2026-09-04T00:00:00Z", retrieval_backend="openalex",
            retrieval_success=True, search_trace=[{"status": "success"}], candidates=[],
        )

    original_open = Path.open
    blocked_path = (
        "raw_candidates.jsonl" if failure == "raw_write" else "general_solution_assessments.jsonl"
    )

    def open_file(path, mode="r", *args, **kwargs):
        if failure.endswith("_write") and mode == "a" and path.name == blocked_path:
            raise OSError("disk full")
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_file)
    client = GeneralSolutionLLM(ApiSettings(
        openrouter_endpoint="https://example.test/v1/chat/completions",
        openrouter_api_key=CHAT_TEST_KEY, openrouter_model="test-model", retries=0,
    ), transport=transport)
    with pytest.raises(RuntimeError, match="exact model mismatch|disk full|401|quotas are exhausted"):
        run_general_solution(
            RunOptions(
                input_path=source, run_id="fatal-errors", output_root=output_root,
                retrieval_cutoff="2026-09-04", continue_on_item_error=True,
            ),
            llm=client, retrieve=retrieve,
        )
    assert calls == ["planner"]
    run_dir = output_root / "fatal-errors"
    progress = json.loads((run_dir / "progress.json").read_text())
    assert progress["status"] == "incomplete"
    assert progress["execution_status"] == "finished"
    assert (progress["completed"], progress["failed"]) == (0, 1)
    assert (run_dir / "general_solution_assessments.jsonl").read_text() == ""


@pytest.mark.parametrize("fatal", [False, True])
def test_continue_parallel_batch_records_all_inflight_failures(tmp_path, fatal) -> None:
    import json
    import threading

    from aiproblem_founder.general_solution_agent.pipeline import RunOptions, run_general_solution
    from aiproblem_founder.general_solution_agent.retrieval import RetrievalPacket
    from aiproblem_founder.solved_agent.openalex_client import OpenAlexQuotaExhausted

    identities = [dict(_identity(), item_id=item_id) for item_id in ("first", "second", "next-batch")]
    source = tmp_path / "input.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in identities), encoding="utf-8")
    calls = []
    inflight = threading.Barrier(2)

    class FakeLLM:
        requested_model = "test-model"

        def plan_queries(self, _identity, _cutoff):
            return [], {"returned_model": "test-model"}

    def retrieve(identity, _queries, cutoff):
        calls.append(identity["item_id"])
        if identity["item_id"] != "next-batch":
            inflight.wait(timeout=3)
        if identity["item_id"] == "first" and fatal:
            raise OpenAlexQuotaExhausted(reset_seconds=3600)
        if identity["item_id"] != "next-batch":
            raise ConnectionError("retrieval retries exhausted")
        return RetrievalPacket(
            identity=identity, retrieval_cutoff=cutoff,
            retrieved_at="2026-09-04T00:00:00Z", retrieval_backend="openalex",
            retrieval_success=True, search_trace=[{"status": "success"}], candidates=[],
        )

    opts = RunOptions(
        input_path=source, run_id="parallel-errors", output_root=tmp_path / "runs",
        retrieval_cutoff="2026-09-04", concurrency=2, continue_on_item_error=True,
    )
    if fatal:
        with pytest.raises(OpenAlexQuotaExhausted):
            run_general_solution(opts, llm=FakeLLM(), retrieve=retrieve)
    else:
        result = run_general_solution(opts, llm=FakeLLM(), retrieve=retrieve)
        assert (result["status"], result["completed"], result["failed"]) == ("incomplete", 1, 2)
    run_dir = tmp_path / "runs" / "parallel-errors"
    progress = json.loads((run_dir / "progress.json").read_text())
    assert set(progress["failed_items"]) == {"first", "second"}
    assert progress["execution_status"] == "finished"
    assert set(calls) == ({"first", "second"} if fatal else {"first", "second", "next-batch"})


def test_parallel_run_replenishes_before_slowest_item_finishes(tmp_path) -> None:
    import json
    import threading

    from aiproblem_founder.general_solution_agent.pipeline import RunOptions, run_general_solution
    from aiproblem_founder.general_solution_agent.retrieval import RetrievalPacket

    identities = [dict(_identity(), item_id=item_id) for item_id in (
        "slow", "fast-1", "fast-2", "fast-3", "next",
    )]
    source = tmp_path / "input.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in identities), encoding="utf-8")
    initial_workers = threading.Barrier(4)
    next_started = threading.Event()

    class FakeLLM:
        requested_model = "test-model"

        def plan_queries(self, _identity, _cutoff):
            return [], {"returned_model": "test-model"}

    def retrieve(identity, _queries, cutoff):
        if identity["item_id"] == "next":
            next_started.set()
        else:
            initial_workers.wait(timeout=3)
        if identity["item_id"] == "slow":
            assert next_started.wait(timeout=2), "idle workers waited for the slow item"
        return RetrievalPacket(
            identity=identity, retrieval_cutoff=cutoff,
            retrieved_at="2026-09-04T00:00:00Z", retrieval_backend="openalex",
            retrieval_success=True, search_trace=[{"status": "success"}], candidates=[],
        )

    result = run_general_solution(
        RunOptions(
            input_path=source, run_id="rolling-workers", output_root=tmp_path / "runs",
            retrieval_cutoff="2026-09-04", concurrency=4,
        ),
        llm=FakeLLM(), retrieve=retrieve,
    )
    assert (result["status"], result["completed"], result["failed"]) == ("complete", 5, 0)


def test_continue_rechecks_configuration_before_starting_next_batch(tmp_path, monkeypatch) -> None:
    import json
    import socket
    from contextlib import nullcontext

    from aiproblem_founder.general_solution_agent.pipeline import RunOptions, run_general_solution
    from aiproblem_founder.general_solution_agent.retrieval import RetrievalPacket
    from aiproblem_founder.shared.settings import ApiSettings

    source = tmp_path / "input.jsonl"
    source.write_text("".join(
        json.dumps(dict(_identity(), item_id=item_id)) + "\n" for item_id in ("done", "pending")
    ), encoding="utf-8")
    probes = []
    calls = []

    def check_configuration(settings):
        probes.append(settings.openrouter_endpoint)
        if len(probes) > 1:
            raise RuntimeError("model configuration became unavailable")

    monkeypatch.setattr("aiproblem_founder.general_solution_agent.pipeline._preflight", check_configuration)

    class FakeLLM:
        requested_model = "test-model"
        settings = ApiSettings(
            openrouter_api_key=CHAT_TEST_KEY, openrouter_model="test-model",
            openrouter_endpoint="https://example.test/v1/chat/completions",
        )

        def plan_queries(self, identity, _cutoff):
            calls.append(identity["item_id"])
            return [], {"returned_model": "test-model"}

    def retrieve(identity, _queries, cutoff):
        return RetrievalPacket(
            identity=identity, retrieval_cutoff=cutoff,
            retrieved_at="2026-09-04T00:00:00Z", retrieval_backend="openalex",
            retrieval_success=True, search_trace=[{"status": "success"}], candidates=[],
        )

    with pytest.raises(RuntimeError, match="model configuration became unavailable"):
        run_general_solution(
            RunOptions(
                input_path=source, run_id="relay-down", output_root=tmp_path / "runs",
                retrieval_cutoff="2026-09-04", continue_on_item_error=True,
            ),
            llm=FakeLLM(), retrieve=retrieve,
        )
    assert calls == ["done"]
    run_dir = tmp_path / "runs" / "relay-down"
    progress = json.loads((run_dir / "progress.json").read_text())
    assert (progress["status"], progress["completed"], progress["pending"]) == ("incomplete", 1, 1)
    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    assert "model configuration became unavailable" in manifest["execution_history"][-1]["run_error"]["error"]


@pytest.mark.parametrize("status,exit_code", [("complete", 0), ("incomplete", 1)])
def test_continue_cli_passes_explicit_policy_and_exits_nonzero_when_incomplete(
    monkeypatch, capsys, status, exit_code,
) -> None:
    import json

    from aiproblem_founder.general_solution_agent import cli

    def run(opts):
        assert opts.continue_on_item_error is True
        assert opts.resume is True
        return {"status": status, "completed": 1, "failed": int(status == "incomplete")}

    monkeypatch.setattr(cli, "run_general_solution", run)
    args = [
        "run", "--input", "input.jsonl", "--run-id", "cli-test", "--resume",
        "--continue-on-item-error", "--format", "json",
    ]
    if exit_code:
        with pytest.raises(SystemExit) as caught:
            cli.main(args)
        assert caught.value.code == exit_code
    else:
        cli.main(args)
    assert json.loads(capsys.readouterr().out)["status"] == status


def test_resume_reuses_only_same_run_raw_packet_and_allows_concurrency_change(
    tmp_path, monkeypatch,
) -> None:
    import json

    from aiproblem_founder.general_solution_agent import pipeline
    from aiproblem_founder.general_solution_agent.pipeline import RunOptions, run_general_solution
    from aiproblem_founder.general_solution_agent.retrieval import RetrievalPacket

    source = tmp_path / "input.jsonl"
    source.write_text(json.dumps(_identity()) + "\n", encoding="utf-8")
    output_root = tmp_path / "runs" / "general_solution"
    calls = {"retrieve": 0}

    class FakeLLM:
        requested_model = "test-model"

        def __init__(self, fail_assessment):
            self.fail_assessment = fail_assessment

        def plan_queries(self, _identity, _cutoff):
            return ([
                {"intent": "exact_task_solution", "query": "exact"},
                {"intent": "core_subproblem_solution", "query": "core"},
            ], {"returned_model": "test-model"})

        def assess_candidates(self, _identity, candidates, _cutoff):
            if self.fail_assessment:
                raise RuntimeError("structured assessment failed")
            screened = [dict(candidates[0], **{
                "relevance": "exact", "method_type": "theoretical",
                "evidence_type": "primary_study", "scope_coverage": "core_subproblem",
                "produced_solution_result": True, "validation_types": ["proof"],
                "independent_validation": False, "is_framework_only": False,
                "is_phenomenon_only": False, "is_future_proposal": False,
                "evidence_summary": "A proved core result.",
            })]
            return screened, {
                "general_solution_level": 4, "scope_coverage": "core_subproblem",
                "dominant_solution_method": "theoretical", "independent_validation": False,
                "key_paper_indices": [0], "solved_components": ["core theorem"],
                "remaining_named_scope": ["broader assumptions"],
                "reasoning": "A major proved core result.", "confidence": 0.9,
            }, {"returned_model": "test-model"}

    def retrieve(identity, queries, cutoff):
        calls["retrieve"] += 1
        return RetrievalPacket(
            identity=identity, retrieval_cutoff=cutoff,
            retrieved_at="2026-09-04T00:00:00Z", retrieval_backend="openalex",
            retrieval_success=True, search_trace=[{"status": "success"}],
            candidates=[{
                "title": "Theory", "doi": "10.1000/theory", "url": "https://example.org",
                "year": 2024, "venue": "Journal", "cited_by_count": 1,
                "abstract": "Proof", "fulltext_excerpt": "Proof details",
                "evidence_status": "fulltext", "retrieval_intents": ["exact_task_solution"],
            }],
        )

    base = dict(
        input_path=source, run_id="resume-run", output_root=output_root,
        expected_count=1, retrieval_cutoff="2026-09-04",
    )
    with pytest.raises(RuntimeError, match="structured assessment failed"):
        run_general_solution(
            RunOptions(**base, concurrency=1), llm=FakeLLM(True), retrieve=retrieve,
        )
    result = run_general_solution(
        RunOptions(**base, concurrency=4, resume=True), llm=FakeLLM(False), retrieve=retrieve,
    )

    assert result["status"] == "complete"
    assert calls["retrieve"] == 1
    manifest = json.loads((output_root / "resume-run" / "run_manifest.json").read_text())
    assert [entry["concurrency"] for entry in manifest["execution_history"]] == [1, 4]
    assert manifest["contract"]["allow_abstract_on_fulltext_failure"] is False

    run_dir = output_root / "resume-run"
    before = {path.name: path.read_bytes() for path in run_dir.iterdir() if path.is_file()}
    for version_field in ("PROMPT_VERSION", "QUERY_ANCHOR_POLICY", "RUBRIC_VERSION"):
        with monkeypatch.context() as patch:
            patch.setattr(pipeline, version_field, "changed-rule-version")
            with pytest.raises(ValueError, match="resume contract mismatch"):
                run_general_solution(
                    RunOptions(**base, concurrency=1, resume=True),
                    llm=FakeLLM(False), retrieve=retrieve,
                )
        assert {
            path.name: path.read_bytes() for path in run_dir.iterdir() if path.is_file()
        } == before

    with pytest.raises(ValueError, match="resume contract mismatch"):
        run_general_solution(
            RunOptions(
                **base,
                concurrency=1,
                resume=True,
                allow_abstract_on_fulltext_failure=True,
            ),
            llm=FakeLLM(False),
            retrieve=retrieve,
        )


def test_explicit_endpoint_resume_preserves_contract_and_successes(tmp_path) -> None:
    import json
    from dataclasses import replace

    from aiproblem_founder.general_solution_agent.pipeline import RunOptions, run_general_solution
    from aiproblem_founder.general_solution_agent.retrieval import RetrievalPacket
    from aiproblem_founder.shared.settings import ApiSettings

    source = tmp_path / "input.jsonl"
    source.write_text("".join(json.dumps(dict(_identity(), item_id=item_id)) + "\n"
                              for item_id in ("done", "pending")))
    calls = []

    class FakeLLM:
        def __init__(self, settings, fail=False):
            self.settings = settings
            self.requested_model = settings.openrouter_model
            self.fail = fail

        def plan_queries(self, identity, _cutoff):
            calls.append(identity["item_id"])
            if self.fail and identity["item_id"] == "pending":
                raise RuntimeError("temporary item failure")
            return [], {"returned_model": self.requested_model}

    def retrieve(identity, _queries, cutoff):
        return RetrievalPacket(
            identity, cutoff, "2026-09-04T00:00:00Z", "openalex", True,
            [{"status": "success"}], [],
        )

    settings = ApiSettings(openrouter_model="R01", openrouter_api_key=CHAT_TEST_KEY,
                           openrouter_endpoint="https://old.example/v1/chat/completions")
    opts = RunOptions(input_path=source, run_id="endpoint-resume", output_root=tmp_path,
                      retrieval_cutoff="2026-09-04", continue_on_item_error=True)
    result = run_general_solution(opts, llm=FakeLLM(settings, fail=True), retrieve=retrieve)
    assert result["status"] == "incomplete"
    run_dir = tmp_path / opts.run_id
    original_manifest = json.loads((run_dir / "run_manifest.json").read_text())
    original_assessments = (run_dir / "general_solution_assessments.jsonl").read_bytes()
    before = {path.name: path.read_bytes() for path in run_dir.iterdir() if path.is_file()}
    changed = replace(settings, openrouter_endpoint="https://new.example/v1/chat/completions")
    with pytest.raises(ValueError, match="resume contract mismatch"):
        run_general_solution(replace(opts, resume=True), llm=FakeLLM(changed), retrieve=retrieve)
    assert {path.name: path.read_bytes() for path in run_dir.iterdir() if path.is_file()} == before

    authorized = replace(opts, resume=True, allow_llm_endpoint_change=True, concurrency=4)
    for extra_change in ({"openrouter_model": "other-model"}, {"llm_timeout_seconds": 999}):
        with pytest.raises(ValueError, match="resume contract mismatch"):
            run_general_solution(authorized, llm=FakeLLM(replace(changed, **extra_change)),
                                 retrieve=retrieve)
        assert {path.name: path.read_bytes() for path in run_dir.iterdir() if path.is_file()} == before

    result = run_general_solution(authorized, llm=FakeLLM(changed), retrieve=retrieve)
    assert result["status"] == "complete"
    assert calls == ["done", "pending", "pending"]
    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    assert manifest["contract"] == original_manifest["contract"]
    assert manifest["execution_history"][:-1] == original_manifest["execution_history"]
    assert manifest["execution_history"][-1]["llm_endpoint"] == changed.openrouter_endpoint
    assert manifest["execution_history"][-1]["llm_endpoint_change_authorized"] is True
    assert (run_dir / "general_solution_assessments.jsonl").read_bytes().startswith(original_assessments)
    rows = (run_dir / "general_solution_assessments.jsonl").read_text().splitlines()
    assert [json.loads(line)["item_id"] for line in rows] == ["done", "pending"]


def test_endpoint_change_option_requires_resume_and_is_exposed_in_cli(tmp_path) -> None:
    from aiproblem_founder.general_solution_agent.cli import _parser
    from aiproblem_founder.general_solution_agent.pipeline import RunOptions, run_general_solution

    args = _parser().parse_args([
        "run", "--input", "input.jsonl", "--run-id", "unit", "--resume",
        "--allow-llm-endpoint-change",
    ])
    assert args.resume and args.allow_llm_endpoint_change
    with pytest.raises(ValueError, match="requires --resume"):
        run_general_solution(RunOptions(input_path=tmp_path / "unused.jsonl", run_id="unit",
                                       allow_llm_endpoint_change=True))


def test_read_only_audit_reports_all_review_flags_without_overwriting_levels(tmp_path) -> None:
    import json

    from aiproblem_founder.general_solution_agent.audit import AuditOptions, run_audit

    def write_jsonl(path, rows):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    general_dir = tmp_path / "general"
    general_dir.mkdir()
    general_path = general_dir / "general_solution_assessments.jsonl"
    raw_path = general_dir / "raw_candidates.jsonl"
    agent3_path = tmp_path / "agent3.jsonl"
    solved_path = tmp_path / "solved.jsonl"
    write_jsonl(general_path, [
        {"item_id": "p1", "general_solution_level": 1, "scope_coverage": "none"},
        {"item_id": "p2", "general_solution_level": 4, "scope_coverage": "narrow_ingredient"},
        {"item_id": "p3", "general_solution_level": 5, "scope_coverage": "full_named_scope"},
    ])
    write_jsonl(raw_path, [{
        "item_id": "p1", "stage": "screened", "candidates": [{
            "relevance": "exact", "evidence_type": "primary_study",
        }],
    }])
    write_jsonl(agent3_path, [
        {"item_id": "p1", "overall_class": "D"},
        {"item_id": "p2", "overall_class": "C"},
        {"item_id": "p3", "overall_class": "B"},
    ])
    write_jsonl(solved_path, [
        {"item_id": "p1", "solved_level": 2},
        {"item_id": "p2", "solved_level": 1},
        {"item_id": "p3", "solved_level": 4},
    ])
    before = {path: path.read_bytes() for path in (general_path, raw_path, agent3_path, solved_path)}

    result = run_audit(AuditOptions(
        general_run=general_dir, agent3=agent3_path, ai_solved=solved_path,
        output_dir=tmp_path / "audit",
    ))

    assert result["flag_counts"] == {
        "general_below_ai_solved": 1,
        "agent3_ab_general_high": 1,
        "agent3_cd_general_high": 1,
        "general_high_scope_too_narrow": 1,
        "level1_with_retained_exact_core_primary": 1,
    }
    for path, content in before.items():
        assert path.read_bytes() == content
    general_rows = [json.loads(line) for line in general_path.read_text().splitlines()]
    assert [row["general_solution_level"] for row in general_rows] == [1, 4, 5]


def test_framework_only_candidate_cannot_support_major_progress() -> None:
    from aiproblem_founder.general_solution_agent.assessor import assess_from_evidence

    candidate = {
        "title": "A proposed framework", "doi": "10.1000/framework",
        "url": "https://example.org/framework", "method_type": "hybrid",
        "relevance": "exact", "evidence_type": "primary_study",
        "scope_coverage": "core_subproblem", "produced_solution_result": True,
        "validation_types": ["conceptual_example"], "independent_validation": False,
        "evidence_status": "fulltext", "is_framework_only": True,
        "is_phenomenon_only": False, "is_future_proposal": False,
        "evidence_summary": "The paper proposes a framework without a real solved result.",
    }
    proposal = {
        "general_solution_level": 4, "scope_coverage": "core_subproblem",
        "dominant_solution_method": "hybrid", "independent_validation": False,
        "key_paper_indices": [0], "solved_components": [],
        "remaining_named_scope": ["actual solution and validation"],
        "reasoning": "A framework was proposed.", "confidence": 0.8,
    }

    assessment = assess_from_evidence(
        identity=_identity(), candidates=[candidate], proposal=proposal,
        retrieval_success=True, retrieval_cutoff="2026-09-04",
        retrieved_at="2026-09-04T00:00:00Z",
    )

    assert assessment.general_solution_level <= 2


def test_query_schema_failure_is_retried_then_succeeds() -> None:
    import json

    from aiproblem_founder.general_solution_agent.llm import GeneralSolutionLLM
    from aiproblem_founder.shared.settings import ApiSettings

    calls = 0

    def transport(_url, _payload, _headers, _timeout):
        nonlocal calls
        calls += 1
        queries = {
            "exact_task_solution": {
                "query_terms": ["exact", "task", "terms", "result", "model"]
            },
            "core_subproblem_solution": {
                "query_terms": ["core", "task", "terms", "result", "method"]
            },
        }
        if calls == 1:
            queries.pop("core_subproblem_solution")
        return json.dumps({
            "model": "R01",
            "choices": [{"message": {"content": json.dumps({"queries": queries})}}],
        }).encode()

    client = GeneralSolutionLLM(ApiSettings(
        openrouter_endpoint="http://127.0.0.1:1/v1/chat/completions",
        openrouter_api_key=CHAT_TEST_KEY, openrouter_model="R01", retries=1,
    ), transport=transport, sleep=lambda _seconds: None)

    queries, metadata = client.plan_queries(_identity(), "2026-09-04")

    assert len(queries) == 2
    assert metadata["attempts"] == 2
    assert calls == 2


def test_requests_read_timeout_is_retried_then_succeeds() -> None:
    import json
    import requests

    from aiproblem_founder.general_solution_agent.llm import GeneralSolutionLLM
    from aiproblem_founder.shared.settings import ApiSettings

    calls = 0

    def transport(_url, _payload, _headers, _timeout):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise requests.exceptions.ReadTimeout("transient relay timeout")
        queries = {
            "exact_task_solution": {
                "query_terms": ["exact", "task", "terms", "result", "model"]
            },
            "core_subproblem_solution": {
                "query_terms": ["core", "task", "terms", "result", "method"]
            },
        }
        return json.dumps({
            "model": "R01",
            "choices": [{"message": {"content": json.dumps({"queries": queries})}}],
        }).encode()

    client = GeneralSolutionLLM(ApiSettings(
        openrouter_endpoint="http://127.0.0.1:1/v1/chat/completions",
        openrouter_api_key=CHAT_TEST_KEY, openrouter_model="R01", retries=1,
    ), transport=transport, sleep=lambda _seconds: None)

    queries, metadata = client.plan_queries(_identity(), "2026-09-04")

    assert len(queries) == 2
    assert metadata["attempts"] == 2
    assert calls == 2


def test_llm_transient_retries_use_solved_backoff_and_keep_request_timeout() -> None:
    import json

    from aiproblem_founder.general_solution_agent.llm import GeneralSolutionLLM
    from aiproblem_founder.shared.settings import ApiSettings

    class RelayError(RuntimeError):
        status_code = 502

    timeouts = []
    waits = []

    def transport(_url, _payload, _headers, timeout):
        timeouts.append(timeout)
        if len(timeouts) <= 3:
            raise RelayError("HTTP 502 from model relay")
        return json.dumps({
            "model": "R01",
            "choices": [{"message": {"content": json.dumps({"queries": {
                "exact_task_solution": {"query_terms": ["exact", "task", "terms", "result", "model"]},
                "core_subproblem_solution": {"query_terms": ["core", "task", "terms", "result", "method"]},
            }})}}],
        }).encode()

    client = GeneralSolutionLLM(ApiSettings(
        openrouter_api_key=CHAT_TEST_KEY, openrouter_model="R01",
        retries=3, llm_timeout_seconds=240,
    ), transport=transport, sleep=waits.append)

    queries, metadata = client.plan_queries(_identity(), "2026-09-04")

    assert waits == [10.0, 20.0, 40.0]
    assert timeouts == [240] * 4
    assert metadata["attempts"] == 4
    assert len(queries) == 2


@pytest.mark.parametrize("stage", ["planner", "assessor"])
@pytest.mark.parametrize("failure", [502, 404, "timeout"])
def test_llm_service_failure_stops_batch_after_bounded_retries(tmp_path, stage, failure) -> None:
    import json

    from aiproblem_founder.general_solution_agent.llm import GeneralSolutionLLM
    from aiproblem_founder.general_solution_agent.pipeline import RunOptions, run_general_solution
    from aiproblem_founder.general_solution_agent.retrieval import RetrievalPacket
    from aiproblem_founder.shared.settings import ApiSettings

    class RelayError(RuntimeError):
        status_code = failure

    original_error = (
        TimeoutError("model service timed out") if failure == "timeout"
        else RelayError(f"HTTP {failure} from model relay")
    )
    calls = []
    waits = []
    source = tmp_path / "input.jsonl"
    source.write_text("".join(
        json.dumps(dict(_identity(), item_id=item_id)) + "\n" for item_id in ("first", "unstarted")
    ), encoding="utf-8")

    def transport(_url, payload, _headers, _timeout):
        call_stage = (
            "planner" if payload["response_format"]["json_schema"]["name"].endswith("query_plan")
            else "assessor"
        )
        calls.append(call_stage)
        if call_stage == stage:
            raise original_error
        return json.dumps({
            "model": "test-model",
            "choices": [{"message": {"content": json.dumps({"queries": {
                "exact_task_solution": {"query_terms": ["exact", "task", "terms", "result", "model"]},
                "core_subproblem_solution": {"query_terms": ["core", "task", "terms", "result", "method"]},
            }})}}],
        }).encode()

    def retrieve(identity, _queries, cutoff):
        return RetrievalPacket(
            identity=identity, retrieval_cutoff=cutoff,
            retrieved_at="2026-09-04T00:00:00Z", retrieval_backend="openalex",
            retrieval_success=True, search_trace=[{"status": "success"}],
            candidates=[{
                "title": "Direct paper", "doi": "10.1000/direct",
                "url": "https://doi.org/10.1000/direct", "year": 2024,
                "abstract": "A direct result", "evidence_status": "abstract_only",
            }],
        )

    client = GeneralSolutionLLM(ApiSettings(
        openrouter_endpoint="https://example.test/v1/chat/completions",
        openrouter_api_key=CHAT_TEST_KEY, openrouter_model="test-model", retries=3,
    ), transport=transport, sleep=waits.append)
    with pytest.raises(RuntimeError, match="LLM request failed") as caught:
        run_general_solution(
            RunOptions(
                input_path=source, run_id="service-errors", output_root=tmp_path / "runs",
                retrieval_cutoff="2026-09-04", continue_on_item_error=True,
            ),
            llm=client, retrieve=retrieve,
        )

    assert caught.value.__cause__ is original_error
    expected_attempts = 1 if failure == 404 else 4
    assert calls == (["planner"] if stage == "assessor" else []) + [stage] * expected_attempts
    assert waits == ([] if failure == 404 else [10.0, 20.0, 40.0])
    run_dir = tmp_path / "runs" / "service-errors"
    progress = json.loads((run_dir / "progress.json").read_text())
    assert (progress["status"], progress["execution_status"]) == ("incomplete", "finished")
    assert (progress["completed"], progress["failed"]) == (0, 1)
    assert set(progress["failed_items"]) == {"first"}
    assert (run_dir / "general_solution_assessments.jsonl").read_text() == ""
    raw = [json.loads(line) for line in (run_dir / "raw_candidates.jsonl").read_text().splitlines()]
    assert [row["stage"] for row in raw] == (["retrieved"] if stage == "assessor" else [])
    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    execution = manifest["execution_history"][-1]
    assert execution["run_error"]["error_type"] == "LLMServiceError"
    assert execution["llm_retry_backoffs_seconds"] == [10.0, 20.0, 40.0]
    assert execution["llm_service_error_policy"] == "stop_run"
