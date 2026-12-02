from __future__ import annotations

import secrets

import json
import re
import urllib.parse
import pytest

from aiproblem_founder.shared import http_utils
from aiproblem_founder.shared.http_utils import http_get_response, redact_url_secrets
from aiproblem_founder.shared.net_guard import NetworkUnavailableError
from aiproblem_founder.shared.settings import ApiSettings
from aiproblem_founder.shared.models import SolvedAssessment
from aiproblem_founder.solved_agent.campaign import (
    build_cost_quality_report,
    evaluate_canary_gate,
    evaluate_pilot_gate,
    finalize_stopped_ground_truth,
    prepare_agent3_success_input,
    prepare_pilot_inputs,
    repair_duplicate_checkpoint,
)
from aiproblem_founder.solved_agent.assessor import assess_problem
from aiproblem_founder.solved_agent import assessor, deep_searcher, pipeline, searcher
from aiproblem_founder.solved_agent._llm_retry import (
    LLMOutputSchemaError,
    call_with_retry,
)
from aiproblem_founder.solved_agent import openalex_client as openalex_client_module
from aiproblem_founder.solved_agent.openalex_client import (
    OpenAlexClient,
    OpenAlexHttpError,
    OpenAlexQuotaExhausted,
    OpenAlexResponse,
    OpenAlexTransportError,
)
from aiproblem_founder.solved_agent.runtime_audit import item_audit
from aiproblem_founder.solved_agent.searcher import search_top_venue_ai_papers
from aiproblem_founder.solved_agent.searcher import VenueHit
from aiproblem_founder.solved_agent.pipeline import run_pipeline


OPENALEX_TEST_KEY_2 = secrets.token_hex(16)
CHAT_TEST_KEY = secrets.token_hex(16)
OPENALEX_TEST_KEY_3 = secrets.token_hex(16)
OPENALEX_TEST_KEY_4 = secrets.token_hex(16)
OPENALEX_TEST_KEY_5 = secrets.token_hex(16)
OPENALEX_TEST_KEY_6 = secrets.token_hex(16)
OPENALEX_TEST_KEY_7 = secrets.token_hex(16)
OPENALEX_ALTERNATE_TEST_KEY = secrets.token_hex(16)
OPENALEX_SINGLE_TEST_KEY = secrets.token_hex(16)


def test_openalex_uses_key2_then_switches_to_key3_after_daily_quota_exhaustion() -> None:
    seen_urls: list[str] = []

    def transport(url: str, timeout: float) -> OpenAlexResponse:
        seen_urls.append(url)
        if ('api_key=' + OPENALEX_TEST_KEY_2) in url:
            raise OpenAlexHttpError(
                status_code=429,
                body=b'{"error":"daily budget exhausted"}',
                headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "3600"},
            )
        return OpenAlexResponse(
            body=json.dumps({"results": [{"id": "W1"}], "meta": {"cost_usd": 0.001}}).encode(),
            headers={"X-RateLimit-Remaining": "0.95"},
        )

    client = OpenAlexClient(
        ApiSettings(openalex_api_key2=OPENALEX_TEST_KEY_2, openalex_api_key3=OPENALEX_TEST_KEY_3),
        transport=transport,
    )

    payload = client.get_json("/works", {"search": "protein folding"})

    assert payload["results"][0]["id"] == "W1"
    assert ('api_key=' + OPENALEX_TEST_KEY_2) in seen_urls[0]
    assert ('api_key=' + OPENALEX_TEST_KEY_3) in seen_urls[1]
    assert client.audit_snapshot()["key_switches"] == 1
    assert client.audit_snapshot()["active_key"] == "key3"


def test_openalex_failover_can_reach_key7_in_order() -> None:
    seen_keys: list[str] = []

    def transport(url: str, timeout: float) -> OpenAlexResponse:
        key = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)["api_key"][0]
        seen_keys.append(key)
        if key != OPENALEX_TEST_KEY_7:
            raise OpenAlexHttpError(
                status_code=429,
                body=b'{"error":"daily budget exhausted"}',
                headers={"X-RateLimit-Remaining": "0"},
            )
        return OpenAlexResponse(
            body=b'{"results": [], "meta": {"cost_usd": 0.001}}',
            headers={"X-RateLimit-Remaining": "9990"},
        )

    client = OpenAlexClient(
        ApiSettings(
            openalex_api_key2=OPENALEX_TEST_KEY_2,
            openalex_api_key3=OPENALEX_TEST_KEY_3,
            openalex_api_key4=OPENALEX_TEST_KEY_4,
            openalex_api_key5=OPENALEX_TEST_KEY_5,
            openalex_api_key6=OPENALEX_TEST_KEY_6,
            openalex_api_key7=OPENALEX_TEST_KEY_7,
        ),
        transport=transport,
    )

    assert client.get_json("/works", {"search": "weather"})["results"] == []
    assert seen_keys == [
        OPENALEX_TEST_KEY_2, OPENALEX_TEST_KEY_3, OPENALEX_TEST_KEY_4, OPENALEX_TEST_KEY_5, OPENALEX_TEST_KEY_6, OPENALEX_TEST_KEY_7,
    ]
    assert client.audit_snapshot()["key_switches"] == 5
    assert client.audit_snapshot()["active_key"] == "key7"


def test_openalex_transient_429_retries_same_key_without_switching() -> None:
    seen_urls: list[str] = []

    def transport(url: str, timeout: float) -> OpenAlexResponse:
        seen_urls.append(url)
        if len(seen_urls) == 1:
            raise OpenAlexHttpError(
                status_code=429,
                body=b'{"error":"too many requests"}',
                headers={
                    "X-RateLimit-Remaining": "75",
                    "X-RateLimit-Credits-Used": "10",
                    "Retry-After": "0",
                },
            )
        return OpenAlexResponse(body=b'{"results": [], "meta": {"cost_usd": 0.001}}', headers={})

    client = OpenAlexClient(
        ApiSettings(
            openalex_api_key2=OPENALEX_TEST_KEY_2,
            openalex_api_key3=OPENALEX_TEST_KEY_3,
            retries=1,
        ),
        transport=transport,
        sleep=lambda _: None,
    )

    assert client.get_json("/works", {"search": "weather"})["results"] == []
    assert all(('api_key=' + OPENALEX_TEST_KEY_2) in url for url in seen_urls)
    assert client.audit_snapshot()["key_switches"] == 0
    assert client.audit_snapshot()["active_key"] == "key2"


def test_openalex_switches_when_remaining_credits_cannot_fund_search() -> None:
    seen_urls: list[str] = []

    def transport(url: str, timeout: float) -> OpenAlexResponse:
        seen_urls.append(url)
        if ('api_key=' + OPENALEX_TEST_KEY_2) in url:
            raise OpenAlexHttpError(
                status_code=429,
                body=b'{"error":"rate limit exceeded"}',
                headers={
                    "X-RateLimit-Remaining": "1",
                    "X-RateLimit-Credits-Used": "10",
                    "X-RateLimit-Reset": "3600",
                },
            )
        return OpenAlexResponse(
            body=b'{"results": [], "meta": {"cost_usd": 0.001}}',
            headers={"X-RateLimit-Remaining": "9990"},
        )

    client = OpenAlexClient(
        ApiSettings(openalex_api_key2=OPENALEX_TEST_KEY_2, openalex_api_key3=OPENALEX_TEST_KEY_3),
        transport=transport,
    )

    assert client.get_json("/works", {"search": "weather"})["results"] == []
    assert ('api_key=' + OPENALEX_TEST_KEY_3) in seen_urls[-1]
    assert client.audit_snapshot()["key_switches"] == 1


def test_openalex_caps_transient_retry_after_at_sixty_seconds() -> None:
    attempts = 0
    sleeps: list[float] = []

    def transport(url: str, timeout: float) -> OpenAlexResponse:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OpenAlexHttpError(
                status_code=429,
                body=b'{"error":"too many requests"}',
                headers={
                    "X-RateLimit-Remaining": "100",
                    "X-RateLimit-Credits-Used": "10",
                    "Retry-After": "9999",
                },
            )
        return OpenAlexResponse(body=b'{"results": [], "meta": {}}', headers={})

    client = OpenAlexClient(
        ApiSettings(openalex_api_key2=OPENALEX_TEST_KEY_2, retries=1),
        transport=transport,
        sleep=sleeps.append,
    )

    assert client.get_json("/works", {"search": "weather"})["results"] == []
    assert sleeps == [60.0]


def test_openalex_stops_when_key2_and_key3_daily_quotas_are_exhausted() -> None:
    def transport(url: str, timeout: float) -> OpenAlexResponse:
        raise OpenAlexHttpError(
            status_code=429,
            body=b'{"error":"daily budget exhausted"}',
            headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1800"},
        )

    client = OpenAlexClient(
        ApiSettings(openalex_api_key2=OPENALEX_TEST_KEY_2, openalex_api_key3=OPENALEX_TEST_KEY_3),
        transport=transport,
    )

    with pytest.raises(OpenAlexQuotaExhausted) as caught:
        client.get_json("/works", {"search": "materials"})

    assert caught.value.reset_seconds == 1800
    assert client.audit_snapshot()["active_key"] == "key3"
    assert client.audit_snapshot()["quota_exhausted"] is True


def test_url_redaction_hides_openalex_keys_but_preserves_audit_context() -> None:
    redacted = redact_url_secrets(
        f"https://api.openalex.org/works?search=protein+folding&api_key={OPENALEX_TEST_KEY_2}&per-page=30"
    )

    assert OPENALEX_TEST_KEY_2 not in redacted
    assert "api_key=%3Credacted%3E" in redacted
    assert "search=protein+folding" in redacted
    assert "per-page=30" in redacted


def test_agent3_success_checkpoint_becomes_frozen_solved_input(tmp_path) -> None:
    source = tmp_path / "assessments.jsonl"
    rows = [
        {
            "item_id": "a3_one",
            "run_id": "readiness-l1-full-v1",
            "input_content_sha256": "content-one",
            "source_run_id": "readiness-l1-full-v1",
            "dossier": {
                "problem_name": "Problem one",
                "domain": "Domain A",
                "topic_id": "T1",
            },
            "judge": {"overall_class": "A", "confidence": 0.8, "ai_advance_mode": "acceleration"},
        },
        {
            "item_id": "a3_two",
            "run_id": "readiness-l1-full-v1",
            "input_content_sha256": "content-two",
            "source_run_id": "readiness-l1-full-v1",
            "dossier": {
                "problem_name": "Problem two",
                "domain": "Domain B",
                "topic_id": "T2",
            },
            "judge": {"overall_class": "D", "confidence": 0.3, "ai_advance_mode": "unclear"},
        },
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    manifest = prepare_agent3_success_input(source, tmp_path / "prepared")
    prepared = json.loads((tmp_path / "prepared" / "clusters.json").read_text(encoding="utf-8"))

    assert manifest["source_run_id"] == "readiness-l1-full-v1"
    assert manifest["count"] == 2
    assert manifest["class_counts"] == {"A": 1, "B": 0, "C": 0, "D": 1}
    assert len(manifest["source_sha256"]) == 64
    assert len(manifest["clusters_sha256"]) == 64
    assert prepared == [
        {
            "rank": 1,
            "item_id": "a3_one",
            "canonical_problem": "Problem one",
            "domain": "Domain A",
            "topic_id": "T1",
            "agent3_class": "A",
            "agent3_confidence": 0.8,
            "ai_advance_mode": "acceleration",
            "input_content_sha256": "content-one",
            "source_run_id": "readiness-l1-full-v1",
        },
        {
            "rank": 2,
            "item_id": "a3_two",
            "canonical_problem": "Problem two",
            "domain": "Domain B",
            "topic_id": "T2",
            "agent3_class": "D",
            "agent3_confidence": 0.3,
            "ai_advance_mode": "unclear",
            "input_content_sha256": "content-two",
            "source_run_id": "readiness-l1-full-v1",
        },
    ]


def test_canary_sample_has_two_items_per_class_and_distinct_domains(tmp_path) -> None:
    clusters = []
    for class_name in "ABCD":
        for index in range(24):
            clusters.append({
                "rank": len(clusters) + 1,
                "item_id": f"{class_name}{index}",
                "canonical_problem": f"Problem {class_name}{index}",
                "domain": f"Domain {class_name}{index}",
                "topic_id": f"T{class_name}{index}",
                "agent3_class": class_name,
                "agent3_confidence": index / 23,
                "ai_advance_mode": "unclear",
                "input_content_sha256": f"sha-{class_name}{index}",
            })
    source = tmp_path / "clusters.json"
    source.write_text(json.dumps(clusters), encoding="utf-8")

    result = prepare_pilot_inputs(source, tmp_path / "pilot", seed="test-seed")
    canary = json.loads((tmp_path / "pilot" / "canary8.json").read_text(encoding="utf-8"))

    assert result["canary_count"] == 8
    assert {label: sum(row["agent3_class"] == label for row in canary) for label in "ABCD"} == {
        "A": 2,
        "B": 2,
        "C": 2,
        "D": 2,
    }
    assert len({row["domain"] for row in canary}) == 8


def test_pilot64_and_repeat12_have_frozen_class_quotas_and_reuse_canary(tmp_path) -> None:
    clusters = []
    for class_name in "ABCD":
        for index in range(24):
            clusters.append({
                "rank": len(clusters) + 1,
                "item_id": f"{class_name}{index:02d}",
                "canonical_problem": f"Problem {class_name}{index}",
                "domain": f"Domain {class_name}{index}",
                "topic_id": f"T{class_name}{index}",
                "agent3_class": class_name,
                "agent3_confidence": index / 23,
                "ai_advance_mode": [
                    "unclear",
                    "acceleration",
                    "novel_solutions",
                    "accuracy_or_scale_jump",
                ][index % 4],
                "input_content_sha256": f"sha-{class_name}{index}",
            })
    source = tmp_path / "clusters.json"
    source.write_text(json.dumps(clusters), encoding="utf-8")

    result = prepare_pilot_inputs(source, tmp_path / "pilot", seed="test-seed")
    canary = json.loads((tmp_path / "pilot" / "canary8.json").read_text(encoding="utf-8"))
    pilot = json.loads((tmp_path / "pilot" / "pilot64.json").read_text(encoding="utf-8"))
    repeat = json.loads((tmp_path / "pilot" / "repeat12.json").read_text(encoding="utf-8"))

    assert result["pilot_count"] == 64
    assert result["repeat_count"] == 12
    assert {label: sum(row["agent3_class"] == label for row in pilot) for label in "ABCD"} == {
        "A": 16,
        "B": 20,
        "C": 16,
        "D": 12,
    }
    assert {row["item_id"] for row in canary} <= {row["item_id"] for row in pilot}
    assert {row["item_id"] for row in repeat} <= {row["item_id"] for row in pilot}
    assert len({row["item_id"] for row in repeat}) == 12


def test_each_item_audits_openalex_cost_key_and_remaining_budget() -> None:
    def transport(url: str, timeout: float) -> OpenAlexResponse:
        return OpenAlexResponse(
            body=b'{"results": [], "meta": {"cost_usd": 0.001}}',
            headers={
                "X-RateLimit-Limit": "1.0",
                "X-RateLimit-Remaining": "0.72",
                "X-RateLimit-Reset": "1200",
            },
        )

    client = OpenAlexClient(
        ApiSettings(openalex_api_key2=OPENALEX_TEST_KEY_2),
        transport=transport,
    )

    with item_audit("a3_one") as audit:
        client.get_json("/works", {"search": "protein folding"})

    snapshot = audit.snapshot()
    assert snapshot["openalex"] == {
        "requests": 1,
        "requests_by_endpoint": {"search": 1},
        "requests_by_key": {"key2": 1},
        "cost_usd": 0.001,
        "rate_limited": 0,
        "transport_errors": 0,
        "retries": 0,
        "key_switches": 0,
        "remaining_credits": {"key2": 0.72},
        "reset_seconds": {"key2": 1200},
    }


def test_http_response_interface_preserves_rate_limit_headers(monkeypatch) -> None:
    class FakeResponse:
        content = b'{"results": []}'
        status_code = 200
        headers = {"X-RateLimit-Remaining": "0.81"}

        def raise_for_status(self) -> None:
            return None

    class FakeRequests:
        @staticmethod
        def get(**kwargs):
            return FakeResponse()

    monkeypatch.setattr(http_utils, "_try_import_requests", lambda: FakeRequests())

    response = http_get_response("https://api.openalex.org/works", retries=0)

    assert response.body == b'{"results": []}'
    assert response.status_code == 200
    assert response.headers["X-RateLimit-Remaining"] == "0.81"


def test_solved_search_uses_audited_openalex_client() -> None:
    def transport(url: str, timeout: float) -> OpenAlexResponse:
        payload = {
            "results": [{
                "id": "https://openalex.org/W1",
                "display_name": "AI solves the target problem",
                "publication_year": 2025,
                "cited_by_count": 20,
                "relevance_score": 9.0,
                "abstract_inverted_index": {"AI": [0], "solution": [1]},
                "primary_location": {
                    "landing_page_url": "https://example.test/paper",
                    "source": {
                        "id": "https://openalex.org/S137773608",
                        "display_name": "Nature",
                    },
                },
            }],
            "meta": {"cost_usd": 0.001},
        }
        return OpenAlexResponse(body=json.dumps(payload).encode(), headers={})

    settings = ApiSettings(openalex_api_key2=OPENALEX_TEST_KEY_2)
    client = OpenAlexClient(settings, transport=transport)

    with item_audit("a3_one") as audit:
        hits = search_top_venue_ai_papers(
            "Target problem",
            settings,
            use_llm_filter=False,
            use_web_search=False,
            use_deep_search=False,
            openalex_client=client,
        )

    assert [hit.title for hit in hits] == ["AI solves the target problem"]
    assert audit.snapshot()["openalex"]["requests"] == 1


def test_solved_assessment_preserves_agent3_identity_and_runtime_metrics() -> None:
    assessment = assess_problem(
        cluster_rank=7,
        canonical_problem="Target problem",
        domain="Target domain",
        hits=[],
        excerpts={},
        settings=ApiSettings(),
        use_llm=False,
        source_run_id="readiness-l1-full-v1",
        item_id="a3_target",
        topic_id="T123",
        runtime_metrics={"openalex": {"requests": 2, "cost_usd": 0.002}},
    )

    assert assessment.item_id == "a3_target"
    assert assessment.topic_id == "T123"
    assert assessment.runtime_metrics["openalex"]["requests"] == 2


def test_llm_assessor_assigns_level1_when_search_retains_no_evidence(monkeypatch) -> None:
    payload = {
        "model": "R01",
        "choices": [{"message": {"content": json.dumps({
            "solved_level": 1,
            "reasoning": "No candidate survived the AI/problem relevance screen.",
            "missing_evidence": ["on-topic Tier1/Tier2 AI paper"],
            "confidence": 0.9,
        })}}],
        "usage": {},
    }
    calls = 0

    def response(_url, request, **kwargs):
        nonlocal calls
        calls += 1
        schema = request["response_format"]["json_schema"]["schema"]
        assert schema["properties"]["solved_level"]["const"] == 1
        assert "key_paper_index" not in schema["properties"]
        assert "do NOT output key_paper_index" in request["messages"][0]["content"]
        assert "OMIT key_paper_index entirely" in request["messages"][1]["content"]
        return json.dumps(payload).encode()

    monkeypatch.setattr(assessor, "http_post_json", response)
    settings = ApiSettings(
        openrouter_api_key=CHAT_TEST_KEY,
        openrouter_model="R01",
        openrouter_review_model="R01",
    )

    result = assess_problem(
        cluster_rank=8,
        canonical_problem="Unsolved target problem",
        domain="Target domain",
        hits=[],
        excerpts={},
        settings=settings,
        use_llm=True,
    )

    assert calls == 1
    assert result.solved_level == 1
    assert result.key_paper_url == ""


def test_llm_transient_retry_is_bounded_and_raises_after_budget() -> None:
    attempts = 0

    def failing_call() -> dict:
        nonlocal attempts
        attempts += 1
        raise TimeoutError("relay stalled")

    with pytest.raises(TimeoutError, match="relay stalled"):
        call_with_retry(
            failing_call,
            label="R01 assessor",
            max_retries=2,
            sleep=lambda _: None,
        )

    assert attempts == 3


def test_llm_transient_retries_are_recorded_in_item_audit() -> None:
    attempts = 0

    def flaky_call() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise json.JSONDecodeError("invalid model JSON", "{", 1)
        return "recovered"

    with item_audit("retry-audit") as audit:
        result = call_with_retry(
            flaky_call,
            label="R01 relevance filter",
            max_retries=3,
            sleep=lambda _: None,
        )

    assert result == "recovered"
    assert attempts == 3
    assert audit.snapshot()["llm"]["retries"] == 2


def test_llm_assessor_audits_model_tokens_and_stage(monkeypatch) -> None:
    llm_payload = {
        "model": "R01",
        "choices": [{
            "finish_reason": "stop",
            "message": {"content": json.dumps({
                "solved_level": 1,
                "key_paper_index": 0,
                "scope_coverage": "none",
                "independent_validation": False,
                "material_named_scope_limitation": True,
                "breakthrough_evidence": [],
                "hard_cap": "none",
                "reasoning": "No relevant evidence.",
                "missing_evidence": ["top-venue paper"],
                "confidence": 0.7,
            })},
        }],
        "usage": {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125},
    }
    monkeypatch.setattr(assessor, "http_post_json", lambda *args, **kwargs: json.dumps(llm_payload).encode())
    settings = ApiSettings(
        openrouter_api_key=CHAT_TEST_KEY,
        openrouter_model="R01",
        openrouter_review_model="R01",
    )
    hit = VenueHit(
        title="AI paper for target problem",
        url="https://example.test/paper",
        year=2025,
        venue="PNAS",
        venue_tier="tier2",
        source_id="S1",
        cited_by_count=10,
        abstract="AI directly addresses the target problem.",
    )

    with item_audit("a3_one") as audit:
        assess_problem(
            cluster_rank=1,
            canonical_problem="Target problem",
            domain="Target domain",
            hits=[hit],
            excerpts={"S1": "AI directly addresses the target problem."},
            settings=settings,
            use_llm=True,
        )

    llm = audit.snapshot()["llm"]
    assert llm["calls"] == 1
    assert llm["calls_by_stage"] == {"assessor": 1}
    assert llm["prompt_tokens"] == 100
    assert llm["completion_tokens"] == 25
    assert llm["total_tokens"] == 125
    assert llm["returned_models"] == ["R01"]


def test_assessor_candidate_schema_uses_non_negative_bounded_index() -> None:
    schema = assessor._assess_schema(3)["schema"]["properties"]["key_paper_index"]

    assert schema == {"type": "integer", "minimum": 0, "maximum": 2}


def test_assessor_prompt_enforces_named_scope_calibration() -> None:
    prompt = assessor._build_user_prompt("Target problem", "Domain", [])

    assert "NAMED-SCOPE INVARIANT" in prompt
    assert "specialist-level performance" in prompt
    assert "leading operational baseline" in prompt
    assert "generalizable quantitative indicator" in prompt
    assert "Level 4 does NOT require one singular definitive benchmark" in prompt
    assert "historical-origin or causal-identification" in prompt


def _structured_assessor_result(
    hit: VenueHit,
    *,
    proposed_level: int,
    scope_coverage: str,
    independent_validation: bool,
    material_named_scope_limitation: bool,
    breakthrough_signal: str | None = None,
    hard_cap: str = "none",
) -> dict:
    breakthrough_evidence = []
    if breakthrough_signal:
        breakthrough_evidence.append({
            "candidate_index": 0,
            "signal": breakthrough_signal,
        })
    return {
        "solved_level": proposed_level,
        "key_paper_url": hit.url,
        "scope_coverage": scope_coverage,
        "independent_validation": independent_validation,
        "material_named_scope_limitation": material_named_scope_limitation,
        "breakthrough_evidence": breakthrough_evidence,
        "hard_cap": hard_cap,
        "reasoning": "Structured evidence supports deterministic adjudication.",
        "missing_evidence": [],
        "confidence": 0.8,
    }


def test_structured_assessor_breakthrough_signal_stabilizes_level_four(monkeypatch) -> None:
    hit = VenueHit(
        title="Cross-family task system",
        url="https://example.test/cross-family",
        year=2024,
        venue="Nature Methods",
        venue_tier="tier1",
        source_id="S1",
        cited_by_count=100,
        abstract="The system produced an experimentally validated discovery.",
        relation_to_problem="exact",
    )
    monkeypatch.setattr(assessor, "_llm_assess", lambda *args, **kwargs: (
        _structured_assessor_result(
            hit,
            proposed_level=3,
            scope_coverage="narrow_ingredient",
            independent_validation=False,
            material_named_scope_limitation=True,
            breakthrough_signal="experimentally_validated_discovery",
        )
    ))

    result = assess_problem(
        cluster_rank=1,
        canonical_problem="Accurate prediction across families",
        domain="Structural biology",
        hits=[hit],
        excerpts={hit.evidence_key(): hit.abstract},
        settings=ApiSettings(openrouter_api_key=CHAT_TEST_KEY),
    )

    assert result.solved_level == 4


def test_structured_assessor_core_subproblem_signal_does_not_force_level_four(
    monkeypatch,
) -> None:
    hit = VenueHit(
        title="Experimentally validated adjacent discovery",
        url="https://example.test/adjacent",
        year=2024,
        venue="Nature",
        venue_tier="tier1",
        source_id="S1",
        cited_by_count=100,
        abstract="The work produced an experimentally validated discovery.",
        relation_to_problem="core_subproblem",
    )
    monkeypatch.setattr(assessor, "_llm_assess", lambda *args, **kwargs: (
        _structured_assessor_result(
            hit,
            proposed_level=3,
            scope_coverage="core_subproblem",
            independent_validation=False,
            material_named_scope_limitation=True,
            breakthrough_signal="experimentally_validated_discovery",
        )
    ))

    result = assess_problem(
        cluster_rank=1,
        canonical_problem="A narrower named task",
        domain="Materials science",
        hits=[hit],
        excerpts={hit.evidence_key(): hit.abstract},
        settings=ApiSettings(openrouter_api_key=CHAT_TEST_KEY),
    )

    assert result.solved_level == 3


def test_structured_assessor_core_subproblems_cannot_be_level_four(
    monkeypatch,
) -> None:
    hit = VenueHit(
        title="Global threshold mapping for one component",
        url="https://example.test/core-subproblem",
        year=2024,
        venue="Nature",
        venue_tier="tier1",
        source_id="S1",
        cited_by_count=100,
        abstract="Machine learning maps a threshold for one component globally.",
        relation_to_problem="core_subproblem",
    )
    monkeypatch.setattr(assessor, "_llm_assess", lambda *args, **kwargs: (
        _structured_assessor_result(
            hit,
            proposed_level=4,
            scope_coverage="core_subproblem",
            independent_validation=True,
            material_named_scope_limitation=True,
            breakthrough_signal="previously_unattainable_result",
        )
    ))

    result = assess_problem(
        cluster_rank=1,
        canonical_problem="System-level thresholds across all named drivers",
        domain="Climate science",
        hits=[hit],
        excerpts={hit.evidence_key(): hit.abstract},
        settings=ApiSettings(openrouter_api_key=CHAT_TEST_KEY),
    )

    assert result.solved_level == 3
    assert "objective_no_exact_candidate_cap_3" in result.adjudication["applied_rules"]


def test_structured_assessor_unsupported_signal_cannot_jump_two_to_four(
    monkeypatch,
) -> None:
    hit = VenueHit(
        title="Molecular dynamics of crystallization",
        url="https://example.test/crystallization",
        year=2025,
        venue="JACS",
        venue_tier="tier2",
        source_id="S1",
        cited_by_count=10,
        abstract="Molecular dynamics reveals a crystallization mechanism.",
        relation_to_problem="exact",
    )
    monkeypatch.setattr(assessor, "_llm_assess", lambda *args, **kwargs: (
        _structured_assessor_result(
            hit,
            proposed_level=2,
            scope_coverage="narrow_ingredient",
            independent_validation=False,
            material_named_scope_limitation=True,
            breakthrough_signal="meaningful_human_decision_support_gain",
        )
    ))

    result = assess_problem(
        cluster_rank=1,
        canonical_problem="Crystallization mechanism",
        domain="Materials science",
        hits=[hit],
        excerpts={hit.evidence_key(): hit.abstract},
        settings=ApiSettings(openrouter_api_key=CHAT_TEST_KEY),
    )

    assert result.solved_level == 2


def test_structured_assessor_derives_all_other_cap_from_metadata(monkeypatch) -> None:
    hit = VenueHit(
        title="Topology-optimized optical structure",
        url="https://example.test/optics",
        year=2024,
        venue="Science Advances",
        venue_tier="other",
        source_id="S1",
        cited_by_count=100,
        abstract="The experimentally validated structure reaches the target.",
        relation_to_problem="exact",
    )
    monkeypatch.setattr(assessor, "_llm_assess", lambda *args, **kwargs: (
        _structured_assessor_result(
            hit,
            proposed_level=4,
            scope_coverage="full_named_scope",
            independent_validation=False,
            material_named_scope_limitation=False,
            hard_cap="none",
        )
    ))

    result = assess_problem(
        cluster_rank=1,
        canonical_problem="Target optical structure",
        domain="Optics",
        hits=[hit],
        excerpts={hit.evidence_key(): hit.abstract},
        settings=ApiSettings(openrouter_api_key=CHAT_TEST_KEY),
    )

    assert result.solved_level == 2
    assert "objective_all_other_cap_2" in result.adjudication["applied_rules"]


def test_structured_assessor_derives_tier2_cap_without_verified_breakthrough(
    monkeypatch,
) -> None:
    hit = VenueHit(
        title="Initial target benchmark",
        url="https://example.test/benchmark",
        year=2024,
        venue="JACS",
        venue_tier="tier2",
        source_id="S1",
        cited_by_count=20,
        abstract="The model reports an initial result on the target task.",
        relation_to_problem="exact",
    )
    monkeypatch.setattr(assessor, "_llm_assess", lambda *args, **kwargs: (
        _structured_assessor_result(
            hit,
            proposed_level=4,
            scope_coverage="full_named_scope",
            independent_validation=False,
            material_named_scope_limitation=False,
            hard_cap="none",
        )
    ))

    result = assess_problem(
        cluster_rank=1,
        canonical_problem="Target benchmark",
        domain="Materials science",
        hits=[hit],
        excerpts={hit.evidence_key(): hit.abstract},
        settings=ApiSettings(openrouter_api_key=CHAT_TEST_KEY),
    )

    assert result.solved_level == 2
    assert (
        "objective_tier2_only_without_verified_breakthrough_cap_2"
        in result.adjudication["applied_rules"]
    )


def test_structured_assessor_historical_enabling_cap_overrides_level_three(monkeypatch) -> None:
    hit = VenueHit(
        title="Machine-learning simulation of one prebiotic reaction",
        url="https://example.test/prebiotic",
        year=2024,
        venue="Nature Chemistry",
        venue_tier="tier1",
        source_id="S1",
        cited_by_count=100,
        abstract="A tool simulates one possible prebiotic reaction.",
        relation_to_problem="core_subproblem",
    )
    monkeypatch.setattr(assessor, "_llm_assess", lambda *args, **kwargs: (
        _structured_assessor_result(
            hit,
            proposed_level=3,
            scope_coverage="narrow_ingredient",
            independent_validation=False,
            material_named_scope_limitation=True,
            hard_cap="none",
        )
    ))

    result = assess_problem(
        cluster_rank=1,
        canonical_problem="Infer the historical pathways that gave rise to life",
        domain="Origin of life",
        hits=[hit],
        excerpts={hit.evidence_key(): hit.abstract},
        settings=ApiSettings(openrouter_api_key=CHAT_TEST_KEY),
    )

    assert result.solved_level == 2


def test_structured_assessor_text_verified_operational_route_reaches_level_five(
    monkeypatch,
) -> None:
    hit = VenueHit(
        title="Global forecasting system",
        url="https://example.test/forecast",
        year=2024,
        venue="Nature",
        venue_tier="tier1",
        source_id="S1",
        cited_by_count=100,
        abstract=(
            "The model produces better forecasts than the world's best operational "
            "forecasting system across the named horizon."
        ),
        relation_to_problem="exact",
    )
    monkeypatch.setattr(assessor, "_llm_assess", lambda *args, **kwargs: (
        _structured_assessor_result(
            hit,
            proposed_level=4,
            scope_coverage="full_named_scope",
            independent_validation=True,
            material_named_scope_limitation=True,
            breakthrough_signal="leading_operational_benchmark",
        )
    ))

    result = assess_problem(
        cluster_rank=1,
        canonical_problem="Global forecasting across the named horizon",
        domain="Atmospheric science",
        hits=[hit],
        excerpts={hit.evidence_key(): hit.abstract},
        settings=ApiSettings(openrouter_api_key=CHAT_TEST_KEY),
    )

    assert result.solved_level == 5


def test_structured_assessor_provisional_four_cannot_self_upgrade_from_ceiling_flag(
    monkeypatch,
) -> None:
    hit = VenueHit(
        title="Broad benchmark advance with remaining named limitations",
        url="https://example.test/broad-advance",
        year=2024,
        venue="Nature",
        venue_tier="tier1",
        source_id="S1",
        cited_by_count=100,
        abstract="The model is highly accurate but has named robustness gaps.",
        relation_to_problem="exact",
    )
    monkeypatch.setattr(assessor, "_llm_assess", lambda *args, **kwargs: (
        _structured_assessor_result(
            hit,
            proposed_level=4,
            scope_coverage="full_named_scope",
            independent_validation=True,
            material_named_scope_limitation=False,
            breakthrough_signal="experimental_ceiling",
        )
    ))

    result = assess_problem(
        cluster_rank=1,
        canonical_problem="Broad prediction task",
        domain="Structural biology",
        hits=[hit],
        excerpts={hit.evidence_key(): hit.abstract},
        settings=ApiSettings(openrouter_api_key=CHAT_TEST_KEY),
    )

    assert result.solved_level == 4


def test_structured_assessor_provisional_five_requires_textual_ceiling(
    monkeypatch,
) -> None:
    hit = VenueHit(
        title="Human-competitive benchmark result",
        url="https://example.test/benchmark",
        year=2024,
        venue="Nature",
        venue_tier="tier1",
        source_id="S1",
        cited_by_count=100,
        abstract="The model approaches expert performance on a limited benchmark.",
        relation_to_problem="exact",
    )
    monkeypatch.setattr(assessor, "_llm_assess", lambda *args, **kwargs: (
        _structured_assessor_result(
            hit,
            proposed_level=5,
            scope_coverage="full_named_scope",
            independent_validation=True,
            material_named_scope_limitation=False,
            breakthrough_signal="experimental_ceiling",
        )
    ))

    result = assess_problem(
        cluster_rank=1,
        canonical_problem="Automated benchmark task",
        domain="Mathematics",
        hits=[hit],
        excerpts={hit.evidence_key(): hit.abstract},
        settings=ApiSettings(openrouter_api_key=CHAT_TEST_KEY),
    )

    assert result.solved_level == 4


def test_structured_assessor_textual_atomic_accuracy_supports_ceiling_route(
    monkeypatch,
) -> None:
    hit = VenueHit(
        title="Prediction at atomic accuracy",
        url="https://example.test/atomic",
        year=2024,
        venue="Nature",
        venue_tier="tier1",
        source_id="S1",
        cited_by_count=100,
        abstract="Predictions reach atomic accuracy competitive with experiments.",
        relation_to_problem="exact",
    )
    monkeypatch.setattr(assessor, "_llm_assess", lambda *args, **kwargs: (
        _structured_assessor_result(
            hit,
            proposed_level=5,
            scope_coverage="full_named_scope",
            independent_validation=True,
            material_named_scope_limitation=False,
            breakthrough_signal="experimental_ceiling",
        )
    ))

    result = assess_problem(
        cluster_rank=1,
        canonical_problem="Prediction from sequence",
        domain="Structural biology",
        hits=[hit],
        excerpts={hit.evidence_key(): hit.abstract},
        settings=ApiSettings(openrouter_api_key=CHAT_TEST_KEY),
    )

    assert result.solved_level == 5


def test_structured_assessor_full_scope_expert_validation_stabilizes_level_five(
    monkeypatch,
) -> None:
    hit = VenueHit(
        title="Specialist-level diagnosis on independent datasets",
        url="https://example.test/diagnosis",
        year=2024,
        venue="JAMA",
        venue_tier="tier2",
        source_id="S1",
        cited_by_count=100,
        abstract="The system matches specialists on two independent datasets.",
        relation_to_problem="exact",
    )
    monkeypatch.setattr(assessor, "_llm_assess", lambda *args, **kwargs: (
        _structured_assessor_result(
            hit,
            proposed_level=4,
            scope_coverage="full_named_scope",
            independent_validation=True,
            material_named_scope_limitation=False,
            breakthrough_signal="human_expert_performance",
        )
    ))

    result = assess_problem(
        cluster_rank=1,
        canonical_problem="Diagnosis at specialist level",
        domain="Medical imaging",
        hits=[hit],
        excerpts={hit.evidence_key(): hit.abstract},
        settings=ApiSettings(openrouter_api_key=CHAT_TEST_KEY),
    )

    assert result.solved_level == 5


def test_llm_assessor_retries_invalid_candidate_index_and_derives_url(monkeypatch) -> None:
    responses = iter([3, 0])
    requests = 0

    def assessor_response(*args, **kwargs):
        nonlocal requests
        requests += 1
        return json.dumps({
            "model": "R01",
            "choices": [{"message": {"content": json.dumps({
                "solved_level": 4,
                "key_paper_index": next(responses),
                "scope_coverage": "full_named_scope",
                "independent_validation": True,
                "material_named_scope_limitation": True,
                "breakthrough_evidence": [],
                "hard_cap": "none",
                "reasoning": "The retained paper supports major progress.",
                "missing_evidence": [],
                "confidence": 0.8,
            })}}],
            "usage": {},
        }).encode()

    monkeypatch.setattr(assessor, "http_post_json", assessor_response)
    monkeypatch.setattr(
        assessor,
        "call_with_retry",
        lambda fn, **kwargs: call_with_retry(fn, sleep=lambda _: None, **kwargs),
    )
    settings = ApiSettings(
        openrouter_api_key=CHAT_TEST_KEY,
        openrouter_model="R01",
        openrouter_review_model="R01",
        retries=1,
    )
    hit = VenueHit(
        title="Retrieved paper",
        url="https://example.test/retrieved",
        year=2024,
        venue="Nature",
        venue_tier="tier1",
        source_id="S1",
        cited_by_count=100,
        abstract="AI directly addresses the target problem.",
    )

    with item_audit("assessor-index-retry") as audit:
        result = assess_problem(
            cluster_rank=1,
            canonical_problem="Target problem",
            domain="Target domain",
            hits=[hit],
            excerpts={"S1": "AI directly addresses the target problem."},
            settings=settings,
            use_llm=True,
        )

    assert requests == 2
    assert result.key_paper_url == hit.url
    assert audit.snapshot()["llm"]["retries"] == 1


def test_llm_assessor_retries_empty_length_response(monkeypatch) -> None:
    responses = iter([
        {"finish_reason": "length", "content": ""},
        {
            "finish_reason": "stop",
            "content": json.dumps({
                "solved_level": 4,
                "key_paper_index": 0,
                "scope_coverage": "full_named_scope",
                "independent_validation": True,
                "material_named_scope_limitation": True,
                "breakthrough_evidence": [],
                "hard_cap": "none",
                "reasoning": "The retained paper supports major progress.",
                "missing_evidence": [],
                "confidence": 0.8,
            }),
        },
    ])
    requests = 0

    def assessor_response(*args, **kwargs):
        nonlocal requests
        requests += 1
        response = next(responses)
        return json.dumps({
            "model": "R01",
            "choices": [{
                "finish_reason": response["finish_reason"],
                "message": {"content": response["content"]},
            }],
            "usage": {},
        }).encode()

    monkeypatch.setattr(assessor, "http_post_json", assessor_response)
    monkeypatch.setattr(
        assessor,
        "call_with_retry",
        lambda fn, **kwargs: call_with_retry(fn, sleep=lambda _: None, **kwargs),
    )
    settings = ApiSettings(
        openrouter_api_key=CHAT_TEST_KEY,
        openrouter_model="R01",
        openrouter_review_model="R01",
        retries=1,
    )
    hit = VenueHit(
        title="Retrieved paper",
        url="https://example.test/retrieved",
        year=2024,
        venue="Nature",
        venue_tier="tier1",
        source_id="S1",
        cited_by_count=100,
        abstract="AI directly addresses the target problem.",
    )

    with item_audit("assessor-empty-retry") as audit:
        result = assess_problem(
            cluster_rank=1,
            canonical_problem="Target problem",
            domain="Target domain",
            hits=[hit],
            excerpts={"S1": "AI directly addresses the target problem."},
            settings=settings,
            use_llm=True,
        )

    assert requests == 2
    assert result.key_paper_url == hit.url
    assert audit.snapshot()["llm"]["retries"] == 1


def test_llm_assessor_rejects_key_paper_index_outside_retained_evidence(monkeypatch) -> None:
    hit = VenueHit(
        title="Retrieved paper",
        url="https://example.test/retrieved",
        year=2024,
        venue="Nature",
        venue_tier="tier1",
        source_id="S1",
        cited_by_count=100,
        abstract="AI directly addresses the target problem.",
    )
    payload = {
        "model": "R01",
        "choices": [{"message": {"content": json.dumps({
            "solved_level": 4,
            "key_paper_index": 1,
            "reasoning": "A remembered paper supports major progress.",
            "missing_evidence": [],
            "confidence": 0.8,
        })}}],
        "usage": {},
    }
    monkeypatch.setattr(
        assessor, "http_post_json", lambda *args, **kwargs: json.dumps(payload).encode(),
    )
    settings = ApiSettings(
        openrouter_api_key=CHAT_TEST_KEY,
        openrouter_model="R01",
        openrouter_review_model="R01",
        retries=0,
    )

    with pytest.raises(LLMOutputSchemaError, match="retained candidates"):
        assess_problem(
            cluster_rank=1,
            canonical_problem="Target problem",
            domain="Target domain",
            hits=[hit],
            excerpts={"S1": "AI directly addresses the target problem."},
            settings=settings,
            use_llm=True,
        )


def test_pipeline_streams_agent3_identity_and_per_item_runtime_metrics(tmp_path) -> None:
    clusters = [{
        "rank": 1,
        "item_id": "a3_one",
        "topic_id": "T1",
        "canonical_problem": "Target problem",
        "domain": "Target domain",
        "source_run_id": "readiness-l1-full-v1",
    }]
    input_path = tmp_path / "clusters.json"
    input_path.write_text(json.dumps(clusters), encoding="utf-8")

    def transport(url: str, timeout: float) -> OpenAlexResponse:
        return OpenAlexResponse(
            body=b'{"results": [], "meta": {"cost_usd": 0.001}}',
            headers={"X-RateLimit-Remaining": "0.9"},
        )

    settings = ApiSettings(openalex_api_key2=OPENALEX_TEST_KEY_2)
    client = OpenAlexClient(settings, transport=transport)
    output_dir = tmp_path / "run"

    result = run_pipeline(
        input_clusters=str(input_path),
        output_dir=output_dir,
        use_llm=False,
        use_web_search=False,
        use_deep_search=False,
        settings=settings,
        openalex_client=client,
    )
    assessment = json.loads((output_dir / "solved_assessments.jsonl").read_text())
    progress = json.loads((output_dir / "progress.json").read_text())

    assert result["counts"] == {
        "total": 1,
        "level_1": 1,
        "level_2": 0,
        "level_3": 0,
        "level_4": 0,
        "level_5": 0,
    }
    assert assessment["item_id"] == "a3_one"
    assert assessment["topic_id"] == "T1"
    assert assessment["source_run_id"] == "readiness-l1-full-v1"
    assert assessment["runtime_metrics"]["openalex"]["requests"] == 1
    assert assessment["runtime_metrics"]["openalex"]["cost_usd"] == 0.001
    assert progress["status"] == "done"
    assert progress["config"]["top_k"] == 3
    assert progress["config"]["candidate_pool"] == 20
    assert progress["config"]["max_rounds"] == 5


def test_relevance_filter_rejects_missing_or_wrong_returned_model(monkeypatch) -> None:
    hit = VenueHit(
        title="Target paper", url="https://example.test", year=2025,
        venue="Nature", venue_tier="tier1", source_id="S1",
        cited_by_count=10, abstract="Uses machine learning.",
    )
    payload = {
        "model": "different-model",
        "choices": [{"message": {"content": '{"is_ai_paper": true, "reason": "AI"}'}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    monkeypatch.setattr(searcher, "http_post_json", lambda *a, **k: json.dumps(payload).encode())
    settings = ApiSettings(
        openrouter_api_key=CHAT_TEST_KEY,
        openrouter_model="R01",
        openrouter_review_model="R01",
    )

    with item_audit("a3_one") as audit, pytest.raises(ValueError, match="different-model"):
        searcher._is_ai_paper_llm("Target problem", hit, settings)

    assert audit.snapshot()["llm"]["calls_by_stage"] == {"relevance_filter": 1}


def test_deep_search_planner_audits_and_requires_specified_model_identity(monkeypatch) -> None:
    payload = {
        "model": "R01",
        "choices": [{"message": {"content": json.dumps({
            "queries": [
                "target problem machine learning",
                "target task neural network",
            ],
        })}}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28},
    }
    monkeypatch.setattr(deep_searcher, "http_post_json", lambda *a, **k: json.dumps(payload).encode())
    settings = ApiSettings(
        openrouter_api_key=CHAT_TEST_KEY,
        openrouter_model="R01",
        deep_search_model="R01",
    )

    with item_audit("a3_one") as audit:
        result = deep_searcher._plan_search_queries("Target problem", settings)

    assert result == [
        "target problem machine learning",
        "target task neural network",
    ]
    llm = audit.snapshot()["llm"]
    assert llm["calls_by_stage"] == {"planner": 1}
    assert llm["returned_models"] == ["R01"]
    assert llm["total_tokens"] == 28


def test_query_planner_adds_ai_terms_when_model_omits_them(monkeypatch) -> None:
    monkeypatch.setattr(
        deep_searcher,
        "http_post_json",
        lambda *args, **kwargs: json.dumps({
            "model": "R01",
            "choices": [{"message": {"content": json.dumps({
                "queries": [
                    "chip floorplanning PPA optimization",
                    "integrated circuit physical design",
                ],
            })}}],
            "usage": {},
        }).encode(),
    )
    settings = ApiSettings(
        openrouter_api_key=CHAT_TEST_KEY,
        deep_search_model="R01",
    )

    queries = deep_searcher._plan_search_queries("chip floorplanning", settings)

    assert queries == [
        "chip floorplanning PPA optimization machine learning",
        "integrated circuit physical design machine learning",
    ]


def test_canary_gate_and_cost_report_use_per_item_audit(tmp_path) -> None:
    run_dir = tmp_path / "canary"
    run_dir.mkdir()
    rows = []
    for index in range(8):
        rows.append({
            "item_id": f"item-{index}",
            "solved_level": 1 + index % 5,
            "runtime_metrics": {
                "openalex": {
                    "requests": 2, "cost_usd": 0.001 + index * 0.001,
                    "requests_by_key": {"key2": 2}, "remaining_credits": {"key2": 0.8},
                    "rate_limited": 0, "key_switches": 0,
                },
                "llm": {
                    "calls": 3, "total_tokens": 100 + index,
                    "latency_seconds": 1.5, "retries": 0,
                    "retries_by_error": {},
                    "returned_models": ["R01"],
                },
                "retrieval": {"elapsed_seconds": 2.0, "fulltext_success_rate": 1.0},
            },
        })
    (run_dir / "solved_assessments.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8",
    )
    (run_dir / "progress.json").write_text(json.dumps({"status": "done", "failed_ranks": []}))
    evidence_packets = []
    query_plans = []
    for row in rows:
        packet = {"item_id": row["item_id"]}
        packet["evidence_sha256"] = pipeline._canonical_sha256(packet)
        evidence_packets.append(packet)
        plan = {
            "item_id": row["item_id"],
            "planner_model": "R01",
            "planner_seed": 20260807,
            "queries": ["target machine learning", "target neural network"],
        }
        plan["query_plan_sha256"] = pipeline._canonical_sha256(plan)
        query_plans.append(plan)
    (run_dir / "evidence_packets.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in evidence_packets),
        encoding="utf-8",
    )
    (run_dir / "query_plans.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in query_plans),
        encoding="utf-8",
    )

    gate = evaluate_canary_gate(run_dir, required_model="R01")
    report = build_cost_quality_report(run_dir, total_target=8940)

    assert gate["passed"] is True
    assert report["items"] == 8
    assert report["openalex_cost_usd"]["median"] == pytest.approx(0.0045)
    assert report["openalex_cost_usd"]["p95"] == pytest.approx(0.008)
    assert report["projection"]["target_items"] == 8940
    assert report["projection"]["estimated_openalex_cost_usd"] == pytest.approx(40.23)
    assert report["attempt_accounting"]["source"] == "completed_rows"


def test_cost_report_aggregates_failed_and_successful_attempts_per_item(tmp_path) -> None:
    run_dir = tmp_path / "attempt-audit"
    run_dir.mkdir()
    row = {
        "cluster_rank": 1,
        "item_id": "item-1",
        "solved_level": 2,
        "runtime_metrics": {"item_id": "item-1"},
    }
    (run_dir / "solved_assessments.jsonl").write_text(json.dumps(row) + "\n")

    def event(status: str, oa_cost: float, llm_calls: int, elapsed: float) -> dict:
        return {
            "item_id": "item-1",
            "cluster_rank": 1,
            "status": status,
            "elapsed_seconds": elapsed,
            "runtime_metrics": {
                "item_id": "item-1",
                "openalex": {
                    "requests": 1,
                    "cost_usd": oa_cost,
                    "remaining_credits": {"key2": 10.0},
                },
                "llm": {
                    "calls": llm_calls,
                    "total_tokens": llm_calls * 100,
                    "latency_seconds": float(llm_calls),
                },
                "retrieval": {"fulltext_attempted": 1, "fulltext_success": 1},
            },
        }

    events = [event("failed", 0.003, 2, 4.0), event("success", 0.001, 1, 2.0)]
    (run_dir / "runtime_attempts.jsonl").write_text(
        "".join(json.dumps(value) + "\n" for value in events), encoding="utf-8",
    )

    report = build_cost_quality_report(run_dir, total_target=1)

    assert report["attempt_accounting"] == {
        "source": "runtime_attempts.jsonl",
        "events_seen": 2,
        "failed_events": 1,
        "complete_coverage": True,
    }
    assert report["accounted_items"] == 1
    assert report["openalex_cost_usd"]["mean"] == pytest.approx(0.004)
    assert report["llm_calls_per_item"]["mean"] == pytest.approx(3.0)
    assert report["total_elapsed_seconds_per_item"]["mean"] == pytest.approx(6.0)
    assert report["fulltext"] == {
        "attempted": 2,
        "success": 2,
        "success_rate": 1.0,
    }


def test_cost_report_does_not_count_abstract_fallback_as_fulltext(tmp_path) -> None:
    run_dir = tmp_path / "fulltext-audit"
    run_dir.mkdir()
    row = {
        "item_id": "item-1",
        "solved_level": 2,
        "runtime_metrics": {
            "openalex": {"requests": 4, "cost_usd": 0.004},
            "llm": {},
            "retrieval": {"fulltext_attempted": 1, "fulltext_success": 1},
        },
    }
    packet = {
        "item_id": "item-1",
        "selected_candidates": [{"excerpt": "[ABSTRACT]\nOnly abstract text."}],
    }
    (run_dir / "solved_assessments.jsonl").write_text(json.dumps(row) + "\n")
    (run_dir / "evidence_packets.jsonl").write_text(json.dumps(packet) + "\n")

    report = build_cost_quality_report(run_dir, total_target=1)

    assert report["fulltext"] == {
        "attempted": 1,
        "success": 0,
        "success_rate": 0.0,
    }


def test_pipeline_marks_incomplete_when_any_item_fails(tmp_path, monkeypatch) -> None:
    input_path = tmp_path / "clusters.json"
    input_path.write_text(json.dumps([{
        "rank": 1, "item_id": "a3_one", "canonical_problem": "Target problem",
        "domain": "Domain", "source_run_id": "readiness-l1-full-v1",
    }]))
    client = OpenAlexClient(
        ApiSettings(openalex_api_key2=OPENALEX_TEST_KEY_2),
        transport=lambda u, t: OpenAlexResponse(body=b'{"results": [], "meta": {}}', headers={}),
    )
    monkeypatch.setattr(pipeline, "search_top_venue_ai_papers", lambda *a, **k: (_ for _ in ()).throw(ValueError("bad schema")))

    with pytest.raises(RuntimeError, match="AI solution review incomplete"):
        run_pipeline(
            input_clusters=str(input_path), output_dir=tmp_path / "run",
            use_llm=False, use_web_search=False, use_deep_search=False,
            settings=ApiSettings(openalex_api_key2=OPENALEX_TEST_KEY_2), openalex_client=client,
        )
    progress = json.loads((tmp_path / "run" / "progress.json").read_text())
    attempts = [
        json.loads(line)
        for line in (tmp_path / "run" / "runtime_attempts.jsonl").read_text().splitlines()
    ]

    assert progress["status"] == "incomplete"
    assert len(attempts) == 1
    assert attempts[0]["status"] == "failed"
    assert attempts[0]["error_type"] == "ValueError"
    assert attempts[0]["runtime_metrics"]["item_id"] == "a3_one"


def test_pipeline_stops_and_checkpoints_when_both_openalex_keys_exhaust(tmp_path) -> None:
    input_path = tmp_path / "clusters.json"
    input_path.write_text(json.dumps([{
        "rank": 1, "item_id": "a3_one", "canonical_problem": "Target problem",
        "domain": "Domain", "source_run_id": "readiness-l1-full-v1",
    }]))
    calls = 0

    def transport(url: str, timeout: float) -> OpenAlexResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return OpenAlexResponse(body=b'{"results": [], "meta": {}}', headers={})
        raise OpenAlexHttpError(
            status_code=429, body=b'{"error":"daily budget exhausted"}',
            headers={"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "900"},
        )

    settings = ApiSettings(openalex_api_key2=OPENALEX_TEST_KEY_2, openalex_api_key3=OPENALEX_TEST_KEY_3)
    client = OpenAlexClient(settings, transport=transport)

    with pytest.raises(OpenAlexQuotaExhausted):
        run_pipeline(
            input_clusters=str(input_path), output_dir=tmp_path / "run",
            use_llm=False, use_web_search=False, use_deep_search=False,
            settings=settings, openalex_client=client,
        )
    progress = json.loads((tmp_path / "run" / "progress.json").read_text())

    assert progress["status"] == "incomplete_quota"
    assert progress["failed_ranks"] == [1]


def test_pilot_gate_requires_human_quality_and_repeat_stability(tmp_path) -> None:
    pilot_dir = tmp_path / "pilot"
    repeat_dir = tmp_path / "repeat"
    pilot_dir.mkdir()
    repeat_dir.mkdir()
    pilot_rows = [{
        "item_id": f"item-{index}", "solved_level": 1 + index % 5,
        "runtime_metrics": {"llm": {"returned_models": ["R01"]}},
    } for index in range(64)]
    repeat_rows = [{
        "item_id": pilot_rows[index]["item_id"],
        "solved_level": pilot_rows[index]["solved_level"],
        "runtime_metrics": {
            "openalex": {"requests": 0},
            "llm": {
                "calls": 1,
                "calls_by_stage": {"assessor": 1},
                "returned_models": ["R01"],
            },
        },
    } for index in range(12)]
    (pilot_dir / "solved_assessments.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in pilot_rows), encoding="utf-8",
    )
    (repeat_dir / "solved_assessments.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in repeat_rows), encoding="utf-8",
    )
    pilot_packets = []
    for row in pilot_rows:
        packet = {"item_id": row["item_id"], "selected_candidates": []}
        packet["evidence_sha256"] = pipeline._canonical_sha256(packet)
        pilot_packets.append(packet)
    repeat_ids = {row["item_id"] for row in repeat_rows}
    (pilot_dir / "evidence_packets.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in pilot_packets), encoding="utf-8",
    )
    (repeat_dir / "evidence_packets.jsonl").write_text(
        "".join(
            json.dumps(row) + "\n"
            for row in pilot_packets if row["item_id"] in repeat_ids
        ),
        encoding="utf-8",
    )
    (pilot_dir / "progress.json").write_text(json.dumps({"status": "done"}))
    reviews = tmp_path / "human_review.jsonl"
    reviews.write_text("".join(json.dumps({
        "item_id": row["item_id"], "level_exact_or_adjacent": True,
        "top1_relevant": True, "ai_core_method": True, "venue_tier_correct": True,
        "evidence_supported": True, "key_paper_url_valid": True,
        "severe_ab_false_positive": False,
    }) + "\n" for row in pilot_rows), encoding="utf-8")

    gate = evaluate_pilot_gate(pilot_dir, repeat_dir, reviews, required_model="R01")

    assert gate["passed"] is True
    assert gate["metrics"]["technical_success_rate"] == 1.0
    assert gate["metrics"]["repeat_exact_rate"] == 1.0


def test_pilot_gate_uses_paper_denominator_and_enforces_review_fields(tmp_path) -> None:
    pilot_dir = tmp_path / "pilot"
    repeat_dir = tmp_path / "repeat"
    pilot_dir.mkdir()
    repeat_dir.mkdir()
    pilot_rows = [{
        "item_id": f"item-{index}", "solved_level": 2,
        "runtime_metrics": {"llm": {"returned_models": ["R01"]}},
    } for index in range(64)]
    repeat_rows = [{
        "item_id": f"item-{index}", "solved_level": 2,
        "runtime_metrics": {
            "openalex": {"requests": 0},
            "llm": {
                "calls_by_stage": {"assessor": 1},
                "returned_models": ["R01"],
            },
        },
    } for index in range(12)]
    (pilot_dir / "solved_assessments.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in pilot_rows), encoding="utf-8",
    )
    (repeat_dir / "solved_assessments.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in repeat_rows), encoding="utf-8",
    )
    packets = []
    for index, row in enumerate(pilot_rows):
        packet = {
            "item_id": row["item_id"],
            "selected_candidates": ([{"title": "paper"}] if index < 10 else []),
        }
        packet["evidence_sha256"] = pipeline._canonical_sha256(packet)
        packets.append(packet)
    (pilot_dir / "evidence_packets.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in packets), encoding="utf-8",
    )
    (repeat_dir / "evidence_packets.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in packets[:12]), encoding="utf-8",
    )
    (pilot_dir / "progress.json").write_text(json.dumps({"status": "done"}))
    reviews = tmp_path / "reviews.jsonl"
    reviews.write_text("".join(json.dumps({
        "item_id": row["item_id"],
        "level_exact_or_adjacent": True,
        "top1_relevant": True,
        "ai_core_method": index not in {0, 1},
        "venue_tier_correct": True,
        "evidence_supported": True,
        "key_paper_url_valid": True,
        "severe_ab_false_positive": False,
    }) + "\n" for index, row in enumerate(pilot_rows)), encoding="utf-8")

    gate = evaluate_pilot_gate(pilot_dir, repeat_dir, reviews, required_model="R01")

    assert gate["metrics"]["top1_applicable"] == 10
    assert gate["metrics"]["ai_core_method_rate"] == 0.8
    assert gate["checks"]["ai_core_method"] is False
    assert gate["passed"] is False


def test_openalex_transport_error_never_exposes_key_in_exception(monkeypatch) -> None:
    def fail(*args, **kwargs):
        raise RuntimeError(
            ('ProxyError for https://api.openalex.org/works?api_key=' + OPENALEX_ALTERNATE_TEST_KEY)
        )

    monkeypatch.setattr(openalex_client_module, "http_get_response", fail)
    client = OpenAlexClient(ApiSettings(openalex_api_key2=OPENALEX_ALTERNATE_TEST_KEY))

    with pytest.raises(RuntimeError) as caught:
        client.get_json("/works", {"search": "target"})

    assert OPENALEX_ALTERNATE_TEST_KEY not in str(caught.value)
    assert "api_key=" not in str(caught.value)


def test_openalex_transport_error_retries_long_enough_for_tunnel_recovery() -> None:
    attempts = 0
    waits: list[float] = []

    def transport(url: str, timeout: float) -> OpenAlexResponse:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise OpenAlexTransportError("OpenAlex transport failed (ProxyError)")
        return OpenAlexResponse(body=b'{"results": [], "meta": {}}', headers={})

    client = OpenAlexClient(
        ApiSettings(openalex_api_key2=OPENALEX_TEST_KEY_2, retries=3),
        transport=transport, sleep=waits.append,
    )

    assert client.get_json("/works", {"search": "target"})["results"] == []
    assert attempts == 3
    assert waits == [10.0, 20.0]


def test_pipeline_stops_entire_run_after_network_retry_exhaustion(tmp_path, monkeypatch) -> None:
    input_path = tmp_path / "clusters.json"
    input_path.write_text(json.dumps([{
        "rank": 1, "item_id": "one", "canonical_problem": "One", "domain": "D",
    }, {
        "rank": 2, "item_id": "two", "canonical_problem": "Two", "domain": "D",
    }]))
    client = OpenAlexClient(
        ApiSettings(openalex_api_key2=OPENALEX_TEST_KEY_2),
        transport=lambda u, t: OpenAlexResponse(body=b'{"results": [], "meta": {}}', headers={}),
    )
    attempted: list[str] = []

    def fail(problem, *args, **kwargs):
        attempted.append(problem)
        raise NetworkUnavailableError("OpenAlex transport failed")

    monkeypatch.setattr(pipeline, "search_top_venue_ai_papers", fail)
    with pytest.raises(NetworkUnavailableError):
        run_pipeline(
            input_clusters=str(input_path), output_dir=tmp_path / "run",
            use_llm=False, use_web_search=False, use_deep_search=False,
            settings=ApiSettings(openalex_api_key2=OPENALEX_TEST_KEY_2), openalex_client=client,
        )
    progress = json.loads((tmp_path / "run" / "progress.json").read_text())

    assert attempted == ["One"]
    assert progress["status"] == "incomplete_network"


def test_openalex_query_is_bounded_and_http_400_never_becomes_empty_evidence() -> None:
    long_problem = "word " * 200
    seen_urls: list[str] = []

    def transport(url: str, timeout: float) -> OpenAlexResponse:
        seen_urls.append(url)
        raise OpenAlexHttpError(status_code=400, body=b'{"error":"bad query"}')

    settings = ApiSettings(openalex_api_key2=OPENALEX_TEST_KEY_2)
    client = OpenAlexClient(settings, transport=transport)

    with pytest.raises(OpenAlexHttpError) as caught:
        searcher._fetch_candidates(
            long_problem, settings, min_year=2018, per_page=30,
            openalex_client=client,
        )

    assert caught.value.status_code == 400
    encoded_search = seen_urls[0].split("search=", 1)[1].split("&", 1)[0]
    assert len(encoded_search) <= 150


def test_openalex_http_error_suppresses_secret_bearing_exception_chain(monkeypatch) -> None:
    class Response:
        status_code = 400
        headers = {}
        content = b'{"error":"bad query"}'

    class UnsafeHttpError(RuntimeError):
        response = Response()

    def fail(*args, **kwargs):
        raise UnsafeHttpError(
            ('bad URL https://api.openalex.org/works?api_key=' + OPENALEX_SINGLE_TEST_KEY)
        )

    monkeypatch.setattr(openalex_client_module, "http_get_response", fail)
    client = OpenAlexClient(ApiSettings(openalex_api_key2=OPENALEX_SINGLE_TEST_KEY))

    with pytest.raises(OpenAlexHttpError) as caught:
        client.get_json("/works", {"search": "target"})

    assert caught.value.__suppress_context__ is True
    assert OPENALEX_SINGLE_TEST_KEY not in str(caught.value)


def test_run_directory_lock_rejects_concurrent_pipeline(tmp_path) -> None:
    first = pipeline._acquire_run_lock(tmp_path)
    try:
        with pytest.raises(RuntimeError, match="already active"):
            pipeline._acquire_run_lock(tmp_path)
    finally:
        first.close()
    second = pipeline._acquire_run_lock(tmp_path)
    second.close()


def test_duplicate_checkpoint_repair_keeps_latest_and_preserves_backup(tmp_path) -> None:
    checkpoint = tmp_path / "solved_assessments.jsonl"
    backup = tmp_path / "original.jsonl"
    rows = [
        {"item_id": "one", "assessed_at": "2026-01-01T00:00:00Z", "solved_level": 1},
        {"item_id": "two", "assessed_at": "2026-01-01T00:00:00Z", "solved_level": 2},
        {"item_id": "one", "assessed_at": "2026-01-02T00:00:00Z", "solved_level": 1},
    ]
    checkpoint.write_text("".join(json.dumps(row) + "\n" for row in rows))

    result = repair_duplicate_checkpoint(checkpoint, backup)
    repaired = [json.loads(line) for line in checkpoint.read_text().splitlines()]

    assert result["original_count"] == 3
    assert result["repaired_count"] == 2
    assert result["duplicate_item_ids"] == ["one"]
    assert backup.read_text() == "".join(json.dumps(row) + "\n" for row in rows)
    assert repaired[0]["assessed_at"] == "2026-01-02T00:00:00Z"


def test_partial_ground_truth_stop_is_fail_closed_and_reports_best_case(tmp_path) -> None:
    rows = [
        {"cluster_rank": 1, "solved_level": 5},
        {"cluster_rank": 2, "solved_level": 4},
        {"cluster_rank": 3, "solved_level": 4},
        {"cluster_rank": 4, "solved_level": 4},
        {"cluster_rank": 5, "solved_level": 4},
        {"cluster_rank": 6, "solved_level": 4},
        {"cluster_rank": 7, "solved_level": 4},
        {"cluster_rank": 8, "solved_level": 1},
    ]
    (tmp_path / "solved_assessments.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8",
    )
    (tmp_path / "progress.json").write_text(json.dumps({"status": "running"}))

    report = finalize_stopped_ground_truth(tmp_path, reason="severe level error")
    progress = json.loads((tmp_path / "progress.json").read_text())

    assert report["passed"] is False
    assert report["processed"] == 8
    assert report["partial_exact_accuracy"] == 0.625
    assert report["best_possible_within_one_accuracy"] == pytest.approx(18 / 19, abs=1e-6)
    assert report["severe_differences"][0]["rank"] == 8
    assert progress["status"] == "stopped_quality_gate"


def test_public_search_keeps_core_subproblem_and_drops_adjacent_ai_paper(monkeypatch) -> None:
    payload = {
        "results": [
            {
                "id": "https://openalex.org/W_OFF",
                "display_name": "Memristor neural network hardware",
                "publication_year": 2024,
                "cited_by_count": 100,
                "relevance_score": 99.0,
                "abstract_inverted_index": {"AI": [0], "hardware": [1]},
                "primary_location": {
                    "landing_page_url": "https://example.test/off-topic",
                    "source": {"id": "https://openalex.org/S137773608", "display_name": "Nature"},
                },
            },
            {
                "id": "https://openalex.org/W_ON",
                "display_name": "A graph placement methodology for fast chip design",
                "publication_year": 2021,
                "cited_by_count": 50,
                "relevance_score": 10.0,
                "abstract_inverted_index": {
                    "reinforcement": [0], "learning": [1], "macro": [2], "placement": [3],
                },
                "primary_location": {
                    "landing_page_url": "https://example.test/on-topic",
                    "source": {"id": "https://openalex.org/S137773608", "display_name": "Nature"},
                },
            },
        ],
        "meta": {"cost_usd": 0.001},
    }
    client = OpenAlexClient(
        ApiSettings(openalex_api_key2=OPENALEX_TEST_KEY_2),
        transport=lambda url, timeout: OpenAlexResponse(body=json.dumps(payload).encode(), headers={}),
    )

    def relevance_response(url, request, **kwargs):
        prompt = request["messages"][1]["content"]
        assert "[0] Paper title: Memristor neural network hardware" in prompt
        assert "[1] Paper title: A graph placement methodology for fast chip design" in prompt
        response = {
            "model": "R01",
            "choices": [{"message": {"content": json.dumps({"results": [
                {
                    "candidate_index": 0,
                    "is_ai_paper": True,
                    "ai_role": "central",
                    "ai_method_evidence": "neural network",
                    "addresses_problem": False,
                    "relation_to_problem": "adjacent",
                    "reason": "AI but unrelated",
                },
                {
                    "candidate_index": 1,
                    "is_ai_paper": True,
                    "ai_role": "central",
                    "ai_method_evidence": "reinforcement learning",
                    "addresses_problem": True,
                    "relation_to_problem": "core_subproblem",
                    "reason": "direct core subproblem",
                },
            ]})}}],
            "usage": {},
        }
        return json.dumps(response).encode()

    monkeypatch.setattr(searcher, "http_post_json", relevance_response)
    settings = ApiSettings(
        openalex_api_key2=OPENALEX_TEST_KEY_2,
        openrouter_api_key=CHAT_TEST_KEY,
        openrouter_model="R01",
        openrouter_review_model="R01",
    )

    hits = search_top_venue_ai_papers(
        "chip floorplanning PPA optimization",
        settings,
        use_deep_search=False,
        use_web_search=False,
        use_llm_filter=True,
        openalex_client=client,
    )

    assert [hit.title for hit in hits] == ["A graph placement methodology for fast chip design"]
    assert hits[0].relation_to_problem == "core_subproblem"


def test_public_search_batches_twenty_candidates_and_returns_top_three(monkeypatch) -> None:
    def work(index: int) -> dict:
        return {
            "id": f"https://openalex.org/W{index}",
            "display_name": f"AI paper {index}",
            "publication_year": 2025,
            "cited_by_count": 100 - index,
            "relevance_score": 100.0 - index,
            "abstract_inverted_index": {
                "machine": [0], "learning": [1], "target": [2], str(index): [3],
            },
            "primary_location": {
                "landing_page_url": f"https://example.test/paper-{index}",
                "source": {
                    "id": "https://openalex.org/S137773608",
                    "display_name": "Nature",
                },
            },
        }

    payload = {"results": [work(i) for i in range(25)], "meta": {"cost_usd": 0.001}}
    settings = ApiSettings(
        openalex_api_key2=OPENALEX_TEST_KEY_2,
        openrouter_api_key=CHAT_TEST_KEY,
        openrouter_model="R01",
        openrouter_review_model="R01",
    )
    client = OpenAlexClient(
        settings,
        transport=lambda url, timeout: OpenAlexResponse(
            body=json.dumps(payload).encode(), headers={},
        ),
    )
    requests: list[dict] = []

    def batch_response(url, request, **kwargs):
        requests.append(request)
        results = []
        for index in range(20):
            keep = index in {0, 1, 2}
            results.append({
                "candidate_index": index,
                "is_ai_paper": True,
                "ai_role": "central",
                "ai_method_evidence": "machine learning",
                "addresses_problem": keep,
                "relation_to_problem": "exact" if keep else "adjacent",
                "reason": "on topic" if keep else "not the target problem",
            })
        return json.dumps({
            "model": "R01",
            "choices": [{"message": {"content": json.dumps({"results": results})}}],
            "usage": {},
        }).encode()

    monkeypatch.setattr(searcher, "http_post_json", batch_response)

    trace: dict = {}
    hits = search_top_venue_ai_papers(
        "target scientific problem",
        settings,
        use_deep_search=False,
        use_web_search=False,
        openalex_client=client,
        trace=trace,
    )

    assert len(requests) == 1
    result_schema = requests[0]["response_format"]["json_schema"]["schema"]["properties"]["results"]
    assert result_schema["minItems"] == 20
    assert result_schema["maxItems"] == 20
    assert result_schema["items"]["properties"]["candidate_index"]["maximum"] == 19
    assert "[19] Paper title: AI paper 19" in requests[0]["messages"][1]["content"]
    assert "AI paper 20" not in requests[0]["messages"][1]["content"]
    assert [hit.title for hit in hits] == ["AI paper 0", "AI paper 1", "AI paper 2"]
    assert len(trace["candidate_pool_judgments"]) == 20
    assert trace["candidate_pool_judgments"][3]["addresses_problem"] is False
    assert trace["candidate_pool_judgments"][0]["ai_method_evidence"] == "machine learning"


def test_batch_relevance_reconciles_redundant_relation_without_retry(monkeypatch) -> None:
    hit = VenueHit(
        title="Ambiguous relation paper",
        url="https://example.test/paper",
        year=2025,
        venue="Nature",
        venue_tier="tier1",
        source_id="S1",
        cited_by_count=10,
        abstract="Uses machine learning on a related task.",
    )
    calls = 0

    def response(*args, **kwargs):
        nonlocal calls
        calls += 1
        return json.dumps({
            "model": "R01",
            "choices": [{"message": {"content": json.dumps({"results": [{
                "candidate_index": 0,
                "is_ai_paper": True,
                "ai_role": "central",
                "ai_method_evidence": "machine learning",
                "addresses_problem": False,
                "relation_to_problem": "core_subproblem",
                "reason": "Related but does not answer the queried problem.",
            }]})}}],
            "usage": {},
        }).encode()

    monkeypatch.setattr(searcher, "http_post_json", response)
    settings = ApiSettings(
        openrouter_api_key=CHAT_TEST_KEY,
        openrouter_model="R01",
        openrouter_review_model="R01",
        retries=0,
    )

    with item_audit("item") as audit:
        kept = searcher._filter_ai_papers_batch("target problem", [hit], settings)
        snapshot = audit.snapshot()

    assert kept == []
    assert calls == 1
    assert hit.relation_to_problem == "adjacent"
    assert hit.relevance_reason.startswith("[reconciled relation core_subproblem->adjacent")
    assert snapshot["llm"]["relevance_reconciliations"] == 1


def test_batch_relevance_fails_closed_on_ungrounded_or_noncentral_ai(monkeypatch) -> None:
    hits = [
        VenueHit(
            title="Seeded crystallization mechanism",
            url="https://example.test/crystallization",
            year=2025,
            venue="JACS",
            venue_tier="tier2",
            source_id="S1",
            cited_by_count=10,
            abstract="Molecular dynamics simulations reveal a nucleation mechanism.",
        ),
        VenueHit(
            title="Machine-learning interatomic potential",
            url="https://example.test/ml-potential",
            year=2025,
            venue="Nature",
            venue_tier="tier1",
            source_id="S2",
            cited_by_count=10,
            abstract="A machine-learning interatomic potential predicts the target property.",
        ),
    ]

    def response(*args, **kwargs):
        return json.dumps({
            "model": "R01",
            "choices": [{"message": {"content": json.dumps({"results": [
                {
                    "candidate_index": 0,
                    "is_ai_paper": True,
                    "ai_role": "supporting",
                    "ai_method_evidence": "Molecular dynamics simulations",
                    "addresses_problem": True,
                    "relation_to_problem": "exact",
                    "reason": "AI/ML is not the central methodology.",
                },
                {
                    "candidate_index": 1,
                    "is_ai_paper": True,
                    "ai_role": "central",
                    "ai_method_evidence": "machine-learning interatomic potential",
                    "addresses_problem": True,
                    "relation_to_problem": "exact",
                    "reason": "Machine learning is the primary predictive method.",
                },
            ]})}}],
            "usage": {},
        }).encode()

    monkeypatch.setattr(searcher, "http_post_json", response)
    settings = ApiSettings(
        openrouter_api_key=CHAT_TEST_KEY,
        openrouter_model="R01",
        openrouter_review_model="R01",
        retries=0,
    )

    with item_audit("ai-grounding") as audit:
        kept = searcher._filter_ai_papers_batch("target problem", hits, settings)

    assert [hit.title for hit in kept] == ["Machine-learning interatomic potential"]
    assert hits[0].is_ai_paper is False
    assert hits[0].relevance_reason.startswith("[reconciled is_ai_paper true->false")
    assert audit.snapshot()["llm"]["relevance_reconciliations"] == 1


def test_batch_relevance_repairs_cross_candidate_ai_evidence_from_own_abstract(
    monkeypatch,
) -> None:
    hit = VenueHit(
        title="Dislocation mobility in refractory alloys",
        url="https://example.test/ml-potential",
        year=2025,
        venue="Nature Communications",
        venue_tier="tier1",
        source_id="S1",
        cited_by_count=10,
        abstract="Simulations use a highly accurate machine-learning interatomic potential.",
    )

    def response(*args, **kwargs):
        return json.dumps({
            "model": "R01",
            "choices": [{"message": {"content": json.dumps({"results": [{
                "candidate_index": 0,
                "is_ai_paper": True,
                "ai_role": "central",
                "ai_method_evidence": "physics-informed statistical model",
                "addresses_problem": True,
                "relation_to_problem": "core_subproblem",
                "reason": "The ML potential is the primary simulation method.",
            }]})}}],
            "usage": {},
        }).encode()

    monkeypatch.setattr(searcher, "http_post_json", response)
    settings = ApiSettings(
        openrouter_api_key=CHAT_TEST_KEY,
        openrouter_model="R01",
        openrouter_review_model="R01",
        retries=0,
    )

    with item_audit("ai-evidence-repair") as audit:
        kept = searcher._filter_ai_papers_batch("target problem", [hit], settings)

    assert kept == [hit]
    assert hit.ai_method_evidence == "machine-learning"
    assert hit.relevance_reason.startswith("[reconciled ai_method_evidence")
    assert audit.snapshot()["llm"]["relevance_reconciliations"] == 1


def test_title_normalisation_deduplicates_preprint_and_publication() -> None:
    first = "3D-printed multilayer structures for high–numerical aperture metalenses"
    second = "3D Printed Multilayer Structures for High Numerical Aperture Metalenses"

    assert searcher._canonical_title_key(first) == searcher._canonical_title_key(second)


def test_candidate_cap_keeps_high_relevance_tier2_and_exact_beats_core(monkeypatch) -> None:
    def work(index: int) -> dict:
        return {
            "id": f"https://openalex.org/W{index}",
            "display_name": f"Tier1 core paper {index}",
            "publication_year": 2025,
            "cited_by_count": 100 - index,
            "relevance_score": 200.0 - index,
            "abstract_inverted_index": {"machine": [0], "learning": [1]},
            "primary_location": {
                "landing_page_url": f"https://example.test/core-{index}",
                "source": {
                    "id": "https://openalex.org/S137773608",
                    "display_name": "Nature",
                },
            },
        }

    definitive = {
        "id": "https://openalex.org/W_DEFINITIVE",
        "display_name": "Definitive specialist-level target result",
        "publication_year": 2024,
        "cited_by_count": 500,
        "relevance_score": 1000.0,
        "abstract_inverted_index": {
            "machine": [0], "learning": [1], "specialist": [2], "target": [3],
        },
        "primary_location": {
            "landing_page_url": "https://example.test/definitive",
            "source": {
                "id": "https://openalex.org/S172573765",
                "display_name": "JAMA",
            },
        },
    }
    payload = {
        "results": [work(index) for index in range(20)] + [definitive],
        "meta": {"cost_usd": 0.001},
    }
    client = OpenAlexClient(
        ApiSettings(openalex_api_key2=OPENALEX_TEST_KEY_2),
        transport=lambda url, timeout: OpenAlexResponse(
            body=json.dumps(payload).encode(), headers={},
        ),
    )

    def relevance_response(url, request, **kwargs):
        prompt = request["messages"][1]["content"]
        titles = re.findall(r"\[\d+\] Paper title: (.+)", prompt)
        assert len(titles) == 20
        assert titles[0] == "Definitive specialist-level target result"
        results = []
        for index, title in enumerate(titles):
            exact = title == "Definitive specialist-level target result"
            results.append({
                "candidate_index": index,
                "is_ai_paper": True,
                "ai_role": "central",
                "ai_method_evidence": "machine learning",
                "addresses_problem": True,
                "relation_to_problem": "exact" if exact else "core_subproblem",
                "reason": "exact stated task" if exact else "core subproblem",
            })
        return json.dumps({
            "model": "R01",
            "choices": [{"message": {"content": json.dumps({"results": results})}}],
            "usage": {},
        }).encode()

    monkeypatch.setattr(searcher, "http_post_json", relevance_response)
    settings = ApiSettings(
        openalex_api_key2=OPENALEX_TEST_KEY_2,
        openrouter_api_key=CHAT_TEST_KEY,
        openrouter_model="R01",
        openrouter_review_model="R01",
    )

    hits = search_top_venue_ai_papers(
        "specialist-level target task",
        settings,
        top_k=1,
        candidate_pool=20,
        use_deep_search=False,
        use_web_search=False,
        openalex_client=client,
    )

    assert [hit.title for hit in hits] == ["Definitive specialist-level target result"]
    assert hits[0].venue_tier == "tier2"
    assert hits[0].relation_to_problem == "exact"


def test_assessor_prompt_states_generic_level_boundaries() -> None:
    hit = VenueHit(
        title="Landmark AI result",
        url="https://example.test/landmark",
        year=2025,
        venue="Nature",
        venue_tier="tier1",
        source_id="S1",
        cited_by_count=500,
        abstract="The method reaches the stated task-level benchmark.",
        relation_to_problem="exact",
    )

    prompt = assessor._build_user_prompt(
        "target scientific task",
        "target domain",
        [(hit, "The method reaches the stated task-level benchmark.")],
    )

    assert "Relevance screening: exact" in prompt
    assert "Do not expand an 'including' clause" in prompt
    assert "regulatory approval" in prompt
    assert "single landmark" in prompt
    assert "popularity, citation count, adoption, scale, or the existence of multiple tools" in prompt
    assert "alternative routes to Level 5, not cumulative requirements" in prompt
    assert "no method dominates" in prompt
    assert "Tier2-only evaluation or benchmark papers" in prompt
    assert "critical named domain" in prompt
    assert "HARD CAPS (apply before choosing a level)" in prompt
    assert "EVERY retained on-topic candidate, without exception" in prompt
    assert "Do not apply this cap when any Tier1 exact or core_subproblem candidate remains" in prompt
    assert "do not infer definitive-benchmark status from venue prestige" in prompt
    assert "self-reported improvement over prior specialized tools" in prompt
    assert "the broad scientific problem remains unsolved does not by itself bar Level 4" in prompt


def test_batch_relevance_schema_error_retries_the_whole_batch(monkeypatch) -> None:
    payload = {
        "results": [
            {
                "id": "https://openalex.org/W1",
                "display_name": "Target AI paper",
                "publication_year": 2025,
                "cited_by_count": 10,
                "relevance_score": 10.0,
                "abstract_inverted_index": {"machine": [0], "learning": [1]},
                "primary_location": {
                    "landing_page_url": "https://example.test/target",
                    "source": {
                        "id": "https://openalex.org/S137773608",
                        "display_name": "Nature",
                    },
                },
            },
        ],
        "meta": {"cost_usd": 0.001},
    }
    settings = ApiSettings(
        openalex_api_key2=OPENALEX_TEST_KEY_2,
        openrouter_api_key=CHAT_TEST_KEY,
        openrouter_model="R01",
        openrouter_review_model="R01",
        retries=1,
    )
    client = OpenAlexClient(
        settings,
        transport=lambda url, timeout: OpenAlexResponse(
            body=json.dumps(payload).encode(), headers={},
        ),
    )
    responses = iter([
        {"is_ai_paper": True, "addresses_problem": True},
        {"results": [{
            "candidate_index": 0,
            "is_ai_paper": True,
            "ai_role": "central",
            "ai_method_evidence": "machine learning",
            "addresses_problem": True,
            "relation_to_problem": "exact",
            "reason": "directly on topic",
        }]},
    ])
    requests = 0

    def batch_response(*args, **kwargs):
        nonlocal requests
        requests += 1
        return json.dumps({
            "model": "R01",
            "choices": [{"message": {"content": json.dumps(next(responses))}}],
            "usage": {},
        }).encode()

    monkeypatch.setattr(searcher, "http_post_json", batch_response)
    monkeypatch.setattr(
        searcher,
        "call_with_retry",
        lambda fn, **kwargs: call_with_retry(fn, sleep=lambda _: None, **kwargs),
    )

    with item_audit("batch-schema-retry") as audit:
        hits = search_top_venue_ai_papers(
            "target scientific problem",
            settings,
            use_deep_search=False,
            use_web_search=False,
            openalex_client=client,
        )

    assert requests == 2
    assert [hit.title for hit in hits] == ["Target AI paper"]
    assert audit.snapshot()["llm"]["retries"] == 1


def test_public_search_does_not_count_corrections_as_independent_papers() -> None:
    def work(work_id: str, title: str) -> dict:
        return {
            "id": f"https://openalex.org/{work_id}",
            "display_name": title,
            "publication_year": 2022,
            "cited_by_count": 10,
            "relevance_score": 10.0,
            "abstract_inverted_index": {"reinforcement": [0], "learning": [1]},
            "primary_location": {
                "landing_page_url": f"https://example.test/{work_id}",
                "source": {
                    "id": "https://openalex.org/S137773608",
                    "display_name": "Nature",
                },
            },
        }

    payload = {
        "results": [
            work("W_MAIN", "A graph placement methodology for fast chip design"),
            work("W_CORR", "Author Correction: A graph placement methodology for fast chip design"),
        ],
        "meta": {"cost_usd": 0.001},
    }
    settings = ApiSettings(openalex_api_key2=OPENALEX_TEST_KEY_2)
    client = OpenAlexClient(
        settings,
        transport=lambda url, timeout: OpenAlexResponse(
            body=json.dumps(payload).encode(), headers={},
        ),
    )

    hits = search_top_venue_ai_papers(
        "chip floorplanning",
        settings,
        use_deep_search=False,
        use_web_search=False,
        use_llm_filter=False,
        openalex_client=client,
    )

    assert [hit.title for hit in hits] == [
        "A graph placement methodology for fast chip design",
    ]


def test_solved_query_planner_returns_two_seeded_queries(monkeypatch) -> None:
    requests: list[dict] = []

    def planner_response(url, request, **kwargs):
        requests.append(request)
        return json.dumps({
            "model": "R01",
            "choices": [{"message": {"content": json.dumps({
                "queries": [
                    "protein structure prediction machine learning",
                    "amino acid sequence neural network folding",
                ],
            })}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }).encode()

    monkeypatch.setattr(deep_searcher, "http_post_json", planner_response)
    settings = ApiSettings(
        openrouter_api_key=CHAT_TEST_KEY,
        deep_search_model="R01",
        solved_seed=20260807,
        judge_thinking=False,
    )

    queries = deep_searcher._plan_search_queries(
        "Predicting protein structure from amino acid sequence", settings,
    )

    assert queries == [
        "protein structure prediction machine learning",
        "amino acid sequence neural network folding",
    ]
    assert len(requests) == 1
    assert requests[0]["seed"] == 20260807
    assert requests[0]["chat_template_kwargs"] == {"enable_thinking": False}


def test_solved_deep_search_runs_fixed_tier_and_broad_lanes(monkeypatch) -> None:
    monkeypatch.setattr(
        deep_searcher,
        "_plan_search_queries",
        lambda problem, settings: [
            "target problem machine learning",
            "target task neural network",
        ],
    )
    calls: list[tuple[str, bool, bool]] = []

    def fake_fetch(query, settings, *, broad=False, **kwargs):
        calls.append((query, broad, kwargs.get("require_abstract", True)))
        suffix = f"{len(calls)}"
        return [VenueHit(
            title=f"paper-{suffix}",
            url=f"https://example.test/{suffix}",
            year=2025,
            venue="Specialist Journal" if broad else "Nature",
            venue_tier="other" if broad else "tier1",
            source_id=f"S{suffix}",
            cited_by_count=10,
            abstract="machine learning addresses the target task",
            raw={"id": f"https://openalex.org/W{suffix}"},
        )]

    monkeypatch.setattr(deep_searcher, "_fetch_candidates", fake_fetch)
    settings = ApiSettings(
        openrouter_api_key=CHAT_TEST_KEY,
        openalex_api_key2=OPENALEX_TEST_KEY_2,
    )

    trace: dict = {}
    hits = deep_searcher.run_deep_search(
        "target problem", settings, candidate_limit=20, trace=trace,
    )

    assert calls == [
        ("target problem machine learning", False, False),
        ("target problem machine learning", True, True),
        ("target task neural network", False, False),
        ("target task neural network", True, True),
    ]
    assert [hit.title for hit in hits] == ["paper-1", "paper-2", "paper-3", "paper-4"]
    assert [hit.retrieval_rank for hit in hits] == [1, 2, 3, 4]
    assert trace["query_plan"] == [
        "target problem machine learning",
        "target task neural network",
    ]
    assert len(trace["lanes"]) == 4


def test_fulltext_excerpts_are_keyed_by_paper_not_shared_venue(monkeypatch) -> None:
    hits = [
        VenueHit(
            title="Science paper one", url="https://doi.org/10.1/one", year=2024,
            venue="Science", venue_tier="tier1", source_id="S3880285",
            cited_by_count=5, abstract="one", doi="https://doi.org/10.1/one",
        ),
        VenueHit(
            title="Science paper two", url="https://doi.org/10.1/two", year=2025,
            venue="Science", venue_tier="tier1", source_id="S3880285",
            cited_by_count=6, abstract="two", doi="https://doi.org/10.1/two",
        ),
    ]
    monkeypatch.setattr(
        pipeline,
        "fetch_paper_excerpt",
        lambda hit, **kwargs: f"fulltext for {hit.title}",
    )

    excerpts = pipeline._fetch_excerpts_parallel(
        hits,
        fulltext_max_chars=6000,
        timeout=1,
        subfield="test",
        settings=ApiSettings(),
        workers=2,
    )

    assert excerpts == {
        hits[0].evidence_key(): "fulltext for Science paper one",
        hits[1].evidence_key(): "fulltext for Science paper two",
    }


def test_other_venue_evidence_is_preserved_for_level_two(monkeypatch) -> None:
    hit = VenueHit(
        title="Initial specialist AI attempt",
        url="https://example.test/initial",
        year=2024,
        venue="Specialist Journal",
        venue_tier="other",
        source_id="S_OTHER",
        cited_by_count=3,
        abstract="A machine-learning attempt on the exact task.",
        relation_to_problem="exact",
    )
    monkeypatch.setattr(assessor, "_llm_assess", lambda *args, **kwargs: {
        "solved_level": 2,
        "key_paper_url": hit.url,
        "reasoning": "A credible initial attempt exists outside top venues.",
        "missing_evidence": ["top-venue validation"],
        "confidence": 0.7,
    })

    result = assess_problem(
        cluster_rank=1,
        canonical_problem="target task",
        domain="target domain",
        hits=[hit],
        excerpts={hit.evidence_key(): "fulltext"},
        settings=ApiSettings(openrouter_api_key=CHAT_TEST_KEY),
    )

    assert result.solved_level == 2
    assert result.tier1_hits == []
    assert result.tier2_hits == []
    assert [paper["title"] for paper in result.other_hits] == [
        "Initial specialist AI attempt",
    ]


def test_pipeline_reuses_frozen_evidence_packet_after_assessor_failure(
    tmp_path, monkeypatch,
) -> None:
    input_path = tmp_path / "clusters.json"
    input_path.write_text(json.dumps([{
        "rank": 1,
        "item_id": "item-one",
        "canonical_problem": "Target problem",
        "domain": "Target domain",
    }]))
    hit = VenueHit(
        title="Target paper",
        url="https://example.test/paper",
        year=2025,
        venue="Nature",
        venue_tier="tier1",
        source_id="S1",
        cited_by_count=10,
        abstract="machine learning solves the target",
        raw={"id": "https://openalex.org/W1"},
    )
    search_calls = 0

    def fake_search(*args, **kwargs):
        nonlocal search_calls
        search_calls += 1
        trace = kwargs.get("trace")
        if trace is not None:
            trace.update({"query_plan": ["target machine learning"], "lanes": []})
        return [hit]

    monkeypatch.setattr(pipeline, "search_top_venue_ai_papers", fake_search)
    monkeypatch.setattr(
        pipeline,
        "_fetch_excerpts_parallel",
        lambda *args, **kwargs: {hit.evidence_key(): "frozen fulltext"},
    )
    monkeypatch.setattr(
        pipeline,
        "assess_problem",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("assessor failed")),
    )
    client = OpenAlexClient(
        ApiSettings(openalex_api_key2=OPENALEX_TEST_KEY_2),
        transport=lambda url, timeout: OpenAlexResponse(
            body=b'{"results": [], "meta": {}}', headers={},
        ),
    )
    output_dir = tmp_path / "run"

    with pytest.raises(RuntimeError, match="AI solution review incomplete"):
        run_pipeline(
            input_clusters=str(input_path),
            output_dir=output_dir,
            use_llm=False,
            use_web_search=False,
            use_deep_search=False,
            settings=ApiSettings(openalex_api_key2=OPENALEX_TEST_KEY_2),
            openalex_client=client,
        )
    first = json.loads((output_dir / "progress.json").read_text())
    assert first["status"] == "incomplete"
    packet_lines = (output_dir / "evidence_packets.jsonl").read_text().splitlines()
    assert len(packet_lines) == 1
    packet = json.loads(packet_lines[0])
    assert packet["item_id"] == "item-one"
    assert packet["selected_candidates"][0]["excerpt_sha256"]

    def successful_assessment(**kwargs):
        assert kwargs["hits"][0].title == "Target paper"
        assert kwargs["excerpts"][kwargs["hits"][0].evidence_key()] == "frozen fulltext"
        return SolvedAssessment(
            cluster_rank=1,
            canonical_problem="Target problem",
            domain="Target domain",
            solved_level=4,
            solved_label="Major Progress",
            tier1_hits=[kwargs["hits"][0].to_dict()],
            item_id="item-one",
        )

    monkeypatch.setattr(pipeline, "assess_problem", successful_assessment)
    second = run_pipeline(
        input_clusters=str(input_path),
        output_dir=output_dir,
        resume_run_id=first["run_id"],
        use_llm=False,
        use_web_search=False,
        use_deep_search=False,
        settings=ApiSettings(openalex_api_key2=OPENALEX_TEST_KEY_2),
        openalex_client=client,
    )

    assert second["counts"]["total"] == 1
    assert search_calls == 1
    assert len((output_dir / "evidence_packets.jsonl").read_text().splitlines()) == 1


def test_pipeline_replays_external_evidence_without_openalex_or_search(
    tmp_path, monkeypatch,
) -> None:
    input_path = tmp_path / "clusters.json"
    input_path.write_text(json.dumps([{
        "rank": 1,
        "item_id": "item-one",
        "canonical_problem": "Target problem",
        "domain": "Target domain",
    }]))
    hit = VenueHit(
        title="Frozen paper",
        url="https://example.test/frozen",
        year=2025,
        venue="Nature",
        venue_tier="tier1",
        source_id="S1",
        cited_by_count=10,
        abstract="machine learning solves the target",
        raw={"id": "https://openalex.org/W1"},
    )
    source_packet = pipeline._build_evidence_packet(
        identity="item-one",
        item_id="item-one",
        cluster_rank=1,
        problem="Target problem",
        domain="Target domain",
        search_trace={"query_plan": ["target machine learning", "target neural network"]},
        hits=[hit],
        excerpts={hit.evidence_key(): "frozen fulltext"},
    )
    evidence_source = tmp_path / "source_evidence.jsonl"
    evidence_source.write_text(json.dumps(source_packet) + "\n")

    def no_openalex(url: str, timeout: float) -> OpenAlexResponse:
        raise AssertionError("OpenAlex must not be called during frozen replay")

    monkeypatch.setattr(
        pipeline,
        "search_top_venue_ai_papers",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("search must not run during frozen replay")
        ),
    )

    def replay_assessment(**kwargs):
        assert kwargs["hits"][0].title == "Frozen paper"
        assert kwargs["excerpts"][kwargs["hits"][0].evidence_key()] == "frozen fulltext"
        return SolvedAssessment(
            cluster_rank=1,
            canonical_problem="Target problem",
            domain="Target domain",
            solved_level=4,
            solved_label="Major Progress",
            tier1_hits=[kwargs["hits"][0].to_dict()],
            item_id="item-one",
        )

    monkeypatch.setattr(pipeline, "assess_problem", replay_assessment)
    client = OpenAlexClient(
        ApiSettings(openalex_api_key2=OPENALEX_TEST_KEY_2), transport=no_openalex,
    )
    output_dir = tmp_path / "replay"
    result = run_pipeline(
        input_clusters=str(input_path),
        output_dir=output_dir,
        use_llm=False,
        settings=ApiSettings(openalex_api_key2=OPENALEX_TEST_KEY_2),
        openalex_client=client,
        evidence_input=evidence_source,
    )

    assessment = json.loads((output_dir / "solved_assessments.jsonl").read_text())
    progress = json.loads((output_dir / "progress.json").read_text())
    assert result["counts"]["total"] == 1
    assert assessment["runtime_metrics"]["openalex"]["requests"] == 0
    assert progress["config"]["evidence_mode"] == "frozen_replay"
    assert (output_dir / "evidence_packets.jsonl").read_text() == evidence_source.read_text()


def test_query_plan_is_frozen_before_openalex_and_reused_on_resume(
    tmp_path, monkeypatch,
) -> None:
    input_path = tmp_path / "clusters.json"
    input_path.write_text(json.dumps([{
        "rank": 1,
        "item_id": "item-one",
        "canonical_problem": "Target problem",
        "domain": "Target domain",
    }]))
    planner_calls = 0

    def fixed_plan(problem, settings):
        nonlocal planner_calls
        planner_calls += 1
        return ["target machine learning", "target neural network"]

    fetch_calls = 0

    def interrupted_fetch(*args, **kwargs):
        nonlocal fetch_calls
        fetch_calls += 1
        if fetch_calls == 1:
            raise NetworkUnavailableError("interrupted after query planning")
        return []

    monkeypatch.setattr(deep_searcher, "_plan_search_queries", fixed_plan)
    monkeypatch.setattr(deep_searcher, "_fetch_candidates", interrupted_fetch)
    client = OpenAlexClient(
        ApiSettings(openalex_api_key2=OPENALEX_TEST_KEY_2),
        transport=lambda url, timeout: OpenAlexResponse(
            body=b'{"results": [], "meta": {}}', headers={},
        ),
    )
    settings = ApiSettings(
        openalex_api_key2=OPENALEX_TEST_KEY_2, openrouter_api_key=CHAT_TEST_KEY,
    )
    output_dir = tmp_path / "run"

    with pytest.raises(NetworkUnavailableError):
        run_pipeline(
            input_clusters=str(input_path), output_dir=output_dir,
            use_llm=False, settings=settings, openalex_client=client,
        )
    assert len((output_dir / "query_plans.jsonl").read_text().splitlines()) == 1

    monkeypatch.setattr(
        deep_searcher,
        "_plan_search_queries",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("planner must not run again after resume")
        ),
    )
    result = run_pipeline(
        input_clusters=str(input_path), output_dir=output_dir,
        resume_run_id="resume-id", use_llm=False,
        settings=settings, openalex_client=client,
    )

    assert result["counts"]["total"] == 1
    assert planner_calls == 1
    assert len((output_dir / "query_plans.jsonl").read_text().splitlines()) == 1
