from __future__ import annotations

import secrets
import importlib.util, json, sys
from pathlib import Path
from unittest.mock import patch
import pytest
from aiproblem_founder.shared.settings import ApiSettings, _mask_secret
from aiproblem_founder.shared.http_utils import _public_llm_payload, _check_llm_identity, ExactModelMismatch, sanitize_diagnostic

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from release_common import configuration
from check_release import inspect

OPENALEX_TEST_KEY = secrets.token_hex(16)


def test_credentials_are_fully_masked():
    secret=secrets.token_hex(16)
    assert _mask_secret(secret)=='********'
    message=f'Authorization: Bearer {secret}; https' + f'://user:{secret}@example.org/v1?api_key={secret}'
    assert secret not in sanitize_diagnostic(message,secrets=[secret])
    url='https'+'://name:'+secret+'@example.org/v1?api_key='+secret
    assert secret not in json.dumps(ApiSettings(openrouter_endpoint=url,openrouter_api_key=secret).masked_dict())

def test_exact_model_identity():
    payload={'model':'requested','messages':[]}
    assert _check_llm_identity(payload,b'{"model":"requested"}')
    with pytest.raises(ExactModelMismatch):_check_llm_identity(payload,b'{"model":"different"}')
    with pytest.raises(ExactModelMismatch):_check_llm_identity(payload,b'{}')

def test_parameter_policy_is_explicit(monkeypatch):
    p={'model':'m','messages':[],'temperature':0,'max_tokens':10}
    monkeypatch.delenv('AIPROBLEM_LLM_OMIT_PARAMETERS',raising=False)
    assert _public_llm_payload(p)==p
    monkeypatch.setenv('AIPROBLEM_LLM_OMIT_PARAMETERS','temperature,max_tokens')
    assert _public_llm_payload(p)=={'model':'m','messages':[]}
    assert 'temperature' in p
    monkeypatch.setenv('AIPROBLEM_LLM_OMIT_PARAMETERS','response_format')
    schema_payload={**p,'response_format':{'type':'json_schema','json_schema':{'schema':{'type':'object','required':['queries']}}}}
    converted=_public_llm_payload(schema_payload)
    assert 'queries' in converted['messages'][0]['content'] and 'response_format' not in converted
    assert schema_payload['messages']==[]
    monkeypatch.setenv('AIPROBLEM_LLM_OMIT_PARAMETERS','model')
    with pytest.raises(ValueError):_public_llm_payload(p)

def test_missing_configuration_fails_before_network(tmp_path,monkeypatch):
    with pytest.raises(ValueError,match='file missing'):configuration(tmp_path/'missing')
    env=tmp_path/'private.env';env.write_text('AIPROBLEM_OPENROUTER_API_KEY=\n')
    with pytest.raises(ValueError,match='Required configuration'):configuration(env)

def test_discovery_retries_are_bounded():
    from aiproblem_founder.agent1.extract import _call_openrouter_batch_retry_forever
    with patch('aiproblem_founder.agent1.extract._call_openrouter_batch',return_value=None) as call, patch('aiproblem_founder.agent1.extract.time.sleep'), patch('aiproblem_founder.agent1.extract.write_stage'):
        with pytest.raises(RuntimeError,match='3 attempts'):_call_openrouter_batch_retry_forever([object()],'d',ApiSettings())
        assert call.call_count==3

@pytest.mark.parametrize('status',[400,401,403])
def test_http_auth_errors_fail_immediately(status):
    import requests
    from aiproblem_founder.agent1.ranker import _call_openrouter_score_batch_retry_forever
    response=requests.Response();response.status_code=status
    error=requests.HTTPError('authentication error',response=response)
    class Cluster:
        candidates=[]
    with patch('aiproblem_founder.agent1.ranker._format_score_cluster',return_value='question'),patch('aiproblem_founder.shared.http_utils.http_post_json',side_effect=error) as call:
        with pytest.raises(RuntimeError,match=f'HTTP {status}'):_call_openrouter_score_batch_retry_forever([Cluster()],ApiSettings())
        assert call.call_count==1

def test_scanner_rejects_private_files_and_secrets(tmp_path):
    secret=('sk' + '-' + secrets.token_hex(16)).encode()
    (tmp_path/'.env').write_bytes(b'API_KEY='+secret)
    result=inspect(tmp_path,[secret])
    assert {r['category'] for r in result['findings']} >= {'excluded_file','provider_key','known_credential'}
    assert secret.decode() not in json.dumps(result)

def test_real_samples_preserve_grouping():
    import pandas as pd
    d=pd.read_csv(ROOT/'examples/micropiled_curves.csv')
    assert d.curve_id.nunique()==6 and d.groupby('curve_id').q_over_cu.nunique().min()>1
    ae=pd.read_csv(ROOT/'examples/acoustic_emission.csv')
    assert all(set(g.role)=={'reference','query'} for _,g in ae.groupby('region'))

def test_one_openalex_key_is_sufficient():
    from aiproblem_founder.solved_agent.openalex_client import OpenAlexClient
    client=OpenAlexClient(ApiSettings(openalex_api_key=OPENALEX_TEST_KEY))
    assert len(client._keys)==1

def test_exception_logging_redacts_environment_secrets(monkeypatch):
    import logging,io
    from aiproblem_founder.shared.http_utils import install_safe_logging
    secret=secrets.token_hex(16)
    monkeypatch.setenv('AIPROBLEM_OPENROUTER_API_KEY',secret)
    stream=io.StringIO();handler=logging.StreamHandler(stream)
    logger=logging.getLogger('release-test');logger.addHandler(handler)
    previous=logging.getLogRecordFactory()
    try:
        install_safe_logging()
        try:raise RuntimeError('Provider echoed '+secret)
        except RuntimeError:logger.exception('Authorization: Bearer %s',secret)
    finally:
        logger.removeHandler(handler);logging.setLogRecordFactory(previous)
    assert secret not in stream.getvalue()
    assert 'redacted' in stream.getvalue()

def test_network_failure_exits_safely(monkeypatch,capsys):
    from release_common import safe_main
    from aiproblem_founder.shared.http_utils import http_post_json
    import requests
    secret=secrets.token_hex(16)
    monkeypatch.setenv('AIPROBLEM_OPENROUTER_API_KEY',secret)
    with patch('requests.post',side_effect=requests.ConnectionError('network unavailable '+secret)) as call:
        with pytest.raises(SystemExit) as exc:
            safe_main(lambda:http_post_json('http://127.0.0.1:1/v1/chat/completions',
                {'model':'m','messages':[]},headers={'Authorization':f'Bearer {secret}'},timeout=.1))
    assert exc.value.code==1 and call.call_count==1
    assert secret not in capsys.readouterr().err

def test_missing_input_exits_before_api(tmp_path):
    import subprocess
    p=subprocess.run([sys.executable,str(ROOT/'scripts/run_pipeline.py'),'--input-clusters',str(tmp_path/'absent'),
        '--output-dir',str(tmp_path/'out')],capture_output=True,text=True)
    assert p.returncode==1 and 'Input clusters' in p.stderr
    assert not (tmp_path/'out').exists()


def test_planning_label_verifies_wire_identity_and_keeps_public_metadata(monkeypatch):
    from aiproblem_founder.benchmark_agent.r5_llm import preflight_exact_model, strict_chat_json
    from aiproblem_founder.benchmark_agent.r5_io import R5DataError

    identifier = "local-test-model"
    monkeypatch.setenv("AIPROBLEM_MODEL_M01", identifier)
    settings = ApiSettings(openrouter_endpoint="https://example.test/v1/chat/completions")
    registry = lambda *args, **kwargs: json.dumps({"data": [{"id": identifier}]}).encode()
    verified = preflight_exact_model("M01", settings, get_fn=registry)
    assert verified == {"verification_method": "models_registry", "model": "M01"}

    def transport(endpoint, payload, **kwargs):
        assert payload["model"] == identifier
        return json.dumps({"model": identifier, "provider": "test-provider",
                           "id": "test-request", "usage": {"total_tokens": 12},
                           "choices": [{"message": {"content": "{}"}}]}).encode()

    _, metadata = strict_chat_json(model="M01", system_prompt="format", user_prompt="question",
                                   settings=settings, max_tokens=10, retries=0, post_fn=transport)
    assert metadata["returned_model"] == "M01" and metadata["usage"] == {"total_tokens": 12}
    assert identifier not in json.dumps(metadata)
    assert "provider" not in metadata and "request_id" not in metadata
    with pytest.raises(R5DataError, match="not advertised"):
        preflight_exact_model("M01", settings, get_fn=lambda *args, **kwargs: b'{"data":[{"id":"other"}]}')
    monkeypatch.delenv("AIPROBLEM_MODEL_M01")
    with pytest.raises(R5DataError, match="AIPROBLEM_MODEL_M01"):
        preflight_exact_model("M01", settings, get_fn=registry)
