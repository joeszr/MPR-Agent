"""OpenAI-compatible client: retry policy, auth failures and malformed tool arguments."""

import httpx
import pytest

from rf_copilot.llm import client as client_module
from rf_copilot.llm.client import LLMError, Message, OpenAICompatibleClient

OK = {'choices': [{'message': {'content': '好的'}}], 'usage': {'prompt_tokens': 3}}


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(client_module.time, 'sleep', lambda _seconds: None)


def _client(responses: list):
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        item = responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    llm = OpenAICompatibleClient('https://llm.invalid/v1', 'test-key', 'm',
                                 transport=httpx.MockTransport(handler))
    return llm, calls


def _ask(llm):
    return llm.complete([Message(role='user', content='hi')])


@pytest.mark.parametrize('first', [httpx.Response(429), httpx.Response(503),
                                   httpx.ConnectError('down')])
def test_transient_failure_is_retried_once(first):
    llm, calls = _client([first, httpx.Response(200, json=OK)])
    assert _ask(llm).text == '好的'
    assert len(calls) == 2


def test_second_transient_failure_gives_up():
    llm, calls = _client([httpx.Response(500), httpx.Response(500)])
    with pytest.raises(LLMError, match='HTTP 500'):
        _ask(llm)
    assert len(calls) == 2


@pytest.mark.parametrize('status', [401, 403])
def test_auth_failure_is_not_retried(status):
    llm, calls = _client([httpx.Response(status), httpx.Response(200, json=OK)])
    with pytest.raises(LLMError, match='authentication failed'):
        _ask(llm)
    assert len(calls) == 1


def test_malformed_completion_raises():
    llm, _ = _client([httpx.Response(200, json={'unexpected': True})])
    with pytest.raises(LLMError, match='malformed completion'):
        _ask(llm)


def test_invalid_tool_argument_json_does_not_crash():
    body = {'choices': [{'message': {'content': None, 'tool_calls': [
        {'id': 'c1', 'function': {'name': 'search_knowledge', 'arguments': '{not json'}}]}}]}
    llm, _ = _client([httpx.Response(200, json=body)])
    reply = _ask(llm)
    assert reply.tool_calls[0].name == 'search_knowledge'
    assert reply.tool_calls[0].arguments == {}


def test_request_carries_temperature_and_max_tokens():
    import json
    llm, calls = _client([httpx.Response(200, json=OK)])
    _ask(llm)
    body = json.loads(calls[0].content)
    assert body['temperature'] == 0.0 and body['max_tokens'] == 1024


def test_extra_body_is_sent_but_cannot_replace_the_conversation():
    import json

    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json=OK)

    llm = OpenAICompatibleClient(
        'https://llm.invalid/v1', 'test-key', 'm', transport=httpx.MockTransport(handler),
        extra_body={'thinking': {'type': 'disabled'}, 'model': 'other'})
    _ask(llm)
    body = json.loads(calls[0].content)
    assert body['thinking'] == {'type': 'disabled'}
    assert body['model'] == 'm' and body['messages'][0]['content'] == 'hi'
