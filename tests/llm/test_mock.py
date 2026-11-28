"""Mock LLM mode: scripted decisions behind the real tool runner, and startup validation."""

import pytest
from pydantic import ValidationError

from rf_copilot.config.settings import Settings
from rf_copilot.llm.client import Message
from rf_copilot.llm.mock import MockLLM, MockScript, load_script

ROOT_URL = 'postgresql+psycopg://rf_copilot:secret@127.0.0.1:5432/rf_copilot'


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    # Settings also reads ./.env; run from an empty directory so a developer's live
    # configuration (e.g. RF_LLM_MODE=live in the project .env) cannot leak into these tests.
    monkeypatch.chdir(tmp_path)
    for name in ('RF_LLM_MODE', 'LLM_BASE_URL', 'LLM_API_KEY', 'LLM_MODEL',
                 'LLM_UNIT_PRICE_PER_1M', 'LLM_OUTPUT_PRICE_PER_1M', 'LLM_MONTHLY_BUDGET',
                 'LLM_TEMPERATURE', 'LLM_MAX_TOKENS', 'LLM_TIMEOUT_S', 'LLM_EXTRA_BODY'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('DATABASE_URL', ROOT_URL)


@pytest.fixture
def script_payload():
    return {
        'version': 1,
        'default': [{'say': '请把问题说得更具体一些。'}],
        'rules': [
            {'match': ['EVM', '256QAM'],
             'steps': [{'tool': 'search_knowledge', 'args': {'query': '256QAM EVM'}},
                       {'say': '256QAM 的 EVM 要求见引用的规范条款。'}]},
            {'match': ['提交', '仿真'],
             'steps': [{'tool': 'submit_simulation', 'args': {'configs': [{'rb_count': 1}]}},
                       {'tool': 'get_experiment', 'args': {'job_id': '$last_job_id'}},
                       {'say': '已提交并查询到结果。'}]},
        ],
    }


def _question(text: str) -> list[Message]:
    return [Message(role='system', content='system prompt'),
            Message(role='user', content=text)]


def test_mock_mode_needs_no_llm_config():
    settings = Settings()
    assert settings.llm_mode == 'mock'


def test_empty_optional_llm_variables_are_treated_as_unset(monkeypatch):
    # docker compose passes unset optional variables as empty strings.
    for name in ('LLM_BASE_URL', 'LLM_API_KEY', 'LLM_MODEL', 'LLM_UNIT_PRICE_PER_1M'):
        monkeypatch.setenv(name, '')
    settings = Settings()
    assert settings.llm_mode == 'mock' and settings.llm_unit_price_per_1m is None


def test_live_mode_with_empty_variables_still_names_them(monkeypatch):
    monkeypatch.setenv('RF_LLM_MODE', 'live')
    for name in ('LLM_BASE_URL', 'LLM_API_KEY', 'LLM_MODEL', 'LLM_UNIT_PRICE_PER_1M'):
        monkeypatch.setenv(name, '')
    with pytest.raises(ValueError, match='LLM_UNIT_PRICE_PER_1M'):
        Settings()


def test_live_mode_requires_config(monkeypatch):
    monkeypatch.setenv('RF_LLM_MODE', 'live')
    with pytest.raises(ValidationError, match='LLM_API_KEY'):
        Settings()


def test_live_mode_names_every_missing_setting(monkeypatch):
    monkeypatch.setenv('RF_LLM_MODE', 'live')
    monkeypatch.setenv('LLM_API_KEY', 'sk-test')
    with pytest.raises(ValidationError) as excinfo:
        Settings()
    message = str(excinfo.value)
    assert 'LLM_BASE_URL' in message and 'LLM_MODEL' in message


def test_live_mode_accepts_complete_config(monkeypatch):
    monkeypatch.setenv('RF_LLM_MODE', 'live')
    monkeypatch.setenv('LLM_BASE_URL', 'https://example.test/v1')
    monkeypatch.setenv('LLM_API_KEY', 'sk-test')
    monkeypatch.setenv('LLM_MODEL', 'demo-model')
    monkeypatch.setenv('LLM_UNIT_PRICE_PER_1M', '2.5')
    monkeypatch.setenv('LLM_MONTHLY_BUDGET', '20')
    settings = Settings()
    assert settings.llm_mode == 'live' and settings.llm_model == 'demo-model'
    assert settings.llm_temperature == 0.0 and settings.llm_max_tokens == 1024
    assert settings.llm_timeout_s == 60.0


def test_live_mode_requires_a_monthly_budget(monkeypatch):
    monkeypatch.setenv('RF_LLM_MODE', 'live')
    monkeypatch.setenv('LLM_BASE_URL', 'https://example.test/v1')
    monkeypatch.setenv('LLM_API_KEY', 'sk-test')
    monkeypatch.setenv('LLM_MODEL', 'demo-model')
    monkeypatch.setenv('LLM_UNIT_PRICE_PER_1M', '2.5')
    with pytest.raises(ValueError, match='LLM_MONTHLY_BUDGET'):
        Settings()


def test_unknown_mode_is_rejected(monkeypatch):
    monkeypatch.setenv('RF_LLM_MODE', 'offline')
    with pytest.raises(ValidationError, match='RF_LLM_MODE'):
        Settings()


def test_script_must_end_with_a_message(script_payload):
    broken = dict(script_payload)
    broken['rules'] = [{'match': ['EVM'],
                        'steps': [{'tool': 'search_knowledge', 'args': {'query': 'q'}}]}]
    with pytest.raises(ValueError, match='say'):
        MockScript.model_validate(broken)


def test_script_rejects_unknown_tool(script_payload):
    broken = dict(script_payload)
    broken['default'] = [{'tool': 'delete_everything', 'args': {}}]
    with pytest.raises(ValueError, match='delete_everything'):
        MockScript.model_validate(broken)


def test_mock_llm_returns_tool_call_then_message(script_payload):
    llm = MockLLM(MockScript.model_validate(script_payload))
    first = llm.complete(_question('256QAM 的 EVM 要求?'), [])
    assert [call.name for call in first.tool_calls] == ['search_knowledge']
    assert first.tool_calls[0].arguments == {'query': '256QAM EVM'}

    history = _question('256QAM 的 EVM 要求?') + [
        Message(role='assistant', content='', tool_calls=first.tool_calls),
        Message(role='tool', content='{"status": "ok"}', tool_call_id=first.tool_calls[0].id),
    ]
    second = llm.complete(history, [])
    assert second.tool_calls == [] and 'EVM' in second.text


def test_mock_llm_repeats_the_final_message(script_payload):
    llm = MockLLM(MockScript.model_validate(script_payload))
    history = _question('256QAM 的 EVM 要求?') + [
        Message(role='assistant', content='', tool_calls=[]),
        Message(role='assistant', content='第一版结论'),
    ]
    reply = llm.complete(history, [])
    assert reply.tool_calls == [] and reply.text.strip()


def test_unmatched_question_uses_the_default_script(script_payload):
    llm = MockLLM(MockScript.model_validate(script_payload))
    reply = llm.complete(_question('今天天气怎么样'), [])
    assert reply.tool_calls == [] and '具体' in reply.text


def _finished_turn(question: str, llm: MockLLM) -> list[Message]:
    history = _question(question)
    first = llm.complete(history, [])
    history += [Message(role='assistant', content='', tool_calls=first.tool_calls),
                Message(role='tool', content='{"status": "ok"}', tool_call_id=first.tool_calls[0].id)]
    return history + [Message(role='assistant', content=llm.complete(history, []).text)]


def test_second_question_in_a_session_gets_its_own_rule(script_payload):
    llm = MockLLM(MockScript.model_validate(script_payload))
    history = _finished_turn('256QAM 的 EVM 要求?', llm)
    reply = llm.complete(history + [Message(role='user', content='帮我提交一个仿真')], [])
    assert [call.name for call in reply.tool_calls] == ['submit_simulation']


def test_unmatched_follow_up_after_a_finished_answer_uses_default(script_payload):
    llm = MockLLM(MockScript.model_validate(script_payload))
    history = _finished_turn('256QAM 的 EVM 要求?', llm)
    reply = llm.complete(history + [Message(role='user', content='今天天气怎么样')], [])
    assert reply.tool_calls == [] and '具体' in reply.text


def test_unmatched_follow_up_resumes_an_unfinished_submission(script_payload):
    llm = MockLLM(MockScript.model_validate(script_payload))
    history = _question('帮我提交一个仿真')
    first = llm.complete(history, [])
    history += [Message(role='assistant', content='', tool_calls=first.tool_calls),
                Message(role='tool', content='{"job_id": "j1", "status": "queued"}',
                        tool_call_id=first.tool_calls[0].id),
                Message(role='user', content='继续')]
    reply = llm.complete(history, [])
    assert reply.tool_calls[0].name == 'get_experiment'


def test_job_id_placeholder_uses_the_last_tool_result(script_payload):
    llm = MockLLM(MockScript.model_validate(script_payload))
    question = _question('帮我提交两个仿真')
    first = llm.complete(question, [])
    assert first.tool_calls[0].name == 'submit_simulation'
    job_id = '11111111-2222-3333-4444-555555555555'
    history = question + [
        Message(role='assistant', content='', tool_calls=first.tool_calls),
        Message(role='tool', content=f'{{"job_id": "{job_id}", "status": "queued"}}',
                tool_call_id=first.tool_calls[0].id),
    ]
    second = llm.complete(history, [])
    assert second.tool_calls[0].name == 'get_experiment'
    assert second.tool_calls[0].arguments == {'job_id': job_id}


def test_shipped_script_is_valid_and_covers_the_demo_flow():
    script = load_script()
    assert script.rules, 'the shipped demo script must contain at least one rule'
    questions = [word for rule in script.rules for word in rule.match]
    assert {'EVM'} <= set(questions) or 'EVM' in ' '.join(questions)


def test_extra_body_is_parsed_from_json(monkeypatch):
    monkeypatch.setenv('LLM_EXTRA_BODY', '{"thinking": {"type": "disabled"}}')
    assert Settings().llm_extra_body == {'thinking': {'type': 'disabled'}}


def test_extra_body_cannot_set_client_owned_fields(monkeypatch):
    monkeypatch.setenv('LLM_EXTRA_BODY', '{"tools": []}')
    with pytest.raises(ValueError, match='must not set tools'):
        Settings()


def test_last_job_id_without_a_prior_job_is_a_script_error(script_payload):
    llm = MockLLM(MockScript.model_validate(script_payload))
    history = _question('帮我提交一个仿真')
    first = llm.complete(history, [])
    history = history + [
        Message(role='assistant', content=first.text, tool_calls=first.tool_calls),
        Message(role='tool', content='{"error": "invalid_arguments"}',
                tool_call_id=first.tool_calls[0].id)]
    with pytest.raises(ValueError, match='last_job_id'):
        llm.complete(history, [])
