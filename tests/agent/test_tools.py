"""Budget, validation, trace and comparison behaviour of the tool runner."""

from uuid import uuid4

import pytest
from sqlalchemy import select

from rf_copilot.agent.models import ToolInvocation
from rf_copilot.agent.tools import TOOL_SPECS, compare


def test_budget_survives_restart(make_runner, session_id, tools_used):
    for _ in range(6):
        result = make_runner(session_id).call('get_experiment', {'job_id': str(uuid4())})
        assert result['error'] == 'not_found'
    assert make_runner(session_id).call(
        'get_experiment', {'job_id': str(uuid4())})['error'] == 'budget_exhausted'
    assert tools_used(session_id) == 6


def test_third_submission_rejected(make_runner, session_id, cfg_payload):
    runner = make_runner(session_id)
    assert runner.call('submit_simulation', cfg_payload(seed=1))['status'] == 'queued'
    assert runner.call('submit_simulation', cfg_payload(seed=2))['status'] == 'queued'
    assert runner.call('submit_simulation', cfg_payload(seed=3))[
        'error'] == 'experiment_budget_exhausted'


def test_forged_tool_name_rejected(make_runner, session_id, tools_used):
    result = make_runner(session_id).call('run_shell', {'cmd': 'dir'})
    assert result['error'] == 'unknown_tool'
    assert tools_used(session_id) == 1


def test_invalid_arguments_count_and_return_error(make_runner, session_id, tools_used):
    result = make_runner(session_id).call('get_experiment', {'job_id': 'not-a-uuid'})
    assert result['error'] == 'invalid_arguments'
    assert tools_used(session_id) == 1


def test_trace_records_hash_duration_and_result(make_runner, session_id, session_factory):
    make_runner(session_id).call('search_knowledge', {'query': 'ACLR 限值'})
    with session_factory() as session:
        row = session.execute(select(ToolInvocation)).scalar_one()
    assert row.name == 'search_knowledge'
    assert len(row.args_hash) == 64
    assert row.result_ref['elapsed_ms'] >= 0
    assert row.result_ref['result']['status'] == 'ok'
    assert row.result_ref['result']['hits'][0]['chunk_id'] == 'c1'
    assert row.request_key is None


def test_tool_specs_are_exactly_the_whitelist():
    names = {spec['function']['name'] for spec in TOOL_SPECS}
    assert names == {'search_knowledge', 'submit_simulation', 'get_experiment',
                     'compare_experiments'}
    for spec in TOOL_SPECS:
        assert spec['function']['parameters']['additionalProperties'] is False


def test_compare_incompatible(job_view):
    comparison = compare(job_view(profile_id='p1'), job_view(profile_id='p2'))
    assert all(value is None for value in comparison.metric_delta.values())
    assert comparison.incompatible_reasons


def test_compare_compatible_delta(job_view):
    comparison = compare(job_view(rb_start=0), job_view(rb_start=120))
    assert comparison.incompatible_reasons == []
    assert comparison.param_diff['rb_start'] == (0, 120)
    assert comparison.metric_delta['aclr_left'] == pytest.approx(0.0)
