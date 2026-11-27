"""End-to-end smoke test against a running Compose deployment."""

import pytest


@pytest.mark.integration
def test_smoke(compose_env, small_cp):
    job = compose_env.post('/v1/experiments', json=small_cp()).json()
    assert compose_env.wait_status(job['job_id'], timeout=120) == 'succeeded'

    compose_env.restart('api')
    body = compose_env.get(f"/v1/experiments/{job['job_id']}").json()
    assert body['status'] == 'succeeded'
    assert body['result'][0]['config']['seed'] == 42

    answer = compose_env.post('/v1/questions',
                              json={'question': '256QAM 的 EVM 要求?'}).json()
    assert answer['status'] in ('answered', 'no_evidence', 'clarify')


@pytest.mark.integration
def test_deployment_reports_its_mode(compose_env):
    body = compose_env.get('/v1/meta').json()
    assert body['mode'] in ('mock', 'live')
    assert compose_env.get('/ready').status_code == 200
