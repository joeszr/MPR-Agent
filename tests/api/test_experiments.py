"""HTTP contract for submitting and reading experiments."""

from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from rf_copilot.api.app import create_app
from rf_copilot.jobs.service import ExperimentService

pytestmark = pytest.mark.integration


def valid_payload(**overrides) -> dict:
    config = {
        'waveform': 'cp', 'profile_id': 'fr1_100m_30k_legacy_v1',
        'rb_start': 0, 'rb_count': 1, 'mod_order': 256, 'pa_model': 'HZW_HB',
        'seed': 42, 'trials': 1, 'threshold_profile_id': 'legacy_cp_v1',
        'engine_version': 'engine-v1',
    }
    return {'configs': [config | overrides]}


def test_http_contract(client, fake_dispatcher):
    first = client.post('/v1/experiments', json=valid_payload())
    assert first.status_code == 202
    assert first.json()['status'] == 'queued'
    assert len(fake_dispatcher.calls) == 1

    invalid = client.post('/v1/experiments', json=valid_payload(rb_start=273))
    assert invalid.status_code == 422
    assert fake_dispatcher.calls == [UUID(first.json()['job_id'])]
    assert client.get(f'/v1/experiments/{uuid4()}').status_code == 404


def test_same_payload_returns_same_job(client, fake_dispatcher):
    first = client.post('/v1/experiments', json=valid_payload())
    second = client.post('/v1/experiments', json=valid_payload())
    assert first.status_code == second.status_code == 202
    assert first.json()['job_id'] == second.json()['job_id']
    assert len(fake_dispatcher.calls) == 1


def test_dft_is_rejected_over_http(client, fake_dispatcher):
    payload = valid_payload(waveform='dft', threshold_profile_id='legacy_dft_v1', rb_count=7)
    response = client.post('/v1/experiments', json=payload)
    assert response.status_code == 422
    assert fake_dispatcher.calls == []


def test_get_returns_persisted_job(client):
    created = client.post('/v1/experiments', json=valid_payload()).json()
    response = client.get(f"/v1/experiments/{created['job_id']}")
    assert response.status_code == 200
    job = response.json()
    assert job['id'] == created['job_id']
    assert job['status'] == 'queued'
    assert job['request']['configs'][0]['seed'] == 42
    assert job['result'] is None


def test_error_envelope_carries_request_id(client):
    response = client.post('/v1/experiments', json={'configs': []},
                           headers={'X-Request-ID': 'trace-123'})
    assert response.status_code == 422
    error = response.json()['error']
    assert error['code'] == 'invalid_request'
    assert error['message']
    assert error['request_id'] == 'trace-123'
    assert response.headers['X-Request-ID'] == 'trace-123'


def test_success_response_has_generated_request_id(client):
    response = client.post('/v1/experiments', json=valid_payload())
    assert response.status_code == 202
    request_id = response.headers['X-Request-ID']
    assert UUID(request_id)


def test_unknown_experiment_uses_error_envelope(client):
    response = client.get(f'/v1/experiments/{uuid4()}')
    assert response.status_code == 404
    assert response.json()['error']['code'] == 'not_found'


def test_enqueue_failure_keeps_queued_and_marks_pending(repo, make_request):
    class BrokenDispatcher:
        def enqueue(self, job_id):
            raise ConnectionError('redis is down')

    app = create_app(ExperimentService(repo, BrokenDispatcher()))
    with TestClient(app) as client:
        response = client.post('/v1/experiments', json=valid_payload())
    assert response.status_code == 202
    body = response.json()
    assert body['status'] == 'queued' and body['dispatch_pending'] is True
    assert repo.get(UUID(body['job_id'])).dispatch_pending is True


def test_health_and_ready(client):
    health = client.get('/health')
    assert health.status_code == 200
    assert health.json()['status'] == 'ok'

    ready = client.get('/ready')
    assert ready.status_code == 200
    assert ready.json() == {'status': 'ready', 'checks': {'database': 'ok'}}


def test_ready_reports_database_failure(client, repo, monkeypatch):
    def fail():
        raise ConnectionError('database is down')

    monkeypatch.setattr(repo, 'ping', fail)
    ready = client.get('/ready', headers={'X-Request-ID': 'ready-db-123'})
    assert ready.status_code == 503
    error = ready.json()['error']
    assert error['code'] == 'service_unavailable'
    assert 'database=unavailable' in error['message']
    assert error['request_id'] == ready.headers['X-Request-ID'] == 'ready-db-123'


def test_ready_reports_redis_failure(repo):
    class RedisDownDispatcher:
        def enqueue(self, job_id):
            raise ConnectionError('redis is down')

        def ping(self):
            raise ConnectionError('redis is down')

    app = create_app(ExperimentService(repo, RedisDownDispatcher()))
    with TestClient(app) as client:
        ready = client.get('/ready')
    assert ready.status_code == 503
    error = ready.json()['error']
    assert error['code'] == 'service_unavailable'
    assert 'database=ok' in error['message']
    assert 'redis=unavailable' in error['message']
    assert error['request_id'] == ready.headers['X-Request-ID']
    assert UUID(error['request_id'])
