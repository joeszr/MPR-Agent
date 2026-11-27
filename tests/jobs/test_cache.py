"""Cache expiration, corrupt values, and database fallback."""

import pytest
from fastapi.testclient import TestClient

from rf_copilot.api.app import create_app
from rf_copilot.jobs.service import ExperimentService
from rf_copilot.jobs.worker import run_job

pytestmark = pytest.mark.integration


def test_ttl_and_corrupt_value(cache, redis_client):
    cache.put('sample', [])
    assert cache.get('sample') == []
    key = f'{cache._prefix}:sample'
    assert 1 <= redis_client.ttl(key) <= 86400
    redis_client.set(key, 'invalid-json')
    assert cache.get('sample') is None


def test_cache_deleted_or_unavailable_returns_database(repo, cache, queue,
                                                      redis_client, make_request):
    job, _ = repo.get_or_create(make_request())
    assert run_job(job.id, repo, cache) == 'succeeded'
    service = ExperimentService(repo, queue, cache)
    with TestClient(create_app(service)) as client:
        expected = client.get(f'/v1/experiments/{job.id}').json()
        cache.put(job.request_hash, [])
        assert client.get(f'/v1/experiments/{job.id}').json() == expected
        redis_client.delete(f'{cache._prefix}:{job.request_hash}')
        assert client.get(f'/v1/experiments/{job.id}').json() == expected
        class BrokenCache:
            def get(self, key):
                raise ConnectionError('cache down')
        service._cache = BrokenCache()
        response = client.get(f'/v1/experiments/{job.id}')
        assert response.status_code == 200
        assert response.json() == expected


def test_cache_write_failure_keeps_success(repo, make_request):
    class BrokenCache:
        def put(self, key, result):
            raise ConnectionError('cache full')
    job, _ = repo.get_or_create(make_request())
    assert run_job(job.id, repo, BrokenCache()) == 'succeeded'
    assert repo.get(job.id).result is not None
