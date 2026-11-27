"""Real spawn-process execution and bounded simulation jobs."""

import multiprocessing
import time
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from rf_copilot.jobs.worker import run_job, run_with_timeout
from rf_copilot.sim.schemas import ExperimentRequest


def crash(_):
    raise ValueError('simulation exploded')


@pytest.mark.parametrize('timeout_s', [1, pytest.param(120, marks=pytest.mark.slow)])
def test_hard_timeout_stops_child(timeout_s):
    before = {child.pid for child in multiprocessing.active_children()}
    started = time.monotonic()
    outcome, _ = run_with_timeout(time.sleep, timeout_s + 30, timeout_s)
    assert outcome == 'timeout'
    assert time.monotonic() - started < timeout_s + 10
    assert {child.pid for child in multiprocessing.active_children()} == before


def test_process_exception_and_large_result():
    assert run_with_timeout(crash, None, 5)[0] == 'error'
    assert run_with_timeout(bytes, 2_000_000, 5) == ('ok', bytes(2_000_000))


@pytest.mark.integration
def test_simulation_two_configs_and_cache(repo, cache, make_config):
    request = ExperimentRequest(configs=[make_config(), make_config(rb_start=120, rb_count=12)])
    job, _ = repo.get_or_create(request)
    assert run_job(job.id, repo, cache) == 'succeeded'
    result = repo.get(job.id)
    assert len(result.result) == 2
    assert result.result[0].config == request.configs[0]
    assert cache.get(job.request_hash) == result.result
    assert run_job(job.id, repo, cache) == 'not_claimed'


@pytest.mark.integration
def test_worker_failure_and_timeout(repo, cache, make_request, monkeypatch):
    monkeypatch.setattr('rf_copilot.jobs.worker.run_with_timeout',
                        lambda *args: ('error', 'ValueError: simulation exploded'))
    job, _ = repo.get_or_create(make_request())
    assert run_job(job.id, repo, cache) == 'failed'
    assert 'ValueError' in repo.get(job.id).error_code
    assert cache.get(job.request_hash) is None
    monkeypatch.setattr('rf_copilot.jobs.worker.run_with_timeout',
                        lambda *args: ('timeout', None))
    other, _ = repo.get_or_create(make_request(seed=43))
    assert run_job(other.id, repo, cache) == 'timed_out'


@pytest.mark.integration
def test_late_finish_rejected(repo, cache, make_request, monkeypatch):
    job, _ = repo.get_or_create(make_request())
    def expire(*args):
        repo.expire_running(datetime.now(timezone.utc) + timedelta(seconds=1))
        return 'ok', []
    monkeypatch.setattr('rf_copilot.jobs.worker.run_with_timeout', expire)
    assert run_job(job.id, repo, cache) == 'not_claimed'
    assert repo.get(job.id).status == 'timed_out'
    assert cache.get(job.request_hash) is None
    assert not repo.finish(job.id, uuid4(), 'succeeded', [], None)
