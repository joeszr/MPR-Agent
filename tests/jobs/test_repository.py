"""Job persistence, idempotency, and conditional state transitions."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import pytest

from rf_copilot.jobs.service import request_key
from rf_copilot.sim.schemas import ExperimentRequest

pytestmark = pytest.mark.integration


def now() -> datetime:
    return datetime.now(timezone.utc)


def test_idempotency_and_version(repo, make_request):
    first, created = repo.get_or_create(make_request(seed=42))
    same, created_again = repo.get_or_create(make_request(seed=42))
    assert created and not created_again and first.id == same.id
    assert repo.get_or_create(make_request(seed=43))[0].id != first.id
    assert repo.get_or_create(
        make_request(threshold_profile_id='legacy_dft_v1', waveform='dft'))[0].id != first.id


def test_concurrent_submit_single_row(repo, make_request):
    request = make_request(seed=7)
    with ThreadPoolExecutor(max_workers=8) as pool:
        ids = set(pool.map(lambda _: repo.get_or_create(request)[0].id, range(8)))
    assert len(ids) == 1
    assert len(repo.queued(10)) == 1


def test_claim_and_finish_are_conditional(repo, make_request):
    job, _ = repo.get_or_create(make_request())
    t1, t2 = uuid4(), uuid4()
    assert repo.claim(job.id, t1, now()) is True
    assert repo.claim(job.id, t2, now()) is False
    assert repo.finish(job.id, t2, 'succeeded', [], None) is False
    assert repo.finish(job.id, t1, 'succeeded', [], None) is True
    assert repo.finish(job.id, t1, 'failed', None, 'x') is False

    finished = repo.get(job.id)
    assert finished.status == 'succeeded'
    assert finished.result == []
    assert finished.error_code is None
    assert finished.attempt_token == t1
    assert finished.started_at is not None and finished.finished_at is not None


def test_expire_running_rejects_late_finish(repo, make_request):
    job, _ = repo.get_or_create(make_request())
    token = uuid4()
    assert repo.claim(job.id, token, now() - timedelta(seconds=200)) is True
    assert repo.expire_running(now() - timedelta(seconds=150)) == 1
    assert repo.expire_running(now() - timedelta(seconds=150)) == 0

    expired = repo.get(job.id)
    assert expired.status == 'timed_out'
    assert expired.error_code == 'timeout'
    assert repo.finish(job.id, token, 'succeeded', [], None) is False
    assert repo.get(job.id).status == 'timed_out'


def test_dispatch_pending_and_queue_listing(repo, make_request):
    job, _ = repo.get_or_create(make_request())
    repo.set_dispatch_pending(job.id, True)
    assert repo.get(job.id).dispatch_pending is True
    assert [item.id for item in repo.queued(10)] == [job.id]

    repo.mark_dispatched(job.id)
    assert repo.get(job.id).dispatch_pending is False


def test_request_key_is_stable_and_order_sensitive(make_config):
    first, second = make_config(seed=42), make_config(rb_start=100, rb_count=10)
    one = ExperimentRequest(configs=[first, second])
    two = ExperimentRequest(configs=[second, first])
    assert request_key(one) == request_key(ExperimentRequest(configs=[first, second]))
    assert request_key(one) != request_key(two)
    assert len(request_key(one)) == 64


def test_get_or_create_stores_normalized_request(repo, make_request):
    request = make_request(seed=42)
    job, _ = repo.get_or_create(request)
    assert isinstance(job.id, UUID)
    assert job.status == 'queued'
    assert job.request == request.model_dump(mode='json')
    assert job.request_hash == request_key(request)
    assert job.dispatch_pending is False
    assert job.created_at.tzinfo is not None


def test_get_unknown_returns_none(repo):
    assert repo.get(uuid4()) is None
