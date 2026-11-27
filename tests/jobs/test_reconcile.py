"""Database-driven recovery without touching other Redis namespaces."""

from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from rf_copilot.jobs.reconcile import reconcile
from rf_copilot.jobs.service import ExperimentService
from rf_copilot.jobs.worker import run_job

pytestmark = pytest.mark.integration


def test_enqueue_failure_then_reconcile(repo, queue, cache, make_request):
    class BrokenDispatcher:
        def enqueue(self, job_id):
            raise ConnectionError('queue down')
    job = ExperimentService(repo, BrokenDispatcher()).submit(make_request())
    assert job.dispatch_pending
    assert reconcile(queue, repo, datetime.now(timezone.utc))['requeued'] == 1
    assert not repo.get(job.id).dispatch_pending
    reserved = queue.reserve(1)
    assert reserved == job.id
    assert run_job(reserved, repo, cache) == 'succeeded'
    queue.ack(reserved)


def test_redis_flush_requeues(repo, queue, redis_client, make_request):
    job = ExperimentService(repo, queue).submit(make_request())
    redis_client.delete(queue._jobs, queue._processing)
    assert reconcile(queue, repo, datetime.now(timezone.utc))['requeued'] == 1
    assert queue.contains(job.id)
    assert reconcile(queue, repo, datetime.now(timezone.utc))['requeued'] == 0


def test_running_crash_expires_without_retry(repo, queue, make_request):
    job = ExperimentService(repo, queue).submit(make_request())
    assert queue.reserve(1) == job.id
    now = datetime.now(timezone.utc)
    assert repo.claim(job.id, uuid4(), now - timedelta(seconds=151))
    assert reconcile(queue, repo, now)['timed_out'] == 1
    assert repo.get(job.id).status == 'timed_out'


def test_reconcile_scans_beyond_already_dispatched_first_page(repo, queue, make_request):
    jobs = [ExperimentService(repo, queue).submit(make_request(seed=seed))
            for seed in (41, 42, 43)]
    queue.ack(jobs[2].id)
    queue.reserve(1)
    # Leave the first two jobs present; only the last page has a missing message.
    queue._redis.lrem(queue._jobs, 0, str(jobs[2].id))
    assert reconcile(queue, repo, datetime.now(timezone.utc), batch_size=2)['requeued'] == 1
    assert queue.contains(jobs[2].id)
