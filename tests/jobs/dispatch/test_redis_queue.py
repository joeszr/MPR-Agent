"""Redis reservation, acknowledgement, and restart recovery."""

from uuid import uuid4

import pytest

from .contract import DispatcherContract

pytestmark = pytest.mark.integration


class TestRedisContract(DispatcherContract):
    pass


def test_reserve_ack_and_recover(queue, redis_client):
    job_id = uuid4()
    queue.enqueue(job_id)
    assert queue.contains(job_id)
    assert queue.reserve(1) == job_id
    assert redis_client.lpos(queue._processing, str(job_id)) == 0
    assert queue.recover_processing() == 1
    assert queue.reserve(1) == job_id
    queue.ack(job_id)
    assert not queue.contains(job_id)
    assert queue.reserve(.05) is None


def test_fifo(queue):
    first, second = uuid4(), uuid4()
    queue.enqueue(first)
    queue.enqueue(second)
    assert queue.reserve(1) == first
    assert queue.reserve(1) == second
