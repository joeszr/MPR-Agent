"""Isolated Redis resources for background job tests."""

from uuid import uuid4

import pytest
from redis import Redis

from rf_copilot.config.settings import Settings


@pytest.fixture
def redis_client():
    client = Redis.from_url(Settings().redis_url, socket_connect_timeout=3, socket_timeout=3)
    client.ping()
    yield client
    client.close()


@pytest.fixture
def redis_prefix(redis_client):
    prefix = f'rf-test:{uuid4()}'
    yield prefix
    keys = list(redis_client.scan_iter(match=f'{prefix}:*'))
    if keys:
        redis_client.delete(*keys)


@pytest.fixture
def queue(redis_client, redis_prefix):
    from rf_copilot.jobs.dispatch.redis_queue import RedisJobQueue
    return RedisJobQueue(redis_client, prefix=f'{redis_prefix}:queue')


@pytest.fixture
def cache(redis_client, redis_prefix):
    from rf_copilot.jobs.cache import ResultCache
    return ResultCache(redis_client, prefix=f'{redis_prefix}:result')
