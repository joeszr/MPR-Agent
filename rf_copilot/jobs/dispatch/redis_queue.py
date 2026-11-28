"""Redis list queue shared by the API and workers."""

import logging
from uuid import UUID

from redis import Redis

logger = logging.getLogger(__name__)


class RedisJobQueue:
    def __init__(self, redis_client: Redis, prefix: str = 'rf:queue'):
        self._redis = redis_client
        self._jobs = f'{prefix}:jobs'
        self._processing = f'{prefix}:processing'

    def enqueue(self, job_id: UUID) -> None:
        self._redis.lpush(self._jobs, str(job_id))

    def ping(self) -> None:
        self._redis.ping()

    def reserve(self, timeout_s: float = 5) -> UUID | None:
        if timeout_s <= 0:
            raise ValueError('reserve timeout must be positive')
        value = self._redis.blmove(self._jobs, self._processing, timeout_s, 'RIGHT', 'LEFT')
        if value is None:
            return None
        try:
            return UUID(value.decode() if isinstance(value, bytes) else value)
        except (ValueError, AttributeError):
            # A non-UUID message would be recovered and re-reserved forever; drop it loudly.
            logger.error('dropping malformed queue message %r', value)
            self._redis.lrem(self._processing, 1, value)
            return None

    def ack(self, job_id: UUID) -> None:
        self._redis.lrem(self._processing, 1, str(job_id))

    def contains(self, job_id: UUID) -> bool:
        return any(self._redis.lpos(key, str(job_id)) is not None
                   for key in (self._jobs, self._processing))

    def recover_processing(self) -> int:
        count = 0
        while self._redis.lmove(self._processing, self._jobs, 'RIGHT', 'LEFT') is not None:
            count += 1
        return count
