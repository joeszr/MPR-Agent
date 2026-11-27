"""Best-effort, expiring cache for successful simulation results."""

import json
import logging

from pydantic import TypeAdapter
from redis import Redis

from rf_copilot.sim.schemas import SimResult

logger = logging.getLogger(__name__)
_results = TypeAdapter(list[SimResult])


class ResultCache:
    def __init__(self, redis_client: Redis, prefix: str = 'rf:result', ttl_s: int = 86400):
        if ttl_s <= 0:
            raise ValueError('cache TTL must be positive')
        self._redis = redis_client
        self._prefix = prefix
        self._ttl_s = ttl_s

    def get(self, key: str) -> list[SimResult] | None:
        try:
            value = self._redis.get(f'{self._prefix}:{key}')
            return None if value is None else _results.validate_json(value)
        except Exception:
            logger.warning('result cache read failed', exc_info=True)
            return None

    def put(self, key: str, result: list[SimResult]) -> None:
        try:
            payload = json.dumps([item.model_dump(mode='json') for item in result],
                                 allow_nan=False, separators=(',', ':'))
            self._redis.set(f'{self._prefix}:{key}', payload, ex=self._ttl_s)
        except Exception:
            logger.warning('result cache write failed', exc_info=True)
