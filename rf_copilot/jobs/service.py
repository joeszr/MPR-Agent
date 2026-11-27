"""Idempotent experiment submission on top of the job repository."""

import hashlib
import json
import logging
from typing import TYPE_CHECKING, Any
from uuid import UUID

from rf_copilot.sim.schemas import ExperimentRequest
from .dispatch.base import Dispatcher
from .models import JobView

if TYPE_CHECKING:
    from .repository import JobRepository

logger = logging.getLogger(__name__)


def request_key(request: ExperimentRequest) -> str:
    """Hash the normalised request so identical work maps to one job."""
    payload = json.dumps(request.model_dump(mode='json'), sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


class ExperimentService:
    def __init__(self, repo: 'JobRepository', dispatcher: Dispatcher, cache: Any = None):
        self._repo = repo
        self._dispatcher = dispatcher
        self._cache = cache

    def submit(self, request: ExperimentRequest) -> JobView:
        job, created = self._repo.get_or_create(request)
        if not created:
            return job
        try:
            self._dispatcher.enqueue(job.id)
        except Exception:
            logger.exception('failed to enqueue job %s', job.id)
            self._repo.set_dispatch_pending(job.id, True)
            return self._repo.get(job.id) or job
        return job

    def get(self, job_id: UUID) -> JobView | None:
        if self._cache is None:
            return self._repo.get(job_id)
        job = self._repo.get(job_id, include_result=False)
        if job is not None and job.status == 'succeeded' and self._cache is not None:
            try:
                result = self._cache.get(job.request_hash)
                if result is not None and [item.config.model_dump(mode='json')
                                           for item in result] == job.request['configs']:
                    return job.model_copy(update={'result': result})
            except Exception:
                logger.warning('cache unavailable; using database job_id=%s', job_id,
                               exc_info=True)
            return self._repo.get(job_id)
        return job

    def readiness(self) -> dict[str, str]:
        checks: dict[str, str] = {}
        try:
            self._repo.ping()
        except Exception:
            checks['database'] = 'unavailable'
        else:
            checks['database'] = 'ok'
        ping = getattr(self._dispatcher, 'ping', None)
        if ping is not None:
            try:
                ping()
            except Exception:
                checks['redis'] = 'unavailable'
            else:
                checks['redis'] = 'ok'
        return checks
