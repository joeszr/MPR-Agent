"""Experiment submission and lookup endpoints."""

import logging
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from rf_copilot.jobs.models import JobStatus, JobView
from rf_copilot.jobs.service import ExperimentService
from rf_copilot.sim.schemas import ExperimentRequest
from . import get_service

router = APIRouter(prefix='/v1/experiments', tags=['experiments'])
logger = logging.getLogger(__name__)


class JobAccepted(BaseModel):
    job_id: UUID
    status: JobStatus
    dispatch_pending: bool


@router.post('', status_code=202, response_model=JobAccepted)
def submit_experiment(payload: ExperimentRequest, request: Request,
                      service: ExperimentService = Depends(get_service)) -> JobAccepted:
    if any(config.waveform != 'cp' for config in payload.configs):
        raise HTTPException(status_code=422, detail='Only cp waveform is exposed over HTTP')
    job = service.submit(payload)
    logger.info('accepted job_id=%s request_id=%s', job.id,
                getattr(request.state, 'request_id', None))
    return JobAccepted(job_id=job.id, status=job.status, dispatch_pending=job.dispatch_pending)


@router.get('/{job_id}', response_model=JobView)
def get_experiment(job_id: UUID,
                   service: ExperimentService = Depends(get_service)) -> JobView:
    job = service.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail='Experiment not found')
    return job
