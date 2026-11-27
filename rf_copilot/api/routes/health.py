"""Liveness and readiness endpoints."""

from fastapi import APIRouter, Depends, HTTPException

from rf_copilot.jobs.service import ExperimentService
from . import get_service

router = APIRouter(tags=['health'])


@router.get('/health')
def health() -> dict[str, str]:
    return {'status': 'ok'}


@router.get('/ready')
def ready(service: ExperimentService = Depends(get_service)) -> dict[str, object]:
    checks = service.readiness()
    if all(value == 'ok' for value in checks.values()):
        return {'status': 'ready', 'checks': checks}
    diagnostics = ', '.join(f'{name}={state}' for name, state in checks.items())
    raise HTTPException(status_code=503, detail=f'Service not ready: {diagnostics}')
