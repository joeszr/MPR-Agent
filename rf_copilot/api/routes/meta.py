"""Deployment metadata the demo UI needs: which mode is running."""

from fastapi import APIRouter, Request

router = APIRouter(tags=['meta'])


@router.get('/v1/meta')
def meta(request: Request) -> dict[str, object]:
    settings = getattr(request.app.state, 'settings', None)
    mode = getattr(settings, 'llm_mode', 'mock')
    payload: dict[str, object] = {'mode': mode, 'model': None, 'unit_price_per_1m': None}
    if mode == 'live':
        payload['model'] = settings.llm_model
        payload['unit_price_per_1m'] = settings.llm_unit_price_per_1m
    return payload
