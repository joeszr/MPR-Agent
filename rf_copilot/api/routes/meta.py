"""Deployment metadata the demo UI needs: which mode is running."""

from fastapi import APIRouter, Request

from rf_copilot.rag.runtime import retrieval_state

router = APIRouter(tags=['meta'])


@router.get('/v1/meta')
def meta(request: Request) -> dict[str, object]:
    settings = getattr(request.app.state, 'settings', None)
    mode = getattr(settings, 'llm_mode', 'mock')
    payload: dict[str, object] = {'mode': mode, 'model': None, 'unit_price_per_1m': None}
    retriever = getattr(request.app.state, 'retriever', None)
    payload['retrieval'] = retrieval_state(retriever) if retriever is not None else None
    if mode == 'live':
        payload['model'] = settings.llm_model
        payload['unit_price_per_1m'] = settings.llm_unit_price_per_1m
        payload['monthly_budget'] = settings.llm_monthly_budget
        agent = getattr(request.app.state, 'agent', None)
        ledger = getattr(getattr(agent, 'llm', None), 'ledger', None)
        if ledger is not None:
            try:
                payload['month_cost'] = round(ledger.month_cost(), 6)
            except Exception:  # meta must stay up even if the ledger query fails
                payload['month_cost'] = None
    return payload
