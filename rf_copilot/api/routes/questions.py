"""Natural-language questions answered by the bounded agent."""

import logging

from fastapi import APIRouter, HTTPException, Request

from rf_copilot.agent.schemas import AgentResponse, QuestionRequest
from rf_copilot.agent.workflow import AgentService, SessionConflict

router = APIRouter(prefix='/v1/questions', tags=['questions'])
logger = logging.getLogger(__name__)


@router.post('', response_model=AgentResponse)
def ask_question(payload: QuestionRequest, request: Request) -> AgentResponse:
    agent: AgentService | None = getattr(request.app.state, 'agent', None)
    if agent is None:
        raise HTTPException(status_code=503, detail='Agent is not configured')
    try:
        response = agent.handle(payload)
    except SessionConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    logger.info('answered session_id=%s status=%s', response.session_id, response.status)
    return response
