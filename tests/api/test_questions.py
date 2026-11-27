"""HTTP contract for the natural-language questions endpoint."""

from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from rf_copilot.agent.schemas import AgentResponse
from rf_copilot.agent.workflow import SessionConflict
from rf_copilot.api.app import create_app

pytestmark = pytest.mark.integration


def test_agent_unavailable_returns_503(client):
    response = client.post('/v1/questions', json={'question': 'ACLR 限值是多少'})
    assert response.status_code == 503
    assert response.json()['error']['code'] == 'service_unavailable'


def test_session_conflict_returns_409(service):
    class BusyAgent:
        def handle(self, request):
            raise SessionConflict('session is busy')

    with TestClient(create_app(service, agent=BusyAgent())) as client:
        response = client.post('/v1/questions', json={'question': 'ACLR 限值是多少'})
    assert response.status_code == 409
    assert response.json()['error']['code'] == 'session_busy'


def test_question_returns_agent_response(service):
    class StubAgent:
        def handle(self, request):
            return AgentResponse(session_id=request.session_id or uuid4(), status='answered')

    with TestClient(create_app(service, agent=StubAgent())) as client:
        response = client.post('/v1/questions', json={'question': 'ACLR 限值是多少',
                                                      'session_id': str(uuid4())})
    assert response.status_code == 200
    body = response.json()
    assert body['status'] == 'answered'
    assert body['job_ids'] == []


def test_empty_question_is_rejected(client):
    response = client.post('/v1/questions', json={'question': ''})
    assert response.status_code == 422
    assert response.json()['error']['code'] == 'invalid_request'
