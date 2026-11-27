"""Mock mode drives the production tool path: same runner, citations and numeric check."""

from pathlib import Path
from uuid import uuid4

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import select

from rf_copilot.agent.models import ToolInvocation
from rf_copilot.agent.schemas import QuestionRequest
from rf_copilot.agent.tools import AgentLimits, ToolRunner
from rf_copilot.agent.workflow import AgentService
from rf_copilot.jobs.models import Job
from rf_copilot.llm.mock import MockLLM, load_script
from rf_copilot.rag.retrieve import Retriever, load_chunks

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def mock_agent(session_factory, experiments):
    corpus = load_chunks(ROOT / 'data' / 'knowledge' / 'chunks.jsonl')
    retriever = Retriever(corpus)
    limits = AgentLimits()

    def runner_factory(session_id):
        return ToolRunner(session_id, session_factory, retriever, experiments, limits)

    return AgentService(llm=MockLLM(load_script()), runner_factory=runner_factory,
                        session_factory=session_factory, checkpointer=InMemorySaver(),
                        limits=limits)


def _tools_called(session_factory, session_id) -> list[str]:
    with session_factory() as session:
        rows = session.execute(select(ToolInvocation.name)
                               .where(ToolInvocation.session_id == session_id)).scalars().all()
    return list(rows)


@pytest.mark.integration
def test_mock_answer_is_built_from_real_retrieval(mock_agent, session_factory):
    session_id = uuid4()
    response = mock_agent.handle(QuestionRequest(session_id=session_id,
                                                 question='256QAM 的 EVM 要求是什么？'))
    assert response.status == 'answered'
    assert response.answer is not None and response.answer.citations
    assert response.answer.citations[0].document_id == 'project-sim-thresholds'
    assert 'search_knowledge' in _tools_called(session_factory, session_id)


@pytest.mark.integration
def test_mock_submission_creates_a_real_job(mock_agent, session_factory):
    session_id = uuid4()
    response = mock_agent.handle(QuestionRequest(session_id=session_id,
                                                 question='帮我提交一个仿真'))
    assert response.status in ('waiting', 'answered')
    assert response.job_ids, 'submitting through the mock script must queue a real job'
    with session_factory() as session:
        stored = session.get(Job, response.job_ids[0])
    assert stored is not None
    assert stored.request['configs'][0]['seed'] == 42
