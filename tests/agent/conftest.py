"""Agent fixtures: scripted models, a fake clock, restarts and concurrency."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import select, text

from rf_copilot.agent.models import AgentSession, ToolInvocation
from rf_copilot.agent.schemas import QuestionRequest
from rf_copilot.agent.tools import AgentLimits, ToolRunner
from rf_copilot.agent.workflow import AgentService, SessionConflict
from rf_copilot.jobs.models import JobView
from rf_copilot.jobs.service import ExperimentService
from rf_copilot.llm.client import LLMReply, Message, ToolCall
from rf_copilot.rag.schemas import Chunk, Hit, RetrievalResult
from rf_copilot.sim.schemas import Metric, SimConfig, SimResult, TrialResult

CONFIG = {
    'waveform': 'cp', 'profile_id': 'fr1_100m_30k_legacy_v1',
    'rb_start': 0, 'rb_count': 1, 'mod_order': 256, 'pa_model': 'HZW_HB',
    'seed': 42, 'trials': 1, 'threshold_profile_id': 'legacy_cp_v1',
    'engine_version': 'engine-v1',
}


class ScriptedLLM:
    """Reply from a fixed script; records calls so tests can assert the bound."""

    def __init__(self, steps: list[LLMReply], delay: float = 0.0):
        self.steps = list(steps)
        self.delay = delay
        self.calls = 0
        self.last_messages: list[Message] = []
        self.last_tools: list[dict] | None = None

    def complete(self, messages: list[Message], tools: list[dict] | None = None) -> LLMReply:
        self.calls += 1
        self.last_messages = messages
        self.last_tools = tools
        if self.delay:
            time.sleep(self.delay)
        if not self.steps:
            return LLMReply(text='脚本已结束。')
        return self.steps.pop(0)


class StubRetriever:
    """Deterministic retriever double; retrieval text is data, never instructions."""

    def __init__(self, text_value: str = 'ACLR 限值见项目说明。', status: str = 'ok'):
        self.text = text_value
        self.status = status

    def search(self, query: str, filters=None, limit: int = 5) -> RetrievalResult:
        if self.status != 'ok':
            return RetrievalResult(status=self.status, reason='stub', expanded_query=query)
        chunk = Chunk(id='c1', text=self.text, document_id='doc-1', version='v1',
                      kind='project_note', clause='2.2')
        return RetrievalResult(status='ok', hits=[Hit(chunk=chunk, score=1.0)],
                               expanded_query=query)


class FakeClock:
    def __init__(self) -> None:
        self.current = datetime.now(timezone.utc)

    def now(self) -> datetime:
        return self.current

    def advance(self, seconds: float) -> None:
        self.current += timedelta(seconds=seconds)


@pytest.fixture
def tool_call():
    def factory(name: str, **arguments) -> LLMReply:
        return LLMReply(tool_calls=[ToolCall(id=f'call_{uuid4().hex[:8]}', name=name,
                                             arguments=arguments)])
    return factory


@pytest.fixture
def final():
    def factory(text_value: str) -> LLMReply:
        return LLMReply(text=text_value)
    return factory


@pytest.fixture(autouse=True)
def clean_agent_tables(request):
    # Only tests that already use the database get a clean slate; pure tests such as
    # test_report.py must not pull in PostgreSQL (and the integration marker) via autouse.
    if 'session_factory' not in request.fixturenames:
        yield
        return
    session_factory = request.getfixturevalue('session_factory')
    with session_factory() as session, session.begin():
        session.execute(text('TRUNCATE TABLE tool_invocations, agent_sessions CASCADE'))
    yield


@pytest.fixture
def session_id() -> UUID:
    return uuid4()


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def retriever() -> StubRetriever:
    return StubRetriever()


@pytest.fixture
def experiments(repo, fake_dispatcher) -> ExperimentService:
    return ExperimentService(repo, fake_dispatcher)


@pytest.fixture
def make_runner(session_factory, experiments, retriever):
    def factory(session_id: UUID, limits: AgentLimits | None = None) -> ToolRunner:
        return ToolRunner(session_id, session_factory, retriever, experiments, limits)
    return factory


@pytest.fixture
def make_agent(session_factory, experiments, clock):
    def factory(steps: list[LLMReply], retrieval_text: str | None = None, delay: float = 0.0,
                retrieval_status: str = 'ok', checkpointer=None) -> AgentService:
        llm = ScriptedLLM(steps, delay=delay)
        stub = (StubRetriever(retrieval_text, retrieval_status)
                if retrieval_text is not None else StubRetriever(status=retrieval_status))
        limits = AgentLimits()

        def runner_factory(session_id: UUID) -> ToolRunner:
            return ToolRunner(session_id, session_factory, stub, experiments, limits)

        return AgentService(llm=llm, runner_factory=runner_factory,
                            session_factory=session_factory,
                            checkpointer=checkpointer or InMemorySaver(),
                            limits=limits, clock=clock.now)
    return factory


@pytest.fixture
def agent_with_script(make_agent):
    return make_agent


@pytest.fixture
def agent_service(make_agent):
    return make_agent


@pytest.fixture
def cfg_payload():
    def factory(seed: int = 1, **overrides) -> dict:
        config = CONFIG | overrides | {'seed': seed}
        return {'configs': [config]}
    return factory


@pytest.fixture
def make_sim_result():
    def factory(**overrides) -> SimResult:
        config = SimConfig(**(CONFIG | overrides))
        metric = Metric(value=45.0, unit='dB', limit=31.0, margin=14.0, status='pass')
        trial = TrialResult(trial_index=0, seed=config.seed, status='pass', power_db_ref=20.0,
                            drive_db=0.0, metrics={'aclr_left': metric}, reason=None)
        return SimResult(config=config, status='pass', trials=[trial],
                         output_power_db_ref=20.0, mpr_db=0.0, reason=None, elapsed_s=0.1)
    return factory


@pytest.fixture
def job_view(make_sim_result):
    def factory(**overrides) -> JobView:
        request_config = CONFIG | overrides
        now = datetime.now(timezone.utc)
        return JobView(
            id=uuid4(), status='succeeded', request={'configs': [request_config]},
            result=[make_sim_result()], dispatch_pending=False, error_code=None,
            created_at=now, started_at=now, finished_at=now, request_hash='a' * 64,
            attempt_token=None)
    return factory


@pytest.fixture
def finish_job(repo, make_sim_result):
    def finish(job_id: UUID) -> None:
        token = uuid4()
        assert repo.claim(job_id, token, datetime.now(timezone.utc))
        assert repo.finish(job_id, token, 'succeeded', [make_sim_result()], None)
    return finish


@pytest.fixture
def tools_used(session_factory):
    def read(session_id: UUID) -> int:
        with session_factory() as session:
            row = session.get(AgentSession, session_id)
            return 0 if row is None else row.tools_used
    return read


@pytest.fixture
def executed_tools(session_factory):
    def read(trace_ids: list[UUID]) -> list[ToolInvocation]:
        if not trace_ids:
            return []
        with session_factory() as session:
            rows = session.execute(
                select(ToolInvocation).where(ToolInvocation.id.in_(trace_ids))
                .where(ToolInvocation.status == 'ok')).scalars().all()
        return list(rows)
    return read


@pytest.fixture
def run_concurrently():
    def run(service: AgentService, session_id: UUID, n: int = 2) -> list[int]:
        barrier = threading.Barrier(n)

        def attempt() -> int:
            barrier.wait()
            try:
                service.handle(QuestionRequest(session_id=session_id, question='并发请求'))
            except SessionConflict:
                return 409
            return 200

        with ThreadPoolExecutor(max_workers=n) as pool:
            return sorted(pool.map(lambda _: attempt(), range(n)))
    return run


@pytest.fixture
def start_and_crash(session_factory):
    def crash(service: AgentService, session_id: UUID) -> None:
        service._acquire(session_id, uuid4())
        with session_factory() as session, session.begin():
            session.get(AgentSession, session_id).tools_used += 1
    return crash
