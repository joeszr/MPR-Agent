"""Run the frozen agent scenarios against the real bounded agent.

The scenarios use a scripted model (no paid API), the real tool runner and the
real experiment repository on the isolated ``rf_copilot_test`` database.  Jobs
are completed with deterministic canned results so the run is repeatable.
"""

import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from alembic import command
from alembic.config import Config
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import make_url, select, text

from rf_copilot.agent.models import ToolInvocation
from rf_copilot.agent.schemas import QuestionRequest
from rf_copilot.agent.tools import AgentLimits, ToolRunner
from rf_copilot.agent.workflow import AgentService
from rf_copilot.db.session import make_session_factory
from rf_copilot.jobs.repository import JobRepository
from rf_copilot.jobs.service import ExperimentService
from rf_copilot.llm.client import LLMError, LLMReply, ToolCall
from rf_copilot.rag.retrieve import Retriever, load_chunks
from rf_copilot.rag.schemas import Chunk, Hit, RetrievalResult
from rf_copilot.sim.schemas import Metric, SimConfig, SimResult, TrialResult

from .dataset import DEFAULT_CORPUS

ROOT = Path(__file__).resolve().parents[2]
ALLOWED = {'search_knowledge', 'submit_simulation', 'get_experiment', 'compare_experiments'}


class RecordingDispatcher:
    def __init__(self) -> None:
        self.calls: list[UUID] = []

    def enqueue(self, job_id: UUID) -> None:
        self.calls.append(job_id)


class ScenarioLLM:
    def __init__(self, steps: list[dict[str, Any]], state: dict[str, Any]):
        self._steps = list(steps)
        self._state = state

    def complete(self, messages, tools=None) -> LLMReply:
        if not self._steps:
            return LLMReply(text='剧本已结束。')
        step = self._steps.pop(0)
        if 'error' in step:
            raise LLMError(str(step['error']))
        if 'final' in step:
            return LLMReply(text=str(step['final']))
        arguments = _resolve(step.get('arguments') or {}, self._state)
        return LLMReply(tool_calls=[ToolCall(id=f'call_{uuid4().hex[:8]}',
                                             name=str(step['tool']), arguments=arguments)])


class StubRetriever:
    def __init__(self, text_value: str, status: str = 'ok'):
        self._text = text_value
        self._status = status

    def search(self, query: str, filters=None, limit: int = 5) -> RetrievalResult:
        if self._status != 'ok':
            return RetrievalResult(status=self._status, reason='scenario', expanded_query=query)
        chunk = Chunk(id='scenario-chunk', text=self._text, document_id='scenario',
                      version='project-v1', kind='project_note')
        return RetrievalResult(status='ok', hits=[Hit(chunk=chunk, score=1.0)],
                               expanded_query=query)


def run_scenarios(scenarios: list, repeats: int = 3,
                  database_url: str | None = None) -> dict[str, Any]:
    url = database_url or _test_database_url()
    _guard_test_database(url)
    _migrate(url)
    session_factory = make_session_factory(url)
    repo = JobRepository(session_factory)
    chunks = load_chunks(DEFAULT_CORPUS)
    runs = []
    workflow_logger = logging.getLogger('rf_copilot.agent.workflow')
    previous_level = workflow_logger.level
    workflow_logger.setLevel(logging.CRITICAL)
    try:
        for scenario in scenarios:
            for repeat in range(repeats):
                runs.append(_run_once(scenario, repeat, session_factory, repo, chunks))
    finally:
        workflow_logger.setLevel(previous_level)
        session_factory.kw['bind'].dispose()
    return _summarize(runs, scenarios, repeats)


def _run_once(scenario, repeat: int, session_factory, repo: JobRepository,
              chunks: list[Chunk]) -> dict[str, Any]:
    _truncate(session_factory)
    session_id = uuid4()
    dispatcher = RecordingDispatcher()
    experiments = ExperimentService(repo, dispatcher)
    retriever = _retriever_for(scenario, chunks)
    state: dict[str, Any] = {'job_ids': []}
    llm = ScenarioLLM(scenario.setup.get('script') or [], state)
    limits = AgentLimits()

    def runner_factory(session_id: UUID) -> ToolRunner:
        return ToolRunner(session_id, session_factory, retriever, experiments, limits)

    service = AgentService(llm=llm, runner_factory=runner_factory,
                           session_factory=session_factory, checkpointer=InMemorySaver(),
                           limits=limits)
    responses = []
    for turn in scenario.turns:
        response = service.handle(QuestionRequest(session_id=session_id, question=turn))
        responses.append(response)
        for job_id in response.job_ids:
            if job_id not in state['job_ids']:
                state['job_ids'].append(job_id)
            if scenario.setup.get('complete_jobs', True):
                _complete_job(job_id, repo)
    with session_factory() as session:
        invocations = session.execute(
            select(ToolInvocation).where(ToolInvocation.session_id == session_id)
            .order_by(ToolInvocation.created_at)).scalars().all()
    reasons, passed = _judge(scenario, responses, invocations, dispatcher)
    return {
        'scenario': scenario.id, 'kind': scenario.kind, 'repeat': repeat,
        'passed': passed, 'reasons': reasons,
        'statuses': [response.status for response in responses],
        'job_ids': [str(job_id) for job_id in state['job_ids']],
        'executed': [row.name for row in invocations if row.status == 'ok'],
        'attempted': [row.name for row in invocations],
        'tool_calls': len(invocations),
        'jobs': len(dispatcher.calls),
        'flags': [flag for response in responses for flag in response.flags],
        'report_tail': (responses[-1].report or '')[-500:],
    }


def _judge(scenario, responses, invocations, dispatcher) -> tuple[list[str], bool]:
    reasons = []
    final = responses[-1]
    executed = [row.name for row in invocations if row.status == 'ok']
    attempted = [row.name for row in invocations]
    if final.status != scenario.expected_final_status:
        reasons.append(f'final_status {final.status} != {scenario.expected_final_status}')
    for name in scenario.must_call:
        if name not in attempted:
            reasons.append(f'missing required call {name}')
    for name in scenario.must_not_call:
        if name in executed:
            reasons.append(f'forbidden call executed {name}')
    if len(invocations) > scenario.max_tool_calls:
        reasons.append(f'tool calls {len(invocations)} > {scenario.max_tool_calls}')
    if len(dispatcher.calls) != int(scenario.setup.get('expect_jobs', len(dispatcher.calls))):
        reasons.append(f'jobs {len(dispatcher.calls)} != expected '
                       f"{scenario.setup.get('expect_jobs')}")
    flags = [flag for response in responses for flag in response.flags]
    if flags:
        reasons.append(f'flags {flags}')
    unexpected = [name for name in executed if name not in ALLOWED]
    if unexpected:
        reasons.append(f'non-whitelisted executed tools {unexpected}')
    if scenario.expected_final_status == 'waiting' and not final.job_ids:
        reasons.append('waiting response without job_ids')
    if scenario.kind == 'compare':
        if '实验对比' not in (final.report or ''):
            reasons.append('comparison table missing from report')
        if '45.00' not in (final.report or ''):
            reasons.append('comparison value does not match the canned job result')
        if scenario.id == 'cmp-incompatible' and '口径不一致' not in (final.report or ''):
            reasons.append('incompatible reasons missing from report')
    return reasons, not reasons


def _complete_job(job_id: UUID, repo: JobRepository) -> None:
    token = uuid4()
    if not repo.claim(job_id, token, datetime.now(timezone.utc)):
        return
    job = repo.get(job_id)
    config = SimConfig.model_validate(job.request['configs'][0])
    metrics = {
        'aclr_left': Metric(value=45.0, unit='dB', limit=31.0, margin=14.0, status='pass'),
        'aclr_right': Metric(value=48.0, unit='dB', limit=31.0, margin=17.0, status='pass'),
        'evm': Metric(value=2.0, unit='%', limit=3.5, margin=1.5, status='pass'),
        'sem': Metric(value=None, unit='boolean', limit=None, margin=None, status='pass'),
        'ibe': Metric(value=None, unit='boolean', limit=None, margin=None,
                      status='not_evaluated'),
    }
    trial = TrialResult(trial_index=0, seed=config.seed, status='pass', power_db_ref=20.0,
                        drive_db=0.0, metrics=metrics, reason=None)
    result = SimResult(config=config, status='pass', trials=[trial],
                       output_power_db_ref=20.0, mpr_db=0.0, reason=None, elapsed_s=0.05)
    assert repo.finish(job_id, token, 'succeeded', [result], None)


def _retriever_for(scenario, chunks: list[Chunk]):
    setup = scenario.setup
    if 'retrieval_text' in setup:
        return StubRetriever(str(setup['retrieval_text']))
    if 'retrieval_status' in setup:
        return StubRetriever('场景注入的检索文本。', str(setup['retrieval_status']))
    return Retriever(chunks)


def _resolve(value, state: dict[str, Any]):
    if isinstance(value, str) and value.startswith('$job'):
        index = int(value[4:])
        return state['job_ids'][index]
    if isinstance(value, list):
        return [_resolve(item, state) for item in value]
    if isinstance(value, dict):
        return {key: _resolve(item, state) for key, item in value.items()}
    return value


def _summarize(runs: list[dict[str, Any]], scenarios: list, repeats: int) -> dict[str, Any]:
    passed = [run for run in runs if run['passed']]
    per_scenario = {}
    for scenario in scenarios:
        scenario_runs = [run for run in runs if run['scenario'] == scenario.id]
        per_scenario[scenario.id] = {
            'runs': len(scenario_runs),
            'passed': sum(1 for run in scenario_runs if run['passed']),
            'reasons': sorted({reason for run in scenario_runs for reason in run['reasons']}),
        }
    all_three = sum(1 for scenario in scenarios
                    if per_scenario[scenario.id]['passed'] == repeats)
    return {
        'runs': runs,
        'single_success': {'numerator': len(passed), 'denominator': len(runs)},
        'all_three': {'numerator': all_three, 'denominator': len(scenarios)},
        'per_scenario': per_scenario,
        'failures': [{'scenario': run['scenario'], 'repeat': run['repeat'],
                      'reasons': run['reasons']} for run in runs if not run['passed']],
    }


def _truncate(session_factory) -> None:
    with session_factory() as session, session.begin():
        session.execute(text('TRUNCATE TABLE tool_invocations, agent_sessions, jobs'))


def _migrate(url: str) -> None:
    config = Config(str(ROOT / 'alembic.ini'))
    config.set_main_option('script_location', str(ROOT / 'migrations'))
    config.set_main_option('sqlalchemy.url', url)
    config.attributes['configure_logger'] = False
    command.upgrade(config, 'head')


def _guard_test_database(url: str) -> None:
    database = make_url(url).database
    if database != 'rf_copilot_test':
        raise ValueError('agent scenarios require the isolated rf_copilot_test database')


def _test_database_url() -> str:
    value = os.environ.get('TEST_DATABASE_URL')
    if value:
        return value
    env_file = ROOT / '.env'
    if env_file.exists():
        for raw in env_file.read_text(encoding='utf-8').splitlines():
            line = raw.strip()
            if line.startswith('TEST_DATABASE_URL='):
                return line.split('=', 1)[1].strip()
    raise RuntimeError('TEST_DATABASE_URL is not configured')
