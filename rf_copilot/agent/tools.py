"""The single execution path for bounded tool calls.

Every tool call, whether it comes from a LangGraph node or a future MCP server,
reserves budget and writes a trace row before it executes.  Failures are
returned as data, never raised to the model.
"""

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from typing import Any, cast
from uuid import UUID

from pydantic import BaseModel, ValidationError
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session, sessionmaker

from rf_copilot.jobs.models import JobView
from rf_copilot.jobs.service import ExperimentService
from rf_copilot.rag.retrieve import Retriever
from rf_copilot.sim.schemas import ExperimentRequest
from .models import AgentSession, ToolInvocation
from .schemas import (CompareExperimentsArgs, Comparison, GetExperimentArgs, JobSummary,
                      SearchKnowledgeArgs, SubmitSimulationArgs)

logger = logging.getLogger(__name__)

_TOOLS: dict[str, type[BaseModel]] = {
    'search_knowledge': SearchKnowledgeArgs,
    'submit_simulation': SubmitSimulationArgs,
    'get_experiment': GetExperimentArgs,
    'compare_experiments': CompareExperimentsArgs,
}

_DESCRIPTIONS = {
    'search_knowledge': '检索 3GPP 射频规范与项目说明，返回带出处的段落。',
    'submit_simulation': '提交一个仿真实验（1—2 个配置，每个配置 1—3 次试验），返回 job_id。',
    'get_experiment': '按 job_id 查询实验状态与结果；queued/running 时需稍后再查。',
    'compare_experiments': '对比 2 个已完成的实验，参数档不一致时不做差值。',
}

TOOL_NAMES: frozenset[str] = frozenset(_TOOLS)

TOOL_SPECS: list[dict[str, Any]] = [
    {'type': 'function',
     'function': {'name': name, 'description': _DESCRIPTIONS[name],
                  'parameters': model.model_json_schema()}}
    for name, model in _TOOLS.items()
]

_COMPATIBILITY_KEYS = ('profile_id', 'threshold_profile_id', 'engine_version')


@dataclass(frozen=True)
class AgentLimits:
    max_tools: int = 6
    max_experiments: int = 2
    max_rounds: int = 7
    lease_s: int = 600


@dataclass(frozen=True)
class _Reservation:
    invocation_id: UUID | None = None
    error: str | None = None
    message: str = ''


class ToolFailure(Exception):
    """A validated tool call that cannot produce data, e.g. an unknown job."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class ToolRunner:
    def __init__(self, session_id: UUID, session_factory: sessionmaker,
                 retriever: Retriever, experiments: ExperimentService,
                 limits: AgentLimits | None = None):
        self._session_id = session_id
        self._session_factory = session_factory
        self._retriever = retriever
        self._experiments = experiments
        self._limits = limits or AgentLimits()
        self.trace_ids: list[UUID] = []

    def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        digest = _args_hash(name, arguments)
        parsed, error = self._validate(name, arguments)
        reservation = self._reserve(
            name, digest, count_experiment=parsed is not None and name == 'submit_simulation')
        if reservation.error is not None:
            self.trace_ids.append(reservation.invocation_id)
            return {'error': reservation.error, 'message': reservation.message}
        self.trace_ids.append(reservation.invocation_id)
        if error is not None:
            return self._finish(reservation, error, started)
        try:
            payload = self._execute(name, parsed)
        except ToolFailure as exc:
            return self._finish(reservation, (exc.code, exc.message), started)
        except Exception as exc:  # tools return failures as data
            logger.exception('tool %s failed session=%s', name, self._session_id)
            return self._finish(reservation, ('tool_failed', str(exc)[:200]), started)
        return self._finish(reservation, None, started, payload)

    def _validate(self, name: str,
                  arguments: dict[str, Any]) -> tuple[BaseModel | None, tuple[str, str] | None]:
        model = _TOOLS.get(name)
        if model is None:
            return None, ('unknown_tool', f'unknown tool {name!r}')
        try:
            return model.model_validate(arguments), None
        except ValidationError as exc:
            first = exc.errors()[0] if exc.errors() else {}
            location = '.'.join(str(part) for part in first.get('loc', ()))
            message = first.get('msg', 'invalid arguments')
            return None, ('invalid_arguments', f'{location}: {message}' if location else message)

    def _reserve(self, name: str, digest: str, *, count_experiment: bool) -> _Reservation:
        with self._session_factory() as session, session.begin():
            ensure_session(session, self._session_id)
            row = session.execute(
                select(AgentSession).where(AgentSession.id == self._session_id)
                .with_for_update()).scalar_one()
            if row.tools_used >= self._limits.max_tools:
                message = f'工具调用已达上限 {self._limits.max_tools} 次'
                return self._reject(session, row, name, digest, 'budget_exhausted', message)
            if count_experiment and row.experiments_submitted >= self._limits.max_experiments:
                message = f'实验提交已达上限 {self._limits.max_experiments} 个'
                return self._reject(session, row, name, digest,
                                    'experiment_budget_exhausted', message)
            row.tools_used += 1
            if count_experiment:
                row.experiments_submitted += 1
            invocation = ToolInvocation(
                session_id=self._session_id, name=name, args_hash=digest, status='reserved',
                request_key=str(row.active_request) if row.active_request else None)
            session.add(invocation)
            session.flush()
            return _Reservation(invocation_id=invocation.id)

    def _reject(self, session: Session, row: AgentSession, name: str, digest: str,
                error: str, message: str) -> _Reservation:
        """Trace a denied call without consuming budget."""
        invocation = ToolInvocation(
            session_id=self._session_id, name=name, args_hash=digest, status='error',
            request_key=str(row.active_request) if row.active_request else None,
            result_ref={'elapsed_ms': 0, 'result': {'error': error, 'message': message}})
        session.add(invocation)
        session.flush()
        return _Reservation(invocation_id=invocation.id, error=error, message=message)

    def _finish(self, reservation: _Reservation, error: tuple[str, str] | None,
                started: float, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        if error is not None:
            result: dict[str, Any] = {'error': error[0], 'message': error[1]}
        else:
            result = dict(payload or {})
        with self._session_factory() as session, session.begin():
            invocation = session.get(ToolInvocation, reservation.invocation_id)
            if invocation is not None:
                invocation.status = 'error' if error is not None else 'ok'
                invocation.result_ref = {'elapsed_ms': elapsed_ms, 'result': result}
        return result

    def _execute(self, name: str, parsed: BaseModel | None) -> dict[str, Any]:
        if name == 'search_knowledge':
            args = cast(SearchKnowledgeArgs, parsed)
            retrieval = self._retriever.search(args.query, args.filters)
            return {
                'status': retrieval.status,
                'reason': retrieval.reason,
                'expanded_query': retrieval.expanded_query,
                'hits': [_hit_payload(hit) for hit in retrieval.hits],
            }
        if name == 'submit_simulation':
            args = cast(SubmitSimulationArgs, parsed)
            return _job_payload(self._experiments.submit(ExperimentRequest(configs=args.configs)))
        if name == 'get_experiment':
            args = cast(GetExperimentArgs, parsed)
            job = self._experiments.get(args.job_id)
            if job is None:
                raise ToolFailure('not_found', f'实验 {args.job_id} 不存在')
            return _job_payload(job)
        if name == 'compare_experiments':
            args = cast(CompareExperimentsArgs, parsed)
            first, second = (self._experiments.get(job_id) for job_id in args.job_ids)
            if first is None or second is None:
                missing = args.job_ids[0] if first is None else args.job_ids[1]
                raise ToolFailure('not_found', f'实验 {missing} 不存在')
            return compare(first, second).model_dump(mode='json')
        raise ToolFailure('unknown_tool', f'unknown tool {name!r}')


def compare(first: JobView, second: JobView) -> Comparison:
    jobs = [_summarise(first), _summarise(second)]
    first_config, second_config = _first_config(first), _first_config(second)
    param_diff = {
        key: (first_config.get(key), second_config.get(key))
        for key in sorted(set(first_config) | set(second_config))
        if first_config.get(key) != second_config.get(key)
    }
    reasons = []
    for key in _COMPATIBILITY_KEYS:
        if first_config.get(key) != second_config.get(key):
            reasons.append(f'{key} 不一致：{first_config.get(key)} vs {second_config.get(key)}')
    for job in (first, second):
        if job.status != 'succeeded':
            reasons.append(f'实验 {job.id} 状态为 {job.status}')
    metric_delta: dict[str, float | None] = {}
    for key in sorted(set(jobs[0].metrics) | set(jobs[1].metrics)):
        left, right = jobs[0].metrics.get(key), jobs[1].metrics.get(key)
        if (reasons or left is None or right is None or left.unit != right.unit
                or left.value is None or right.value is None):
            metric_delta[key] = None
        else:
            metric_delta[key] = round(left.value - right.value, 6)
    return Comparison(jobs=jobs, param_diff=param_diff, metric_delta=metric_delta,
                      incompatible_reasons=reasons)


def _summarise(job: JobView) -> JobSummary:
    configs = _configs(job)
    first = job.result[0] if job.result else None
    metrics = first.trials[0].metrics if first is not None and first.trials else {}
    return JobSummary(job_id=job.id, status=job.status,
                      config=configs[0] if configs else {},
                      output_power_db_ref=first.output_power_db_ref if first else None,
                      metrics=metrics)


def _configs(job: JobView) -> list[dict[str, Any]]:
    return [config for config in job.request.get('configs') or [] if isinstance(config, dict)]


def _first_config(job: JobView) -> dict[str, Any]:
    configs = _configs(job)
    return configs[0] if configs else {}


def _job_payload(job: JobView) -> dict[str, Any]:
    return {
        'job_id': str(job.id),
        'status': job.status,
        'error_code': job.error_code,
        'configs': _configs(job),
        'result': [item.model_dump(mode='json') for item in (job.result or [])],
    }


def _hit_payload(hit) -> dict[str, Any]:
    chunk = hit.chunk
    return {'chunk_id': chunk.id, 'score': hit.score, 'text': chunk.text,
            'document_id': chunk.document_id, 'version': chunk.version, 'kind': chunk.kind,
            'clause': chunk.clause, 'page': chunk.page, 'source_url': chunk.source_url}


def _args_hash(name: str, arguments: dict[str, Any]) -> str:
    payload = json.dumps({'name': name, 'arguments': arguments}, sort_keys=True,
                         separators=(',', ':'), default=str)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def ensure_session(session: Session, session_id: UUID) -> None:
    session.execute(
        pg_insert(AgentSession).values(id=session_id)
        .on_conflict_do_nothing(index_elements=[AgentSession.id]))
