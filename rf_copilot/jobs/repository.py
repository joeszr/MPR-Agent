"""PostgreSQL-backed job state machine and idempotent creation."""

from datetime import datetime, timezone
from uuid import UUID, uuid4

from sqlalchemy import select, text, tuple_, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import defer, sessionmaker

from rf_copilot.sim.schemas import ExperimentRequest, SimResult
from .models import Job, JobView, TerminalStatus
from .service import request_key


class JobRepository:
    def __init__(self, session_factory: sessionmaker):
        self._session_factory = session_factory

    def get_or_create(self, request: ExperimentRequest) -> tuple[JobView, bool]:
        """Insert by request hash, or return the row that already won the race."""
        payload = request.model_dump(mode='json')
        digest = request_key(request)
        statement = (
            pg_insert(Job)
            .values(id=uuid4(), request_hash=digest, status='queued', request=payload,
                    dispatch_pending=False, created_at=datetime.now(timezone.utc))
            .on_conflict_do_nothing(index_elements=[Job.request_hash])
            .returning(Job.id)
        )
        with self._session_factory() as session, session.begin():
            created_id = session.execute(statement).scalar_one_or_none()
            if created_id is None:
                job = session.execute(
                    select(Job).where(Job.request_hash == digest)).scalar_one()
                return JobView.model_validate(job), False
            return JobView.model_validate(session.get(Job, created_id)), True

    def get(self, job_id: UUID, *, include_result: bool = True) -> JobView | None:
        with self._session_factory() as session:
            options = [] if include_result else [defer(Job.result, raiseload=True)]
            job = session.get(Job, job_id, options=options)
            if job is None:
                return None
            if include_result:
                return JobView.model_validate(job)
            values = {name: getattr(job, name) for name in JobView.model_fields
                      if name != 'result'}
            return JobView.model_validate(values | {'result': None})

    def claim(self, job_id: UUID, token: UUID, now: datetime) -> bool:
        statement = (
            update(Job)
            .where(Job.id == job_id, Job.status == 'queued')
            .values(status='running', attempt_token=token, started_at=now, dispatch_pending=False)
            .returning(Job.id)
        )
        with self._session_factory() as session, session.begin():
            return session.execute(statement).scalar_one_or_none() is not None

    def finish(self, job_id: UUID, token: UUID, status: TerminalStatus,
               result: list[SimResult] | None, error: str | None) -> bool:
        if status not in ('succeeded', 'failed', 'timed_out'):
            raise ValueError(f'finish requires a terminal status, got {status!r}')
        payload = None if result is None else [item.model_dump(mode='json') for item in result]
        statement = (
            update(Job)
            .where(Job.id == job_id, Job.status == 'running', Job.attempt_token == token)
            .values(status=status, result=payload, error_code=error,
                    finished_at=datetime.now(timezone.utc))
            .returning(Job.id)
        )
        with self._session_factory() as session, session.begin():
            return session.execute(statement).scalar_one_or_none() is not None

    def set_dispatch_pending(self, job_id: UUID, value: bool) -> None:
        with self._session_factory() as session, session.begin():
            session.execute(update(Job).where(Job.id == job_id).values(dispatch_pending=value))

    def queued(self, limit: int, *, after: tuple[datetime, UUID] | None = None) -> list[JobView]:
        statement = (
            select(Job).where(Job.status == 'queued')
            .order_by(Job.created_at, Job.id).limit(limit)
        )
        if after is not None:
            statement = statement.where(tuple_(Job.created_at, Job.id) > tuple_(*after))
        with self._session_factory() as session:
            return [JobView.model_validate(job) for job in session.scalars(statement)]

    def mark_dispatched(self, job_id: UUID) -> None:
        with self._session_factory() as session, session.begin():
            session.execute(update(Job).where(
                Job.id == job_id, Job.status == 'queued').values(dispatch_pending=False))

    def expire_running(self, before: datetime) -> int:
        statement = (
            update(Job)
            .where(Job.status == 'running', Job.started_at.is_not(None), Job.started_at < before)
            .values(status='timed_out', error_code='timeout',
                    finished_at=datetime.now(timezone.utc))
            .returning(Job.id)
        )
        with self._session_factory() as session, session.begin():
            return len(session.execute(statement).scalars().all())

    def ping(self) -> None:
        with self._session_factory() as session:
            session.execute(text('SELECT 1'))
