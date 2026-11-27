"""Database model and serialisable view of a simulation job."""

from datetime import datetime
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict
from sqlalchemy import CHAR, Boolean, DateTime, String, text
from sqlalchemy.dialects.postgresql import JSONB, UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column

from rf_copilot.db.base import Base
from rf_copilot.sim.schemas import SimResult

JobStatus = Literal['queued', 'running', 'succeeded', 'failed', 'timed_out']
TerminalStatus = Literal['succeeded', 'failed', 'timed_out']


class Job(Base):
    __tablename__ = 'jobs'

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    request_hash: Mapped[str] = mapped_column(CHAR(64), unique=True, nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    request: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    result: Mapped[list[dict[str, Any]] | None] = mapped_column(JSONB)
    error_code: Mapped[str | None] = mapped_column(String(64))
    dispatch_pending: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=text('false'))
    attempt_token: Mapped[UUID | None] = mapped_column(PG_UUID(as_uuid=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True, server_default=text('now()'))
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class JobView(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    status: JobStatus
    request: dict[str, Any]
    result: list[SimResult] | None
    dispatch_pending: bool
    error_code: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    request_hash: str
    attempt_token: UUID | None
