"""Durable agent sessions, tool budgets and the tool-call trace."""

from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import CHAR, DateTime, ForeignKey, String, text
from sqlalchemy.dialects.postgresql import JSONB, UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column

from rf_copilot.db.base import Base

InvocationStatus = str  # 'reserved', 'ok' or 'error'


class AgentSession(Base):
    """Budget counters and the single-request lease for one conversation."""

    __tablename__ = 'agent_sessions'

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    tools_used: Mapped[int] = mapped_column(nullable=False, default=0, server_default=text('0'))
    experiments_submitted: Mapped[int] = mapped_column(
        nullable=False, default=0, server_default=text('0'))
    active_request: Mapped[UUID | None] = mapped_column(PG_UUID(as_uuid=True))
    lease_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    lease_token: Mapped[UUID | None] = mapped_column(PG_UUID(as_uuid=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text('now()'))


class ToolInvocation(Base):
    """Transactional record of one reserved tool call, successful or not."""

    __tablename__ = 'tool_invocations'

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    session_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True),
        ForeignKey('agent_sessions.id', ondelete='CASCADE'), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(64), nullable=False)
    args_hash: Mapped[str] = mapped_column(CHAR(64), nullable=False)
    status: Mapped[InvocationStatus] = mapped_column(String(16), nullable=False)
    result_ref: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    request_key: Mapped[str | None] = mapped_column(String(64), index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=text('now()'))
