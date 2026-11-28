"""Token and cost ledger for live LLM calls, with a hard monthly budget.

Every live call goes through :class:`MeteredLLM`:

1. ``reserve`` takes a PostgreSQL advisory lock, sums this UTC month's spend and refuses the
   call if spend plus the call's worst-case cost would pass ``monthly_budget``. Otherwise it
   inserts a ``reserved`` row carrying that worst-case cost. The lock serialises reservations,
   so concurrent requests cannot jointly overshoot the cap.
2. After the call, ``settle`` replaces the estimate with the provider's reported usage.

Worst case = every character of the prompt counted as one input token (generous for both
Chinese and English) plus ``max_tokens`` output tokens. If the provider omits ``usage``,
the estimate is kept and the row is marked ``estimated``. A transport failure keeps the
estimate too (the provider may have billed the request); an HTTP error response costs 0.
A row left ``reserved`` by a crash keeps counting its estimate, which errs on the safe side.
"""

import contextvars
import json
from datetime import datetime, timezone
from typing import Callable
from uuid import UUID, uuid4

from sqlalchemy import DateTime, Float, Integer, String, func, select, text, update
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column, sessionmaker

from rf_copilot.db.base import Base
from .client import LLMError, LLMReply, Message

# Arbitrary constant key for pg_advisory_xact_lock; one ledger per database.
_LOCK_KEY = 0x5246_4C4C  # "RFLL"
# Rows whose cost counts toward the budget. 'error' rows cost 0 and are kept for the trace.
_COUNTED = ('reserved', 'ok', 'estimated', 'unknown')

# Set by the agent around a request so ledger rows can be attributed to a session.
current_session: contextvars.ContextVar[UUID | None] = contextvars.ContextVar(
    'rf_llm_session', default=None)


class LLMBudgetExceeded(LLMError):
    """The monthly budget does not cover this call's worst-case cost."""


class LLMUsage(Base):
    """One live completion: tokens, cost and how the cost was determined."""

    __tablename__ = 'llm_usage'

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    session_id: Mapped[UUID | None] = mapped_column(PG_UUID(as_uuid=True), index=True)
    model: Mapped[str] = mapped_column(String(128), nullable=False)
    # reserved -> ok | estimated | unknown | error
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    input_tokens: Mapped[int | None] = mapped_column(Integer)
    output_tokens: Mapped[int | None] = mapped_column(Integer)
    cost: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False,
                                                 index=True)


def month_start(now: datetime) -> datetime:
    now = now.astimezone(timezone.utc)
    return now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


class UsageLedger:
    def __init__(self, session_factory: sessionmaker, input_price_per_1m: float,
                 output_price_per_1m: float | None, monthly_budget: float,
                 clock: Callable[[], datetime] | None = None):
        self._session_factory = session_factory
        self._input_price = input_price_per_1m
        self._output_price = output_price_per_1m or input_price_per_1m
        self._budget = monthly_budget
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    @property
    def monthly_budget(self) -> float:
        return self._budget

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self._input_price + output_tokens * self._output_price) / 1e6

    def month_cost(self) -> float:
        with self._session_factory() as session:
            return self._spent(session)

    def reserve(self, model: str, input_tokens: int, output_tokens: int) -> UUID:
        estimate = self.cost(input_tokens, output_tokens)
        with self._session_factory() as session, session.begin():
            session.execute(text('SELECT pg_advisory_xact_lock(:key)'), {'key': _LOCK_KEY})
            spent = self._spent(session)
            if spent + estimate > self._budget:
                raise LLMBudgetExceeded(
                    f'monthly LLM budget {self._budget:g} reached: spent {spent:.4f}, '
                    f'this call may cost up to {estimate:.4f}')
            row = LLMUsage(session_id=current_session.get(), model=model, status='reserved',
                           input_tokens=input_tokens, output_tokens=output_tokens,
                           cost=estimate, created_at=self._clock())
            session.add(row)
            session.flush()
            return row.id

    def settle(self, usage_id: UUID, status: str, input_tokens: int | None = None,
               output_tokens: int | None = None) -> None:
        values: dict = {'status': status}
        if status == 'ok':
            values |= {'input_tokens': input_tokens, 'output_tokens': output_tokens,
                       'cost': self.cost(input_tokens or 0, output_tokens or 0)}
        elif status == 'error':
            values |= {'input_tokens': 0, 'output_tokens': 0, 'cost': 0.0}
        # 'estimated' and 'unknown' keep the reserved worst-case cost.
        with self._session_factory() as session, session.begin():
            session.execute(update(LLMUsage).where(LLMUsage.id == usage_id).values(**values))

    def _spent(self, session) -> float:
        total = session.execute(
            select(func.coalesce(func.sum(LLMUsage.cost), 0.0))
            .where(LLMUsage.created_at >= month_start(self._clock()))
            .where(LLMUsage.status.in_(_COUNTED))).scalar_one()
        return float(total)


class MeteredLLM:
    """Wrap a live client: refuse calls past the budget, record what each call cost."""

    def __init__(self, inner, ledger: UsageLedger, model: str, max_tokens: int):
        self._inner = inner
        self._ledger = ledger
        self._model = model
        self._max_tokens = max_tokens

    @property
    def ledger(self) -> UsageLedger:
        return self._ledger

    def complete(self, messages: list[Message], tools: list[dict] | None = None) -> LLMReply:
        usage_id = self._ledger.reserve(self._model, _prompt_size(messages, tools),
                                        self._max_tokens)
        try:
            reply = self._inner.complete(messages, tools)
        except LLMError as exc:
            transport = str(exc).startswith('transport error')
            self._ledger.settle(usage_id, 'unknown' if transport else 'error')
            raise
        except Exception:
            self._ledger.settle(usage_id, 'unknown')
            raise
        if reply.input_tokens is None or reply.output_tokens is None:
            self._ledger.settle(usage_id, 'estimated')
        else:
            self._ledger.settle(usage_id, 'ok', reply.input_tokens, reply.output_tokens)
        return reply

    def close(self) -> None:
        close = getattr(self._inner, 'close', None)
        if close is not None:
            close()


def _prompt_size(messages: list[Message], tools: list[dict] | None) -> int:
    """Upper-bound input tokens: one token per character of the serialised request."""
    payload = [message.model_dump(mode='json') for message in messages]
    return len(json.dumps(payload, ensure_ascii=False)) + len(
        json.dumps(tools or [], ensure_ascii=False))
