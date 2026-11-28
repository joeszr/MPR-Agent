"""Usage ledger: real cost per call, a hard monthly cap, and safe handling of failures."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pytest
from sqlalchemy import select, text

from rf_copilot.llm.client import LLMError, LLMReply, Message
from rf_copilot.llm.usage import LLMBudgetExceeded, LLMUsage, MeteredLLM, UsageLedger

NOW = datetime(2026, 11, 27, 12, 0, tzinfo=timezone.utc)
PROMPT = [Message(role='user', content='hi')]


@pytest.fixture(autouse=True)
def clean_usage(session_factory):
    with session_factory() as session, session.begin():
        session.execute(text('TRUNCATE TABLE llm_usage'))
    yield


class FakeLLM:
    def __init__(self, reply=None, error: Exception | None = None):
        self.reply = reply or LLMReply(text='ok', input_tokens=1000, output_tokens=500)
        self.error = error
        self.calls = 0

    def complete(self, messages, tools=None):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.reply


def _ledger(session_factory, budget=10.0, clock=lambda: NOW):
    # 2 per 1M input, 8 per 1M output: 1000 in + 500 out = 0.002 + 0.004 = 0.006
    return UsageLedger(session_factory, 2.0, 8.0, budget, clock=clock)


def _rows(session_factory):
    with session_factory() as session:
        return session.execute(select(LLMUsage)).scalars().all()


def test_successful_call_records_reported_tokens_and_cost(session_factory):
    ledger = _ledger(session_factory)
    MeteredLLM(FakeLLM(), ledger, 'm', max_tokens=1024).complete(PROMPT)
    [row] = _rows(session_factory)
    assert row.status == 'ok' and row.input_tokens == 1000 and row.output_tokens == 500
    assert row.cost == pytest.approx(0.006)
    assert ledger.month_cost() == pytest.approx(0.006)


def test_output_price_defaults_to_input_price(session_factory):
    ledger = UsageLedger(session_factory, 2.0, None, 10.0, clock=lambda: NOW)
    assert ledger.cost(1000, 500) == pytest.approx(0.003)


def test_call_is_refused_before_reaching_the_model_when_budget_is_spent(session_factory):
    # Worst case of one call: ~40 prompt chars at 2/1M + 1024 output tokens at 8/1M ≈ 0.0083.
    ledger = _ledger(session_factory, budget=0.005)
    inner = FakeLLM()
    with pytest.raises(LLMBudgetExceeded, match='monthly LLM budget'):
        MeteredLLM(inner, ledger, 'm', max_tokens=1024).complete(PROMPT)
    assert inner.calls == 0
    assert _rows(session_factory) == []


def test_missing_usage_keeps_the_worst_case_estimate(session_factory):
    ledger = _ledger(session_factory)
    MeteredLLM(FakeLLM(LLMReply(text='ok')), ledger, 'm', max_tokens=1024).complete(PROMPT)
    [row] = _rows(session_factory)
    assert row.status == 'estimated' and row.output_tokens == 1024
    assert row.cost > 1024 * 8.0 / 1e6


def test_http_error_costs_nothing(session_factory):
    ledger = _ledger(session_factory)
    with pytest.raises(LLMError):
        MeteredLLM(FakeLLM(error=LLMError('completion failed: HTTP 500')), ledger, 'm',
                   max_tokens=1024).complete(PROMPT)
    [row] = _rows(session_factory)
    assert row.status == 'error' and row.cost == 0
    assert ledger.month_cost() == 0


def test_transport_error_keeps_the_estimate(session_factory):
    ledger = _ledger(session_factory)
    with pytest.raises(LLMError):
        MeteredLLM(FakeLLM(error=LLMError('transport error: ReadTimeout')), ledger, 'm',
                   max_tokens=1024).complete(PROMPT)
    [row] = _rows(session_factory)
    assert row.status == 'unknown' and row.cost > 0
    assert ledger.month_cost() == pytest.approx(row.cost)


def test_previous_month_does_not_count(session_factory):
    october = _ledger(session_factory, clock=lambda: datetime(2026, 10, 31, 23, 0,
                                                              tzinfo=timezone.utc))
    MeteredLLM(FakeLLM(), october, 'm', max_tokens=1024).complete(PROMPT)
    assert _ledger(session_factory).month_cost() == 0


def test_concurrent_reservations_never_overshoot_the_budget(session_factory):
    # Each reservation is ~0.0083 worst case; a budget of 0.05 admits at most 6 of 20.
    ledger = _ledger(session_factory, budget=0.05)

    def attempt(_):
        try:
            ledger.reserve('m', 40, 1024)
            return True
        except LLMBudgetExceeded:
            return False

    with ThreadPoolExecutor(max_workers=10) as pool:
        admitted = sum(pool.map(attempt, range(20)))
    assert admitted == int(0.05 // ledger.cost(40, 1024))
    assert ledger.month_cost() <= 0.05


def test_rows_are_attributed_to_the_current_session(session_factory):
    from uuid import uuid4
    from rf_copilot.llm.usage import current_session

    session_id = uuid4()
    token = current_session.set(session_id)
    try:
        MeteredLLM(FakeLLM(), _ledger(session_factory), 'm', max_tokens=1024).complete(PROMPT)
    finally:
        current_session.reset(token)
    [row] = _rows(session_factory)
    assert row.session_id == session_id
