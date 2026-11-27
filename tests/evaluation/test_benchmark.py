"""Benchmark summary keeps cache hits out of the simulation latency."""

import pytest

from rf_copilot.evaluation.benchmark import mark_deduplicated, summarize


def record(**overrides):
    values = {'cache_hit': False, 'status': 'succeeded', 'submit_ms': 5.0,
              'queue_ms': 10.0, 'compute_ms': 100.0, 'llm_ms': 0.0, 'e2e_ms': 120.0}
    return values | overrides


def test_benchmark_separates_cache_hits():
    summary = summarize([
        record(compute_ms=100.0),
        record(compute_ms=300.0),
        record(cache_hit=True, compute_ms=9999.0, queue_ms=None),
    ])
    assert summary['compute_ms']['p50'] == 100.0
    assert summary['compute_ms']['p95'] == 300.0
    assert summary['cache_hits'] == 1
    assert summary['hit_rate'] == pytest.approx(1 / 3)


def test_benchmark_counts_failures():
    summary = summarize([record(), record(status='failed')])
    assert summary['failures'] == 1


def test_benchmark_segments_use_available_records():
    summary = summarize([record(queue_ms=None), record(queue_ms=20.0)])
    assert summary['queue_ms']['n'] == 1
    assert summary['queue_ms']['p50'] == 20.0


def test_cold_duplicates_are_measured_as_hits():
    records = mark_deduplicated([
        record(job_id='j1', submitted_at=2.0),
        record(job_id='j1', submitted_at=1.0),
        record(job_id='j2', submitted_at=3.0),
    ])
    assert [r['cache_hit'] for r in records] == [True, False, False]
    assert records[0]['compute_ms'] is None and records[1]['compute_ms'] == 100.0
    assert all('submitted_at' not in r for r in records)
    assert summarize(records)['compute_ms']['n'] == 2
