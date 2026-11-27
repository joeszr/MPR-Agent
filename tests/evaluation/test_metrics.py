"""Metric definitions that the report must quote unchanged."""

import pytest

from rf_copilot.evaluation.metrics import (paired_outcomes, percentile, recall_at_k,
                                           retrieval_inputs, support_rate, wilson_interval)


def test_recall_definition():
    assert recall_at_k([{'a', 'b'}, {'c'}], [['a'], ['c']]) == pytest.approx(0.75)


def test_recall_excludes_no_answer(split_questions):
    questions = split_questions('test', answerable=2, conditional=0, no_answer=1)
    gold, predicted = retrieval_inputs(questions, {'test-a0': ['pn-aclr'],
                                                   'test-n0': ['pn-aclr']})
    assert len(gold) == len(predicted) == 2
    assert gold[0] == {'pn-aclr'}


def test_wilson_interval_bounds():
    low, high = wilson_interval(18, 18)
    assert 0.80 < low < 0.85
    assert high == pytest.approx(1.0)


def test_support_rate_empty_is_none():
    assert support_rate([]) == (0, 0, None)


def test_support_rate_counts_only_explicit_booleans():
    annotations = [{'supported': True}, {'supported': False}, {'note': 'unmarked'}]
    assert support_rate(annotations) == (1, 3, pytest.approx(1 / 3))


def test_paired_outcomes():
    assert paired_outcomes([True, True, False, False], [True, False, True, False]) == {
        'both': 1, 'a_only': 1, 'b_only': 1, 'neither': 1}


def test_percentile_is_none_without_samples():
    assert percentile([], 0.5) is None


def test_percentile_nearest_rank():
    assert percentile([10, 20, 30, 40], 0.5) == 20
    assert percentile([10, 20, 30, 40], 0.95) == 40
