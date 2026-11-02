"""Exercise real subprocess capture, isolation, reproducibility and hard timeout."""

import json
from pathlib import Path

import pytest

from rf_copilot.sim.baseline import capture

FIXTURES = Path(__file__).parent / 'fixtures'
pytestmark = pytest.mark.integration


def write_cases(tmp_path, cases):
    path = tmp_path / 'cases.json'
    path.write_text(json.dumps(cases), encoding='utf-8')
    return path


def test_real_capture_is_reproducible_and_does_not_change_parent(tmp_path):
    import CP_ofdm_mainV6 as cp
    previous = (cp.MONTE_CARLO, cp.mod_order, cp.PA_MODEL_TYPE)
    cases = [{'id': 'cp', 'kind': 'real', 'config': {
        'waveform': 'cp', 'rb_start': 0, 'rb_count': 1}}]
    path = write_cases(tmp_path, cases)
    first = capture(path, tmp_path / 'first.json')[0]
    second = capture(path, tmp_path / 'second.json')[0]
    assert first['status'] == second['status'] == 'captured'
    assert first['outputpower'] == second['outputpower']
    assert first['trials'] == second['trials']
    assert first['trials'][0]['seed'] == 42
    assert first['elapsed_s'] > 0
    assert first['power_unit'] == 'dB_ref'
    assert first['environment']['numpy']
    assert (cp.MONTE_CARLO, cp.mod_order, cp.PA_MODEL_TYPE) == previous


def test_each_trial_uses_its_own_derived_seed(tmp_path):
    cases = [
        {'id': 'multi', 'kind': 'real', 'config': {'trials': 2}},
        {'id': 'seed43', 'kind': 'real', 'config': {'seed': 43}},
    ]
    result = capture(write_cases(tmp_path, cases), tmp_path / 'out.json')
    assert [trial['seed'] for trial in result[0]['trials']] == [42, 43]
    assert result[0]['trials'][1]['outputpower'] == result[1]['outputpower']


def test_invalid_skipped_and_substitutes_are_distinct(tmp_path):
    cases = json.loads((FIXTURES / 'sim_cases.json').read_text(encoding='utf-8'))[6:]
    results = capture(write_cases(tmp_path, cases), tmp_path / 'out.json')
    assert [row['status'] for row in results] == [
        'invalid', 'skipped', 'expected_only', 'expected_only', 'expected_only', 'expected_only']
    assert all(row['outputpower'] is None for row in results)
    assert results[0]['origin'] == 'contract_validation'
    assert results[1]['reason'] == 'dft_non_5_smooth'
    assert results[2]['expected']['status'] == 'error'
    assert results[4]['expected']['margin'] == 0
    assert results[5]['expected']['status'] == 'not_evaluated'


def test_timeout_terminates_child_and_serialises_strict_json(tmp_path):
    cases = [{'id': 'cp', 'kind': 'real', 'config': {}}]
    output = tmp_path / 'out.json'
    result = capture(write_cases(tmp_path, cases), output, timeout_s=0.001)
    assert result[0]['status'] == 'timeout'
    assert result[0]['outputpower'] is None
    assert result[0]['reason'] == 'case_timeout'
    assert json.loads(output.read_text(), parse_constant=lambda x: pytest.fail(x)) == result


@pytest.mark.parametrize('timeout', [0, -1, float('nan'), float('inf')])
def test_invalid_timeout_rejected(tmp_path, timeout):
    with pytest.raises(ValueError):
        capture(write_cases(tmp_path, []), tmp_path / 'out.json', timeout_s=timeout)


def test_committed_baseline_has_twelve_honest_records():
    cases = json.loads((FIXTURES / 'sim_cases.json').read_text(encoding='utf-8'))
    rows = json.loads((FIXTURES / 'legacy_baseline.json').read_text(encoding='utf-8'),
                      parse_constant=lambda x: pytest.fail(x))
    assert len(cases) == len(rows) == 12
    assert [row['id'] for row in rows] == [case['id'] for case in cases]
    assert [row['status'] for row in rows[:8]] == ['captured'] * 6 + ['invalid', 'skipped']
    assert all(row['status'] == 'expected_only' for row in rows[8:])
    assert all(row['config']['seed'] == 42 and row['config']['trials'] == 1 for row in rows[:8])
    assert all(row['elapsed_s'] >= 0 for row in rows)
