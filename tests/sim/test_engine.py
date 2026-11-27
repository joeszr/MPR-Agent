import pytest
from rf_copilot.sim.engine import search, simulate
from rf_copilot.sim.schemas import TrialResult, Metric


def trial(k, passed=True, index=0):
    return TrialResult(trial_index=index, seed=42+index, status='pass' if passed else 'fail',
                       power_db_ref=k, drive_db=k, reason=None,
                       metrics={'aclr_left': Metric(value=32 if passed else 30, unit='dB',
                           limit=31, margin=1 if passed else -1, status='pass' if passed else 'fail')})


def test_search_returns_metrics_of_last_success():
    best = search(lambda k: trial(k, k <= -10), -15)
    assert best.drive_db == pytest.approx(-10)
    assert best.metrics['aclr_left'].status == 'pass'


def test_search_respects_drive_cap():
    calls = []
    def evaluate(k):
        calls.append(k)
        return trial(k)
    best = search(evaluate, -15, max_db=10)
    assert best.status == 'error' and best.reason == 'search_limit'
    assert max(calls) <= 10


def test_search_evaluation_budget_and_no_success():
    calls = []
    def evaluate(k):
        calls.append(k)
        return trial(k)
    assert search(evaluate, -15, max_evaluations=2).reason == 'search_limit'
    assert len(calls) == 2
    best = search(lambda k: trial(k, False), -15)
    assert best.reason == 'no_valid_point' and best.power_db_ref is None


def test_partial_trials_fail_whole(monkeypatch, make_config):
    from rf_copilot.sim import cp
    monkeypatch.setattr(cp, 'evaluate_drive', lambda signal, k, profile, thresholds, pa_model:
                        trial(k, signal.trial_index == 0 and k <= -10, signal.trial_index))
    r = simulate(make_config(trials=2))
    assert r.trials[0].status == 'pass'
    assert r.trials[1].status == 'error' and r.trials[1].power_db_ref is None
    assert r.status == 'error' and r.output_power_db_ref is None


def test_dft_non_smooth_skipped(make_config):
    r = simulate(make_config(waveform='dft', rb_count=7, threshold_profile_id='legacy_dft_v1'))
    assert r.status == 'skipped' and r.output_power_db_ref is None


def test_reproducibility_and_parent_globals(make_config):
    import CP_ofdm_mainV6 as legacy
    previous = legacy.MONTE_CARLO, legacy.NRB, legacy.PA_MODEL_TYPE
    a, b = simulate(make_config()), simulate(make_config())
    assert a.status == b.status == 'pass'
    assert a.trials == b.trials and a.mpr_db is None
    assert a.trials[0].metrics['ibe'].status == 'not_evaluated'
    assert (legacy.MONTE_CARLO, legacy.NRB, legacy.PA_MODEL_TYPE) == previous


def test_trials_use_independent_seeds_and_linear_mean(make_config):
    import numpy as np
    result = simulate(make_config(trials=2))
    single = simulate(make_config(seed=43))
    assert result.trials[1].power_db_ref == single.trials[0].power_db_ref
    expected = 10*np.log10(np.mean([10**(t.power_db_ref/10) for t in result.trials]))
    assert result.output_power_db_ref == pytest.approx(expected)


def test_new_core_ignores_legacy_configuration_globals(monkeypatch, make_config):
    import CP_ofdm_mainV6 as legacy
    expected = simulate(make_config()).trials
    monkeypatch.setattr(legacy, 'NRB', 1)
    monkeypatch.setattr(legacy, 'Fs', 1)
    monkeypatch.setattr(legacy, 'PA_MODEL_TYPE', 'MP1')
    assert simulate(make_config()).trials == expected


def test_dft_resampling_stops_at_one_hundred(monkeypatch, make_config):
    import numpy as np
    import DFT_ofdm_mainV2 as legacy
    calls = []
    def constant_symbols(bits, order, input_type):
        calls.append(1)
        return np.ones((12, 1), dtype=complex)
    monkeypatch.setattr(legacy, 'qammod', constant_symbols)
    result = simulate(make_config(waveform='dft', threshold_profile_id='legacy_dft_v1'))
    assert len(calls) == 100
    assert result.status == 'error' and result.reason == 'resample_limit'
    assert result.output_power_db_ref is None


def test_dft_valid_trial_and_strict_json(make_config):
    import json
    result = simulate(make_config(waveform='dft', rb_count=1, threshold_profile_id='legacy_dft_v1'))
    assert result.status == 'pass'
    assert result.trials[0].metrics['ibe'].status == 'pass'
    json.loads(result.model_dump_json(), parse_constant=lambda x: pytest.fail(x))


def test_dft_multi_rb_hzw_hb_finds_compliant_drive(make_config):
    # HZW_HB fails at low drive; the search must start at the HZW start point (-15 dB),
    # not the MP1 one (-25 dB), or this valid allocation is misreported as no_valid_point.
    result = simulate(make_config(waveform='dft', rb_start=120, rb_count=12,
                                  threshold_profile_id='legacy_dft_v1'))
    assert result.status == 'pass', result.reason
    assert result.output_power_db_ref is not None


def test_results_carry_legacy_caveats(make_config):
    cp_result = simulate(make_config())
    assert 'evm_snr_not_applied' in cp_result.caveats
    assert 'ibe_not_evaluated' in cp_result.caveats
    dft_qpsk = simulate(make_config(waveform='dft', mod_order=4, threshold_profile_id='legacy_dft_v1'))
    assert 'dft_qpsk_evm_threshold_experimental' in dft_qpsk.caveats
    assert 'ibe_not_evaluated' not in dft_qpsk.caveats
