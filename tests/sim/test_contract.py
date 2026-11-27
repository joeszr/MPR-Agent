"""Boundary rules for the simulation input/output contract."""

import json

import pytest
from pydantic import ValidationError

from rf_copilot.sim.profiles import RadioProfile, get_profile
from rf_copilot.sim.schemas import ExperimentRequest, Metric, SimResult, TrialResult

pytestmark = pytest.mark.unit


def test_profile_and_budget(make_config):
    cfg = make_config(rb_start=272, rb_count=1)
    profile = get_profile(cfg.profile_id)
    assert (profile.nrb, profile.cbw_mhz, profile.scs_khz) == (273, 100, 30)
    assert (profile.fs_khz, profile.ifft, profile.cp_len) == (614400, 20480, 15360)
    assert profile.reference_power_db_ref is None
    assert len(ExperimentRequest(configs=[cfg, cfg]).configs) == 2
    with pytest.raises(ValidationError):
        ExperimentRequest(configs=[cfg, cfg, cfg])
    with pytest.raises(ValidationError):
        ExperimentRequest(configs=[])


@pytest.mark.parametrize('override', [
    {'rb_start': 273}, {'rb_start': -1}, {'rb_count': 0},
    {'rb_start': 200, 'rb_count': 74}, {'trials': 4}, {'trials': 0},
    {'pa_model': 'MP1'}, {'seed': -1}, {'seed': 2**32},
    {'seed': 2**32 - 1, 'trials': 2}, {'unknown_field': 1},
    {'profile_id': 'unknown'}, {'waveform': 'other'}, {'mod_order': 1024},
    {'threshold_profile_id': 'legacy_dft_v1'},
    {'rb_start': 0.5}, {'rb_count': True},
])
def test_invalid_configs_rejected(make_config, override):
    with pytest.raises(ValidationError):
        make_config(**override)


def test_supported_waveforms_modulations_and_seed_boundary(make_config):
    for order in (4, 16, 64, 256):
        assert make_config(mod_order=order).mod_order == order
    assert make_config(seed=2**32 - 1).seed == 2**32 - 1
    assert make_config(waveform='dft', threshold_profile_id='legacy_dft_v1').waveform == 'dft'


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), -float('inf')])
def test_result_never_serialises_non_finite(make_config, bad):
    metric = Metric(value=bad, unit='dB', limit=bad, margin=bad, status='error')
    trial = TrialResult(trial_index=0, seed=42, status='error', power_db_ref=bad,
                        drive_db=bad, metrics={'aclr_left': metric}, reason='non_finite')
    result = SimResult(config=make_config(), status='error', trials=[trial],
                       output_power_db_ref=bad, mpr_db=bad, reason='non_finite', elapsed_s=0)
    data = json.loads(result.model_dump_json(), parse_constant=lambda x: pytest.fail(x))
    assert result.output_power_db_ref is None
    assert data['mpr_db'] is None and data['trials'][0]['drive_db'] is None
    assert data['trials'][0]['metrics']['aclr_left']['value'] is None
    assert data['trials'][0]['metrics']['aclr_left']['limit'] is None
    assert data['trials'][0]['metrics']['aclr_left']['margin'] is None


def test_result_round_trip_and_extra_fields_forbidden(make_config):
    cfg = make_config()
    result = SimResult(config=cfg, status='error', trials=[],
                       output_power_db_ref=None, mpr_db=None, reason='x', elapsed_s=0)
    assert SimResult.model_validate_json(result.model_dump_json()) == result
    for model, values in [
        (ExperimentRequest, dict(configs=[cfg])),
        (Metric, dict(value=None, unit='dB', limit=None, margin=None, status='not_evaluated')),
        (TrialResult, dict(trial_index=0, seed=42, status='error', power_db_ref=None,
                           drive_db=None, metrics={}, reason='x')),
        (SimResult, result.model_dump()),
    ]:
        with pytest.raises(ValidationError):
            model(**(values | {'unknown_field': 1}))


def test_unknown_profile_and_non_finite_elapsed_rejected(make_config):
    with pytest.raises(ValueError):
        get_profile('unknown')
    with pytest.raises(ValidationError):
        SimResult(config=make_config(), status='error', trials=[],
                  output_power_db_ref=None, mpr_db=None, reason='x', elapsed_s=float('nan'))


def test_profile_accepts_optional_finite_reference_without_calibrating_registry():
    profile = RadioProfile(profile_id='fr1_100m_30k_legacy_v1', reference_power_db_ref=-5.0)
    assert profile.reference_power_db_ref == -5.0
    assert get_profile(profile.profile_id).reference_power_db_ref is None
    for bad in (float('nan'), float('inf'), -float('inf')):
        with pytest.raises(ValidationError):
            RadioProfile(profile_id=profile.profile_id, reference_power_db_ref=bad)


@pytest.mark.parametrize('version', ['engine-v2', 'x' * 10_000])
def test_unknown_engine_version_is_rejected(make_config, version):
    with pytest.raises(ValidationError):
        make_config(engine_version=version)
