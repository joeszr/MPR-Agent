"""Explicit-parameter adapter for the extracted CP numerical primitives."""
from types import SimpleNamespace
import math
import numpy as np
import CP_ofdm_mainV6 as legacy
from .metrics import evm_metric, ratio_metric
from .schemas import Metric, TrialResult


def context(profile):
    return SimpleNamespace(NRB=profile.nrb, CBW=profile.cbw_mhz, Fs=profile.fs_khz,
        ifft_length=profile.ifft, REF_SCS=profile.scs_khz, scs=profile.scs_khz,
        ds=1, FFT_factor=profile.fs_khz/profile.ifft,
        bins_per_1MHz=1000/(profile.fs_khz/profile.ifft),
        scs_step=profile.scs_khz/(profile.fs_khz/profile.ifft),
        symbol_count=1, CP_length=profile.cp_len, SNR=40, freq_band='FR1')


def thresholds(config):
    evm = {4: 17.5 if config.waveform == 'cp' else 3.5, 16: 12.5, 64: 8, 256: 3.5}
    return SimpleNamespace(EVMLevel=evm[config.mod_order], ACLR_spec=31)


def caveats(config) -> list[str]:
    """Known limits of the legacy measurements, attached to every result (spec section 5)."""
    notes = ['evm_snr_not_applied']  # legacy EVM checks compute noise power but never add it
    if config.waveform == 'cp':
        notes.append('ibe_not_evaluated')
    if config.waveform == 'dft' and config.mod_order == 4:
        notes.append('dft_qpsk_evm_threshold_experimental')  # 3.5% is a tightened, non-spec value
    return notes


def result_from_evaluation(raw, signal, k, limits, waveform):
    aclr, sem, ibe, evm = raw.flags
    metrics = {name: ratio_metric(raw.aclr[name], limits.ACLR_spec)
               for name in ('aclr_left', 'aclr_right')}
    metrics['evm'] = evm_metric(raw.evm, limits.EVMLevel)
    metrics['sem'] = Metric(value=None, unit='boolean', limit=None, margin=None,
                            status='pass' if sem else 'fail')
    metrics['ibe'] = Metric(value=None, unit='boolean', limit=None, margin=None,
                            status='not_evaluated' if waveform == 'cp' else ('pass' if ibe else 'fail'))
    finite_power = math.isfinite(raw.power) and raw.power > 0
    status = ('error' if not finite_power or any(m.status == 'error' for m in metrics.values())
              else ('pass' if all(raw.flags) else 'fail'))
    return TrialResult(trial_index=signal.trial_index, seed=signal.seed, status=status,
                       power_db_ref=10*np.log10(raw.power) if finite_power else None,
                       drive_db=k, metrics=metrics, reason='non_finite_measurement' if status == 'error' else None)


def evaluate_drive(signal, k_db, profile, thresholds, pa_model):
    raw = legacy.evaluate_drive(signal, k_db, context(profile), thresholds, pa_model, detailed=True)
    return result_from_evaluation(raw, signal, k_db, thresholds, 'cp')


def run(config, profile, trial_index):
    from .engine import search
    seed = config.seed+trial_index
    signal = legacy.build_trial_signal(context(profile), config.rb_start, config.rb_count,
                                       config.mod_order, np.random.RandomState(seed))
    signal.trial_index, signal.seed = trial_index, seed
    limits = thresholds(config)
    return search(lambda k: evaluate_drive(signal, k, profile, limits, config.pa_model), -15)
