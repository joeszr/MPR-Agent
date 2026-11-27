"""Bounded DFT signal sampling and explicit-parameter drive evaluation."""
import numpy as np
import DFT_ofdm_mainV2 as legacy
from .cp import context, thresholds, result_from_evaluation
from .schemas import TrialResult

# Legacy start points per PA model (DFT_ofdm_mainV2.py: 'MP1=-25, HZW=-15').
# HZW_HB fails at low drive, so starting at the MP1 value hides valid points.
START_DB = {'HZW_HB': -15}


def evaluate_drive(signal, k_db, profile, thresholds, pa_model):
    raw = legacy.evaluate_drive(signal, k_db, context(profile), thresholds, pa_model, detailed=True)
    return result_from_evaluation(raw, signal, k_db, thresholds, 'dft')


def run(config, profile, trial_index):
    from .engine import search
    seed = config.seed+trial_index
    try:
        signal = legacy.build_trial_signal(context(profile), config.rb_start, config.rb_count,
            config.mod_order, np.random.RandomState(seed), max_resamples=100)
    except ValueError as exc:
        if str(exc) != 'resample_limit':
            raise
        return TrialResult(trial_index=trial_index, seed=seed, status='error', reason='resample_limit',
                           power_db_ref=None, drive_db=None, metrics={})
    signal.trial_index, signal.seed = trial_index, seed
    limits = thresholds(config)
    return search(lambda k: evaluate_drive(signal, k, profile, limits, config.pa_model),
                  START_DB[config.pa_model])
