"""Bounded search and independent-trial simulation orchestration."""
from collections.abc import Callable
import json
import time
import numpy as np
from . import cp, dft
from .metrics import mpr
from .profiles import get_profile
from .schemas import SimConfig, SimResult, TrialResult


def search(evaluate: Callable[[float], TrialResult], start_db: float,
           max_db=10.0, max_evaluations=200) -> TrialResult:
    """Search from start_db < max_db with a positive evaluation budget.

    The simulation adapters supply fixed valid bounds; this is not a public
    replacement for SimConfig input validation.
    """
    k, count, best, last = start_db, 0, None, None
    for step in (5, 1, .2):
        while True:
            if count >= max_evaluations or k >= max_db:
                return _search_error(last, 'search_limit')
            previous = k
            k = min(k+step, max_db)
            last = evaluate(k)
            count += 1
            if last.status == 'error':
                return last.model_copy(update={'power_db_ref': None})
            if last.status != 'pass':
                k = previous
                break
            best = last
    return best if best is not None else _search_error(last, 'no_valid_point')


def _search_error(last, reason):
    return last.model_copy(update={'status': 'error', 'reason': reason, 'power_db_ref': None})


def simulate(config: SimConfig) -> SimResult:
    start = time.perf_counter()
    profile = get_profile(config.profile_id)
    size = 12*config.rb_count
    for factor in (2, 3, 5):
        while size % factor == 0:
            size //= factor
    if config.waveform == 'dft' and size != 1:
        return SimResult(config=config, status='skipped', trials=[], output_power_db_ref=None,
                         mpr_db=None, reason='dft_non_5_smooth', elapsed_s=time.perf_counter()-start,
                         caveats=cp.caveats(config))
    runner = cp if config.waveform == 'cp' else dft
    trials = [runner.run(config, profile, i) for i in range(config.trials)]
    success = all(t.status == 'pass' for t in trials)
    power = float(10*np.log10(np.mean([10**(t.power_db_ref/10) for t in trials]))) if success else None
    return SimResult(config=config, status='pass' if success else 'error', trials=trials,
                     output_power_db_ref=power, mpr_db=mpr(power, profile.reference_power_db_ref) if success else None,
                     reason=('reference_power_unavailable' if profile.reference_power_db_ref is None else None)
                            if success else next(t.reason for t in trials if t.status != 'pass'),
                     elapsed_s=time.perf_counter()-start, caveats=cp.caveats(config))


def smoke(waveform, seed):
    results = []
    for rb_start, rb_count in ((0, 1), (120, 12)):
        config = SimConfig(waveform=waveform, profile_id='fr1_100m_30k_legacy_v1',
            rb_start=rb_start, rb_count=rb_count, mod_order=256, pa_model='HZW_HB',
            seed=seed, trials=1, threshold_profile_id=f'legacy_{waveform}_v1', engine_version='engine-v1')
        results.append(simulate(config).model_dump(mode='json'))
    print(json.dumps({'power_unit': 'dB_ref', 'results': results}, ensure_ascii=False, allow_nan=False))
