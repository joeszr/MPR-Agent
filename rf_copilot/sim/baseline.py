"""Capture legacy behavior in bounded child processes, never in the caller.

`captured` means a measurement was recorded, not that RF limits passed.
Substitute cases contain expectations only; Task 2 must exercise them.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time

from pydantic import ValidationError

from .profiles import get_profile
from .schemas import SimConfig


def _config_values(case: dict) -> dict:
    waveform = case.get('config', {}).get('waveform', 'cp')
    return dict(
        waveform=waveform, profile_id='fr1_100m_30k_legacy_v1',
        rb_start=0, rb_count=1, mod_order=256, pa_model='HZW_HB', seed=42,
        trials=1, threshold_profile_id=f'legacy_{waveform}_v1', engine_version='engine-v1',
    ) | case.get('config', {})


def _run_case(case: dict) -> dict:
    if case['kind'] == 'substitute':
        return dict(status='expected_only', origin='expectation',
                    reason='not_executed_in_task1', expected=case['expected'])

    values = _config_values(case)
    try:
        cfg = SimConfig(**values)
    except ValidationError as exc:
        return dict(status='invalid', origin='contract_validation', config=values,
                    reason=str(exc))

    # All legacy global mutations are confined to this disposable process.
    import numpy as np

    profile = get_profile(cfg.profile_id)
    legacy = importlib.import_module('CP_ofdm_mainV6' if cfg.waveform == 'cp' else 'DFT_ofdm_mainV2')
    settings = dict(
        freq_band='FR1', PA_MODEL_TYPE=cfg.pa_model, NRB=profile.nrb,
        CBW=profile.cbw_mhz, Fs=profile.fs_khz, ifft_length=profile.ifft,
        REF_SCS=profile.scs_khz, scs=profile.scs_khz, CP_length=profile.cp_len,
        FFT_factor=profile.fs_khz / profile.ifft,
        bins_per_1MHz=1000 / (profile.fs_khz / profile.ifft),
        scs_step=profile.scs_khz / (profile.fs_khz / profile.ifft),
        mod_order=cfg.mod_order, bit_per_symbol=int(math.log2(cfg.mod_order)),
        EVMLevel={4: 17.5 if cfg.waveform == 'cp' else 3.5, 16: 12.5, 64: 8, 256: 3.5}[cfg.mod_order],
        ACLR_spec=31, MONTE_CARLO=1, SNR=40, symbol_count=1,
    )
    for name, value in settings.items():
        setattr(legacy, name, value)

    trials = []
    for index in range(cfg.trials):
        seed = cfg.seed + index
        result = legacy.simulate_config(cfg.rb_count, cfg.rb_start,
                                        cfg.rb_start + cfg.rb_count - 1,
                                        np.random.RandomState(seed))
        if result is None:
            return dict(status='skipped', origin='legacy', reason='dft_non_5_smooth',
                        config=cfg.model_dump(), trials=[])
        power, aclr, sem, ibe, evm = map(float, result)
        trials.append(dict(trial_index=index, seed=seed,
                           outputpower=power if math.isfinite(power) else None,
                           legacy_check_counts=dict(aclr=aclr, sem=sem, ibe=ibe, evm=evm)))
    if any(trial['outputpower'] is None for trial in trials):
        return dict(status='error', origin='legacy', reason='non_finite_legacy_power',
                    config=cfg.model_dump(), trials=trials)
    mean_power = float(10 * np.log10(np.mean([10 ** (t['outputpower'] / 10) for t in trials])))
    return dict(status='captured', origin='legacy', config=cfg.model_dump(),
                outputpower=mean_power, trials=trials, reason=None)


def _worker() -> None:
    # Keep stdout exclusively for the JSON protocol, even if legacy code prints.
    import contextlib
    import io

    case = json.load(sys.stdin)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            record = _run_case(case)
    except Exception as exc:
        record = dict(status='error', reason=f'{type(exc).__name__}: {exc}', origin='legacy')
    print(json.dumps(record, allow_nan=False))


def _read_cases(path: Path) -> list[dict]:
    def reject_constant(value):
        raise ValueError(f'Non-finite JSON value: {value}')

    cases = json.loads(Path(path).read_text(encoding='utf-8'), parse_constant=reject_constant)
    if not isinstance(cases, list):
        raise ValueError('Cases must be a JSON list')
    identifiers = set()
    for case in cases:
        if not isinstance(case, dict) or not isinstance(case.get('id'), str) or not case['id']:
            raise ValueError('Each case needs a nonempty string id')
        if case['id'] in identifiers:
            raise ValueError(f'Duplicate case id: {case["id"]}')
        identifiers.add(case['id'])
        if case.get('kind') not in {'real', 'invalid', 'skip', 'substitute'}:
            raise ValueError(f'Unknown case kind: {case.get("kind")}')
        if not isinstance(case.get('config', {}), dict):
            raise ValueError('Case config must be an object')
        if case['kind'] == 'substitute' and not isinstance(case.get('expected'), dict):
            raise ValueError('Substitute cases need an expected object')
    return cases


def capture(cases_path: Path, out_path: Path, timeout_s: float = 120) -> list[dict]:
    """Capture each case in a fresh interpreter; timeout includes process startup.

    Real trials call the old entry point with MONTE_CARLO=1 and seed+i.
    On timeout subprocess.run kills and reaps its child before returning.
    """
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError('timeout_s must be finite and positive')
    cases = _read_cases(cases_path)
    environment = dict(python=platform.python_version(), platform=platform.platform(),
                       **{name: importlib.metadata.version(name) for name in ('numpy', 'scipy', 'pydantic')})
    records = []
    for case in cases:
        start = time.perf_counter()
        record = dict(id=case['id'], kind=case['kind'], outputpower=None,
                      power_unit='dB_ref', trials=[], reason=None, environment=environment)
        try:
            child = subprocess.run(
                [sys.executable, '-m', 'rf_copilot.sim.baseline', '--worker'],
                input=json.dumps(case, allow_nan=False), capture_output=True,
                encoding='utf-8', timeout=timeout_s, check=False,
            )
            if child.returncode:
                record.update(status='error', reason=f'child_exit_{child.returncode}',
                              stderr=child.stderr[-2000:])
            else:
                record.update(json.loads(child.stdout))
        except subprocess.TimeoutExpired:
            record.update(status='timeout', reason='case_timeout')
        except (OSError, ValueError) as exc:
            record.update(status='error', reason=f'{type(exc).__name__}: {exc}')
        record['elapsed_s'] = time.perf_counter() - start
        records.append(record)
    output = Path(out_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(records, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return records


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--cases', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--timeout', type=float, default=120)
    args = parser.parse_args(argv)
    if args.worker:
        _worker()
        return 0
    if args.cases is None or args.out is None:
        parser.error('--cases and --out are required')
    rows = capture(args.cases, args.out, args.timeout)
    for row in rows:
        print(f'{row["id"]}: {row["status"]}, {row["elapsed_s"]:.3f}s')
    print(f'Wrote {len(rows)} records to {args.out}')
    return int(any(row['status'] in {'error', 'timeout'} for row in rows))


if __name__ == '__main__':
    raise SystemExit(main())
