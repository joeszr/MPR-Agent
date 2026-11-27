"""Legacy measurement conventions, explicit limits and margins."""
import math
import numpy as np
from matlab_builtins import comm_evm
from .schemas import Metric


def ratio_metric(value, limit):
    finite = math.isfinite(value)
    return Metric(value=value, unit='dB', limit=limit,
                  margin=value-limit if finite else None,
                  status=('pass' if value >= limit else 'fail') if finite else 'error')


def aclr_from_powers(main, left, right, limit):
    with np.errstate(divide='ignore', invalid='ignore'):
        values = [float(10*np.log10(main)-10*np.log10(adj)) for adj in (left, right)]
    return {name: ratio_metric(value, limit) for name, value in zip(('aclr_left', 'aclr_right'), values)}


def evm_metric(value, limit):
    finite = math.isfinite(value)
    return Metric(value=value, unit='%', limit=limit,
                  margin=limit-value if finite else None,
                  status=('pass' if value < limit else 'fail') if finite else 'error')


def evm_from_symbols(reference, received, limit):
    return evm_metric(float(comm_evm(reference, received)), limit)


def mpr(power_db_ref, reference_db_ref):
    return None if reference_db_ref is None else reference_db_ref-power_db_ref
