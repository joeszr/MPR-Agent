import numpy as np
import pytest
from rf_copilot.sim.metrics import aclr_from_powers, evm_metric, evm_from_symbols, mpr


def test_metrics_have_physical_meaning():
    m = aclr_from_powers(1, .001, .001, 31)['aclr_left']
    assert m.value == pytest.approx(30)
    assert m.margin == pytest.approx(-1) and m.status == 'fail'
    assert aclr_from_powers(1, .001, .001, 30)['aclr_right'].status == 'pass'
    assert mpr(-8, None) is None
    assert mpr(-8, -5) == 3


def test_evm_equal_limit_fails():
    m = evm_metric(3.5, 3.5)
    assert m.status == 'fail' and m.margin == 0
    ref = np.array([1+1j, -1-1j])
    assert evm_from_symbols(ref, ref*1.01, 3.5).value == pytest.approx(1)


def test_non_finite_metrics_report_error():
    assert evm_metric(float('nan'), 3.5).status == 'error'
    assert aclr_from_powers(1, 0, .001, 31)['aclr_left'].value is None
