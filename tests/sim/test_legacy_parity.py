import json
from pathlib import Path
import pytest
from rf_copilot.sim.engine import simulate
from rf_copilot.sim.schemas import SimConfig

CASES = json.loads((Path(__file__).parent/'fixtures/legacy_baseline.json').read_text())[:6]


@pytest.mark.parametrize('case', CASES, ids=[c['id'] for c in CASES])
def test_legacy_power_parity(case):
    result = simulate(SimConfig(**case['config']))
    assert result.status == 'pass'
    assert result.trials[0].power_db_ref == pytest.approx(case['outputpower'], rel=1e-5, abs=1e-6)
