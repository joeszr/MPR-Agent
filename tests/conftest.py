"""Shared simulation configuration factory."""

import pytest

from rf_copilot.sim.schemas import SimConfig


@pytest.fixture
def make_config():
    def factory(**overrides):
        values = dict(
            waveform='cp', profile_id='fr1_100m_30k_legacy_v1',
            rb_start=0, rb_count=1, mod_order=256, pa_model='HZW_HB',
            seed=42, trials=1, threshold_profile_id='legacy_cp_v1',
            engine_version='engine-v1',
        )
        return SimConfig(**(values | overrides))
    return factory
