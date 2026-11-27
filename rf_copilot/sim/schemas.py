"""Validated, JSON-safe input and output contracts for the phase-one core."""

import math
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .profiles import get_profile

Status = Literal['pass', 'fail', 'not_evaluated', 'skipped', 'error']
Seed = Annotated[int, Field(strict=True, ge=0, le=2**32 - 1)]


NullableFinite = float | None


class Contract(BaseModel):
    model_config = ConfigDict(extra='forbid')

    @field_validator('value', 'limit', 'margin', 'power_db_ref', 'drive_db',
                     'output_power_db_ref', 'mpr_db', mode='before', check_fields=False)
    @classmethod
    def finite_measurements(cls, value):
        return None if value is not None and not math.isfinite(float(value)) else value


class SimConfig(Contract):
    waveform: Literal['cp', 'dft']
    profile_id: Literal['fr1_100m_30k_legacy_v1']
    rb_start: int = Field(strict=True, ge=0)
    rb_count: int = Field(strict=True, ge=1)
    mod_order: Literal[4, 16, 64, 256]
    pa_model: Literal['HZW_HB']
    seed: Seed
    trials: int = Field(strict=True, ge=1, le=3)
    threshold_profile_id: Literal['legacy_cp_v1', 'legacy_dft_v1']
    # Only the engine that actually runs may be named; a new engine adds its id here, and
    # because the id is part of the request hash, that also invalidates cached results.
    engine_version: Literal['engine-v1']

    @model_validator(mode='after')
    def validate_configuration(self):
        profile = get_profile(self.profile_id)
        if self.rb_start + self.rb_count > profile.nrb:
            raise ValueError('RB allocation exceeds the radio profile')
        if self.threshold_profile_id != f'legacy_{self.waveform}_v1':
            raise ValueError('Threshold profile must match the waveform')
        if self.seed + self.trials - 1 > 2**32 - 1:
            raise ValueError('Derived trial seeds exceed the RandomState seed range')
        return self


class ExperimentRequest(Contract):
    configs: list[SimConfig] = Field(min_length=1, max_length=2)


class Metric(Contract):
    value: NullableFinite
    unit: str
    limit: NullableFinite
    margin: NullableFinite
    status: Status


class TrialResult(Contract):
    trial_index: int = Field(strict=True, ge=0)
    seed: Seed
    status: Status
    power_db_ref: NullableFinite
    drive_db: NullableFinite
    metrics: dict[str, Metric]
    reason: str | None


class SimResult(Contract):
    config: SimConfig
    status: Status
    trials: list[TrialResult]
    output_power_db_ref: NullableFinite
    mpr_db: NullableFinite
    reason: str | None
    elapsed_s: float = Field(ge=0, allow_inf_nan=False)
    # Machine-readable limits of this result that the API/agent must surface, e.g.
    # 'evm_snr_not_applied' or 'dft_qpsk_evm_threshold_experimental'.
    caveats: list[str] = Field(default_factory=list)
