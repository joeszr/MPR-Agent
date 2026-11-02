"""Versioned legacy radio parameters; these are not a standards certification."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class RadioProfile(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    profile_id: Literal['fr1_100m_30k_legacy_v1']
    cbw_mhz: Literal[100] = 100
    scs_khz: Literal[30] = 30
    nrb: Literal[273] = 273
    fs_khz: Literal[614400] = 614400
    ifft: Literal[20480] = 20480
    cp_len: Literal[15360] = 15360
    reference_power_db_ref: float | None = Field(default=None, allow_inf_nan=False)


_LEGACY = RadioProfile(profile_id='fr1_100m_30k_legacy_v1')


def get_profile(profile_id: str) -> RadioProfile:
    if profile_id != _LEGACY.profile_id:
        raise ValueError(f'Unknown radio profile: {profile_id}')
    return _LEGACY
