"""Environment-backed service configuration."""

from typing import Literal

from pydantic import AliasChoices, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings shared by the API, worker, and scheduler."""

    # env_ignore_empty: compose passes unset optional variables as "" (e.g.
    # LLM_UNIT_PRICE_PER_1M: ${LLM_UNIT_PRICE_PER_1M:-}); treat them as not set instead of
    # failing to parse "" as a number in mock mode.
    model_config = SettingsConfigDict(env_file='.env', env_file_encoding='utf-8',
                                      extra='ignore', populate_by_name=True,
                                      env_ignore_empty=True)

    database_url: str
    redis_url: str = 'redis://127.0.0.1:6379/0'
    dispatcher: Literal['redis', 'celery'] = 'redis'
    queue_prefix: str = 'rf:queue'
    result_prefix: str = 'rf:result'
    job_time_limit_s: int = Field(default=120, gt=0)
    reconcile_interval_s: int = Field(default=15, gt=0)
    running_grace_s: int = Field(default=150, gt=0)
    result_ttl_s: int = Field(default=86400, gt=0)

    # Bounded agent: budgets are per-session counts; the lease admits one request at a time.
    agent_max_tools: int = Field(default=6, gt=0)
    agent_max_experiments: int = Field(default=2, gt=0)
    agent_max_rounds: int = Field(default=7, gt=0)
    agent_lease_s: int = Field(default=600, gt=0)

    # Demo mode is the default: no API key, scripted decisions, identical tool path.
    # RF_LLM_MODE is the documented switch; the plain name keeps code and tests readable.
    llm_mode: Literal['mock', 'live'] = Field(
        default='mock', validation_alias=AliasChoices('RF_LLM_MODE', 'llm_mode'))
    mock_script_path: str = 'data/demo/mock_script.yaml'

    # OpenAI-compatible chat completions; live mode requires every field below.
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_model: str | None = None
    llm_unit_price_per_1m: float | None = Field(default=None, gt=0)

    @model_validator(mode='after')
    def validate_llm_mode(self):
        """Fail at startup, not on the first request, when live mode is under-configured."""
        if self.llm_mode != 'live':
            return self
        required = {
            'LLM_BASE_URL': self.llm_base_url,
            'LLM_API_KEY': self.llm_api_key,
            'LLM_MODEL': self.llm_model,
            'LLM_UNIT_PRICE_PER_1M': self.llm_unit_price_per_1m,
        }
        missing = [name for name, value in required.items() if value is None or value == '']
        if missing:
            raise ValueError(
                f"llm_mode='live' requires {', '.join(missing)}; "
                "set them in .env or switch RF_LLM_MODE=mock")
        return self
