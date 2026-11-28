"""Environment-backed service configuration."""

from pathlib import Path
from typing import Any, Literal

from pydantic import AliasChoices, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT = Path(__file__).resolve().parents[2]

# Request fields the client always sets itself; LLM_EXTRA_BODY may not override them.
_CLIENT_OWNED_FIELDS = frozenset({'model', 'messages', 'tools', 'stream'})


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

    # Retrieval: Qdrant holds versioned collections; weights live in the project model folder
    # (compose mounts it read-only at /app/models). Queries run on CPU inside the container.
    qdrant_url: str = 'http://127.0.0.1:6333'
    models_dir: Path = ROOT / 'models'
    retrieval_device: Literal['cpu', 'cuda'] = 'cpu'
    # Overrides the mode in data/knowledge/retrieval_config.json (RETRIEVAL_MODE). BM25 by
    # default because it needs no models or index; a dense mode that cannot run stops startup.
    # Rerank is opt-in: the cross-encoder needs ~2 s per candidate on a laptop CPU.
    retrieval_mode: Literal['dense', 'bm25', 'hybrid', 'rerank'] = 'bm25'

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
    # Price per 1M input tokens; output tokens use llm_output_price_per_1m when the provider
    # prices them differently. Both are in the same currency as llm_monthly_budget.
    llm_unit_price_per_1m: float | None = Field(default=None, gt=0)
    llm_output_price_per_1m: float | None = Field(default=None, gt=0)
    # Hard cap on month-to-date spend (UTC calendar month); live calls are refused beyond it.
    llm_monthly_budget: float | None = Field(default=None, gt=0)
    llm_temperature: float = Field(default=0.0, ge=0, le=2)
    llm_max_tokens: int = Field(default=1024, gt=0, le=32768)
    llm_timeout_s: float = Field(default=60.0, gt=0, le=600)
    # Provider-specific request fields, given as JSON. DeepSeek needs
    # LLM_EXTRA_BODY={"thinking": {"type": "disabled"}}: its default thinking mode requires
    # reasoning_content to be sent back on every later request that carries tools.
    llm_extra_body: dict[str, Any] | None = None

    @model_validator(mode='after')
    def validate_llm_mode(self):
        """Fail at startup, not on the first request, when live mode is under-configured."""
        reserved = sorted(set(self.llm_extra_body or {}) & _CLIENT_OWNED_FIELDS)
        if reserved:
            raise ValueError(f"LLM_EXTRA_BODY must not set {', '.join(reserved)}; "
                             'they are set by the client')
        if self.llm_mode != 'live':
            return self
        required = {
            'LLM_BASE_URL': self.llm_base_url,
            'LLM_API_KEY': self.llm_api_key,
            'LLM_MODEL': self.llm_model,
            'LLM_UNIT_PRICE_PER_1M': self.llm_unit_price_per_1m,
            'LLM_MONTHLY_BUDGET': self.llm_monthly_budget,
        }
        missing = [name for name, value in required.items() if value is None or value == '']
        if missing:
            raise ValueError(
                f"llm_mode='live' requires {', '.join(missing)}; "
                "set them in .env or switch RF_LLM_MODE=mock")
        return self
