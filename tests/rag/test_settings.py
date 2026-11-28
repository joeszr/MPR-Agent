"""Retrieval settings: defaults point at the host services and the project model folder."""

from pathlib import Path

import pytest

from rf_copilot.config.settings import Settings
from rf_copilot.rag.corpus import ROOT


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for name in ('QDRANT_URL', 'MODELS_DIR', 'RETRIEVAL_DEVICE'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('DATABASE_URL', 'postgresql+psycopg://u:p@127.0.0.1:5432/db')
    return monkeypatch


def test_retrieval_defaults(env):
    s = Settings()
    assert s.qdrant_url == 'http://127.0.0.1:6333'
    assert s.models_dir == ROOT / 'models' and s.retrieval_device == 'cpu'


def test_retrieval_settings_from_env(env):
    env.setenv('QDRANT_URL', 'http://qdrant:6333')
    env.setenv('MODELS_DIR', '/app/models')
    env.setenv('RETRIEVAL_DEVICE', 'cuda')
    s = Settings()
    assert (s.qdrant_url, s.models_dir, s.retrieval_device) == (
        'http://qdrant:6333', Path('/app/models'), 'cuda')


def test_unknown_device_rejected(env):
    env.setenv('RETRIEVAL_DEVICE', 'tpu')
    with pytest.raises(ValueError):
        Settings()
