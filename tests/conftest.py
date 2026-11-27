"""Shared simulation, database, and HTTP fixtures."""

import os
from pathlib import Path
from uuid import UUID

import pytest

from rf_copilot.sim.schemas import ExperimentRequest, SimConfig

# Backend packages (alembic, fastapi, sqlalchemy, ...) are imported inside the fixtures that
# need them, so `pytest tests/sim` runs with only the core install (numpy/scipy/pydantic).

ROOT = Path(__file__).resolve().parents[1]


def _env_value(name: str) -> str:
    value = os.environ.get(name)
    if value:
        return value
    env_file = ROOT / '.env'
    if env_file.exists():
        for raw in env_file.read_text(encoding='utf-8').splitlines():
            line = raw.strip()
            if line and not line.startswith('#') and '=' in line:
                key, _, item = line.partition('=')
                if key.strip() == name:
                    return item.strip()
    raise RuntimeError(f'{name} is required; copy .env.example to .env and set it')


# Fixtures that reach PostgreSQL or Redis. Any test whose fixture closure includes one is
# marked integration automatically, so CI's unit job ("not integration") can never pick
# up a test that needs an external service just because someone forgot the marker.
_SERVICE_FIXTURES = frozenset({'test_database_url', 'migrated_database', 'redis_client'})


def pytest_collection_modifyitems(config, items):
    for item in items:
        if _SERVICE_FIXTURES.intersection(getattr(item, 'fixturenames', ())):
            item.add_marker(pytest.mark.integration)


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


@pytest.fixture
def make_request(make_config):
    def factory(**overrides):
        return ExperimentRequest(configs=[make_config(**overrides)])
    return factory


@pytest.fixture(scope='session')
def test_database_url() -> str:
    from sqlalchemy import make_url

    url = make_url(_env_value('TEST_DATABASE_URL'))
    if url.database != 'rf_copilot_test':
        raise RuntimeError('TEST_DATABASE_URL must point at the isolated rf_copilot_test database')
    return url.render_as_string(hide_password=False)


@pytest.fixture(scope='session')
def migrated_database(test_database_url):
    from alembic import command
    from alembic.config import Config

    config = Config(str(ROOT / 'alembic.ini'))
    config.set_main_option('script_location', str(ROOT / 'migrations'))
    config.set_main_option('sqlalchemy.url', test_database_url)
    config.attributes['configure_logger'] = False
    command.upgrade(config, 'head')
    return test_database_url


@pytest.fixture
def session_factory(migrated_database):
    from rf_copilot.db.session import make_session_factory

    factory = make_session_factory(migrated_database)
    yield factory
    factory.kw['bind'].dispose()


def _truncate(session_factory) -> None:
    from sqlalchemy import text

    with session_factory() as session, session.begin():
        session.execute(text('TRUNCATE TABLE jobs'))


@pytest.fixture
def repo(session_factory):
    from rf_copilot.jobs.repository import JobRepository

    _truncate(session_factory)
    yield JobRepository(session_factory)
    _truncate(session_factory)


class RecordingDispatcher:
    """Dispatcher double that records accepted job ids."""

    def __init__(self):
        self.calls: list[UUID] = []

    def enqueue(self, job_id: UUID) -> None:
        self.calls.append(job_id)


@pytest.fixture
def fake_dispatcher():
    return RecordingDispatcher()


@pytest.fixture
def service(repo, fake_dispatcher):
    from rf_copilot.jobs.service import ExperimentService

    return ExperimentService(repo, fake_dispatcher)


@pytest.fixture
def client(service):
    from fastapi.testclient import TestClient

    from rf_copilot.api.app import create_app

    with TestClient(create_app(service)) as client:
        yield client
