"""Fixtures that talk to an already-running Compose deployment over HTTP.

Nothing here starts or builds containers: the operator runs
``docker compose -p rfc-clean up -d --build`` first and exports RF_COMPOSE_URL.
Set RF_COMPOSE_PROJECT to the same project name when a test needs to restart a service.
"""

import os
import subprocess
import time

import httpx
import pytest


class ComposeEnv:
    """Thin HTTP client for a running deployment, with a container restart helper."""

    def __init__(self, base_url: str, project: str | None = None, timeout: float = 10.0):
        self.base_url = base_url.rstrip('/')
        self.project = project
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout)

    def close(self) -> None:
        self._client.close()

    def get(self, path: str) -> httpx.Response:
        return self._client.get(path)

    def post(self, path: str, json=None) -> httpx.Response:
        return self._client.post(path, json=json)

    def wait_status(self, job_id: str, timeout: float = 120.0) -> str:
        deadline = time.monotonic() + timeout
        status = 'queued'
        while time.monotonic() < deadline:
            status = self.get(f'/v1/experiments/{job_id}').json()['status']
            if status in ('succeeded', 'failed', 'timed_out'):
                return status
            time.sleep(1.0)
        return status

    def restart(self, service: str) -> None:
        if not self.project:
            pytest.skip('RF_COMPOSE_PROJECT is not set; cannot restart containers')
        subprocess.run(['docker', 'compose', '-p', self.project, 'restart', service],
                       check=True, capture_output=True, text=True)
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            try:
                if self.get('/health').status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(1.0)
        raise AssertionError(f'{service} did not become healthy after restart')


@pytest.fixture(scope='session')
def compose_env():
    base_url = os.environ.get('RF_COMPOSE_URL')
    if not base_url:
        pytest.skip('RF_COMPOSE_URL is not set; start the deployment first')
    env = ComposeEnv(base_url, os.environ.get('RF_COMPOSE_PROJECT'))
    yield env
    env.close()


@pytest.fixture
def small_cp():
    def factory(**overrides):
        config = {
            'waveform': 'cp', 'profile_id': 'fr1_100m_30k_legacy_v1',
            'rb_start': 0, 'rb_count': 1, 'mod_order': 256, 'pa_model': 'HZW_HB',
            'seed': 42, 'trials': 1, 'threshold_profile_id': 'legacy_cp_v1',
            'engine_version': 'engine-v1',
        }
        config.update(overrides)
        return {'configs': [config]}
    return factory
