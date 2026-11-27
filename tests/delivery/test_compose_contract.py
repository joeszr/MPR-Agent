"""Static contract for the deployment files: what 'docker compose config' would check.

The machine may not have Docker installed, so the parts that can be asserted without a daemon
are asserted here: service list, loopback-only ports, startup ordering and the demo image.
"""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
COMPOSE = ROOT / 'compose.yaml'


def _compose() -> dict:
    document = yaml.safe_load(COMPOSE.read_text(encoding='utf-8'))
    assert isinstance(document, dict)
    return document


def _text() -> str:
    return COMPOSE.read_text(encoding='utf-8')


def test_every_service_the_readme_promises_exists():
    services = _compose()['services']
    assert {'postgres', 'redis', 'qdrant', 'migrate', 'api', 'worker', 'scheduler',
            'ui'} <= set(services)


def test_every_published_port_is_loopback_only():
    for name, service in _compose()['services'].items():
        for mapping in service.get('ports', []):
            assert str(mapping).startswith('127.0.0.1:'), (name, mapping)


def test_workers_start_only_after_migrations_succeed():
    services = _compose()['services']
    for name in ('api', 'worker', 'scheduler'):
        assert services[name]['depends_on']['migrate']['condition'] == \
            'service_completed_successfully', name


def test_api_is_health_checked_and_the_ui_waits_for_it():
    services = _compose()['services']
    assert 'healthcheck' in services['api']
    assert services['ui']['depends_on']['api']['condition'] == 'service_healthy'


def test_demo_mode_is_the_default_and_the_password_has_no_fallback():
    text = _text()
    assert 'RF_LLM_MODE: ' in text and ':-mock}' in text
    assert 'POSTGRES_PASSWORD:?' in text


def test_no_api_key_is_written_into_the_compose_file():
    assert 'LLM_API_KEY: ' in _text()
    assert 'sk-' not in _text()


def test_weights_are_mounted_read_only():
    assert './models:/app/models:ro' in _text()


def test_the_ui_uses_its_own_image():
    assert _compose()['services']['ui']['build']['dockerfile'] == 'docker/demo.Dockerfile'


def test_ci_workflow_checks_that_only_docs_project_is_public():
    workflow = yaml.safe_load((ROOT / '.github' / 'workflows' / 'ci.yml')
                              .read_text(encoding='utf-8'))
    assert set(workflow['jobs']) == {'unit', 'integration', 'check_public_docs'}
    steps = workflow['jobs']['check_public_docs']['steps']
    run = ' '.join(str(step.get('run', '')) for step in steps)
    assert 'git ls-files docs' in run and '^docs/project/' in run


def test_ci_integration_job_brings_its_own_services():
    workflow = yaml.safe_load((ROOT / '.github' / 'workflows' / 'ci.yml')
                              .read_text(encoding='utf-8'))
    assert set(workflow['jobs']['integration']['services']) == {'postgres', 'redis'}
