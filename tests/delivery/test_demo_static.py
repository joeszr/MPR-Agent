"""The demo must be a pure HTTP client: it proves the API, it does not leak into it."""

import ast
from pathlib import Path

DEMO = Path(__file__).resolve().parents[2] / 'demo' / 'app.py'


def test_demo_app_exists():
    assert DEMO.exists(), 'demo/app.py is the public interface of the project'


def test_demo_uses_http_only():
    source = DEMO.read_text(encoding='utf-8')
    assert 'import rf_copilot' not in source
    assert 'from rf_copilot' not in source


def test_demo_references_the_public_endpoints():
    source = DEMO.read_text(encoding='utf-8')
    for path in ('/v1/meta', '/v1/questions', '/v1/experiments'):
        assert path in source, 'demo never calls ' + path


def test_demo_parses_and_defines_all_three_pages():
    tree = ast.parse(DEMO.read_text(encoding='utf-8'))
    functions = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert {'page_question', 'page_experiment', 'page_compare'} <= functions


def test_demo_reads_the_api_url_from_the_environment():
    source = DEMO.read_text(encoding='utf-8')
    assert "os.environ.get('RF_API_URL'" in source
