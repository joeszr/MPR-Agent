"""User-set retrieval filters cannot be overridden by the model or injected text."""

from rf_copilot.agent.workflow import _merge_filters

USER = {'document_id': None, 'version': 'A', 'band': None, 'power_class': None}


def test_model_cannot_swap_the_user_version():
    merged = _merge_filters({'version': 'B'}, USER)
    assert merged['version'] == 'A'


def test_model_may_narrow_other_fields():
    merged = _merge_filters({'band': 'n78'}, USER)
    assert merged['version'] == 'A' and merged['band'] == 'n78'


def test_missing_model_filters_use_the_user_filters():
    assert _merge_filters(None, USER) == USER
