"""Code-rendered report tables and numeric consistency checks."""

from rf_copilot.agent.report import check_numbers, render_comparison
from rf_copilot.agent.tools import compare


def test_numbers_must_come_from_tools():
    text, flags = check_numbers('左侧 ACLR 余量 0.7 dB',
                                [{'aclr_left': {'margin': 1.25, 'unit': 'dB'}}])
    assert '0.7' not in text
    assert flags == ['unsupported_number:0.7 dB']


def test_supported_numbers_are_kept():
    text, flags = check_numbers('ACLR 余量 1.25 dB',
                                [{'aclr_left': {'margin': 1.25, 'unit': 'dB'}}])
    assert text == 'ACLR 余量 1.25 dB'
    assert flags == []


def test_number_comparison_rounds_to_two_decimals():
    text, flags = check_numbers('余量 1.26 dB', [{'margin': 1.25}])
    assert not flags


def test_clause_numbers_are_not_extracted():
    text, flags = check_numbers('见 6.5.2 条款，带宽 100 MHz', [])
    assert flags == ['unsupported_number:100 MHz']
    assert '100 MHz' not in text


def test_numbers_in_retrieved_text_and_question_are_supported():
    hits = {'hits': [{'chunk': {'text': 'ACLR 限值为 31 dB，适用于 100 MHz 信道。'}}]}
    text, flags = check_numbers('带宽 100 MHz 下 ACLR 限值为 31 dB',
                                [hits, {'question': '100 MHz 带宽下 ACLR 限值是多少？'}])
    assert text == '带宽 100 MHz 下 ACLR 限值为 31 dB'
    assert flags == []


def test_unicode_minus_is_not_read_as_positive():
    text, flags = check_numbers('门限 −30 dB', [{'limit': 30.0}])
    assert flags == ['unsupported_number:−30 dB']


def test_dbc_is_checked():
    text, flags = check_numbers('邻道泄漏 45 dBc', [])
    assert flags == ['unsupported_number:45 dBc']


def test_render_comparison_contains_power_metrics_and_margins(job_view):
    table = render_comparison(compare(job_view(rb_start=0), job_view(rb_start=120)))
    assert '输出功率' in table
    assert 'ACLR（左）' in table
    assert '裕量' in table
    assert '| 参数 rb_start | 0 | 120 | — |' in table


def test_render_comparison_marks_incompatible(job_view):
    table = render_comparison(compare(job_view(profile_id='p1'), job_view(profile_id='p2')))
    assert '口径不一致' in table
