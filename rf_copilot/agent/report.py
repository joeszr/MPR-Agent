"""Code-rendered comparison tables and the numeric consistency check."""

import re
from typing import Any

from pydantic import BaseModel

from .schemas import Comparison

# Accept ASCII '-' and the Unicode minus '−' so '−30 dB' is not checked as +30.
_NUMBER_WITH_UNIT = re.compile(r'(?<![\w.])([-−]?\d+(?:\.\d+)?)\s*(dBm|dBc|dB|%|MHz)(?![\w])')
_UNSUPPORTED = '见上表'
_TOLERANCE = 0.01 + 1e-9

_LABELS = {'aclr_left': 'ACLR（左）', 'aclr_right': 'ACLR（右）', 'evm': 'EVM',
           'sem': 'SEM', 'ibe': 'IBE'}


def render_comparison(comparison: Comparison) -> str:
    """Render parameters, output power, metrics and margins as Markdown."""
    first, second = comparison.jobs
    lines = ['| 项目 | 实验 A | 实验 B | 差值（A−B） |', '|---|---|---|---|']
    lines.append(f'| job_id | `{first.job_id}` | `{second.job_id}` | — |')
    for key, values in comparison.param_diff.items():
        lines.append(f'| 参数 {key} | {_text(values[0])} | {_text(values[1])} | — |')
    power_delta = _delta(first.output_power_db_ref, second.output_power_db_ref)
    lines.append(f'| 输出功率（dB_ref） | {_number(first.output_power_db_ref)} | '
                 f'{_number(second.output_power_db_ref)} | {_number(power_delta)} |')
    for key in sorted(set(first.metrics) | set(second.metrics)):
        label = _LABELS.get(key, key)
        left, right = first.metrics.get(key), second.metrics.get(key)
        unit = left.unit if left is not None else (right.unit if right is not None else '')
        if unit == 'boolean':
            lines.append(f'| {label}（判定） | {_status(left)} | {_status(right)} | — |')
            continue
        lines.append(f'| {label}（{unit}） | {_number(left.value if left else None)} | '
                     f'{_number(right.value if right else None)} | '
                     f'{_number(comparison.metric_delta.get(key))} |')
        left_margin = left.margin if left is not None else None
        right_margin = right.margin if right is not None else None
        if left_margin is not None or right_margin is not None:
            margin_delta = _delta(left_margin, right_margin)
            lines.append(f'| {label} 裕量（{unit}） | {_number(left_margin)} | '
                         f'{_number(right_margin)} | {_number(margin_delta)} |')
    if comparison.incompatible_reasons:
        lines.append('')
        lines.append('口径不一致，差值不计算：' + '；'.join(comparison.incompatible_reasons))
    return '\n'.join(lines)


def check_numbers(text: str, tool_results: list[dict]) -> tuple[str, list[str]]:
    """Replace unit-bearing numbers that no tool result, retrieved text or question supports."""
    supported = _numbers(tool_results)
    flags: list[str] = []

    def replace(match: re.Match) -> str:
        value = _parse(match.group(1))
        if _is_supported(value, supported):
            return match.group(0)
        flags.append(f'unsupported_number:{match.group(1)} {match.group(2)}')
        return _UNSUPPORTED

    return _NUMBER_WITH_UNIT.sub(replace, text), flags


def _parse(number: str) -> float:
    return float(number.replace('−', '-'))


def _numbers(value: Any) -> list[float]:
    """Numeric fields, plus unit-bearing numbers quoted in text.

    Strings matter: retrieved chunk text ("ACLR 限值 31 dB") and the user's own question
    are legitimate sources for a number in the answer. Only number-with-unit matches are
    taken from text, so clause numbers such as "6.5.2" never become support.
    """
    if isinstance(value, str):
        return [_parse(match.group(1)) for match in _NUMBER_WITH_UNIT.finditer(value)]
    if isinstance(value, BaseModel):
        return _numbers(value.model_dump(mode='json'))
    if isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, dict):
        return [number for item in value.values() for number in _numbers(item)]
    if isinstance(value, (list, tuple)):
        return [number for item in value for number in _numbers(item)]
    return []


def _is_supported(value: float, supported: list[float]) -> bool:
    rounded = round(value, 2)
    return any(abs(rounded - round(candidate, 2)) <= _TOLERANCE for candidate in supported)


def _number(value: float | None) -> str:
    return '—' if value is None else f'{value:.2f}'


def _text(value: Any) -> str:
    return '—' if value is None else str(value)


def _status(metric) -> str:
    return '—' if metric is None else metric.status


def _delta(first: float | None, second: float | None) -> float | None:
    return None if first is None or second is None else first - second
