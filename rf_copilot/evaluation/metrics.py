"""Deterministic metrics used by the evaluation report.

Definitions are fixed here and quoted in the report: Recall@5 is macro-averaged
over answerable questions only, intervals are Wilson 95%, and an answer with no
verifiable facts has no support rate (``None``), never 100%.
"""

import math


def recall_at_k(gold: list[set[str]], predicted: list[list[str]], k: int = 5) -> float:
    if k <= 0:
        raise ValueError('k must be positive')
    if len(gold) != len(predicted):
        raise ValueError('gold and predicted must have the same length')
    if not gold:
        return 0.0
    scores = []
    for expected, found in zip(gold, predicted):
        if not expected:
            continue
        scores.append(len(set(found[:k]) & expected) / len(expected))
    return sum(scores) / len(scores) if scores else 0.0


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    if successes < 0 or successes > n:
        raise ValueError('successes must be between 0 and n')
    p = successes / n
    denominator = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (centre - margin) / denominator), min(1.0, (centre + margin) / denominator)


def support_rate(annotations: list[dict]) -> tuple[int, int, float | None]:
    """Return (supported facts, total facts, rate or None).

    Each annotation describes one verifiable fact with a boolean ``supported``.
    """
    if not annotations:
        return 0, 0, None
    total = len(annotations)
    supported = sum(1 for item in annotations if item.get('supported') is True)
    return supported, total, supported / total


def paired_outcomes(a: list[bool], b: list[bool]) -> dict[str, int]:
    if len(a) != len(b):
        raise ValueError('paired inputs must have the same length')
    counts = {'a_only': 0, 'b_only': 0, 'both': 0, 'neither': 0}
    for left, right in zip(a, b):
        if left and right:
            counts['both'] += 1
        elif left:
            counts['a_only'] += 1
        elif right:
            counts['b_only'] += 1
        else:
            counts['neither'] += 1
    return counts


def retrieval_inputs(questions: list, predictions: dict[str, list[str]]
                     ) -> tuple[list[set[str]], list[list[str]]]:
    """Keep answerable questions only; conditional and no-answer never enter Recall."""
    answerable = [question for question in questions if question.category == 'answerable']
    gold = [set(question.gold_chunk_ids) for question in answerable]
    predicted = [list(predictions.get(question.id, [])) for question in answerable]
    return gold, predicted


def percentile(values: list[float], fraction: float) -> float | None:
    """Nearest-rank percentile; ``None`` when there are no samples."""
    if not values:
        return None
    if not 0 <= fraction <= 1:
        raise ValueError('fraction must be between 0 and 1')
    ordered = sorted(values)
    rank = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[rank]
