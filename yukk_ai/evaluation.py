"""Small, dependency-free evaluation helpers for YUKK AI.

These utilities score explicit test outcomes. They do not claim that a
single score measures general intelligence or model quality.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class EvalResult:
    task_id: str
    passed: bool
    category: str = "general"


@dataclass(frozen=True)
class EvalSummary:
    total: int
    passed: int
    accuracy: float
    by_category: dict[str, tuple[int, int]]


def summarize(results: Iterable[EvalResult]) -> EvalSummary:
    items = list(results)
    if not items:
        return EvalSummary(total=0, passed=0, accuracy=0.0, by_category={})

    counts: dict[str, list[int]] = {}
    for item in items:
        bucket = counts.setdefault(item.category, [0, 0])
        bucket[0] += int(item.passed)
        bucket[1] += 1

    passed = sum(item.passed for item in items)
    by_category = {
        category: (values[0], values[1])
        for category, values in sorted(counts.items())
    }
    return EvalSummary(
        total=len(items),
        passed=passed,
        accuracy=passed / len(items),
        by_category=by_category,
    )


def candidate_is_better(
    baseline: EvalSummary,
    candidate: EvalSummary,
    *,
    minimum_accuracy_gain: float = 0.01,
) -> bool:
    """Return True only for a measurable gain with no overall regression.

    Both summaries must represent the same evaluation set (same task IDs);
    callers are responsible for enforcing that requirement.
    """
    if candidate.total == 0 or baseline.total == 0:
        return False
    if candidate.total != baseline.total:
        return False
    if candidate.accuracy < baseline.accuracy:
        return False
    return candidate.accuracy >= baseline.accuracy + minimum_accuracy_gain
