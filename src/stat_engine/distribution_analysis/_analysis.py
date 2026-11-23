"""Shared sample checks for distribution-analysis algorithms.

These helpers are not algorithms. Every analysis in this package reports
evidence about one numeric sample. None of them identifies a distribution.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from stat_engine.core.results import AnalysisResult
from stat_engine.descriptive._numeric import (
    MissingValuePolicy,
    missing_warnings,
)

NOT_AN_IDENTIFICATION = (
    "These features do not identify a probability distribution."
)


def distribution_result(
    algorithm_name: str,
    *,
    count: int,
    missing_count: int,
    missing: MissingValuePolicy,
    evidence: Mapping[str, object],
    limitations: Sequence[str] = (),
    warnings: Sequence[str] = (),
) -> AnalysisResult:
    """Build a result whose metadata is evidence, not a distribution label."""
    return AnalysisResult(
        algorithm_name=algorithm_name,
        warnings=(*missing_warnings(missing_count), *warnings),
        metadata={
            "sample_size": count,
            "missing_count": missing_count,
            "missing_policy": missing.value,
            "identifies_distribution": False,
            "limitations": (NOT_AN_IDENTIFICATION, *limitations),
            "evidence": dict(evidence),
        },
    )


def is_nonnegative_integer_sample(values: Sequence[int | float]) -> bool:
    """Return whether every value is a non-negative integer.

    A whole-number float such as ``1.0`` counts. Booleans never appear here
    because sample parsing rejects them.
    """
    for value in values:
        if isinstance(value, int):
            if value < 0:
                return False
            continue
        if value < 0.0 or value != math.trunc(value):
            return False
    return True
