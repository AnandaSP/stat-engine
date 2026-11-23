"""Shared result shape for profiling algorithms.

Every profile is provisional. Confidence, evidence, and warnings are kept
together so a later step can disagree. These helpers are not algorithms.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

from stat_engine.core.results import AnalysisResult
from stat_engine.profiling._table import ColumnSample, column_sample


def signal(
    *,
    confidence: float,
    evidence: Mapping[str, object],
    warnings: Sequence[str] = (),
) -> dict[str, object]:
    """Return one provisional signal."""
    return {
        "confidence": confidence,
        "evidence": dict(evidence),
        "warnings": tuple(warnings),
    }


def column_result(
    algorithm_name: str,
    column: str,
    data: object,
    detect: Callable[[ColumnSample], Mapping[str, object]],
) -> AnalysisResult:
    """Validate ``column`` in ``data`` and wrap a detector signal."""
    sample = column_sample(data, column)
    found = detect(sample)
    warnings = found["warnings"]
    if isinstance(warnings, str) or not isinstance(warnings, Sequence):
        raise TypeError("detector warnings must be a sequence of strings")
    return AnalysisResult(
        algorithm_name=algorithm_name,
        warnings=tuple(str(item) for item in warnings),
        metadata={
            "column": sample.name,
            "position": sample.position,
            "provisional": True,
            "drops_columns": False,
            "confidence": found["confidence"],
            "evidence": found["evidence"],
        },
    )


def unique_warnings(warnings: Sequence[str]) -> tuple[str, ...]:
    """Drop repeated warning strings while keeping the first occurrence."""
    ordered: list[str] = []
    for warning in warnings:
        if warning not in ordered:
            ordered.append(warning)
    return tuple(ordered)
