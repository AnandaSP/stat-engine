"""Confidence-interval results without hypothesis tests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from stat_engine.core.results import (
    AnalysisResult,
    ConfidenceInterval,
    StatisticalTestResult,
)


def confidence_interval_result(
    algorithm_name: str,
    *,
    estimate: float,
    interval: ConfidenceInterval,
    sample_size: int,
    standard_error: float | None,
    assumptions: Sequence[str],
    method: str,
    warnings: Sequence[str] = (),
    metadata: Mapping[str, object] | None = None,
) -> StatisticalTestResult:
    """Return an inferential result that reports uncertainty, not a p-value."""
    details: dict[str, object] = {
        "estimate": estimate,
        "method": method,
        "uncertainty": {
            "standard_error": standard_error,
            "confidence_interval": interval.to_dict(),
        },
        "population_parameter": "The interval targets a population parameter.",
        "sample_statistic": estimate,
    }
    if metadata is not None:
        details.update(metadata)
    return StatisticalTestResult(
        algorithm_name=algorithm_name,
        statistic=estimate,
        confidence_interval=interval,
        sample_size=sample_size,
        assumptions=tuple(assumptions),
        warnings=tuple(warnings),
        metadata={"evidence": details},
    )


def point_estimate_result(
    algorithm_name: str,
    *,
    estimates: Mapping[str, float],
    sample_size: int,
    method: str,
    assumptions: Sequence[str],
    standard_errors: Mapping[str, float] | None = None,
    warnings: Sequence[str] = (),
) -> AnalysisResult:
    uncertainty: dict[str, object] = {}
    if standard_errors is not None:
        uncertainty["standard_errors"] = dict(standard_errors)
    return AnalysisResult(
        algorithm_name=algorithm_name,
        warnings=tuple(warnings),
        metadata={
            "evidence": {
                "method": method,
                "sample_size": sample_size,
                "population_parameter_estimates": dict(estimates),
                "uncertainty": uncertainty,
                "assumptions": tuple(assumptions),
            },
        },
    )
