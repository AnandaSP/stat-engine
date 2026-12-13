"""Assemble regression diagnostic :class:`~stat_engine.core.results.AnalysisResult`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from stat_engine.core.results import AnalysisResult, StatisticalTestResult

DEFAULT_LIMITATION = (
    "These quantities describe the supplied fit; they do not by themselves "
    "establish that assumptions are violated or satisfied."
)


def diagnostic_result(
    algorithm_name: str,
    *,
    evidence: Mapping[str, object],
    limitations: Sequence[str] = (),
    warnings: Sequence[str] = (),
    interpretation: str | None = None,
    model_kind: str = "ols",
) -> AnalysisResult:
    items = [DEFAULT_LIMITATION, *limitations]
    return AnalysisResult(
        algorithm_name=algorithm_name,
        interpretation=interpretation,
        warnings=tuple(warnings),
        metadata={
            "modifies_dataset": False,
            "model_kind": model_kind,
            "identifies_issue": False,
            "evidence": dict(evidence),
            "limitations": tuple(items),
        },
    )


def diagnostic_test_result(
    algorithm_name: str,
    *,
    statistic: float | None,
    p_value: float | None,
    evidence: Mapping[str, object],
    degrees_of_freedom: Sequence[float] = (),
    sample_size: int | None = None,
    null_hypothesis: str | None = None,
    alternative_hypothesis: str | None = None,
    assumptions: Sequence[str] = (),
    limitations: Sequence[str] = (),
    warnings: Sequence[str] = (),
    interpretation: str | None = None,
    model_kind: str = "ols",
) -> StatisticalTestResult:
    """Build a :class:`StatisticalTestResult` for a diagnostic hypothesis test."""
    items = [DEFAULT_LIMITATION, *limitations]
    return StatisticalTestResult(
        algorithm_name=algorithm_name,
        statistic=statistic,
        p_value=p_value,
        degrees_of_freedom=degrees_of_freedom,
        sample_size=sample_size,
        assumptions=assumptions,
        null_hypothesis=null_hypothesis,
        alternative_hypothesis=alternative_hypothesis,
        diagnostics=dict(evidence),
        interpretation=interpretation,
        warnings=tuple(warnings),
        metadata={
            "modifies_dataset": False,
            "model_kind": model_kind,
            "identifies_issue": False,
            "evidence": dict(evidence),
            "limitations": tuple(items),
        },
    )