"""Build validated hypothesis-test results."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from stat_engine.core.results import (
    ConfidenceInterval,
    EffectSize,
    StatisticalTestResult,
)
from stat_engine.hypothesis_testing._hypothesis import (
    Alternative,
    interpretation_at_alpha,
    reject_null,
    require_significance_level,
)


def hypothesis_test_result(
    test_name: str,
    *,
    null_hypothesis: str,
    alternative: Alternative,
    alpha: float,
    p_value: float | None,
    statistic: float | None = None,
    degrees_of_freedom: Sequence[float] = (),
    effect_size: EffectSize | None = None,
    confidence_interval: ConfidenceInterval | None = None,
    sample_size: int | None = None,
    assumptions: Sequence[str] = (),
    diagnostics: Mapping[str, object] | None = None,
    warnings: Sequence[str] = (),
    metadata: Mapping[str, object] | None = None,
    interpretation: str | None = None,
) -> StatisticalTestResult:
    """Return a :class:`StatisticalTestResult` with hypothesis-test fields set."""
    significance = require_significance_level(alpha)
    rejected = None if p_value is None else reject_null(p_value, alpha=significance)
    details: dict[str, object] = {
        "alpha": significance,
        "alternative": alternative.value,
        "rejected_null": rejected,
    }
    if metadata is not None:
        details.update(metadata)
    if interpretation is None:
        if p_value is None:
            resolved_interpretation = (
                f"No single p-value is reported for {test_name}; "
                "inspect diagnostics and warnings."
            )
        else:
            resolved_interpretation = interpretation_at_alpha(
                p_value=p_value,
                alpha=significance,
                null_hypothesis=null_hypothesis,
            )
    else:
        resolved_interpretation = interpretation
    return StatisticalTestResult(
        algorithm_name=test_name,
        statistic=statistic,
        p_value=p_value,
        degrees_of_freedom=degrees_of_freedom,
        effect_size=effect_size,
        confidence_interval=confidence_interval,
        sample_size=sample_size,
        assumptions=assumptions,
        null_hypothesis=null_hypothesis,
        alternative_hypothesis=_alternative_text(alternative),
        diagnostics={} if diagnostics is None else dict(diagnostics),
        warnings=warnings,
        interpretation=resolved_interpretation,
        metadata=details,
    )


def _alternative_text(alternative: Alternative) -> str:
    if alternative is Alternative.TWO_SIDED:
        return "The parameter differs from the null value."
    if alternative is Alternative.LESS:
        return "The parameter is less than the null value."
    return "The parameter is greater than the null value."