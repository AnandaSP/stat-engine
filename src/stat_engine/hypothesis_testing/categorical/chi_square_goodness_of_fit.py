"""Pearson chi-square goodness-of-fit test."""

from __future__ import annotations

from collections.abc import Sequence

from stat_engine.core.errors import ValidationError
from stat_engine.core.results import StatisticalTestResult
from stat_engine.hypothesis_testing._base import HypothesisTest
from stat_engine.hypothesis_testing._hypothesis import Alternative
from stat_engine.hypothesis_testing._result import hypothesis_test_result
from stat_engine.hypothesis_testing.categorical._contingency import (
    pearson_chi_square,
    require_positive_integer_counts,
)


class ChiSquareGoodnessOfFitTest(HypothesisTest):
    """Chi-square goodness-of-fit test for categorical counts.

    ``data`` is observed counts in one category sequence, or a pair
    ``(observed, expected)`` of equal-length count sequences. When
    ``expected`` is omitted, categories are assumed equally likely.
    The p-value uses a chi-square reference on ``k - 1 - ddof`` degrees of
    freedom.
    """

    name = "chi_square_goodness_of_fit"

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        ddof: int = 0,
    ) -> None:
        super().__init__(alpha=alpha, alternative=Alternative.TWO_SIDED)
        if isinstance(ddof, bool) or not isinstance(ddof, int) or ddof < 0:
            raise ValidationError("ddof must be a nonnegative integer", field="ddof")
        self.ddof = ddof

    def validate(self, data: object) -> None:
        observed, expected = _parse_goodness_of_fit(data)
        if len(observed) < 2:
            raise ValidationError(
                "at least two categories are required",
                field="data",
            )
        _require_matching_totals(observed, expected)

    def execute(self, data: object) -> StatisticalTestResult:
        observed, expected = _parse_goodness_of_fit(data)
        warnings: list[str] = []
        degrees = len(observed) - 1 - self.ddof
        if degrees <= 0:
            raise ValidationError(
                "not enough categories for the requested ddof",
                field="ddof",
            )
        statistic, p_value = pearson_chi_square(
            observed,
            expected,
            degrees_of_freedom=float(degrees),
        )
        if any(count < 5 for count in expected):
            warnings.append(
                "Some expected counts are below 5; chi-square approximation "
                "may be coarse.",
            )
        return hypothesis_test_result(
            self.name,
            null_hypothesis="Counts follow the supplied expected distribution.",
            alternative=self.alternative,
            alpha=self.alpha,
            p_value=p_value,
            statistic=statistic,
            degrees_of_freedom=(float(degrees),),
            sample_size=int(sum(observed)),
            assumptions=(
                "Category counts are mutually exclusive and exhaustive.",
                "The chi-square distribution approximates the null reference.",
            ),
            diagnostics={
                "expected_counts": list(expected),
                "ddof": self.ddof,
                "p_value_method": "chi_square_asymptotic",
            },
            warnings=warnings,
        )


def _parse_goodness_of_fit(
    data: object,
) -> tuple[list[float], list[float]]:
    if isinstance(data, tuple) and len(data) == 2:
        observed = require_positive_integer_counts(data[0], field="observed")
        expected = require_positive_integer_counts(data[1], field="expected")
        if len(observed) != len(expected):
            raise ValidationError(
                "observed and expected must have equal length",
                field="data",
            )
        return observed, expected
    observed = require_positive_integer_counts(data, field="data")
    total = sum(observed)
    uniform = total / len(observed)
    return observed, [uniform] * len(observed)


def _require_matching_totals(
    observed: Sequence[float],
    expected: Sequence[float],
) -> None:
    observed_total = sum(observed)
    expected_total = sum(expected)
    tolerance = max(1e-8, 1e-5 * max(observed_total, expected_total))
    if abs(observed_total - expected_total) > tolerance:
        raise ValidationError(
            "observed and expected totals must agree",
            field="data",
        )
    if any(count <= 0 for count in expected):
        raise ValidationError("expected counts must be positive", field="expected")