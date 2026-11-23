"""Pearson chi-square test of independence in a contingency table."""

from __future__ import annotations

from stat_engine.core.errors import ValidationError
from stat_engine.core.results import StatisticalTestResult
from stat_engine.hypothesis_testing._base import HypothesisTest
from stat_engine.hypothesis_testing._hypothesis import Alternative
from stat_engine.hypothesis_testing._result import hypothesis_test_result
from stat_engine.hypothesis_testing.categorical._contingency import (
    flatten,
    independence_degrees_of_freedom,
    independence_expected_frequencies,
    pearson_chi_square,
    require_count_table,
    yates_adjust_observed,
)


class ChiSquareIndependenceTest(HypothesisTest):
    """Chi-square test that row and column factors are independent.

    ``data`` is a two-dimensional table of nonnegative observed counts
    (nested sequences). Expected frequencies follow from marginal totals.
    When there is one degree of freedom, Yates' correction can be applied to
    the observed counts before the statistic is formed (default ``True``).
    The p-value is an asymptotic chi-square upper tail.
    """

    name = "chi_square_independence"

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        correction: bool = True,
    ) -> None:
        super().__init__(alpha=alpha, alternative=Alternative.TWO_SIDED)
        self.correction = correction

    def validate(self, data: object) -> None:
        table = require_count_table(data)
        if len(table) < 2 or len(table[0]) < 2:
            raise ValidationError(
                "data must have at least two rows and two columns",
                field="data",
            )
        _check_expected_positive(table)

    def execute(self, data: object) -> StatisticalTestResult:
        table = require_count_table(data)
        expected_table = independence_expected_frequencies(table)
        observed_table = table
        degrees = independence_degrees_of_freedom(table)
        warnings: list[str] = []

        if degrees == 1 and self.correction:
            observed_table = yates_adjust_observed(table, expected_table)

        if degrees == 0:
            statistic = 0.0
            p_value = 1.0
        else:
            statistic, p_value = pearson_chi_square(
                flatten(observed_table),
                flatten(expected_table),
                degrees_of_freedom=float(degrees),
            )

        if any(expected == 0.0 for row in expected_table for expected in row):
            warnings.append("Some expected cell counts are zero.")

        paired = zip(flatten(table), flatten(expected_table), strict=True)
        small = [
            observed
            for observed, expected in paired
            if observed < 5 or expected < 5
        ]
        if small:
            warnings.append(
                "Some cells have expected or observed counts below 5; "
                "chi-square approximation may be coarse.",
            )

        return hypothesis_test_result(
            self.name,
            null_hypothesis="Row and column variables are independent.",
            alternative=self.alternative,
            alpha=self.alpha,
            p_value=p_value,
            statistic=statistic,
            degrees_of_freedom=(float(degrees),),
            sample_size=int(sum(flatten(table))),
            assumptions=(
                "Observations are counts from mutually exclusive categories.",
                "Expected frequencies are derived from marginal totals.",
                "The chi-square distribution approximates the null reference.",
            ),
            diagnostics={
                "expected_frequencies": expected_table,
                "correction": self.correction,
                "p_value_method": "chi_square_asymptotic",
            },
            warnings=warnings,
        )


def _check_expected_positive(table: list[list[float]]) -> None:
    expected = independence_expected_frequencies(table)
    if any(value == 0.0 for row in expected for value in row):
        raise ValidationError(
            "expected frequencies include a zero cell; the test is not defined",
            field="data",
        )