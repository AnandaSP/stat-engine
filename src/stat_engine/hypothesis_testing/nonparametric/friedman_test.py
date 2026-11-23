"""Friedman chi-square test for related samples.

Ranks are assigned within each block with tie correction on the Friedman
statistic. The p-value is asymptotic from the in-repo chi-square law on
``k - 1`` degrees of freedom.
"""

from __future__ import annotations

from stat_engine.core.errors import ValidationError
from stat_engine.core.results import StatisticalTestResult
from stat_engine.distributions.continuous.chi_square import ChiSquare
from stat_engine.hypothesis_testing._base import HypothesisTest
from stat_engine.hypothesis_testing._hypothesis import Alternative
from stat_engine.hypothesis_testing._result import hypothesis_test_result
from stat_engine.hypothesis_testing.nonparametric._ranks import (
    average_ranks_by_row,
    tie_terms_from_rows,
)
from stat_engine.hypothesis_testing.nonparametric._sample import (
    require_equal_length_groups,
)


class FriedmanTest(HypothesisTest):
    """Friedman test for repeated measures across three or more conditions.

    ``data`` is a tuple of at least three numeric samples of equal length
    (blocks x treatments). Ranks are assigned within each block. The
    p-value uses a chi-square reference on ``k - 1`` degrees of freedom.
    """

    name = "friedman_test"

    def __init__(self, *, alpha: float = 0.05) -> None:
        super().__init__(alpha=alpha, alternative=Alternative.TWO_SIDED)

    def validate(self, data: object) -> None:
        require_equal_length_groups(data, min_groups=3, min_size=1)

    def execute(self, data: object) -> StatisticalTestResult:
        groups, missing = require_equal_length_groups(
            data,
            min_groups=3,
            min_size=1,
        )
        warnings: list[str] = []
        if missing:
            noun = "value" if missing == 1 else "values"
            warnings.append(f"Omitted {missing} missing {noun} before testing.")

        blocks = len(groups[0])
        treatments = len(groups)
        matrix = [
            [groups[treatment][block] for treatment in range(treatments)]
            for block in range(blocks)
        ]
        ranked = average_ranks_by_row(matrix)

        tie_terms = tie_terms_from_rows(matrix)
        correction = 1.0 - tie_terms / (treatments * (treatments**2 - 1) * blocks)
        if correction <= 0.0:
            raise ValidationError(
                "tie correction factor is non-positive",
                field="data",
            )

        column_sums = [0.0] * treatments
        for row in ranked:
            for index, rank in enumerate(row):
                column_sums[index] += rank

        rank_square_sum = sum(value * value for value in column_sums)
        statistic = (
            12.0 / (treatments * blocks * (treatments + 1)) * rank_square_sum
            - 3.0 * blocks * (treatments + 1)
        ) / correction
        degrees = treatments - 1
        p_value = 1.0 - ChiSquare(degrees).cdf(statistic)
        p_value = max(0.0, min(1.0, p_value))

        if blocks < 10:
            warnings.append(
                "Fewer than ten blocks; chi-square reference may be coarse.",
            )

        return hypothesis_test_result(
            self.name,
            null_hypothesis=(
                "Treatments have the same distribution across repeated blocks."
            ),
            alternative=self.alternative,
            alpha=self.alpha,
            p_value=p_value,
            statistic=statistic,
            degrees_of_freedom=(float(degrees),),
            sample_size=blocks * treatments,
            assumptions=(
                "Blocks are independent; treatments are related within blocks.",
                "Ranks are assigned within each block with tie correction.",
                "The chi-square approximation is used for the p-value.",
            ),
            diagnostics={
                "n_blocks": blocks,
                "n_treatments": treatments,
                "tie_correction": correction,
                "p_value_method": "chi_square_asymptotic",
            },
            warnings=warnings,
        )