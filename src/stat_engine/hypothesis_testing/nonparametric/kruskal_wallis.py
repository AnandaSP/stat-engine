"""Kruskal-Wallis H-test for two or more independent samples.

The ``H`` statistic includes average-rank tie correction. The p-value is
asymptotic: upper tail of
:class:`~stat_engine.distributions.continuous.chi_square.ChiSquare` on ``k - 1``
degrees of freedom (always one-sided on ``H``).
"""

from __future__ import annotations

from stat_engine.core.errors import ValidationError
from stat_engine.core.results import StatisticalTestResult
from stat_engine.distributions.continuous.chi_square import ChiSquare
from stat_engine.hypothesis_testing._base import HypothesisTest
from stat_engine.hypothesis_testing._hypothesis import Alternative
from stat_engine.hypothesis_testing._result import hypothesis_test_result
from stat_engine.hypothesis_testing.nonparametric._ranks import (
    average_ranks,
    tie_correction_factor,
)
from stat_engine.hypothesis_testing.nonparametric._sample import require_grouped_samples


class KruskalWallisTest(HypothesisTest):
    """Kruskal-Wallis H test for independent groups.

    ``data`` is a tuple of two or more one-dimensional numeric samples.
    The p-value references a chi-square distribution on ``k - 1`` degrees of
    freedom (asymptotic). Ties are corrected in the ``H`` statistic.
    """

    name = "kruskal_wallis"

    def __init__(self, *, alpha: float = 0.05) -> None:
        super().__init__(alpha=alpha, alternative=Alternative.TWO_SIDED)

    def validate(self, data: object) -> None:
        require_grouped_samples(data, min_groups=2, min_size=1)

    def execute(self, data: object) -> StatisticalTestResult:
        groups, missing = require_grouped_samples(data, min_groups=2, min_size=1)
        warnings: list[str] = []
        if missing:
            noun = "value" if missing == 1 else "values"
            warnings.append(f"Omitted {missing} missing {noun} before testing.")

        combined = [value for group in groups for value in group]
        ranks, _ = average_ranks(combined)
        tie_factor = tie_correction_factor(ranks)
        if tie_factor == 0.0:
            raise ValidationError(
                "all observations are identical",
                field="data",
            )

        total = len(combined)
        offset = 0
        between = 0.0
        for group in groups:
            size = len(group)
            group_sum = sum(ranks[offset : offset + size])
            between += group_sum * group_sum / size
            offset += size

        h_statistic = (
            12.0 / (total * (total + 1)) * between - 3.0 * (total + 1)
        ) / tie_factor
        degrees = len(groups) - 1
        p_value = 1.0 - ChiSquare(degrees).cdf(h_statistic)
        p_value = max(0.0, min(1.0, p_value))

        if any(len(group) < 5 for group in groups):
            warnings.append(
                "Small group sizes; chi-square reference is approximate.",
            )

        return hypothesis_test_result(
            self.name,
            null_hypothesis=(
                "All groups are drawn from the same continuous distribution."
            ),
            alternative=self.alternative,
            alpha=self.alpha,
            p_value=p_value,
            statistic=h_statistic,
            degrees_of_freedom=(float(degrees),),
            sample_size=total,
            assumptions=(
                "Samples are independent between groups.",
                "Observations are continuous or ranked with tie correction.",
                "The chi-square approximation is used for the p-value.",
            ),
            diagnostics={
                "n_groups": len(groups),
                "group_sizes": [len(group) for group in groups],
                "tie_correction": tie_factor,
                "p_value_method": "chi_square_asymptotic",
            },
            warnings=warnings,
        )