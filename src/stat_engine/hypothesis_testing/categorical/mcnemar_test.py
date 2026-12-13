"""McNemar test for paired 2x2 categorical outcomes."""

from __future__ import annotations

from stat_engine.core.results import StatisticalTestResult
from stat_engine.distributions.continuous.chi_square import ChiSquare
from stat_engine.hypothesis_testing._base import HypothesisTest
from stat_engine.hypothesis_testing._hypothesis import (
    Alternative,
    exact_binomial_p_value,
)
from stat_engine.hypothesis_testing._result import hypothesis_test_result
from stat_engine.hypothesis_testing.categorical._contingency import (
    require_count_table,
    require_two_by_two,
)


class McNemarTest(HypothesisTest):
    """McNemar test of marginal homogeneity for paired binary data.

    ``data`` is a 2x2 table ``[[a, b], [c, d]]`` where ``b`` and ``c`` count
    discordant pairs. With ``b + c <= 25`` and ``exact=True``, the p-value is
    the exact binomial test on the smaller discordant count; otherwise the
    chi-square approximation on one degree of freedom is used (optional
    continuity correction).
    """

    name = "mcnemar_test"

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        correction: bool = True,
        exact: bool = True,
    ) -> None:
        super().__init__(alpha=alpha, alternative=Alternative.TWO_SIDED)
        self.correction = correction
        self.exact = exact

    def validate(self, data: object) -> None:
        table = require_count_table(data)
        require_two_by_two(table)

    def execute(self, data: object) -> StatisticalTestResult:
        table = require_count_table(data)
        require_two_by_two(table)
        discordant_first = int(table[0][1])
        discordant_second = int(table[1][0])
        discordant_total = discordant_first + discordant_second
        warnings: list[str] = []

        if discordant_total == 0:
            return hypothesis_test_result(
                self.name,
                null_hypothesis="Discordant pair counts are equal (b = c).",
                alternative=self.alternative,
                alpha=self.alpha,
                p_value=1.0,
                statistic=0.0,
                sample_size=int(sum(sum(row) for row in table)),
                assumptions=("Paired binary outcomes are tabulated in a 2x2 layout.",),
                diagnostics={
                    "discordant_first": discordant_first,
                    "discordant_second": discordant_second,
                    "p_value_method": "none",
                },
                warnings=("No discordant pairs; test is not informative.",),
            )

        if self.correction:
            numerator = max(0.0, abs(discordant_first - discordant_second) - 1.0)
        else:
            numerator = float(discordant_first - discordant_second)
        statistic = numerator * numerator / discordant_total

        use_exact = self.exact and discordant_total <= 25
        if use_exact:
            p_value = exact_binomial_p_value(
                min(discordant_first, discordant_second),
                discordant_total,
                0.5,
                alternative=Alternative.TWO_SIDED,
            )
            method = "binom_exact"
        else:
            p_value = 1.0 - ChiSquare(1.0).cdf(statistic)
            method = "chi_square_asymptotic"
            if self.exact:
                warnings.append(
                    "More than 25 discordant pairs; chi-square approximation used.",
                )

        return hypothesis_test_result(
            self.name,
            null_hypothesis="Discordant pair counts are equal (b = c).",
            alternative=self.alternative,
            alpha=self.alpha,
            p_value=max(0.0, min(1.0, p_value)),
            statistic=statistic,
            degrees_of_freedom=() if use_exact else (1.0,),
            sample_size=int(sum(sum(row) for row in table)),
            assumptions=(
                "Each subject contributes one paired binary classification.",
                "Only discordant pairs carry information under the null.",
            ),
            diagnostics={
                "discordant_first": discordant_first,
                "discordant_second": discordant_second,
                "correction": self.correction,
                "p_value_method": method,
            },
            warnings=warnings,
        )