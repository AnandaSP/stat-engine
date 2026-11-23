"""Fisher's exact test for a 2x2 contingency table."""

from __future__ import annotations

import math

from stat_engine.core.results import StatisticalTestResult
from stat_engine.hypothesis_testing._base import HypothesisTest
from stat_engine.hypothesis_testing._result import hypothesis_test_result
from stat_engine.hypothesis_testing.categorical._contingency import (
    require_count_table,
    require_two_by_two,
)
from stat_engine.hypothesis_testing.categorical._fisher import (
    fisher_exact_p_value,
    fisher_odds_ratio,
)


class FisherExactTest(HypothesisTest):
    """Fisher's exact test of independence in a 2x2 table.

    ``data`` is a 2-by-2 matrix of nonnegative counts. The p-value is
    **exact**, from the hypergeometric law with fixed margins. The reported
    statistic is the sample odds ratio (unconditional MLE).
    """

    name = "fisher_exact_test"

    def validate(self, data: object) -> None:
        table = require_count_table(data)
        require_two_by_two(table)

    def execute(self, data: object) -> StatisticalTestResult:
        table = require_count_table(data)
        require_two_by_two(table)
        warnings: list[str] = []

        if table[0][0] + table[0][1] == 0 or table[1][0] + table[1][1] == 0:
            return _degenerate_fisher_result(self, table)
        if table[0][0] + table[1][0] == 0 or table[0][1] + table[1][1] == 0:
            return _degenerate_fisher_result(self, table)

        odds = fisher_odds_ratio(table)
        p_value = fisher_exact_p_value(
            table,
            alternative=self.alternative.value,
        )
        if not math.isfinite(odds):
            warnings.append(
                "Odds ratio is infinite because a cell on the anti-diagonal is zero.",
            )

        return hypothesis_test_result(
            self.name,
            null_hypothesis=(
                "The two classification variables are independent (odds ratio = 1)."
            ),
            alternative=self.alternative,
            alpha=self.alpha,
            p_value=p_value,
            statistic=odds if math.isfinite(odds) else None,
            sample_size=int(sum(sum(row) for row in table)),
            assumptions=(
                "Counts are from a 2x2 contingency table with fixed margins.",
                "The p-value sums hypergeometric probabilities.",
            ),
            diagnostics={
                "table": table,
                "p_value_method": "hypergeometric_exact",
            },
            warnings=warnings,
        )


def _degenerate_fisher_result(
    test: FisherExactTest,
    table: list[list[float]],
) -> StatisticalTestResult:
    return hypothesis_test_result(
        test.name,
        null_hypothesis=(
            "The two classification variables are independent (odds ratio = 1)."
        ),
        alternative=test.alternative,
        alpha=test.alpha,
        p_value=1.0,
        statistic=None,
        sample_size=int(sum(sum(row) for row in table)),
        assumptions=(
            "Counts are from a 2x2 contingency table with fixed margins.",
            "The p-value sums hypergeometric probabilities.",
        ),
        diagnostics={"table": table, "p_value_method": "hypergeometric_exact"},
        warnings=("A margin sum is zero; p-value is defined as 1.",),
    )