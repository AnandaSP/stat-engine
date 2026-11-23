"""Cochran Q test for related binary outcomes."""

from __future__ import annotations

from stat_engine.core.errors import ValidationError
from stat_engine.core.results import StatisticalTestResult
from stat_engine.distributions.continuous.chi_square import ChiSquare
from stat_engine.hypothesis_testing._base import HypothesisTest
from stat_engine.hypothesis_testing._hypothesis import Alternative
from stat_engine.hypothesis_testing._result import hypothesis_test_result
from stat_engine.hypothesis_testing.categorical._contingency import (
    require_count_table,
)


class CochranQTest(HypothesisTest):
    """Cochran Q test that several related binary treatments match.

    ``data`` is an ``n x k`` table of ``0`` and ``1`` counts (rows are blocks,
    columns are treatments). At least three treatments (columns) and two rows
    are required. The p-value uses a chi-square reference on ``k - 1`` degrees
    of freedom (asymptotic).
    """

    name = "cochran_q_test"

    def __init__(self, *, alpha: float = 0.05) -> None:
        super().__init__(alpha=alpha, alternative=Alternative.TWO_SIDED)

    def validate(self, data: object) -> None:
        matrix = require_count_table(data)
        if len(matrix) < 2:
            raise ValidationError("data must have at least two blocks", field="data")
        if len(matrix[0]) < 3:
            raise ValidationError(
                "Cochran Q requires at least three treatments",
                field="data",
            )
        _require_binary(matrix)

    def execute(self, data: object) -> StatisticalTestResult:
        matrix = require_count_table(data)
        _require_binary(matrix)
        blocks = len(matrix)
        treatments = len(matrix[0])
        column_totals = [
            sum(row[col] for row in matrix) for col in range(treatments)
        ]
        row_totals = [sum(row) for row in matrix]
        grand_total = sum(column_totals)
        column_squares = sum(value * value for value in column_totals)
        numerator = treatments * (treatments - 1) * column_squares
        numerator -= (treatments - 1) * grand_total * grand_total
        denominator = treatments * grand_total - sum(value**2 for value in row_totals)
        if denominator <= 0.0:
            raise ValidationError(
                "Cochran Q denominator is non-positive; check the table",
                field="data",
            )
        statistic = numerator / denominator
        degrees = treatments - 1
        p_value = 1.0 - ChiSquare(float(degrees)).cdf(statistic)
        warnings: list[str] = []
        if blocks < 10:
            warnings.append(
                "Fewer than ten blocks; chi-square reference may be coarse.",
            )
        return hypothesis_test_result(
            self.name,
            null_hypothesis="Treatment success probabilities are equal across columns.",
            alternative=self.alternative,
            alpha=self.alpha,
            p_value=max(0.0, min(1.0, p_value)),
            statistic=statistic,
            degrees_of_freedom=(float(degrees),),
            sample_size=int(grand_total),
            assumptions=(
                "Each row is a block with binary outcomes on related treatments.",
                "The chi-square distribution approximates the null reference.",
            ),
            diagnostics={
                "n_blocks": blocks,
                "n_treatments": treatments,
                "column_totals": column_totals,
                "p_value_method": "chi_square_asymptotic",
            },
            warnings=warnings,
        )


def _require_binary(matrix: list[list[float]]) -> None:
    for row_index, row in enumerate(matrix):
        for col_index, value in enumerate(row):
            if value not in (0.0, 1.0):
                raise ValidationError(
                    "Cochran Q requires binary (0 or 1) entries",
                    field=f"data[{row_index}][{col_index}]",
                )