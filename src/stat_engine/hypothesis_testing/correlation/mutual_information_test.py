"""Chi-square test of independence on binned pairs (MI setup)."""

from __future__ import annotations

import math

from stat_engine.core.errors import ValidationError
from stat_engine.core.results import StatisticalTestResult
from stat_engine.correlation._core import mutual_information_bits
from stat_engine.correlation._sample import require_paired_vectors
from stat_engine.hypothesis_testing._base import HypothesisTest
from stat_engine.hypothesis_testing._hypothesis import Alternative
from stat_engine.hypothesis_testing._result import hypothesis_test_result
from stat_engine.hypothesis_testing.categorical._contingency import (
    flatten,
    independence_degrees_of_freedom,
    independence_expected_frequencies,
    pearson_chi_square,
)


class MutualInformationTest(HypothesisTest):
    """Independence test on the same bins used for mutual information."""

    name = "mutual_information_test"

    def __init__(self, *, alpha: float = 0.05, bins: int | None = None) -> None:
        super().__init__(alpha=alpha, alternative=Alternative.TWO_SIDED)
        if bins is not None and bins < 2:
            raise ValidationError("bins must be at least 2", field="bins")
        self.bins = bins

    def validate(self, data: object) -> None:
        require_paired_vectors(data, min_size=4)

    def execute(self, data: object) -> StatisticalTestResult:
        x, y, missing = require_paired_vectors(data, min_size=4)
        warnings: list[str] = []
        if missing:
            warnings.append(f"Omitted {missing} missing pairs.")
        n = len(x)
        bins = self.bins if self.bins is not None else max(2, min(6, int(math.sqrt(n))))
        mi, table = mutual_information_bits(x, y, bins=bins)
        degrees = independence_degrees_of_freedom(table)
        expected = independence_expected_frequencies(table)
        if degrees == 0:
            statistic = 0.0
            p_value = 1.0
        else:
            statistic, p_value = pearson_chi_square(
                flatten(table),
                flatten(expected),
                degrees_of_freedom=float(degrees),
            )
        interpretation_bins = (
            f"Binned into {bins}×{bins} cells; chi-square tests independence, "
            "not MI magnitude directly."
        )
        return hypothesis_test_result(
            self.name,
            null_hypothesis="Binned variables are independent.",
            alternative=self.alternative,
            alpha=self.alpha,
            p_value=p_value,
            statistic=statistic,
            degrees_of_freedom=(float(degrees),),
            sample_size=n,
            assumptions=(
                "Independence reference for multinomial counts in bins.",
                interpretation_bins,
            ),
            diagnostics={
                "mutual_information_bits": mi,
                "bins": bins,
                "binned_table": table,
                "p_value_method": "chi_square_independence",
            },
            warnings=warnings,
            metadata={"association_kind": "general_dependence"},
        )