"""Test H0: Pearson population correlation is zero."""

from __future__ import annotations

import math

from stat_engine.core.results import StatisticalTestResult
from stat_engine.correlation._core import correlation_t_p_value, pearson_correlation
from stat_engine.correlation._sample import require_paired_vectors
from stat_engine.hypothesis_testing._base import HypothesisTest
from stat_engine.hypothesis_testing._result import hypothesis_test_result


class PearsonCorrelationTest(HypothesisTest):
    """Two-sided t-test on Pearson r with df = n - 2."""

    name = "pearson_correlation_test"

    def validate(self, data: object) -> None:
        require_paired_vectors(data, min_size=3)

    def execute(self, data: object) -> StatisticalTestResult:
        x, y, missing = require_paired_vectors(data, min_size=3)
        warnings: list[str] = []
        if missing:
            warnings.append(f"Omitted {missing} missing pairs.")
        coefficient = pearson_correlation(x, y)
        n = len(x)
        if coefficient is None:
            p_value = 1.0
            statistic = 0.0
            warnings.append("Constant input; treated as no linear association.")
        else:
            statistic = coefficient
            p_value = correlation_t_p_value(coefficient, df=n - 2)
        if not math.isfinite(p_value):
            p_value = float("nan")
        return hypothesis_test_result(
            self.name,
            null_hypothesis="The Pearson correlation is zero (no linear association).",
            alternative=self.alternative,
            alpha=self.alpha,
            p_value=p_value,
            statistic=statistic,
            degrees_of_freedom=(float(n - 2),),
            sample_size=n,
            assumptions=(
                "Bivariate joint normality supports the t reference for small n.",
                "Outliers influence both r and the p-value.",
            ),
            diagnostics={"pearson_r": coefficient, "p_value_method": "student_t"},
            warnings=warnings,
            metadata={"association_kind": "linear"},
        )