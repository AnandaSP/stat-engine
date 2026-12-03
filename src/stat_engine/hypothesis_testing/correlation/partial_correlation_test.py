"""Test H0: partial Pearson correlation is zero."""

from __future__ import annotations

import math

from stat_engine.core.errors import ValidationError
from stat_engine.core.results import StatisticalTestResult
from stat_engine.correlation._core import correlation_t_p_value, partial_correlation_xy
from stat_engine.correlation._sample import require_partial_input
from stat_engine.hypothesis_testing._base import HypothesisTest
from stat_engine.hypothesis_testing._result import hypothesis_test_result


class PartialCorrelationTest(HypothesisTest):
    """t-test on partial r with df = n - k - 2."""

    name = "partial_correlation_test"

    def validate(self, data: object) -> None:
        require_partial_input(data, min_size=3)

    def execute(self, data: object) -> StatisticalTestResult:
        x, y, controls, missing = require_partial_input(data, min_size=3)
        warnings: list[str] = []
        if missing:
            warnings.append(f"Omitted {missing} missing values.")
        k = len(controls)
        coefficient = partial_correlation_xy(x, y, controls)
        n = len(x)
        df = n - k - 2
        if df < 1:
            raise ValidationError(
                "insufficient degrees of freedom for partial correlation test",
                field="data",
            )
        if coefficient is None:
            statistic = 0.0
            p_value = 1.0
            warnings.append("Singular structure; treated as no partial association.")
        else:
            statistic = coefficient
            p_value = correlation_t_p_value(coefficient, df=df)
        if not math.isfinite(p_value):
            p_value = float("nan")
        return hypothesis_test_result(
            self.name,
            null_hypothesis=(
                "The partial Pearson correlation is zero given the covariates."
            ),
            alternative=self.alternative,
            alpha=self.alpha,
            p_value=p_value,
            statistic=statistic,
            degrees_of_freedom=(float(df),),
            sample_size=n,
            assumptions=(
                "Multivariate linear-Gaussian logic for the t reference.",
                "Covariates enter linearly; interaction terms are not modeled.",
            ),
            diagnostics={
                "partial_r": coefficient,
                "n_controls": k,
            },
            warnings=warnings,
            metadata={"association_kind": "linear_partial"},
        )