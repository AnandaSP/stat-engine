"""Test H0: Spearman monotonic association is zero."""

from __future__ import annotations

import math

from stat_engine.core.results import StatisticalTestResult
from stat_engine.correlation._core import (
    correlation_t_p_value,
    spearman_correlation_parts,
)
from stat_engine.correlation._sample import require_paired_vectors
from stat_engine.hypothesis_testing._base import HypothesisTest
from stat_engine.hypothesis_testing._result import hypothesis_test_result


class SpearmanCorrelationTest(HypothesisTest):
    """t approximation on Spearman rho (df = n - 2) after ranking."""

    name = "spearman_correlation_test"

    def validate(self, data: object) -> None:
        require_paired_vectors(data, min_size=3)

    def execute(self, data: object) -> StatisticalTestResult:
        x, y, missing = require_paired_vectors(data, min_size=3)
        warnings: list[str] = []
        if missing:
            warnings.append(f"Omitted {missing} missing pairs.")
        coefficient, x_ties, y_ties = spearman_correlation_parts(x, y)
        n = len(x)
        if x_ties or y_ties:
            warnings.append("Ties averaged before testing monotonic association.")
        if coefficient is None:
            statistic = 0.0
            p_value = 1.0
            warnings.append("Constant ranks; treated as no monotonic association.")
        else:
            statistic = coefficient
            p_value = correlation_t_p_value(coefficient, df=n - 2)
        if not math.isfinite(p_value):
            p_value = float("nan")
        return hypothesis_test_result(
            self.name,
            null_hypothesis="The Spearman rank correlation is zero.",
            alternative=self.alternative,
            alpha=self.alpha,
            p_value=p_value,
            statistic=statistic,
            degrees_of_freedom=(float(n - 2),),
            sample_size=n,
            assumptions=(
                "Monotonic relationship assessed through ranks.",
                "Asymptotic t reference may be coarse with many ties.",
            ),
            diagnostics={
                "spearman_rho": coefficient,
                "tie_groups_x": len(x_ties),
                "tie_groups_y": len(y_ties),
                "p_value_method": "student_t_on_ranks",
            },
            warnings=warnings,
            metadata={"association_kind": "monotonic"},
        )