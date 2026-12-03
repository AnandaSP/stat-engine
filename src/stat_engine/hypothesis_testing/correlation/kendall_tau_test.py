"""Test H0: Kendall tau-b is zero."""

from __future__ import annotations

import math

from stat_engine.core.results import StatisticalTestResult
from stat_engine.correlation._core import (
    correlation_t_p_value,
    kendall_tau_b,
)
from stat_engine.correlation._sample import require_paired_vectors
from stat_engine.hypothesis_testing._base import HypothesisTest
from stat_engine.hypothesis_testing._result import hypothesis_test_result


class KendallTauTest(HypothesisTest):
    """Asymptotic test on Kendall tau-b (t approximation on tau)."""

    name = "kendall_tau_test"

    def validate(self, data: object) -> None:
        require_paired_vectors(data, min_size=3)

    def execute(self, data: object) -> StatisticalTestResult:
        x, y, missing = require_paired_vectors(data, min_size=3)
        warnings: list[str] = []
        if missing:
            warnings.append(f"Omitted {missing} missing pairs.")
        coefficient, diagnostics = kendall_tau_b(x, y)
        n = len(x)
        if coefficient is None:
            statistic = 0.0
            p_value = 1.0
            warnings.append("Undefined tau-b; treated as no association.")
        else:
            statistic = coefficient
            p_value = correlation_t_p_value(coefficient, df=n - 2)
        if n < 10:
            warnings.append(
                "Small samples: Kendall p-values use a large-sample approximation."
            )
        if not math.isfinite(p_value):
            p_value = float("nan")
        return hypothesis_test_result(
            self.name,
            null_hypothesis="Kendall tau-b is zero.",
            alternative=self.alternative,
            alpha=self.alpha,
            p_value=p_value,
            statistic=statistic,
            degrees_of_freedom=(float(n - 2),),
            sample_size=n,
            assumptions=(
                "Ordinal pairs with tie-corrected tau-b.",
                "P-value uses the same t mapping as Pearson on tau.",
            ),
            diagnostics={**diagnostics, "kendall_tau_b": coefficient},
            warnings=warnings,
            metadata={"association_kind": "monotonic"},
        )