"""Permutation test of independence via distance correlation."""

from __future__ import annotations

import math

from stat_engine.core.errors import ValidationError
from stat_engine.core.results import StatisticalTestResult
from stat_engine.correlation._core import distance_correlation
from stat_engine.correlation._sample import require_paired_vectors
from stat_engine.hypothesis_testing._base import HypothesisTest
from stat_engine.hypothesis_testing._hypothesis import Alternative
from stat_engine.hypothesis_testing._result import hypothesis_test_result
from stat_engine.hypothesis_testing.correlation._distance_permutation import (
    distance_correlation_permutation_p,
)


class DistanceCorrelationTest(HypothesisTest):
    """H0: independence (distance correlation = 0) via label permutation."""

    name = "distance_correlation_test"

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        replicates: int = 499,
        seed: int = 2025,
    ) -> None:
        super().__init__(alpha=alpha, alternative=Alternative.TWO_SIDED)
        if replicates < 99:
            raise ValidationError(
                "replicates must be at least 99",
                field="replicates",
            )
        self.replicates = replicates
        self.seed = seed

    def validate(self, data: object) -> None:
        require_paired_vectors(data, min_size=4)

    def execute(self, data: object) -> StatisticalTestResult:
        x, y, missing = require_paired_vectors(data, min_size=4)
        warnings: list[str] = []
        if missing:
            warnings.append(f"Omitted {missing} missing pairs.")
        coefficient = distance_correlation(x, y)
        if coefficient is None:
            statistic = 0.0
            p_value = 1.0
            warnings.append("Distance correlation undefined; treated as no dependence.")
        else:
            statistic = coefficient
            p_value = distance_correlation_permutation_p(
                x,
                y,
                coefficient,
                replicates=self.replicates,
                seed=self.seed,
            )
        if not math.isfinite(p_value):
            p_value = float("nan")
        warnings.append(
            "P-value from Monte Carlo permutation of y "
            "(fixed seed for reproducibility)."
        )
        return hypothesis_test_result(
            self.name,
            null_hypothesis="The variables are independent (distance correlation = 0).",
            alternative=self.alternative,
            alpha=self.alpha,
            p_value=p_value,
            statistic=statistic,
            sample_size=len(x),
            assumptions=(
                "Exchangeability of y labels under independence.",
                "Permutation reference, not a parametric distribution.",
            ),
            diagnostics={
                "distance_correlation": coefficient,
                "permutation_replicates": self.replicates,
                "seed": self.seed,
            },
            warnings=warnings,
            metadata={"association_kind": "general_dependence"},
        )