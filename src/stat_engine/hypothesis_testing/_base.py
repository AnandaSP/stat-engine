"""Base class for hypothesis tests."""

from __future__ import annotations

from stat_engine.core.algorithm import StatisticalAlgorithm
from stat_engine.hypothesis_testing._hypothesis import (
    Alternative,
    require_alternative,
    require_significance_level,
)


class HypothesisTest(StatisticalAlgorithm[object]):
    """Hypothesis test with explicit ``alpha`` and ``alternative``."""

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        alternative: Alternative = Alternative.TWO_SIDED,
    ) -> None:
        self.alpha = require_significance_level(alpha)
        self.alternative = require_alternative(alternative)