"""Arithmetic mean.

The arithmetic mean of real numbers x_1, ..., x_n is

    mean = (x_1 + ... + x_n) / n

Integer observations are summed exactly in Python integers, then divided
once. That single division is the only rounding step. Floating-point
observations are divided by their largest absolute value, summed with
Neumaier's compensated summation, and scaled back. Compensation keeps a
small term that would otherwise disappear beside a much larger one, and
scaling keeps a sum of huge finite values from overflowing.
"""

from __future__ import annotations

from collections.abc import Sequence

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.descriptive._numeric import (
    MissingValuePolicy,
    arithmetic_mean,
    numeric_result,
    parse_numeric_sample,
    require_missing_policy,
)

__all__ = ["Mean", "MissingValuePolicy"]


class Mean(Algorithm[Sequence[object], AnalysisResult]):
    """Arithmetic mean of a one-dimensional numeric sample.

    ``run`` accepts a sequence of real numbers. The mean is stored in
    ``metadata["mean"]``. ``metadata["sample_size"]`` counts observations
    that entered the average, after the missing-value policy is applied.
    """

    name = "mean"

    def __init__(
        self,
        *,
        missing: MissingValuePolicy = MissingValuePolicy.ERROR,
    ) -> None:
        self.missing = require_missing_policy(missing)

    def validate(self, data: Sequence[object]) -> None:
        """Raise ``ValidationError`` when ``data`` is not a usable sample."""
        parse_numeric_sample(data, missing=self.missing)

    def execute(self, data: Sequence[object]) -> AnalysisResult:
        """Return the arithmetic mean of a sample that has already been validated."""
        values, missing_count = parse_numeric_sample(data, missing=self.missing)
        return numeric_result(
            self.name,
            count=len(values),
            missing_count=missing_count,
            missing=self.missing,
            statistics={"mean": arithmetic_mean(values)},
        )
