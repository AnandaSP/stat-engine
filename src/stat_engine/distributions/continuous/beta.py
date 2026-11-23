"""Beta distribution.

On ``(0, 1)`` the density with shapes ``a`` and ``b`` is

    x^(a - 1) (1 - x)^(b - 1) / B(a, b)

The CDF is the regularized incomplete beta. The mean is ``a / (a + b)``
and the variance is ``a b / ((a + b)^2 (a + b + 1))``. The density is
infinite at 0 when ``a < 1`` and at 1 when ``b < 1``.

Assumptions: ``a`` and ``b`` are finite and strictly positive. This is the
standard beta law on the unit interval, matching ``scipy.stats.beta``
with location 0 and scale 1.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from stat_engine.distributions.continuous._continuous import (
    RealSupport,
    probability_argument,
    real_point,
    regularized_beta,
    require_positive,
    sample_from_quantile,
    unit_quantile,
)
from stat_engine.distributions.discrete._discrete import unit_interval


@dataclass(frozen=True)
class Beta:
    """Beta distribution with shapes ``a`` and ``b`` on ``(0, 1)``."""

    a: float
    b: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "a", require_positive(self.a, field="a"))
        object.__setattr__(self, "b", require_positive(self.b, field="b"))

    def parameters(self) -> dict[str, float]:
        """Return ``a`` and ``b``."""
        return {"a": self.a, "b": self.b}

    def support(self) -> RealSupport:
        """Return the closed unit interval."""
        return RealSupport(0.0, 1.0)

    def pdf(self, x: object) -> float:
        """Return the density at ``x``."""
        return _density(self.log_pdf(x))

    def log_pdf(self, x: object) -> float:
        """Return the log density at ``x``."""
        point = real_point(x)
        if point < 0.0 or point > 1.0 or math.isinf(point):
            return float("-inf")
        if point == 0.0:
            return _endpoint_log_density(self.a, self.b)
        if point == 1.0:
            return _endpoint_log_density(self.b, self.a)
        return (
            (self.a - 1.0) * math.log(point)
            + (self.b - 1.0) * math.log1p(-point)
            - _log_beta(self.a, self.b)
        )

    def cdf(self, x: object) -> float:
        """Return ``P(X <= x)``."""
        point = real_point(x)
        if point <= 0.0:
            return 0.0
        if point >= 1.0:
            return 1.0
        return unit_interval(regularized_beta(point, self.a, self.b))

    def ppf(self, probability: object) -> float:
        """Return the quantile of ``probability``."""
        level = probability_argument(probability)
        return unit_quantile(self.cdf, level)

    def mean(self) -> float:
        """Return ``a / (a + b)``."""
        return self.a / (self.a + self.b)

    def variance(self) -> float:
        """Return ``a b / ((a + b)^2 (a + b + 1))``."""
        total = self.a + self.b
        return self.a * self.b / (total * total * (total + 1.0))

    def sample(
        self,
        size: int = 1,
        *,
        generator: random.Random | None = None,
    ) -> tuple[float, ...]:
        """Draw ``size`` independent beta values."""
        return sample_from_quantile(self.ppf, size, generator)


def _log_beta(left: float, right: float) -> float:
    return math.lgamma(left) + math.lgamma(right) - math.lgamma(left + right)


def _endpoint_log_density(shape_at_end: float, other: float) -> float:
    if shape_at_end < 1.0:
        return float("inf")
    if shape_at_end > 1.0:
        return float("-inf")
    return -_log_beta(1.0, other)


def _density(log_density: float) -> float:
    if log_density == float("-inf"):
        return 0.0
    if log_density == float("inf"):
        return float("inf")
    return math.exp(log_density)
