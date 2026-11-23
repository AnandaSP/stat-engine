"""Exponential distribution.

With scale ``theta`` the density on ``[0, inf)`` is

    (1 / theta) exp(-x / theta)

The mean and the standard deviation are both ``theta``, so the variance
is ``theta^2``. The CDF is ``1 - exp(-x / theta)`` and the quantile is
``-theta log(1 - p)``.

This is the gamma law with shape 1 and the same scale, and it is the
Weibull law with shape 1. Those identities are tested. The formulas here
stay in closed form.

Assumptions: ``scale`` is finite and strictly positive. ``scale`` is the
mean, which is ``scipy.stats.expon``'s scale parameter, not a rate.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from stat_engine.distributions.continuous._continuous import (
    RealSupport,
    probability_argument,
    real_point,
    require_positive,
    sample_from_quantile,
)
from stat_engine.distributions.discrete._discrete import finite_moment


@dataclass(frozen=True)
class Exponential:
    """Exponential distribution with mean ``scale``.

    The default scale is 1.
    """

    scale: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "scale", require_positive(self.scale, field="scale"))

    def parameters(self) -> dict[str, float]:
        """Return the scale."""
        return {"scale": self.scale}

    def support(self) -> RealSupport:
        """Return ``[0, inf)``."""
        return RealSupport(0.0, float("inf"), upper_closed=False)

    def pdf(self, x: object) -> float:
        """Return the density at ``x``."""
        return _density(self.log_pdf(x))

    def log_pdf(self, x: object) -> float:
        """Return the log density at ``x``."""
        point = real_point(x)
        if point < 0.0 or math.isinf(point):
            return float("-inf")
        return -math.log(self.scale) - point / self.scale

    def cdf(self, x: object) -> float:
        """Return ``P(X <= x)``."""
        point = real_point(x)
        if point <= 0.0:
            return 0.0
        if math.isinf(point):
            return 1.0
        return -math.expm1(-point / self.scale)

    def ppf(self, probability: object) -> float:
        """Return the quantile of ``probability``."""
        level = probability_argument(probability)
        if level == 1.0:
            return float("inf")
        return -self.scale * math.log1p(-level)

    def mean(self) -> float:
        """Return ``E[X] = scale``."""
        return self.scale

    def variance(self) -> float:
        """Return ``Var(X) = scale^2``."""
        return finite_moment(self.scale * self.scale, name="variance")

    def sample(
        self,
        size: int = 1,
        *,
        generator: random.Random | None = None,
    ) -> tuple[float, ...]:
        """Draw ``size`` independent exponential values."""
        return sample_from_quantile(self.ppf, size, generator)


def _density(log_density: float) -> float:
    if log_density == float("-inf"):
        return 0.0
    return math.exp(log_density)
