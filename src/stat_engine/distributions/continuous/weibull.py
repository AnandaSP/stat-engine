"""Weibull distribution.

With shape ``c`` and scale ``theta`` the CDF on ``[0, inf)`` is

    1 - exp(-(x / theta)^c)

The density is ``(c / theta) (x / theta)^(c - 1)`` times the survival
factor. The quantile is ``theta (-log(1 - p))^(1 / c)``. The mean is
``theta Gamma(1 + 1 / c)`` and the variance is

    theta^2 (Gamma(1 + 2 / c) - Gamma(1 + 1 / c)^2)

Shape 1 is the exponential distribution with the same scale. At zero the
density is infinite when ``c < 1``.

Assumptions: ``shape`` and ``scale`` are finite and strictly positive.
This is ``scipy.stats.weibull_min`` with shape ``c`` and the same scale,
and with location 0.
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
class Weibull:
    """Weibull distribution with ``shape`` and ``scale``.

    The default scale is 1.
    """

    shape: float
    scale: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", require_positive(self.shape, field="shape"))
        object.__setattr__(self, "scale", require_positive(self.scale, field="scale"))

    def parameters(self) -> dict[str, float]:
        """Return ``shape`` and ``scale``."""
        return {"shape": self.shape, "scale": self.scale}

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
        if point == 0.0:
            if self.shape < 1.0:
                return float("inf")
            if self.shape > 1.0:
                return float("-inf")
            return -math.log(self.scale)
        ratio = point / self.scale
        power = float(ratio**self.shape)
        return (
            math.log(self.shape)
            - math.log(self.scale)
            + (self.shape - 1.0) * math.log(ratio)
            - power
        )

    def cdf(self, x: object) -> float:
        """Return ``P(X <= x)``."""
        point = real_point(x)
        if point <= 0.0:
            return 0.0
        if math.isinf(point):
            return 1.0
        power = float((point / self.scale) ** self.shape)
        return -math.expm1(-power)

    def ppf(self, probability: object) -> float:
        """Return the quantile of ``probability``."""
        level = probability_argument(probability)
        if level == 1.0:
            return float("inf")
        return float(self.scale * (-math.log1p(-level)) ** (1.0 / self.shape))

    def mean(self) -> float:
        """Return ``scale * Gamma(1 + 1 / shape)``."""
        moment = self.scale * float(math.gamma(1.0 + 1.0 / self.shape))
        return finite_moment(moment, name="mean")

    def variance(self) -> float:
        """Return the Weibull variance from the first two gamma moments."""
        first = float(math.gamma(1.0 + 1.0 / self.shape))
        second = float(math.gamma(1.0 + 2.0 / self.shape))
        moment = self.scale * self.scale * (second - first * first)
        return finite_moment(moment, name="variance")

    def sample(
        self,
        size: int = 1,
        *,
        generator: random.Random | None = None,
    ) -> tuple[float, ...]:
        """Draw ``size`` independent Weibull values."""
        return sample_from_quantile(self.ppf, size, generator)


def _density(log_density: float) -> float:
    if log_density == float("-inf"):
        return 0.0
    if log_density == float("inf"):
        return float("inf")
    return math.exp(log_density)
