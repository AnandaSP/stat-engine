"""Uniform distribution.

On the interval from ``low`` to ``high`` the density is constant:

    1 / (high - low)

The CDF rises linearly from 0 to 1 on that interval. The mean is the
midpoint and the variance is ``(high - low)^2 / 12``.

Assumptions: ``low`` and ``high`` are finite and ``high`` is strictly
greater than ``low``. Both endpoints belong to the support. This is the
same law as ``scipy.stats.uniform(loc=low, scale=high - low)``.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from stat_engine.core.errors import ValidationError
from stat_engine.distributions.continuous._continuous import (
    RealSupport,
    probability_argument,
    real_point,
    require_location,
    sample_from_quantile,
)


@dataclass(frozen=True)
class Uniform:
    """Uniform distribution on the closed interval ``[low, high]``."""

    low: float
    high: float

    def __post_init__(self) -> None:
        low = require_location(self.low, field="low")
        high = require_location(self.high, field="high")
        if high <= low:
            raise ValidationError("high must be greater than low", field="high")
        object.__setattr__(self, "low", low)
        object.__setattr__(self, "high", high)

    def parameters(self) -> dict[str, float]:
        """Return the endpoints."""
        return {"low": self.low, "high": self.high}

    def support(self) -> RealSupport:
        """Return the closed interval from ``low`` to ``high``."""
        return RealSupport(self.low, self.high)

    def pdf(self, x: object) -> float:
        """Return the density at ``x``."""
        point = real_point(x)
        if point < self.low or point > self.high:
            return 0.0
        return 1.0 / (self.high - self.low)

    def log_pdf(self, x: object) -> float:
        """Return the log density at ``x``."""
        point = real_point(x)
        if point < self.low or point > self.high:
            return float("-inf")
        return -math.log(self.high - self.low)

    def cdf(self, x: object) -> float:
        """Return ``P(X <= x)``."""
        point = real_point(x)
        if point < self.low:
            return 0.0
        if point >= self.high:
            return 1.0
        return (point - self.low) / (self.high - self.low)

    def ppf(self, probability: object) -> float:
        """Return the quantile of ``probability``."""
        level = probability_argument(probability)
        return self.low + level * (self.high - self.low)

    def mean(self) -> float:
        """Return the midpoint of the interval."""
        return 0.5 * (self.low + self.high)

    def variance(self) -> float:
        """Return ``(high - low)^2 / 12``."""
        width = self.high - self.low
        return width * width / 12.0

    def sample(
        self,
        size: int = 1,
        *,
        generator: random.Random | None = None,
    ) -> tuple[float, ...]:
        """Draw ``size`` independent uniform values."""
        return sample_from_quantile(self.ppf, size, generator)
