"""Pareto distribution.

With shape ``alpha`` and minimum ``xm`` the density on ``[xm, inf)`` is

    alpha xm^alpha / x^(alpha + 1)

The CDF is ``1 - (xm / x)^alpha`` and the quantile is
``xm / (1 - p)^(1 / alpha)``. The mean ``alpha xm / (alpha - 1)`` exists
only for ``alpha > 1``. The variance

    xm^2 alpha / ((alpha - 1)^2 (alpha - 2))

exists only for ``alpha > 2``.

Assumptions: ``shape`` and ``scale`` are finite and strictly positive.
``scale`` is the minimum value ``xm``. This is ``scipy.stats.pareto`` with
shape ``b`` and the same scale.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from stat_engine.core.errors import StatEngineError
from stat_engine.distributions.continuous._continuous import (
    RealSupport,
    probability_argument,
    real_point,
    require_positive,
    sample_from_quantile,
)
from stat_engine.distributions.discrete._discrete import finite_moment


@dataclass(frozen=True)
class Pareto:
    """Pareto distribution with shape ``shape`` and minimum ``scale``."""

    shape: float
    scale: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", require_positive(self.shape, field="shape"))
        object.__setattr__(self, "scale", require_positive(self.scale, field="scale"))

    def parameters(self) -> dict[str, float]:
        """Return ``shape`` and ``scale``."""
        return {"shape": self.shape, "scale": self.scale}

    def support(self) -> RealSupport:
        """Return ``[scale, inf)``."""
        return RealSupport(self.scale, float("inf"), upper_closed=False)

    def pdf(self, x: object) -> float:
        """Return the density at ``x``."""
        return _density(self.log_pdf(x))

    def log_pdf(self, x: object) -> float:
        """Return the log density at ``x``."""
        point = real_point(x)
        if point < self.scale or math.isinf(point):
            return float("-inf")
        return (
            math.log(self.shape)
            + self.shape * math.log(self.scale)
            - (self.shape + 1.0) * math.log(point)
        )

    def cdf(self, x: object) -> float:
        """Return ``P(X <= x)``."""
        point = real_point(x)
        if point < self.scale:
            return 0.0
        if math.isinf(point):
            return 1.0
        return -math.expm1(self.shape * math.log(self.scale / point))

    def ppf(self, probability: object) -> float:
        """Return the quantile of ``probability``."""
        level = probability_argument(probability)
        if level == 1.0:
            return float("inf")
        return float(self.scale / (1.0 - level) ** (1.0 / self.shape))

    def mean(self) -> float:
        """Return ``shape * scale / (shape - 1)`` when ``shape > 1``."""
        if self.shape <= 1.0:
            raise StatEngineError("mean is undefined when shape is at most 1")
        moment = self.shape * self.scale / (self.shape - 1.0)
        return finite_moment(moment, name="mean")

    def variance(self) -> float:
        """Return the Pareto variance when ``shape > 2``."""
        if self.shape <= 2.0:
            raise StatEngineError("variance is undefined when shape is at most 2")
        gap = self.shape - 1.0
        moment = (
            self.scale
            * self.scale
            * self.shape
            / (gap * gap * (self.shape - 2.0))
        )
        return finite_moment(moment, name="variance")

    def sample(
        self,
        size: int = 1,
        *,
        generator: random.Random | None = None,
    ) -> tuple[float, ...]:
        """Draw ``size`` independent Pareto values."""
        return sample_from_quantile(self.ppf, size, generator)


def _density(log_density: float) -> float:
    if log_density == float("-inf"):
        return 0.0
    return math.exp(log_density)
