"""Logistic distribution.

With location ``mu`` and scale ``s`` the CDF is the logistic function of
``z = (x - mu) / s``:

    1 / (1 + exp(-z))

The density is ``exp(-z) / (s (1 + exp(-z))^2)``. The mean is ``mu`` and
the variance is ``s^2 pi^2 / 3``. The quantile is ``mu + s log(p / (1 - p))``.

Assumptions: ``loc`` is finite and ``scale`` is finite and strictly
positive. The support is the whole real line.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from stat_engine.distributions.continuous._continuous import (
    RealSupport,
    probability_argument,
    real_point,
    require_location,
    require_positive,
    sample_from_quantile,
)
from stat_engine.distributions.discrete._discrete import finite_moment


@dataclass(frozen=True)
class Logistic:
    """Logistic distribution with location ``loc`` and scale ``scale``.

    The default is the standard logistic law.
    """

    loc: float = 0.0
    scale: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "loc", require_location(self.loc, field="loc"))
        object.__setattr__(self, "scale", require_positive(self.scale, field="scale"))

    def parameters(self) -> dict[str, float]:
        """Return ``loc`` and ``scale``."""
        return {"loc": self.loc, "scale": self.scale}

    def support(self) -> RealSupport:
        """Return the whole real line."""
        return RealSupport(
            float("-inf"),
            float("inf"),
            lower_closed=False,
            upper_closed=False,
        )

    def pdf(self, x: object) -> float:
        """Return the density at ``x``."""
        return _density(self.log_pdf(x))

    def log_pdf(self, x: object) -> float:
        """Return the log density at ``x``."""
        point = real_point(x)
        if math.isinf(point):
            return float("-inf")
        z_score = (point - self.loc) / self.scale
        if z_score >= 0.0:
            soft = math.log1p(math.exp(-z_score))
            return -z_score - math.log(self.scale) - 2.0 * soft
        soft = math.log1p(math.exp(z_score))
        return z_score - math.log(self.scale) - 2.0 * soft

    def cdf(self, x: object) -> float:
        """Return ``P(X <= x)``."""
        point = real_point(x)
        if point == float("-inf"):
            return 0.0
        if point == float("inf"):
            return 1.0
        z_score = (point - self.loc) / self.scale
        if z_score >= 0.0:
            return 1.0 / (1.0 + math.exp(-z_score))
        exponential = math.exp(z_score)
        return exponential / (1.0 + exponential)

    def ppf(self, probability: object) -> float:
        """Return the quantile of ``probability``."""
        level = probability_argument(probability)
        if level == 0.0:
            return float("-inf")
        if level == 1.0:
            return float("inf")
        return self.loc + self.scale * math.log(level / (1.0 - level))

    def mean(self) -> float:
        """Return ``E[X] = loc``."""
        return self.loc

    def variance(self) -> float:
        """Return ``Var(X) = scale^2 pi^2 / 3``."""
        scale_squared = self.scale * self.scale
        return finite_moment(scale_squared * math.pi * math.pi / 3.0, name="variance")

    def sample(
        self,
        size: int = 1,
        *,
        generator: random.Random | None = None,
    ) -> tuple[float, ...]:
        """Draw ``size`` independent logistic values."""
        return sample_from_quantile(self.ppf, size, generator)


def _density(log_density: float) -> float:
    if log_density == float("-inf"):
        return 0.0
    return math.exp(log_density)
