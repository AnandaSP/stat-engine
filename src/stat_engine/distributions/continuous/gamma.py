"""Gamma distribution.

With shape ``k`` and scale ``theta`` the density on ``(0, inf)`` is

    x^(k - 1) exp(-x / theta) / (Gamma(k) theta^k)

The mean is ``k theta`` and the variance is ``k theta^2``. The CDF is the
lower regularized gamma of ``x / theta``. At zero the density is infinite
when ``k < 1``, equal to ``1 / theta`` when ``k = 1``, and 0 when ``k > 1``.

Assumptions: ``shape`` and ``scale`` are finite and strictly positive.
``scipy.stats.gamma`` calls the shape ``a`` and uses the same scale.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from stat_engine.distributions.continuous._continuous import (
    RealSupport,
    lower_regularized_gamma,
    positive_quantile,
    probability_argument,
    real_point,
    require_positive,
    sample_from_quantile,
)
from stat_engine.distributions.continuous.normal import standard_normal_ppf
from stat_engine.distributions.discrete._discrete import finite_moment, unit_interval


@dataclass(frozen=True)
class Gamma:
    """Gamma distribution with ``shape`` and ``scale``.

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
        return (
            -math.lgamma(self.shape)
            - self.shape * math.log(self.scale)
            + (self.shape - 1.0) * math.log(point)
            - point / self.scale
        )

    def cdf(self, x: object) -> float:
        """Return ``P(X <= x)``."""
        point = real_point(x)
        if point <= 0.0:
            return 0.0
        if math.isinf(point):
            return 1.0
        return unit_interval(
            lower_regularized_gamma(self.shape, point / self.scale)
        )

    def ppf(self, probability: object) -> float:
        """Return the quantile of ``probability``."""
        level = probability_argument(probability)
        return positive_quantile(
            self.cdf,
            level,
            guess=_gamma_guess(self.shape, self.scale, level),
        )

    def mean(self) -> float:
        """Return ``E[X] = shape * scale``."""
        return finite_moment(self.shape * self.scale, name="mean")

    def variance(self) -> float:
        """Return ``Var(X) = shape * scale^2``."""
        return finite_moment(self.shape * self.scale * self.scale, name="variance")

    def sample(
        self,
        size: int = 1,
        *,
        generator: random.Random | None = None,
    ) -> tuple[float, ...]:
        """Draw ``size`` independent gamma values."""
        return sample_from_quantile(self.ppf, size, generator)


def _gamma_guess(shape: float, scale: float, probability: float) -> float:
    if probability <= 0.0:
        return 0.0
    if probability >= 1.0:
        return float("inf")
    level = min(max(probability, 1e-12), 1.0 - 1e-12)
    z_score = standard_normal_ppf(level)
    if shape >= 1.0:
        correction = 1.0 - 1.0 / (9.0 * shape)
        correction += z_score * math.sqrt(1.0 / (9.0 * shape))
        if correction > 0.0:
            return scale * shape * correction**3
    return scale * max(shape, 1e-6) * -math.log1p(-level)


def _density(log_density: float) -> float:
    if log_density == float("-inf"):
        return 0.0
    if log_density == float("inf"):
        return float("inf")
    return math.exp(log_density)
