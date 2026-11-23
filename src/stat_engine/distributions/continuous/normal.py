"""Normal distribution.

A normal random variable with mean ``mu`` and standard deviation ``sigma``
has density

    (1 / (sigma sqrt(2 pi))) exp(-((x - mu) / sigma)^2 / 2)

on the whole real line. The variance is ``sigma^2``.

The CDF is ``0.5 (1 + erf(z / sqrt(2)))`` with ``z = (x - mu) / sigma``.
The quantile uses Acklam's rational approximation. A draw applies that
quantile to a uniform random number.

Assumptions: ``mu`` is finite and ``sigma`` is finite and strictly positive.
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

_ACKLAM_CENTER = (
    -3.969683028665376e01,
    2.209460984245205e02,
    -2.759285104469687e02,
    1.383577518672690e02,
    -3.066479806614716e01,
    2.506628277459239e00,
)
_ACKLAM_CENTER_DENOMINATOR = (
    -5.447609879822406e01,
    1.615858368580409e02,
    -1.556989798598866e02,
    6.680131188771972e01,
    -1.328068155288572e01,
)
_ACKLAM_TAIL = (
    -7.784894002430293e-03,
    -3.223964580411365e-01,
    -2.400758277161838e00,
    -2.549732539343734e00,
    4.374664141464968e00,
    2.938163982698783e00,
)
_ACKLAM_TAIL_DENOMINATOR = (
    7.784695709041462e-03,
    3.224671290700398e-01,
    2.445134137142996e00,
    3.754408661907416e00,
)
_TAIL_SPLIT = 0.02425


@dataclass(frozen=True)
class Normal:
    """Normal distribution with mean ``mu`` and standard deviation ``sigma``.

    The default is the standard normal law.
    """

    mu: float = 0.0
    sigma: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "mu", require_location(self.mu, field="mu"))
        object.__setattr__(self, "sigma", require_positive(self.sigma, field="sigma"))

    def parameters(self) -> dict[str, float]:
        """Return ``mu`` and ``sigma``."""
        return {"mu": self.mu, "sigma": self.sigma}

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
        z_score = (point - self.mu) / self.sigma
        return (
            -0.5 * math.log(2.0 * math.pi)
            - math.log(self.sigma)
            - 0.5 * z_score * z_score
        )

    def cdf(self, x: object) -> float:
        """Return ``P(X <= x)``."""
        point = real_point(x)
        if point == float("-inf"):
            return 0.0
        if point == float("inf"):
            return 1.0
        return standard_normal_cdf((point - self.mu) / self.sigma)

    def ppf(self, probability: object) -> float:
        """Return the quantile of ``probability``."""
        level = probability_argument(probability)
        if level == 0.0:
            return float("-inf")
        if level == 1.0:
            return float("inf")
        return self.mu + self.sigma * standard_normal_ppf(level)

    def mean(self) -> float:
        """Return ``E[X] = mu``."""
        return self.mu

    def variance(self) -> float:
        """Return ``Var(X) = sigma^2``."""
        return self.sigma * self.sigma

    def sample(
        self,
        size: int = 1,
        *,
        generator: random.Random | None = None,
    ) -> tuple[float, ...]:
        """Draw ``size`` independent normal values."""
        return sample_from_quantile(self.ppf, size, generator)


def standard_normal_cdf(z_score: float) -> float:
    """Return the standard normal CDF."""
    return 0.5 * (1.0 + math.erf(z_score / math.sqrt(2.0)))


def standard_normal_ppf(probability: float) -> float:
    """Return the standard normal quantile for ``probability`` in ``(0, 1)``."""
    if probability < _TAIL_SPLIT:
        order = math.sqrt(-2.0 * math.log(probability))
        return _tail_ratio(order)
    if probability > 1.0 - _TAIL_SPLIT:
        order = math.sqrt(-2.0 * math.log(1.0 - probability))
        return -_tail_ratio(order)
    center = probability - 0.5
    radius = center * center
    numerator = _polynomial(_ACKLAM_CENTER, radius) * center
    denominator = _polynomial(_ACKLAM_CENTER_DENOMINATOR, radius) * radius + 1.0
    return numerator / denominator


def _tail_ratio(order: float) -> float:
    numerator = _polynomial(_ACKLAM_TAIL, order)
    denominator = _polynomial(_ACKLAM_TAIL_DENOMINATOR, order) * order + 1.0
    return numerator / denominator


def _polynomial(coefficients: tuple[float, ...], value: float) -> float:
    total = 0.0
    for coefficient in coefficients:
        total = total * value + coefficient
    return total


def _density(log_density: float) -> float:
    if log_density == float("-inf"):
        return 0.0
    if log_density == float("inf"):
        return float("inf")
    return math.exp(log_density)
