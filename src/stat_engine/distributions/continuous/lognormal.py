"""Lognormal distribution.

``X`` is lognormal with parameters ``mu`` and ``sigma`` when ``log(X)`` is
normal with mean ``mu`` and standard deviation ``sigma``. The density on
``(0, inf)`` is the normal density of ``log(x)`` divided by ``x``. The CDF
and quantile are the normal CDF and quantile applied to ``log(x)`` and
``exp`` respectively.

    E[X] = exp(mu + sigma^2 / 2)
    Var(X) = (exp(sigma^2) - 1) exp(2 mu + sigma^2)

Assumptions: ``mu`` is finite and ``sigma`` is finite and strictly
positive. ``scipy.stats.lognorm`` uses shape ``s = sigma`` and
``scale = exp(mu)``.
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
from stat_engine.distributions.continuous.normal import Normal
from stat_engine.distributions.discrete._discrete import finite_moment


@dataclass(frozen=True)
class Lognormal:
    """Lognormal distribution for ``log(X) ~ Normal(mu, sigma)``.

    The default is ``mu = 0`` and ``sigma = 1``.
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
        """Return ``(0, inf)``."""
        return RealSupport(
            0.0,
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
        if point <= 0.0 or math.isinf(point):
            return float("-inf")
        return self._normal().log_pdf(math.log(point)) - math.log(point)

    def cdf(self, x: object) -> float:
        """Return ``P(X <= x)``."""
        point = real_point(x)
        if point <= 0.0:
            return 0.0
        if math.isinf(point):
            return 1.0
        return self._normal().cdf(math.log(point))

    def ppf(self, probability: object) -> float:
        """Return the quantile of ``probability``."""
        level = probability_argument(probability)
        if level == 0.0:
            return 0.0
        if level == 1.0:
            return float("inf")
        return math.exp(self._normal().ppf(level))

    def mean(self) -> float:
        """Return ``exp(mu + sigma^2 / 2)``."""
        moment = math.exp(self.mu + 0.5 * self.sigma * self.sigma)
        return finite_moment(moment, name="mean")

    def variance(self) -> float:
        """Return ``(exp(sigma^2) - 1) exp(2 mu + sigma^2)``."""
        sigma_squared = self.sigma * self.sigma
        moment = math.expm1(sigma_squared) * math.exp(2.0 * self.mu + sigma_squared)
        return finite_moment(moment, name="variance")

    def sample(
        self,
        size: int = 1,
        *,
        generator: random.Random | None = None,
    ) -> tuple[float, ...]:
        """Draw ``size`` independent lognormal values."""
        return sample_from_quantile(self.ppf, size, generator)

    def _normal(self) -> Normal:
        return Normal(mu=self.mu, sigma=self.sigma)


def _density(log_density: float) -> float:
    if log_density == float("-inf"):
        return 0.0
    return math.exp(log_density)
