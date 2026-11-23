"""Poisson distribution.

A Poisson count with mean ``mu`` has

    P(X = k) = exp(-mu) mu^k / k!

for ``k = 0, 1, 2, ...``. The mean and the variance are both ``mu``.

The log mass is ``-mu + k log(mu) - lgamma(k + 1)``. That form stays
finite for large ``k`` where the factorial and the power would overflow.
The CDF adds masses with ``logaddexp`` from 0 through ``floor(x)``. Far
below or far above the mean, where the missing tail is smaller than about
``exp(-80)`` on a normal scale, the CDF returns 0 or 1.

Assumptions: ``mu`` is finite and at least 0. ``mu = 0`` puts all mass on
0. Sampling uses the same CDF inversion as the binomial distribution.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from stat_engine.distributions.discrete._discrete import (
    IntegerSupport,
    exp_probability,
    floor_point,
    integer_point,
    require_generator,
    require_rate,
    require_sample_size,
    running_log_mass,
    sample_by_inversion,
    unit_interval,
)


@dataclass(frozen=True)
class Poisson:
    """Poisson distribution with mean ``mu``.

    ``support`` starts at 0 and has no finite upper bound.
    """

    mu: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "mu", require_rate(self.mu, field="mu"))

    def parameters(self) -> dict[str, float]:
        """Return the mean ``mu``."""
        return {"mu": self.mu}

    def support(self) -> IntegerSupport:
        """Return the support ``0, 1, 2, ...``."""
        return IntegerSupport(0, None)

    def pmf(self, x: object) -> float:
        """Return ``P(X = x)``."""
        return exp_probability(self.log_pmf(x))

    def log_pmf(self, x: object) -> float:
        """Return ``log P(X = x)``, or ``-inf`` for a negative point."""
        point = integer_point(x)
        if point is None:
            return float("-inf")
        return poisson_log_pmf(self.mu, point)

    def cdf(self, x: object) -> float:
        """Return ``P(X <= x)``."""
        point = floor_point(x)
        if point < 0:
            return 0.0
        if self.mu == 0.0:
            return 1.0
        if _beyond_upper_tail(self.mu, point):
            return 1.0
        if _beyond_lower_tail(self.mu, point):
            return 0.0
        log_total = running_log_mass(
            poisson_log_pmf(self.mu, 0),
            point,
            lambda index: math.log(self.mu) - math.log(index),
            first_index=1,
        )
        return unit_interval(exp_probability(log_total))

    def mean(self) -> float:
        """Return ``E[X] = mu``."""
        return self.mu

    def variance(self) -> float:
        """Return ``Var(X) = mu``."""
        return self.mu

    def sample(
        self,
        size: int = 1,
        *,
        generator: random.Random | None = None,
    ) -> tuple[int, ...]:
        """Draw ``size`` independent Poisson values."""
        count = require_sample_size(size)
        random_generator = require_generator(generator)
        return tuple(sample_poisson(self.mu, random_generator) for _ in range(count))


def poisson_log_pmf(mu: float, point: int) -> float:
    """Return ``log P(X = point)`` for a Poisson ``mu`` law."""
    if point < 0:
        return float("-inf")
    if mu == 0.0:
        return 0.0 if point == 0 else float("-inf")
    return -mu + point * math.log(mu) - math.lgamma(point + 1)


def sample_poisson(mu: float, generator: random.Random) -> int:
    """Draw one Poisson value by inverting the CDF."""
    if mu == 0.0:
        return 0
    return sample_by_inversion(
        log_mass_at_zero=-mu,
        log_ratio=lambda point: math.log(mu) - math.log(point),
        generator=generator,
        upper=None,
    )


def _beyond_upper_tail(mu: float, point: int) -> bool:
    return point > mu + 40.0 * math.sqrt(mu) + 80.0


def _beyond_lower_tail(mu: float, point: int) -> bool:
    return point < mu - 40.0 * math.sqrt(mu) - 80.0
