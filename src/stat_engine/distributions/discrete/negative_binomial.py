"""Negative binomial distribution.

This is the number of failures before ``n`` successes, the convention used
by ``scipy.stats.nbinom``:

    P(X = k) = C(k + n - 1, k) p^n (1 - p)^k

for ``k = 0, 1, 2, ...``. The mean is ``n (1 - p) / p`` and the variance is
``n (1 - p) / p^2``.

The log mass uses ``lgamma(k + n) - lgamma(k + 1) - lgamma(n)``. Sampling
draws ``n`` independent geometric trial counts and subtracts one from each,
which is the failure count before each success.

Assumptions: ``n`` is an integer at least 1, and ``p`` is a finite
probability in ``(0, 1]``. ``p = 1`` puts all mass on 0. ``p = 0`` is
rejected. ``n`` here is a success count, not the binomial trial count.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from stat_engine.distributions.discrete._discrete import (
    IntegerSupport,
    exp_probability,
    finite_moment,
    floor_point,
    integer_point,
    require_count,
    require_generator,
    require_sample_size,
    require_success_probability,
    running_log_mass,
    unit_interval,
)
from stat_engine.distributions.discrete.geometric import sample_geometric_trials


@dataclass(frozen=True)
class NegativeBinomial:
    """Negative binomial count of failures before ``n`` successes.

    ``support`` starts at 0 and has no finite upper bound.
    """

    n: int
    p: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "n", require_count(self.n, field="n", minimum=1))
        object.__setattr__(self, "p", require_success_probability(self.p, field="p"))

    def parameters(self) -> dict[str, int | float]:
        """Return the success count ``n`` and the success probability ``p``."""
        return {"n": self.n, "p": self.p}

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
        return negative_binomial_log_pmf(self.n, self.p, point)

    def cdf(self, x: object) -> float:
        """Return ``P(X <= x)``."""
        point = floor_point(x)
        if point < 0:
            return 0.0
        if self.p == 1.0:
            return 1.0
        if _beyond_upper_tail(self.n, self.p, point):
            return 1.0
        log_total = running_log_mass(
            negative_binomial_log_pmf(self.n, self.p, 0),
            point,
            lambda index: _log_ratio(self.n, self.p, index),
            first_index=1,
        )
        return unit_interval(exp_probability(log_total))

    def mean(self) -> float:
        """Return ``E[X] = n (1 - p) / p``."""
        return finite_moment(self.n * (1.0 - self.p) / self.p, name="mean")

    def variance(self) -> float:
        """Return ``Var(X) = n (1 - p) / p^2``."""
        scale = self.p * self.p
        return finite_moment(self.n * (1.0 - self.p) / scale, name="variance")

    def sample(
        self,
        size: int = 1,
        *,
        generator: random.Random | None = None,
    ) -> tuple[int, ...]:
        """Draw ``size`` independent negative binomial values."""
        count = require_sample_size(size)
        random_generator = require_generator(generator)
        return tuple(
            _sample_failures(self.n, self.p, random_generator) for _ in range(count)
        )


def negative_binomial_log_pmf(n: int, p: float, point: int) -> float:
    """Return ``log P(X = point)`` for a negative binomial failure count."""
    if point < 0:
        return float("-inf")
    if p == 1.0:
        return 0.0 if point == 0 else float("-inf")
    return (
        math.lgamma(point + n)
        - math.lgamma(point + 1)
        - math.lgamma(n)
        + n * math.log(p)
        + point * math.log1p(-p)
    )


def _log_ratio(n: int, p: float, point: int) -> float:
    """Return ``log P(X = point) - log P(X = point - 1)``."""
    return math.log(point + n - 1) - math.log(point) + math.log1p(-p)


def _sample_failures(n: int, p: float, generator: random.Random) -> int:
    failures = 0
    for _ in range(n):
        failures += sample_geometric_trials(p, generator) - 1
    return failures


def _beyond_upper_tail(n: int, p: float, point: int) -> bool:
    mean = n * (1.0 - p) / p
    deviation = math.sqrt(n * (1.0 - p) / (p * p))
    return point > mean + 40.0 * deviation + 80.0
