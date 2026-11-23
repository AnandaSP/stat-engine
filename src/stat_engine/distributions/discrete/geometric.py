"""Geometric distribution.

This is the number of trials until the first success, the convention used
by ``scipy.stats.geom``:

    P(X = k) = (1 - p)^(k - 1) p,    k = 1, 2, 3, ...

The mean is ``1 / p`` and the variance is ``(1 - p) / p^2``. The CDF has
the closed form

    P(X <= k) = 1 - (1 - p)^k

for an integer ``k >= 1``, computed as ``-expm1(k log1p(-p))``.

Assumptions: ``p`` is a finite probability in ``(0, 1]``. ``p = 1`` puts
all mass on 1. ``p = 0`` is rejected because the trial would never end.
One less than a draw from this law is one draw from the negative binomial
law that counts failures before a single success.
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
    log_probability,
    require_generator,
    require_sample_size,
    require_success_probability,
    unit_interval,
)


@dataclass(frozen=True)
class Geometric:
    """Geometric distribution for the trial number of the first success.

    ``support`` starts at 1 and has no finite upper bound.
    """

    p: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "p", require_success_probability(self.p, field="p"))

    def parameters(self) -> dict[str, float]:
        """Return the success probability."""
        return {"p": self.p}

    def support(self) -> IntegerSupport:
        """Return the support ``1, 2, 3, ...``."""
        return IntegerSupport(1, None)

    def pmf(self, x: object) -> float:
        """Return ``P(X = x)``."""
        return exp_probability(self.log_pmf(x))

    def log_pmf(self, x: object) -> float:
        """Return ``log P(X = x)``, or ``-inf`` below 1."""
        point = integer_point(x)
        if point is None:
            return float("-inf")
        return geometric_log_pmf(self.p, point)

    def cdf(self, x: object) -> float:
        """Return ``P(X <= x) = 1 - (1 - p)^k`` for ``k = floor(x)``."""
        point = floor_point(x)
        if point < 1:
            return 0.0
        if self.p == 1.0:
            return 1.0
        log_survival = point * math.log1p(-self.p)
        return unit_interval(-math.expm1(log_survival))

    def mean(self) -> float:
        """Return ``E[X] = 1 / p``."""
        return finite_moment(1.0 / self.p, name="mean")

    def variance(self) -> float:
        """Return ``Var(X) = (1 - p) / p^2``."""
        return finite_moment((1.0 - self.p) / (self.p * self.p), name="variance")

    def sample(
        self,
        size: int = 1,
        *,
        generator: random.Random | None = None,
    ) -> tuple[int, ...]:
        """Draw ``size`` independent geometric values."""
        count = require_sample_size(size)
        random_generator = require_generator(generator)
        return tuple(
            sample_geometric_trials(self.p, random_generator) for _ in range(count)
        )


def geometric_log_pmf(p: float, point: int) -> float:
    """Return ``log P(X = point)`` for a geometric trial count."""
    if point < 1:
        return float("-inf")
    if p == 1.0:
        return 0.0 if point == 1 else float("-inf")
    return (point - 1) * math.log1p(-p) + log_probability(p)


def sample_geometric_trials(p: float, generator: random.Random) -> int:
    """Draw the trial number of the first success.

    For ``U`` uniform on ``(0, 1)``, the draw is
    ``floor(log(U) / log(1 - p)) + 1``. The negative binomial sampler adds
    independent copies of one less than this draw.
    """
    if p == 1.0:
        return 1
    uniform = generator.random()
    if uniform == 0.0:
        uniform = math.nextafter(0.0, 1.0)
    point = math.floor(math.log(uniform) / math.log1p(-p)) + 1
    if point < 1:
        return 1
    return int(point)
