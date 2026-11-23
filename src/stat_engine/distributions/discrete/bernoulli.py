"""Bernoulli distribution.

A Bernoulli random variable is the outcome of one trial with success
probability ``p``:

    P(X = 1) = p
    P(X = 0) = 1 - p

The support is ``{0, 1}``. The mean is ``p`` and the variance is
``p (1 - p)``.

Assumptions: ``p`` is a finite probability in ``[0, 1]``. The values
``p = 0`` and ``p = 1`` are included and put all mass on 0 and 1. A
Bernoulli law is the binomial law with one trial; that identity is tested
rather than used to implement this class.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from stat_engine.distributions.discrete._discrete import (
    IntegerSupport,
    floor_point,
    integer_point,
    log_probability,
    require_generator,
    require_sample_size,
)
from stat_engine.probability._probability import require_probability


@dataclass(frozen=True)
class Bernoulli:
    """Bernoulli distribution with success probability ``p``.

    ``pmf`` and ``log_pmf`` accept one point. A non-integer finite point
    has mass 0. ``sample`` returns a tuple of 0s and 1s.
    """

    p: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "p", require_probability(self.p, field="p"))

    def parameters(self) -> dict[str, float]:
        """Return the success probability."""
        return {"p": self.p}

    def support(self) -> IntegerSupport:
        """Return the inclusive support ``0`` through ``1``."""
        return IntegerSupport(0, 1)

    def pmf(self, x: object) -> float:
        """Return ``P(X = x)``."""
        point = integer_point(x)
        if point == 1:
            return self.p
        if point == 0:
            return 1.0 - self.p
        return 0.0

    def log_pmf(self, x: object) -> float:
        """Return ``log P(X = x)``, or ``-inf`` when the mass is 0."""
        point = integer_point(x)
        if point == 1:
            return log_probability(self.p)
        if point == 0:
            return log_probability(1.0 - self.p)
        return float("-inf")

    def cdf(self, x: object) -> float:
        """Return ``P(X <= x)``."""
        point = floor_point(x)
        if point < 0:
            return 0.0
        if point >= 1:
            return 1.0
        return 1.0 - self.p

    def mean(self) -> float:
        """Return ``E[X] = p``."""
        return self.p

    def variance(self) -> float:
        """Return ``Var(X) = p (1 - p)``."""
        return self.p * (1.0 - self.p)

    def sample(
        self,
        size: int = 1,
        *,
        generator: random.Random | None = None,
    ) -> tuple[int, ...]:
        """Draw ``size`` independent Bernoulli values.

        Pass a ``random.Random`` to reproduce the draw. Without one, each
        call uses a new generator.
        """
        count = require_sample_size(size)
        random_generator = require_generator(generator)
        return tuple(
            1 if random_generator.random() < self.p else 0 for _ in range(count)
        )
