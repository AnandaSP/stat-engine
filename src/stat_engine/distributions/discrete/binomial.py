"""Binomial distribution.

The number of successes in ``n`` independent Bernoulli trials is

    P(X = k) = C(n, k) p^k (1 - p)^(n - k)

for ``k = 0, ..., n``. The mean is ``n p`` and the variance is
``n p (1 - p)``.

For ``n`` up to 60 the mass and the CDF use the exact binomial
coefficient. Larger ``n`` uses ``lgamma`` and ``log1p`` and sums the
shorter side of the CDF in log space, so the coefficient is never built
as an integer.

Assumptions: ``n`` is an integer at least 0, and ``p`` is a finite
probability in ``[0, 1]``. ``n = 0``, ``p = 0``, and ``p = 1`` are
degenerate and included. Sampling walks the CDF from 0, which is the same
inversion used for the Poisson distribution.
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
    running_log_mass,
    sample_by_inversion,
    unit_interval,
)
from stat_engine.probability._probability import require_probability


@dataclass(frozen=True)
class Binomial:
    """Binomial distribution for ``n`` trials and success probability ``p``.

    ``support`` is the inclusive range ``0`` through ``n``.
    """

    n: int
    p: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "n", require_count(self.n, field="n", minimum=0))
        object.__setattr__(self, "p", require_probability(self.p, field="p"))

    def parameters(self) -> dict[str, int | float]:
        """Return ``n`` and ``p``."""
        return {"n": self.n, "p": self.p}

    def support(self) -> IntegerSupport:
        """Return the inclusive support ``0`` through ``n``."""
        return IntegerSupport(0, self.n)

    def pmf(self, x: object) -> float:
        """Return ``P(X = x)``."""
        point = integer_point(x)
        if point is None:
            return 0.0
        return binomial_pmf(self.n, self.p, point)

    def log_pmf(self, x: object) -> float:
        """Return ``log P(X = x)``, or ``-inf`` outside ``0, ..., n``."""
        point = integer_point(x)
        if point is None:
            return float("-inf")
        return binomial_log_pmf(self.n, self.p, point)

    def cdf(self, x: object) -> float:
        """Return ``P(X <= x)``."""
        point = floor_point(x)
        if point < 0:
            return 0.0
        if point >= self.n:
            return 1.0
        if self.p == 0.0:
            return 1.0
        if self.p == 1.0:
            return 0.0
        left_count = point + 1
        right_count = self.n - point
        if self.n <= 60:
            if left_count <= right_count:
                total = math.fsum(
                    binomial_pmf(self.n, self.p, index) for index in range(point + 1)
                )
                return unit_interval(total)
            right = math.fsum(
                binomial_pmf(self.n, self.p, index)
                for index in range(point + 1, self.n + 1)
            )
            return unit_interval(1.0 - right)
        if left_count <= right_count:
            return _mass(self.n, self.p, 0, point)
        right = _mass(self.n, self.p, point + 1, self.n)
        return unit_interval(1.0 - right)

    def mean(self) -> float:
        """Return ``E[X] = n p``."""
        return finite_moment(self.n * self.p, name="mean")

    def variance(self) -> float:
        """Return ``Var(X) = n p (1 - p)``."""
        return finite_moment(self.n * self.p * (1.0 - self.p), name="variance")

    def sample(
        self,
        size: int = 1,
        *,
        generator: random.Random | None = None,
    ) -> tuple[int, ...]:
        """Draw ``size`` independent binomial values."""
        count = require_sample_size(size)
        random_generator = require_generator(generator)
        return tuple(
            sample_binomial(self.n, self.p, random_generator) for _ in range(count)
        )


def binomial_pmf(n: int, p: float, point: int) -> float:
    """Return ``P(X = point)`` for a binomial ``(n, p)`` law.

    Modest ``n`` uses the binomial coefficient directly. Larger ``n``
    exponentiates :func:`binomial_log_pmf`, which does not build that
    coefficient as an integer.
    """
    if point < 0 or point > n:
        return 0.0
    if n <= 60:
        probability = math.comb(n, point) * (p**point) * ((1.0 - p) ** (n - point))
        if isinstance(probability, int) or math.isfinite(probability):
            return float(probability)
    return exp_probability(binomial_log_pmf(n, p, point))


def binomial_log_pmf(n: int, p: float, point: int) -> float:
    """Return ``log P(X = point)`` for a binomial ``(n, p)`` law."""
    if point < 0 or point > n:
        return float("-inf")
    if p == 0.0:
        return 0.0 if point == 0 else float("-inf")
    if p == 1.0:
        return 0.0 if point == n else float("-inf")
    return (
        math.lgamma(n + 1)
        - math.lgamma(point + 1)
        - math.lgamma(n - point + 1)
        + point * math.log(p)
        + (n - point) * math.log1p(-p)
    )


def sample_binomial(n: int, p: float, generator: random.Random) -> int:
    """Draw one binomial value by inverting the CDF."""
    if n == 0 or p == 0.0:
        return 0
    if p == 1.0:
        return n

    def log_ratio(point: int) -> float:
        return (
            math.log(n - point + 1)
            - math.log(point)
            + math.log(p)
            - math.log1p(-p)
        )

    return sample_by_inversion(
        log_mass_at_zero=binomial_log_pmf(n, p, 0),
        log_ratio=log_ratio,
        generator=generator,
        upper=n,
    )


def _mass(n: int, p: float, start: int, stop: int) -> float:
    """Return ``P(start <= X <= stop)`` for a binomial law."""
    if start > stop:
        return 0.0
    log_total = running_log_mass(
        binomial_log_pmf(n, p, start),
        stop - start,
        lambda point: (
            math.log(n - point + 1) - math.log(point) + math.log(p) - math.log1p(-p)
        ),
        first_index=start + 1,
    )
    return unit_interval(exp_probability(log_total))
