"""F distribution.

The F law with numerator degrees ``dfn`` and denominator degrees ``dfd``
has CDF

    P(X <= x) = I_u(dfn / 2, dfd / 2)

where ``u = dfn x / (dfn x + dfd)`` and ``I`` is the regularized incomplete
beta. The quantile converts a beta quantile ``b`` by

    (dfd / dfn) b / (1 - b)

The mean ``dfd / (dfd - 2)`` exists only for ``dfd > 2``. The variance

    2 dfd^2 (dfn + dfd - 2) / (dfn (dfd - 2)^2 (dfd - 4))

exists only for ``dfd > 4``. The density is infinite at 0 when ``dfn < 2``.

Assumptions: both degree counts are finite and strictly positive. They do
not have to be integers. This matches ``scipy.stats.f``.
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
from stat_engine.distributions.continuous.beta import Beta
from stat_engine.distributions.discrete._discrete import finite_moment


@dataclass(frozen=True)
class FDistribution:
    """F distribution with numerator ``dfn`` and denominator ``dfd``."""

    dfn: float
    dfd: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "dfn", require_positive(self.dfn, field="dfn"))
        object.__setattr__(self, "dfd", require_positive(self.dfd, field="dfd"))

    def parameters(self) -> dict[str, float]:
        """Return ``dfn`` and ``dfd``."""
        return {"dfn": self.dfn, "dfd": self.dfd}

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
            if self.dfn < 2.0:
                return float("inf")
            if self.dfn > 2.0:
                return float("-inf")
        half_numerator = 0.5 * self.dfn
        half_denominator = 0.5 * self.dfd
        log_beta = (
            math.lgamma(half_numerator)
            + math.lgamma(half_denominator)
            - math.lgamma(half_numerator + half_denominator)
        )
        power = 0.0 if point == 0.0 else (half_numerator - 1.0) * math.log(point)
        return (
            half_numerator * math.log(self.dfn / self.dfd)
            + power
            - log_beta
            - (half_numerator + half_denominator)
            * math.log1p(self.dfn * point / self.dfd)
        )

    def cdf(self, x: object) -> float:
        """Return ``P(X <= x)``."""
        point = real_point(x)
        if point <= 0.0:
            return 0.0
        if math.isinf(point):
            return 1.0
        argument = self.dfn * point / (self.dfn * point + self.dfd)
        return Beta(self.dfn / 2.0, self.dfd / 2.0).cdf(argument)

    def ppf(self, probability: object) -> float:
        """Return the quantile of ``probability``."""
        level = probability_argument(probability)
        if level == 0.0:
            return 0.0
        if level == 1.0:
            return float("inf")
        beta_quantile = Beta(self.dfn / 2.0, self.dfd / 2.0).ppf(level)
        if beta_quantile >= 1.0:
            return float("inf")
        return (self.dfd / self.dfn) * beta_quantile / (1.0 - beta_quantile)

    def mean(self) -> float:
        """Return ``dfd / (dfd - 2)`` when ``dfd > 2``."""
        if self.dfd <= 2.0:
            raise StatEngineError("mean is undefined when dfd is at most 2")
        return self.dfd / (self.dfd - 2.0)

    def variance(self) -> float:
        """Return the F variance when ``dfd > 4``."""
        if self.dfd <= 4.0:
            raise StatEngineError("variance is undefined when dfd is at most 4")
        numerator = 2.0 * self.dfd * self.dfd * (self.dfn + self.dfd - 2.0)
        gap = self.dfd - 2.0
        denominator = self.dfn * gap * gap * (self.dfd - 4.0)
        return finite_moment(numerator / denominator, name="variance")

    def sample(
        self,
        size: int = 1,
        *,
        generator: random.Random | None = None,
    ) -> tuple[float, ...]:
        """Draw ``size`` independent F values."""
        return sample_from_quantile(self.ppf, size, generator)


def _density(log_density: float) -> float:
    if log_density == float("-inf"):
        return 0.0
    if log_density == float("inf"):
        return float("inf")
    return math.exp(log_density)
