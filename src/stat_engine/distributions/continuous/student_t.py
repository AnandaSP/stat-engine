"""Student's t distribution.

With ``df`` degrees of freedom, location ``loc``, and scale ``scale``, a
standard draw ``T`` has density proportional to

    (1 + t^2 / df)^(-(df + 1) / 2)

and the observed value is ``loc + scale T``. The CDF comes from the
regularized beta:

    P(T > t) = 0.5 I_(df / (df + t^2))(df / 2, 1 / 2)

for ``t > 0``, and the left tail is the complement by symmetry. The
quantile inverts that beta probability.

The mean equals ``loc`` only when ``df > 1``. The variance equals
``scale^2 df / (df - 2)`` only when ``df > 2``. Otherwise those methods
raise :class:`~stat_engine.core.StatEngineError`.

Assumptions: ``df`` and ``scale`` are finite and strictly positive, and
``loc`` is finite. This matches ``scipy.stats.t``.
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
    require_location,
    require_positive,
    sample_from_quantile,
)
from stat_engine.distributions.continuous.beta import Beta
from stat_engine.distributions.discrete._discrete import finite_moment


@dataclass(frozen=True)
class StudentT:
    """Student's t distribution with ``df`` degrees of freedom.

    ``loc`` and ``scale`` default to the standard t law.
    """

    df: float
    loc: float = 0.0
    scale: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "df", require_positive(self.df, field="df"))
        object.__setattr__(self, "loc", require_location(self.loc, field="loc"))
        object.__setattr__(self, "scale", require_positive(self.scale, field="scale"))

    def parameters(self) -> dict[str, float]:
        """Return ``df``, ``loc``, and ``scale``."""
        return {"df": self.df, "loc": self.loc, "scale": self.scale}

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
        half = 0.5 * self.df
        return (
            math.lgamma(half + 0.5)
            - math.lgamma(half)
            - 0.5 * math.log(self.df * math.pi)
            - (half + 0.5) * math.log1p(z_score * z_score / self.df)
            - math.log(self.scale)
        )

    def cdf(self, x: object) -> float:
        """Return ``P(X <= x)``."""
        point = real_point(x)
        if point == float("-inf"):
            return 0.0
        if point == float("inf"):
            return 1.0
        z_score = (point - self.loc) / self.scale
        if z_score == 0.0:
            return 0.5
        argument = self.df / (self.df + z_score * z_score)
        tail = 0.5 * Beta(self.df / 2.0, 0.5).cdf(argument)
        if z_score > 0.0:
            return 1.0 - tail
        return tail

    def sf(self, x: object) -> float:
        """Return ``P(X > x)`` directly to avoid ``1 - cdf`` cancellation."""
        point = real_point(x)
        if point == float("-inf"):
            return 1.0
        if point == float("inf"):
            return 0.0
        z_score = (point - self.loc) / self.scale
        if z_score == 0.0:
            return 0.5
        argument = self.df / (self.df + z_score * z_score)
        tail = 0.5 * Beta(self.df / 2.0, 0.5).cdf(argument)
        if z_score > 0.0:
            return tail
        return 1.0 - tail

    def ppf(self, probability: object) -> float:
        """Return the quantile of ``probability``."""
        level = probability_argument(probability)
        if level == 0.0:
            return float("-inf")
        if level == 1.0:
            return float("inf")
        if level == 0.5:
            return self.loc
        sign = 1.0
        upper = level
        if level < 0.5:
            sign = -1.0
            upper = 1.0 - level
        beta_level = 2.0 * (1.0 - upper)
        beta_quantile = Beta(self.df / 2.0, 0.5).ppf(beta_level)
        if beta_quantile <= 0.0:
            magnitude = float("inf")
        else:
            magnitude = math.sqrt(self.df * (1.0 - beta_quantile) / beta_quantile)
        return self.loc + sign * self.scale * magnitude

    def mean(self) -> float:
        """Return ``loc`` when ``df > 1``."""
        if self.df <= 1.0:
            raise StatEngineError("mean is undefined when df is at most 1")
        return self.loc

    def variance(self) -> float:
        """Return ``scale^2 df / (df - 2)`` when ``df > 2``."""
        if self.df <= 2.0:
            raise StatEngineError("variance is undefined when df is at most 2")
        moment = self.scale * self.scale * self.df / (self.df - 2.0)
        return finite_moment(moment, name="variance")

    def sample(
        self,
        size: int = 1,
        *,
        generator: random.Random | None = None,
    ) -> tuple[float, ...]:
        """Draw ``size`` independent t values."""
        return sample_from_quantile(self.ppf, size, generator)


def _density(log_density: float) -> float:
    if log_density == float("-inf"):
        return 0.0
    return math.exp(log_density)
