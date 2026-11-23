"""Chi-square distribution.

A chi-square law with ``df`` degrees of freedom is the gamma law with
shape ``df / 2`` and scale 2. The density, CDF, quantile, and draws are
that gamma law. The mean is ``df`` and the variance is ``2 df``.

Assumptions: ``df`` is finite and strictly positive. It does not have to
be an integer. This matches ``scipy.stats.chi2``.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from stat_engine.distributions.continuous._continuous import (
    RealSupport,
    require_positive,
)
from stat_engine.distributions.continuous.gamma import Gamma


@dataclass(frozen=True)
class ChiSquare:
    """Chi-square distribution with ``df`` degrees of freedom."""

    df: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "df", require_positive(self.df, field="df"))

    def parameters(self) -> dict[str, float]:
        """Return the degrees of freedom."""
        return {"df": self.df}

    def support(self) -> RealSupport:
        """Return ``[0, inf)``."""
        return self._gamma().support()

    def pdf(self, x: object) -> float:
        """Return the density at ``x``."""
        return self._gamma().pdf(x)

    def log_pdf(self, x: object) -> float:
        """Return the log density at ``x``."""
        return self._gamma().log_pdf(x)

    def cdf(self, x: object) -> float:
        """Return ``P(X <= x)``."""
        return self._gamma().cdf(x)

    def ppf(self, probability: object) -> float:
        """Return the quantile of ``probability``."""
        return self._gamma().ppf(probability)

    def mean(self) -> float:
        """Return ``E[X] = df``."""
        return self.df

    def variance(self) -> float:
        """Return ``Var(X) = 2 df``."""
        return 2.0 * self.df

    def sample(
        self,
        size: int = 1,
        *,
        generator: random.Random | None = None,
    ) -> tuple[float, ...]:
        """Draw ``size`` independent chi-square values."""
        return self._gamma().sample(size, generator=generator)

    def _gamma(self) -> Gamma:
        return Gamma(shape=self.df / 2.0, scale=2.0)
