"""Discrete probability distributions."""

from stat_engine.distributions.discrete.bernoulli import Bernoulli
from stat_engine.distributions.discrete.binomial import Binomial
from stat_engine.distributions.discrete.geometric import Geometric
from stat_engine.distributions.discrete.multinomial import (
    CompositionSupport,
    Multinomial,
)
from stat_engine.distributions.discrete.negative_binomial import NegativeBinomial
from stat_engine.distributions.discrete.poisson import Poisson

__all__ = [
    "Bernoulli",
    "Binomial",
    "CompositionSupport",
    "Geometric",
    "Multinomial",
    "NegativeBinomial",
    "Poisson",
]
