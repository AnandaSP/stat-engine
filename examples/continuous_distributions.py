"""A few continuous distributions on closed-form and special-function laws."""

import random

from stat_engine.distributions import (
    Beta,
    ChiSquare,
    Exponential,
    Normal,
    Pareto,
    StudentT,
    Uniform,
)

print("normal cdf", Normal().cdf(0))
print("uniform mean", Uniform(0, 6).mean())
print("exponential quantile", Exponential(2).ppf(0.5))
print("chi-square mean", ChiSquare(5).mean())
print("beta density", Beta(2, 5).pdf(0.3))
print("t variance", StudentT(5).variance())
print("pareto mean", Pareto(3, scale=2).mean())
print("one normal draw", Normal().sample(3, generator=random.Random(1)))
