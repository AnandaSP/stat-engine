"""A few discrete distributions and one multinomial draw."""

import random

from stat_engine.distributions import (
    Bernoulli,
    Binomial,
    Geometric,
    Multinomial,
    NegativeBinomial,
    Poisson,
)

fair_coin = Bernoulli(0.5)
print("bernoulli pmf", fair_coin.pmf(1), "variance", fair_coin.variance())

trials = Binomial(n=10, p=0.3)
print("binomial mean", trials.mean(), "cdf at 2", trials.cdf(2))

arrivals = Poisson(2.5)
print("poisson pmf at 2", arrivals.pmf(2), "variance", arrivals.variance())

waiting = Geometric(0.25)
print("geometric mean", waiting.mean(), "support", waiting.support())

failures = NegativeBinomial(n=1, p=0.25)
print("negative binomial mean", failures.mean())

counts = Multinomial(n=5, probabilities=(0.2, 0.3, 0.5))
print("multinomial mean", counts.mean())
print("one draw", counts.sample(1, generator=random.Random(7)))
