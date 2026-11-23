"""Discrete distributions against closed forms and scipy.stats."""

import math
import random
import warnings
from collections.abc import Callable
from typing import Any, cast

import pytest
from scipy import stats

from stat_engine.core import StatEngineError, ValidationError
from stat_engine.distributions import (
    Bernoulli,
    Binomial,
    Geometric,
    Multinomial,
    NegativeBinomial,
    Poisson,
)
from stat_engine.probability import DiscreteDistribution, Expectation, Variance

_Univariate = Bernoulli | Binomial | Poisson | Geometric | NegativeBinomial
_POINTS = (-1, 0, 0.4, 1, 1.5, 2, 3, 5, 8, 12)


def test_univariate_families_match_scipy() -> None:
    cases = (
        (Bernoulli(0.3), stats.bernoulli(0.3)),
        (Bernoulli(0), stats.bernoulli(0)),
        (Bernoulli(1), stats.bernoulli(1)),
        (Binomial(n=0, p=0.2), stats.binom(0, 0.2)),
        (Binomial(n=8, p=0.0), stats.binom(8, 0.0)),
        (Binomial(n=8, p=1.0), stats.binom(8, 1.0)),
        (Binomial(n=20, p=0.37), stats.binom(20, 0.37)),
        (Poisson(0), stats.poisson(0)),
        (Poisson(0.7), stats.poisson(0.7)),
        (Poisson(4.5), stats.poisson(4.5)),
        (Geometric(1), stats.geom(1)),
        (Geometric(0.2), stats.geom(0.2)),
        (NegativeBinomial(n=1, p=1), stats.nbinom(1, 1)),
        (NegativeBinomial(n=5, p=0.4), stats.nbinom(5, 0.4)),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for distribution, reference in cases:
            _assert_moments(distribution, reference)
            for point in _POINTS:
                _assert_close(distribution.pmf(point), float(reference.pmf(point)))
                _assert_close(
                    distribution.log_pmf(point),
                    float(reference.logpmf(point)),
                )
                _assert_close(distribution.cdf(point), float(reference.cdf(point)))


def test_large_log_masses_match_scipy() -> None:
    binomial = Binomial(n=1000, p=0.5)
    poisson = Poisson(80)
    negative = NegativeBinomial(n=20, p=0.15)

    _assert_close(binomial.log_pmf(500), float(stats.binom(1000, 0.5).logpmf(500)))
    _assert_close(binomial.log_pmf(0), float(stats.binom(1000, 0.5).logpmf(0)))
    _assert_close(poisson.log_pmf(80), float(stats.poisson(80).logpmf(80)))
    _assert_close(poisson.cdf(60), float(stats.poisson(80).cdf(60)))
    _assert_close(negative.log_pmf(40), float(stats.nbinom(20, 0.15).logpmf(40)))
    _assert_close(negative.cdf(30), float(stats.nbinom(20, 0.15).cdf(30)))


def test_poisson_and_binomial_cdf_tails_match_scipy() -> None:
    _assert_close(Poisson(30).cdf(20), float(stats.poisson(30).cdf(20)))
    _assert_close(Poisson(30).cdf(45), float(stats.poisson(30).cdf(45)))
    _assert_close(Binomial(n=40, p=0.7).cdf(25), float(stats.binom(40, 0.7).cdf(25)))
    _assert_close(Binomial(n=40, p=0.2).cdf(3), float(stats.binom(40, 0.2).cdf(3)))


def test_mass_functions_sum_to_one() -> None:
    binomial = Binomial(n=12, p=0.3)
    assert _close(math.fsum(binomial.pmf(point) for point in range(13)), 1.0)
    poisson = Poisson(3)
    assert _close(math.fsum(poisson.pmf(point) for point in range(40)), 1.0)
    geometric = Geometric(0.4)
    assert _close(math.fsum(geometric.pmf(point) for point in range(1, 80)), 1.0)


def test_bernoulli_matches_one_binomial_trial() -> None:
    bernoulli = Bernoulli(0.3)
    binomial = Binomial(n=1, p=0.3)

    assert bernoulli.mean() == binomial.mean()
    assert bernoulli.variance() == binomial.variance()
    for point in (0, 1, 2):
        assert bernoulli.pmf(point) == binomial.pmf(point)
        assert bernoulli.cdf(point) == binomial.cdf(point)


def test_geometric_trials_are_one_more_than_a_single_negative_binomial() -> None:
    geometric = Geometric(0.25)
    failures = NegativeBinomial(n=1, p=0.25)

    assert geometric.mean() == failures.mean() + 1.0
    assert geometric.variance() == failures.variance()
    for point in range(1, 8):
        assert geometric.pmf(point) == failures.pmf(point - 1)


def test_negative_binomial_cdf_matches_the_binomial_identity() -> None:
    # Failures before n successes are at most k exactly when n+k trials
    # contain at least n successes.
    successes = 4
    probability = 0.35
    failures = NegativeBinomial(n=successes, p=probability)
    for count in range(10):
        binomial = Binomial(n=successes + count, p=probability)
        assert _close(failures.cdf(count), 1.0 - binomial.cdf(successes - 1))


def test_binomial_moments_match_the_probability_foundation() -> None:
    distribution = Binomial(n=4, p=0.25)
    outcomes = [0, 1, 2, 3, 4]
    probabilities = [distribution.pmf(point) for point in outcomes]
    atoms = DiscreteDistribution(outcomes=outcomes, probabilities=probabilities)
    expectation = Expectation().run(atoms).metadata["expectation"]
    variance = Variance().run(atoms).metadata["variance"]

    assert expectation == distribution.mean()
    assert _close(variance, distribution.variance())


def test_closed_forms_at_the_boundary() -> None:
    assert Bernoulli(0).pmf(0) == 1.0
    assert Bernoulli(0).log_pmf(1) == float("-inf")
    assert Bernoulli(0).variance() == 0.0
    assert Binomial(n=5, p=0).pmf(0) == 1.0
    assert Binomial(n=5, p=1).mean() == 5.0
    assert Binomial(n=5, p=1).variance() == 0.0
    assert Poisson(0).pmf(0) == 1.0
    assert Poisson(0).log_pmf(3) == float("-inf")
    assert Geometric(1).pmf(1) == 1.0
    assert Geometric(1).support().lower == 1
    assert Geometric(1).support().upper is None
    assert NegativeBinomial(n=3, p=1).pmf(0) == 1.0
    assert NegativeBinomial(n=3, p=1).variance() == 0.0
    assert Poisson(2.5).mean() == Poisson(2.5).variance() == 2.5


def test_non_integer_points_have_no_mass_and_cdf_uses_the_floor() -> None:
    distribution = Binomial(n=5, p=0.4)
    reference = stats.binom(5, 0.4)

    assert distribution.pmf(2.2) == 0.0
    assert distribution.log_pmf(2.2) == float("-inf")
    assert distribution.cdf(2.2) == distribution.cdf(2)
    assert _close(distribution.cdf(2.2), float(reference.cdf(2.2)))


def test_multinomial_matches_scipy_and_the_binomial_margin() -> None:
    probabilities = (0.2, 0.5, 0.3)
    distribution = Multinomial(n=6, probabilities=probabilities)
    reference = stats.multinomial(6, probabilities)

    assert distribution.parameters()["n"] == 6
    assert distribution.support().categories == 3
    _assert_close_sequence(distribution.mean(), reference.mean())
    covariance = reference.cov()
    for row in range(3):
        for column in range(3):
            actual = distribution.variance()[row][column]
            _assert_close(actual, float(covariance[row, column]))
    for counts in ((6, 0, 0), (1, 2, 3), (0, 0, 6), (2, 2, 2), (4, 1, 1)):
        _assert_close(distribution.pmf(counts), float(reference.pmf(counts)))
        _assert_close(distribution.log_pmf(counts), float(reference.logpmf(counts)))

    margin = Binomial(n=6, p=0.2)
    for successes in range(7):
        mass = math.fsum(
            distribution.pmf((successes, failures, 6 - successes - failures))
            for failures in range(6 - successes + 1)
        )
        _assert_close(mass, margin.pmf(successes))


def test_multinomial_orthant_and_impossible_vectors() -> None:
    distribution = Multinomial(n=2, probabilities=(0.5, 0.5))

    assert distribution.pmf((0, 2)) == 0.25
    assert distribution.pmf((1, 1)) == 0.5
    assert distribution.cdf((1, 2)) == 0.75
    assert distribution.cdf((2, 2)) == 1.0
    assert distribution.cdf((-1, 2)) == 0.0
    assert distribution.pmf((2, 2)) == 0.0
    assert distribution.pmf((1.5, 0.5)) == 0.0
    zero = Multinomial(n=2, probabilities=(0.0, 1.0))
    assert zero.pmf((0, 2)) == 1.0
    assert zero.pmf((1, 1)) == 0.0
    assert zero.log_pmf((1, 1)) == float("-inf")


def test_multinomial_probabilities_sum_over_the_support() -> None:
    distribution = Multinomial(n=3, probabilities=(0.2, 0.5, 0.3))
    total = 0.0
    for first in range(4):
        for second in range(4 - first):
            third = 3 - first - second
            total += distribution.pmf((first, second, third))

    assert _close(total, 1.0)


def test_samples_are_reproducible_and_stay_on_the_support() -> None:
    bernoulli = Bernoulli(0.3)
    generator = random.Random(11)
    first = bernoulli.sample(6, generator=generator)
    second = bernoulli.sample(4, generator=generator)
    replay = random.Random(11)
    assert bernoulli.sample(10, generator=replay) == first + second
    assert set(first + second) <= {0, 1}

    binomial = Binomial(n=15, p=0.4)
    draws = binomial.sample(30, generator=random.Random(3))
    assert all(0 <= value <= 15 for value in draws)
    geometric = Geometric(0.3)
    assert all(value >= 1 for value in geometric.sample(20, generator=random.Random(4)))
    poisson = Poisson(2)
    assert all(value >= 0 for value in poisson.sample(20, generator=random.Random(5)))
    counts = Multinomial(n=7, probabilities=(0.2, 0.3, 0.5)).sample(
        12,
        generator=random.Random(6),
    )
    assert all(sum(vector) == 7 for vector in counts)
    assert all(all(entry >= 0 for entry in vector) for vector in counts)


def test_sample_means_track_the_distribution_mean() -> None:
    _assert_sample_mean(Bernoulli(0.3), random.Random(8), 4000, 0.05)
    _assert_sample_mean(Binomial(n=12, p=0.4), random.Random(8), 2000, 0.2)
    _assert_sample_mean(Poisson(2.5), random.Random(8), 2000, 0.2)
    _assert_sample_mean(Geometric(0.4), random.Random(8), 2000, 0.25)
    _assert_sample_mean(NegativeBinomial(n=3, p=0.5), random.Random(8), 2000, 0.3)


def test_an_empty_sample_does_not_draw() -> None:
    generator = random.Random(1)
    assert Poisson(1.5).sample(0, generator=generator) == ()
    assert generator.random() == random.Random(1).random()


def test_invalid_parameters_are_rejected() -> None:
    invalid: tuple[tuple[Callable[[], object], str], ...] = (
        (lambda: Bernoulli(True), "real number"),
        (lambda: Bernoulli(-0.1), "between 0 and 1"),
        (lambda: Bernoulli(1.2), "between 0 and 1"),
        (lambda: Bernoulli(float("nan")), "finite"),
        (lambda: Bernoulli(cast(Any, None)), "real number"),
        (lambda: Binomial(n=-1, p=0.2), "greater than or equal to 0"),
        (lambda: Binomial(n=cast(Any, 1.5), p=0.2), "integer"),
        (lambda: Binomial(n=True, p=0.2), "integer"),
        (lambda: Binomial(n=4, p=2), "between 0 and 1"),
        (lambda: Poisson(-0.1), "non-negative"),
        (lambda: Poisson(float("inf")), "finite"),
        (lambda: Geometric(0), "greater than 0"),
        (lambda: Geometric(1.1), "between 0 and 1"),
        (lambda: NegativeBinomial(n=0, p=0.5), "greater than or equal to 1"),
        (lambda: NegativeBinomial(n=2, p=0), "greater than 0"),
        (lambda: Multinomial(n=-1, probabilities=(1.0,)), "greater than or equal to 0"),
        (
            lambda: Multinomial(n=2, probabilities=(0.2, 0.2)),
            "sum to 1",
        ),
        (
            lambda: Multinomial(n=1, probabilities=()),
            "at least one",
        ),
        (
            lambda: Multinomial(n=1, probabilities=(True,)),
            "real number",
        ),
    )
    for build, match in invalid:
        with pytest.raises(ValidationError, match=match):
            build()


def test_invalid_evaluation_and_sampling_inputs_are_rejected() -> None:
    distribution = Poisson(1.2)
    with pytest.raises(ValidationError, match="real number") as error:
        distribution.pmf(True)

    assert error.value.field == "x"
    with pytest.raises(ValidationError, match="finite"):
        distribution.cdf(float("nan"))
    with pytest.raises(ValidationError, match="random.Random") as generator_error:
        distribution.sample(1, generator=object())  # type: ignore[arg-type]

    assert generator_error.value.field == "generator"
    with pytest.raises(ValidationError, match="greater than or equal to 0"):
        distribution.sample(-1)
    with pytest.raises(ValidationError, match="one entry per category"):
        Multinomial(n=2, probabilities=(0.5, 0.5)).pmf((1, 0, 1))
    with pytest.raises(ValidationError, match="real number"):
        Multinomial(n=1, probabilities=(0.25, 0.75)).log_pmf((True, 1))


def test_a_non_finite_geometric_moment_is_rejected() -> None:
    tiny = Geometric(1e-320)
    with pytest.raises(StatEngineError, match="mean"):
        tiny.mean()


def _assert_moments(distribution: _Univariate, reference: Any) -> None:
    _assert_close(distribution.mean(), float(reference.mean()))
    _assert_close(distribution.variance(), float(reference.var()))


def _assert_sample_mean(
    distribution: _Univariate,
    generator: random.Random,
    size: int,
    tolerance: float,
) -> None:
    draws = distribution.sample(size, generator=generator)
    observed = math.fsum(draws) / size
    assert abs(observed - distribution.mean()) <= tolerance


def _assert_close_sequence(actual: tuple[float, ...], expected: Any) -> None:
    for left, right in zip(actual, expected, strict=True):
        _assert_close(left, float(right))


def _assert_close(actual: object, expected: float) -> None:
    assert _close(actual, expected), (actual, expected)


def _close(actual: object, expected: float) -> bool:
    if isinstance(actual, bool) or not isinstance(actual, (int, float)):
        return False
    if actual == expected:
        return True
    if not math.isfinite(actual) or not math.isfinite(expected):
        return False
    return math.isclose(float(actual), expected, rel_tol=1e-9, abs_tol=1e-9)
