"""Continuous distributions against closed forms and scipy.stats."""

import math
import random
import warnings
from collections.abc import Callable
from typing import Any, cast

import pytest
from scipy import stats

from stat_engine.core import StatEngineError, ValidationError
from stat_engine.distributions import (
    Beta,
    ChiSquare,
    Exponential,
    FDistribution,
    Gamma,
    Logistic,
    Lognormal,
    Normal,
    Pareto,
    StudentT,
    Uniform,
    Weibull,
)

_PROBABILITIES = (0.01, 0.1, 0.5, 0.9, 0.99)


def test_families_match_scipy() -> None:
    cases = (
        (Normal(), stats.norm(), (-2.5, -1, 0, 1, 2.2), True),
        (Normal(2, 0.4), stats.norm(2, 0.4), (1, 2, 2.5, 3), True),
        (Uniform(-1, 3), stats.uniform(-1, 4), (-2, -1, 0, 3, 4), True),
        (Exponential(2), stats.expon(scale=2), (0, 0.5, 2, 10), True),
        (Logistic(1, 2), stats.logistic(1, 2), (-3, 1, 5), True),
        (Gamma(2.5, 1.5), stats.gamma(2.5, scale=1.5), (0, 0.5, 2, 8), True),
        (Gamma(0.5), stats.gamma(0.5), (0, 0.2, 1, 5), True),
        (ChiSquare(4), stats.chi2(4), (0, 1, 4, 10), True),
        (Weibull(1.5, 2), stats.weibull_min(1.5, scale=2), (0, 1, 2, 6), True),
        (
            Lognormal(0.2, 0.5),
            stats.lognorm(0.5, scale=math.exp(0.2)),
            (0.2, 1, 3),
            True,
        ),
        (Pareto(3, 2), stats.pareto(3, scale=2), (1, 2, 3, 8), True),
        (Beta(2, 5), stats.beta(2, 5), (0, 0.2, 0.5, 1), True),
        (Beta(0.5, 0.5), stats.beta(0.5, 0.5), (0, 0.1, 0.5, 1), True),
        (StudentT(5, 1, 2), stats.t(5, 1, 2), (-2, 1, 4), True),
        (StudentT(1), stats.t(1), (-3, 0, 3), False),
        (FDistribution(5, 12), stats.f(5, 12), (0, 0.5, 1, 3), True),
        (FDistribution(1, 5), stats.f(1, 5), (0, 0.5, 2), True),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for distribution, reference, points, moments in cases:
            _compare(distribution, reference, points, moments=moments)


def test_normal_quantiles_in_the_tails() -> None:
    distribution = Normal()
    reference = stats.norm()
    for level in (1e-8, 1e-4, 1 - 1e-4, 1 - 1e-8):
        _assert_close(distribution.ppf(level), float(reference.ppf(level)), tol=1e-6)


def test_exponential_is_gamma_and_weibull_with_shape_one() -> None:
    exponential = Exponential(2.5)
    gamma = Gamma(shape=1, scale=2.5)
    weibull = Weibull(shape=1, scale=2.5)
    for point in (0, 0.4, 1, 3, 8):
        assert _close(exponential.pdf(point), gamma.pdf(point))
        assert _close(exponential.cdf(point), gamma.cdf(point))
        assert _close(exponential.pdf(point), weibull.pdf(point))
        assert _close(exponential.cdf(point), weibull.cdf(point))
    assert exponential.mean() == gamma.mean() == weibull.mean()
    assert exponential.variance() == gamma.variance()
    assert _close(exponential.variance(), weibull.variance())


def test_chi_square_is_a_gamma_law() -> None:
    chi_square = ChiSquare(7)
    gamma = Gamma(shape=3.5, scale=2)
    for point in (0, 1, 4, 9, 20):
        assert chi_square.pdf(point) == gamma.pdf(point)
        assert chi_square.cdf(point) == gamma.cdf(point)
    assert chi_square.mean() == 7
    assert chi_square.variance() == 14


def test_lognormal_applies_the_normal_law_to_the_logarithm() -> None:
    lognormal = Lognormal(0.3, 0.8)
    normal = Normal(0.3, 0.8)
    for point in (0.2, 1, 4):
        assert lognormal.cdf(point) == normal.cdf(math.log(point))
        assert lognormal.ppf(0.4) == math.exp(normal.ppf(0.4))


def test_f_cdf_is_a_beta_probability() -> None:
    distribution = FDistribution(6, 10)
    beta = Beta(3, 5)
    for point in (0.5, 1, 2, 4):
        argument = 6 * point / (6 * point + 10)
        assert distribution.cdf(point) == beta.cdf(argument)


def test_undefined_moments_raise() -> None:
    with pytest.raises(StatEngineError, match="mean is undefined"):
        StudentT(1).mean()
    with pytest.raises(StatEngineError, match="variance is undefined"):
        StudentT(2).variance()
    with pytest.raises(StatEngineError, match="mean is undefined"):
        Pareto(1).mean()
    with pytest.raises(StatEngineError, match="variance is undefined"):
        Pareto(1.5).variance()
    with pytest.raises(StatEngineError, match="mean is undefined"):
        FDistribution(4, 2).mean()
    with pytest.raises(StatEngineError, match="variance is undefined"):
        FDistribution(4, 4).variance()
    assert StudentT(3).variance() == 3
    assert Pareto(3, scale=2).mean() == 3


def test_densities_outside_the_support_are_zero() -> None:
    assert Uniform(0, 1).pdf(-0.1) == 0.0
    assert Uniform(0, 1).log_pdf(2) == float("-inf")
    assert Exponential().pdf(-1) == 0.0
    assert Lognormal().pdf(0) == 0.0
    assert Pareto(2, scale=3).cdf(2) == 0.0
    assert Pareto(2, scale=3).support().lower == 3
    assert Normal().pdf(float("inf")) == 0.0
    assert Gamma(0.5).pdf(0) == float("inf")
    assert Gamma(2).pdf(0) == 0.0
    assert Beta(0.5, 0.5).pdf(0) == float("inf")
    assert Beta(2, 3).pdf(0) == 0.0


def test_samples_are_reproducible_and_stay_on_the_support() -> None:
    normal = Normal(1, 0.5)
    generator = random.Random(4)
    first = normal.sample(5, generator=generator)
    second = normal.sample(3, generator=generator)
    assert normal.sample(8, generator=random.Random(4)) == first + second
    uniform = Uniform(-2, 2)
    uniform_draws = uniform.sample(20, generator=random.Random(1))
    assert all(-2 <= value <= 2 for value in uniform_draws)
    pareto = Pareto(2.5, scale=1.5)
    pareto_draws = pareto.sample(15, generator=random.Random(2))
    assert all(value >= 1.5 for value in pareto_draws)
    beta = Beta(2, 3)
    assert all(0 <= value <= 1 for value in beta.sample(15, generator=random.Random(3)))


def test_sample_means_track_the_distribution_mean() -> None:
    _assert_sample_mean(Normal(0, 1), random.Random(9), 2500, 0.12)
    _assert_sample_mean(Exponential(1.5), random.Random(9), 2500, 0.2)
    _assert_sample_mean(Uniform(0, 4), random.Random(9), 2500, 0.15)
    _assert_sample_mean(Gamma(2, 1), random.Random(9), 2000, 0.2)


def test_an_empty_sample_does_not_draw() -> None:
    generator = random.Random(1)
    assert Logistic().sample(0, generator=generator) == ()
    assert generator.random() == random.Random(1).random()


def test_invalid_parameters_are_rejected() -> None:
    invalid: tuple[tuple[Callable[[], object], str], ...] = (
        (lambda: Normal(mu=0, sigma=0), "greater than 0"),
        (lambda: Normal(mu=0, sigma=-1), "greater than 0"),
        (lambda: Normal(mu=float("nan")), "finite"),
        (lambda: Normal(mu=True), "real number"),
        (lambda: Uniform(1, 1), "greater than low"),
        (lambda: Uniform(2, 1), "greater than low"),
        (lambda: Exponential(0), "greater than 0"),
        (lambda: Gamma(-1), "greater than 0"),
        (lambda: Gamma(1, scale=True), "real number"),
        (lambda: Weibull(cast(Any, None)), "real number"),
        (lambda: Lognormal(sigma=-0.2), "greater than 0"),
        (lambda: Pareto(0), "greater than 0"),
        (lambda: Beta(0, 1), "greater than 0"),
        (lambda: Beta(1, -2), "greater than 0"),
        (lambda: StudentT(0), "greater than 0"),
        (lambda: StudentT(2, scale=0), "greater than 0"),
        (lambda: ChiSquare(-3), "greater than 0"),
        (lambda: FDistribution(4, 0), "greater than 0"),
        (lambda: Logistic(scale=-1), "greater than 0"),
    )
    for build, match in invalid:
        with pytest.raises(ValidationError, match=match):
            build()


def test_invalid_evaluation_points_are_rejected() -> None:
    distribution = Normal()
    with pytest.raises(ValidationError, match="real number") as error:
        distribution.pdf(True)

    assert error.value.field == "x"
    with pytest.raises(ValidationError, match="NaN"):
        distribution.cdf(float("nan"))
    with pytest.raises(ValidationError, match="between 0 and 1") as probability:
        distribution.ppf(1.2)

    assert probability.value.field == "probability"
    with pytest.raises(ValidationError, match="random.Random"):
        distribution.sample(2, generator=object())  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="greater than or equal to 0"):
        distribution.sample(-1)


def test_student_t_sf_avoids_cancellation_and_matches_scipy() -> None:
    try:
        from scipy import stats  # noqa: PLC0415
    except ImportError:
        pytest.skip("scipy.stats unavailable")

    for df, x in ((100.0, 15.0), (500.0, 25.0), (498.0, 37.76), (10.0, -5.0)):
        ours = StudentT(df).sf(x)
        expected = float(stats.t.sf(x, df))
        assert ours > 0.0
        assert ours == pytest.approx(expected, rel=1e-6)


def _compare(
    distribution: Any,
    reference: Any,
    points: tuple[float, ...],
    *,
    moments: bool,
) -> None:
    for point in points:
        _assert_close(distribution.pdf(point), float(reference.pdf(point)))
        _assert_close(
            distribution.log_pdf(point),
            float(reference.logpdf(point)),
            tol=1e-6,
        )
        _assert_close(distribution.cdf(point), float(reference.cdf(point)))
    for level in _PROBABILITIES:
        _assert_close(
            distribution.ppf(level),
            float(reference.ppf(level)),
            tol=1e-5,
        )
    if moments:
        _assert_close(distribution.mean(), float(reference.mean()), tol=1e-8)
        _assert_close(distribution.variance(), float(reference.var()), tol=1e-6)


def _assert_sample_mean(
    distribution: Any,
    generator: random.Random,
    size: int,
    tolerance: float,
) -> None:
    draws = distribution.sample(size, generator=generator)
    observed = math.fsum(draws) / size
    assert abs(observed - distribution.mean()) <= tolerance


def _assert_close(actual: object, expected: float, *, tol: float = 1e-7) -> None:
    assert _close(actual, expected, tol=tol), (actual, expected)


def _close(actual: object, expected: float, *, tol: float = 1e-7) -> bool:
    if isinstance(actual, bool) or not isinstance(actual, (int, float)):
        return False
    if actual == expected:
        return True
    if not math.isfinite(float(actual)) or not math.isfinite(expected):
        return False
    scale = max(1.0, abs(expected))
    return abs(float(actual) - expected) <= tol * scale
