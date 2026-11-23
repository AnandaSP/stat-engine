"""Tests for variance, standard deviation, skewness, and kurtosis."""

import math

import numpy as np
import pytest
from scipy import stats

from stat_engine.core import ValidationError
from stat_engine.descriptive import (
    Kurtosis,
    KurtosisKind,
    Skewness,
    SkewnessKind,
    StandardDeviation,
    Variance,
    VarianceKind,
)


def test_sample_and_population_variance_are_distinct() -> None:
    sample = [1, 2, 3]
    sample_variance = Variance().run(sample)
    population_variance = Variance(kind=VarianceKind.POPULATION).run(sample)

    assert sample_variance.metadata["variance"] == 1.0
    assert sample_variance.metadata["variance_kind"] == "sample"
    assert sample_variance.metadata["divisor"] == 2
    assert population_variance.metadata["variance"] == 2.0 / 3.0
    assert population_variance.metadata["divisor"] == 3
    assert population_variance.metadata["variance"] == float(np.var(sample, ddof=0))
    assert Variance(kind=VarianceKind.POPULATION).run([4]).metadata["variance"] == 0.0


def test_sample_variance_requires_two_observations() -> None:
    with pytest.raises(ValidationError, match="at least 2") as error:
        Variance().run([1.0])

    assert error.value.field == "data"


def test_standard_deviation_is_the_square_root_of_the_selected_variance() -> None:
    sample = [1, 2, 3, 4]
    for kind, ddof in (
        (VarianceKind.SAMPLE, 1),
        (VarianceKind.POPULATION, 0),
    ):
        variance = Variance(kind=kind).run(sample).metadata["variance"]
        deviation = StandardDeviation(kind=kind).run(sample)
        assert isinstance(variance, float)
        assert deviation.metadata["standard_deviation"] == math.sqrt(variance)
        assert deviation.metadata["variance_kind"] == kind.value
        reference = float(np.std(sample, ddof=ddof))
        assert math.isclose(
            float(deviation.metadata["standard_deviation"]),
            reference,
            rel_tol=0.0,
            abs_tol=1e-12,
        )


def test_constant_sample_has_zero_variance_and_undefined_shape() -> None:
    assert Variance().run([2, 2, 2]).metadata["variance"] == 0.0
    with pytest.raises(ValidationError, match="undefined"):
        Skewness().run([2, 2, 2])
    with pytest.raises(ValidationError, match="undefined"):
        Kurtosis().run([2, 2, 2, 2])


def test_skewness_matches_scipy_moment_and_adjusted_forms() -> None:
    sample = [2, 8, 0, 4, 1, 9, 9, 0]
    moment = Skewness().run(sample)
    adjusted = Skewness(kind=SkewnessKind.ADJUSTED).run(sample)

    assert moment.metadata["skewness_kind"] == "moment"
    assert adjusted.metadata["skewness_kind"] == "adjusted"
    assert _close(moment.metadata["skewness"], float(stats.skew(sample, bias=True)))
    assert _close(
        adjusted.metadata["skewness"],
        float(stats.skew(sample, bias=False)),
    )
    assert Skewness().run([1, 2, 3, 4, 5]).metadata["skewness"] == 0.0
    with pytest.raises(ValidationError, match="at least 3"):
        Skewness().run([1, 2])


def test_kurtosis_matches_scipy_moment_excess_and_adjusted_forms() -> None:
    sample = [2, 8, 0, 4, 1, 9, 9, 0]
    excess = Kurtosis().run(sample)
    moment = Kurtosis(kind=KurtosisKind.MOMENT).run(sample)
    adjusted = Kurtosis(kind=KurtosisKind.ADJUSTED_EXCESS).run(sample)

    assert excess.metadata["kurtosis_kind"] == "excess"
    assert _close(excess.metadata["kurtosis"], float(stats.kurtosis(sample)))
    assert _close(
        moment.metadata["kurtosis"],
        float(stats.kurtosis(sample, fisher=False, bias=True)),
    )
    assert _close(
        adjusted.metadata["kurtosis"],
        float(stats.kurtosis(sample, fisher=True, bias=False)),
    )
    with pytest.raises(ValidationError, match="at least 4"):
        Kurtosis(kind=KurtosisKind.ADJUSTED_EXCESS).run([1, 2, 3])


def test_variance_matches_numpy_for_floats() -> None:
    sample = [-2.5, 0.5, 3.0, 4.0]
    ours = Variance(kind=VarianceKind.POPULATION).run(sample).metadata["variance"]
    reference = float(np.var(sample, ddof=0))
    assert isinstance(ours, float)
    assert math.isclose(ours, reference, rel_tol=0.0, abs_tol=1e-12)


def _close(actual: object, expected: float) -> bool:
    if isinstance(actual, bool) or not isinstance(actual, (int, float)):
        return False
    return math.isclose(float(actual), expected, rel_tol=1e-12, abs_tol=1e-12)
