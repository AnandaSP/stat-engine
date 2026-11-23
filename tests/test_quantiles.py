"""Tests for median, quantiles, range, IQR, and MAD."""

import math

import numpy as np
import pytest

from stat_engine.core import StatEngineError, ValidationError
from stat_engine.descriptive import IQR, MAD, Median, Quantile, Range


def test_median_matches_the_type7_midpoint() -> None:
    assert Median().run([3, 1, 2]).metadata["median"] == 2.0
    assert Median().run([1, 2, 3, 4]).metadata["median"] == 2.5
    assert Median().run([7]).metadata["median"] == 7.0
    assert Median().run([1, 2, 3, 4]).metadata["median"] == Quantile(0.5).run(
        [1, 2, 3, 4]
    ).metadata["quantile"]


def test_quantile_endpoints_and_interpolation() -> None:
    sample = [1, 2, 3, 4]
    algorithm = Quantile(0.25)
    result = algorithm.run(sample)

    assert result.metadata["method"] == "hyndman_fan_type7"
    assert result.metadata["probability"] == 0.25
    assert result.metadata["quantile"] == 1.75
    assert Quantile(0).run(sample).metadata["quantile"] == 1.0
    assert Quantile(1).run(sample).metadata["quantile"] == 4.0
    assert Quantile(0.25).run(sample).metadata["quantile"] == float(
        np.quantile(sample, 0.25)
    )


def test_quantile_rejects_a_probability_outside_the_unit_interval() -> None:
    with pytest.raises(ValidationError, match="between 0 and 1") as error:
        Quantile(1.5)
    with pytest.raises(ValidationError, match="real number"):
        Quantile(True)

    assert error.value.field == "probability"


def test_iqr_is_the_distance_between_type7_quartiles() -> None:
    sample = [1, 2, 3, 4]
    result = IQR().run(sample)
    q1 = float(np.quantile(sample, 0.25))
    q3 = float(np.quantile(sample, 0.75))

    assert result.metadata["q1"] == q1
    assert result.metadata["q3"] == q3
    assert result.metadata["iqr"] == q3 - q1
    assert result.metadata["iqr"] == 1.5


def test_range_and_mad_match_their_definitions() -> None:
    spread = Range().run([4, 1, 9])
    assert spread.metadata["minimum"] == 1.0
    assert spread.metadata["maximum"] == 9.0
    assert spread.metadata["range"] == 8.0

    sample = [1, 2, 3, 4]
    center = float(np.median(sample))
    expected = float(np.median(np.abs(np.asarray(sample, dtype=float) - center)))
    assert MAD().run(sample).metadata["mad"] == expected
    assert MAD().run([5]).metadata["mad"] == 0.0


def test_range_rejects_an_integer_width_that_does_not_fit_in_float() -> None:
    with pytest.raises(StatEngineError, match="finite float"):
        Range().run([-(10**400), 10**400])


def test_quantile_matches_numpy_on_an_uneven_probability() -> None:
    sample = [0.2, -1.5, 3.25, 8.0, 8.0]
    probability = 0.1
    ours = Quantile(probability).run(sample).metadata["quantile"]
    reference = float(np.quantile(sample, probability))
    assert isinstance(ours, float)
    assert math.isclose(ours, reference, rel_tol=0.0, abs_tol=1e-12)
