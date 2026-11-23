"""Shared validation behavior for numeric descriptive algorithms."""

import math

import pytest

from stat_engine.core import ValidationError
from stat_engine.descriptive import (
    IQR,
    MAD,
    Kurtosis,
    Median,
    Quantile,
    Range,
    Skewness,
    StandardDeviation,
    SummaryStatistics,
    Variance,
)
from stat_engine.descriptive.mean import Mean, MissingValuePolicy

ALGORITHMS = (
    Mean(),
    Median(),
    Variance(),
    StandardDeviation(),
    Range(),
    IQR(),
    MAD(),
    Quantile(0.5),
    Skewness(),
    Kurtosis(),
    SummaryStatistics(),
)


@pytest.mark.parametrize("algorithm", ALGORITHMS, ids=lambda item: item.name)
def test_numeric_algorithms_reject_bad_samples(algorithm: Mean) -> None:
    with pytest.raises(ValidationError, match="required"):
        algorithm.run(None)  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="at least one"):
        algorithm.run([])
    with pytest.raises(ValidationError, match="one-dimensional sequence"):
        algorithm.run("123")
    with pytest.raises(ValidationError, match="one-dimensional"):
        algorithm.run([[1.0, 2.0]])
    with pytest.raises(ValidationError, match="real number"):
        algorithm.run([1.0, True])
    with pytest.raises(ValidationError, match="missing"):
        algorithm.run([1.0, float("nan")])
    with pytest.raises(ValidationError, match="finite"):
        algorithm.run([1.0, math.inf])


def test_omit_policy_is_shared() -> None:
    sample = [1.0, None, 3.0]
    omitted = (
        Mean(missing=MissingValuePolicy.OMIT),
        Median(missing=MissingValuePolicy.OMIT),
    )
    for algorithm in omitted:
        result = algorithm.run(sample)
        assert result.metadata["sample_size"] == 2
        assert result.metadata["missing_count"] == 1
        assert result.warnings == ("Omitted 1 missing value.",)
