"""Tests for the numeric summary and agreement across descriptive algorithms."""

import math

from stat_engine.descriptive import (
    IQR,
    MAD,
    Kurtosis,
    Mean,
    Median,
    Mode,
    Quantile,
    Range,
    Skewness,
    StandardDeviation,
    SummaryStatistics,
    Variance,
    VarianceKind,
)
from stat_engine.descriptive.mean import MissingValuePolicy


def test_summary_matches_the_individual_algorithms() -> None:
    sample = [1, 2, 2, 3, 4, 6, 9]
    summary = SummaryStatistics().run(sample).metadata

    assert summary["mean"] == Mean().run(sample).metadata["mean"]
    assert summary["median"] == Median().run(sample).metadata["median"]
    assert summary["median"] == Quantile(0.5).run(sample).metadata["quantile"]
    assert summary["minimum"] == Range().run(sample).metadata["minimum"]
    assert summary["maximum"] == Range().run(sample).metadata["maximum"]
    assert summary["range"] == Range().run(sample).metadata["range"]
    assert summary["q1"] == IQR().run(sample).metadata["q1"]
    assert summary["q3"] == IQR().run(sample).metadata["q3"]
    assert summary["iqr"] == IQR().run(sample).metadata["iqr"]
    assert summary["mad"] == MAD().run(sample).metadata["mad"]
    assert summary["population_variance"] == _variance(sample, VarianceKind.POPULATION)
    assert summary["sample_variance"] == _variance(sample, VarianceKind.SAMPLE)
    assert summary["population_standard_deviation"] == _deviation(
        sample,
        VarianceKind.POPULATION,
    )
    sample_deviation = _deviation(sample, VarianceKind.SAMPLE)
    assert summary["sample_standard_deviation"] == sample_deviation
    assert summary["skewness"] == Skewness().run(sample).metadata["skewness"]
    assert summary["skewness_kind"] == "moment"
    assert summary["kurtosis"] == Kurtosis().run(sample).metadata["kurtosis"]
    assert summary["kurtosis_kind"] == "excess"
    mode_metadata = Mode().run(sample).to_dict()["metadata"]
    assert isinstance(mode_metadata, dict)
    summary_payload = SummaryStatistics().run(sample).to_dict()["metadata"]
    assert isinstance(summary_payload, dict)
    assert summary_payload["modes"] == mode_metadata["modes"]
    assert summary["mode_frequency"] == Mode().run(sample).metadata["frequency"]
    assert summary["method"] == "hyndman_fan_type7"
    sample_variance = summary["sample_variance"]
    sample_sd = summary["sample_standard_deviation"]
    assert isinstance(sample_variance, float)
    assert isinstance(sample_sd, float)
    assert math.isclose(sample_sd**2, sample_variance, rel_tol=0.0, abs_tol=1e-12)


def test_summary_leaves_undefined_statistics_empty() -> None:
    result = SummaryStatistics().run([5])

    assert result.metadata["mean"] == 5.0
    assert result.metadata["population_variance"] == 0.0
    assert result.metadata["sample_variance"] is None
    assert result.metadata["sample_standard_deviation"] is None
    assert result.metadata["skewness"] is None
    assert result.metadata["kurtosis"] is None
    assert any("Sample variance" in warning for warning in result.warnings)
    assert any("skewness" in warning for warning in result.warnings)


def test_summary_reports_one_omitted_missing_value() -> None:
    result = SummaryStatistics(missing=MissingValuePolicy.OMIT).run([1.0, None, 3.0])

    assert result.metadata["mean"] == 2.0
    assert result.metadata["sample_size"] == 2
    assert result.metadata["missing_count"] == 1
    assert result.warnings[0] == "Omitted 1 missing value."
    assert any("skewness" in warning for warning in result.warnings)
    assert result.metadata["skewness"] is None


def _variance(sample: list[int], kind: VarianceKind) -> object:
    return Variance(kind=kind).run(sample).metadata["variance"]


def _deviation(sample: list[int], kind: VarianceKind) -> object:
    return StandardDeviation(kind=kind).run(sample).metadata["standard_deviation"]
