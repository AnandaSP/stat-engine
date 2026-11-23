"""Numeric summary assembled from the other descriptive algorithms.

The summary does not define a second mean, median, variance, or quantile.
It runs those algorithms on the cleaned sample and copies their values.
Definitions therefore stay the ones documented on each algorithm.

Included values:

- mean
- five-number summary from the type 7 quantiles: minimum, Q(0.25),
  median, Q(0.75), maximum, plus range and interquartile range
- raw median absolute deviation
- population variance and population standard deviation
- sample variance and sample standard deviation when n >= 2
- moment skewness when n >= 3 and the second moment is positive
- excess kurtosis when n >= 2 and the second moment is positive
- every numeric mode

Sample variance, skewness, or kurtosis that the sample is too small to
define is stored as ``None`` and explained in ``warnings``. A zero second
moment likewise leaves skewness and kurtosis unset.
"""

from __future__ import annotations

from collections.abc import Sequence

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import AnalysisResult
from stat_engine.descriptive._numeric import (
    MissingValuePolicy,
    numeric_result,
    parse_numeric_sample,
    require_missing_policy,
)
from stat_engine.descriptive.iqr import IQR
from stat_engine.descriptive.kurtosis import Kurtosis, KurtosisKind
from stat_engine.descriptive.mad import MAD
from stat_engine.descriptive.mean import Mean
from stat_engine.descriptive.median import Median
from stat_engine.descriptive.mode import Mode
from stat_engine.descriptive.quantile import QUANTILE_METHOD
from stat_engine.descriptive.range import Range
from stat_engine.descriptive.skewness import Skewness, SkewnessKind
from stat_engine.descriptive.standard_deviation import StandardDeviation
from stat_engine.descriptive.variance import Variance, VarianceKind


class SummaryStatistics(Algorithm[Sequence[object], AnalysisResult]):
    """Descriptive summary of a one-dimensional numeric sample.

    Statistic names in the metadata match the individual algorithms.
    ``metadata["method"]`` is the quantile definition used for the median
    and the quartiles.
    """

    name = "summary_statistics"

    def __init__(
        self,
        *,
        missing: MissingValuePolicy = MissingValuePolicy.ERROR,
    ) -> None:
        self.missing = require_missing_policy(missing)

    def validate(self, data: Sequence[object]) -> None:
        """Raise ``ValidationError`` when ``data`` is not a usable numeric sample."""
        parse_numeric_sample(data, missing=self.missing)

    def execute(self, data: Sequence[object]) -> AnalysisResult:
        """Return the summary of a sample that has already been validated."""
        values, missing_count = parse_numeric_sample(data, missing=self.missing)
        warnings: list[str] = []
        mean = _number(Mean().execute(values), "mean")
        median = _number(Median().execute(values), "median")
        spread = Range().execute(values)
        quarters = IQR().execute(values)
        mad = _number(MAD().execute(values), "mad")
        population_variance = _number(
            Variance(kind=VarianceKind.POPULATION).execute(values),
            "variance",
        )
        population_sd = _number(
            StandardDeviation(kind=VarianceKind.POPULATION).execute(values),
            "standard_deviation",
        )
        sample_variance = _optional_number(
            values,
            Variance(kind=VarianceKind.SAMPLE),
            "variance",
            warnings,
            "Sample variance is undefined for fewer than 2 observations.",
        )
        sample_sd = _optional_number(
            values,
            StandardDeviation(kind=VarianceKind.SAMPLE),
            "standard_deviation",
            warnings,
            "Sample standard deviation is undefined for fewer than 2 observations.",
        )
        skewness = _optional_number(
            values,
            Skewness(kind=SkewnessKind.MOMENT),
            "skewness",
            warnings,
            "Moment skewness is undefined for this sample.",
        )
        kurtosis = _optional_number(
            values,
            Kurtosis(kind=KurtosisKind.EXCESS),
            "kurtosis",
            warnings,
            "Excess kurtosis is undefined for this sample.",
        )
        modes = Mode().execute(values)
        return numeric_result(
            self.name,
            count=len(values),
            missing_count=missing_count,
            missing=self.missing,
            warnings=warnings,
            statistics={
                "mean": mean,
                "median": median,
                "minimum": _number(spread, "minimum"),
                "q1": _number(quarters, "q1"),
                "q3": _number(quarters, "q3"),
                "maximum": _number(spread, "maximum"),
                "range": _number(spread, "range"),
                "iqr": _number(quarters, "iqr"),
                "mad": mad,
                "population_variance": population_variance,
                "population_standard_deviation": population_sd,
                "sample_variance": sample_variance,
                "sample_standard_deviation": sample_sd,
                "skewness": skewness,
                "skewness_kind": SkewnessKind.MOMENT.value,
                "kurtosis": kurtosis,
                "kurtosis_kind": KurtosisKind.EXCESS.value,
                "modes": list(_sequence(modes, "modes")),
                "mode_frequency": _number(modes, "frequency"),
                "method": QUANTILE_METHOD,
            },
        )


def _optional_number(
    values: Sequence[int | float],
    algorithm: Algorithm[Sequence[object], AnalysisResult],
    key: str,
    warnings: list[str],
    message: str,
) -> int | float | None:
    try:
        return _number(algorithm.execute(values), key)
    except ValidationError:
        warnings.append(message)
        return None


def _number(result: AnalysisResult, key: str) -> int | float:
    value = result.metadata[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{key} was not a real number", field=key)
    return value


def _sequence(result: AnalysisResult, key: str) -> Sequence[object]:
    value = result.metadata[key]
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise ValidationError(f"{key} was not a sequence", field=key)
    return value
