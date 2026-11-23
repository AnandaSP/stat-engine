"""Confidence interval for the difference of two population means."""

from __future__ import annotations

import math

from stat_engine.core.algorithm import StatisticalAlgorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import ConfidenceInterval, StatisticalTestResult
from stat_engine.distributions.continuous.student_t import StudentT
from stat_engine.estimation._interval import confidence_interval_result
from stat_engine.estimation._sample import require_two_samples


class DifferenceMeansCI(StatisticalAlgorithm[tuple[object, object]]):
    """Welch-style interval for ``mu_1 - mu_2`` without a hypothesis test."""

    name = "difference_means_ci"

    def __init__(self, *, level: float = 0.95) -> None:
        self.level = _require_level(level)

    def validate(self, data: tuple[object, object]) -> None:
        require_two_samples(data[0], data[1], min_size=2)

    def execute(self, data: tuple[object, object]) -> StatisticalTestResult:
        first, second = require_two_samples(data[0], data[1], min_size=2)
        mean_one = sum(first) / len(first)
        mean_two = sum(second) / len(second)
        var_one = sum((value - mean_one) ** 2 for value in first) / (len(first) - 1)
        var_two = sum((value - mean_two) ** 2 for value in second) / (len(second) - 1)
        difference = mean_one - mean_two
        std_error = math.sqrt(var_one / len(first) + var_two / len(second))
        numerator = (var_one / len(first) + var_two / len(second)) ** 2
        denominator = (
            (var_one / len(first)) ** 2 / (len(first) - 1)
            + (var_two / len(second)) ** 2 / (len(second) - 1)
        )
        df = numerator / denominator
        critical = StudentT(df).ppf(0.5 + self.level / 2.0)
        margin = critical * std_error
        interval = ConfidenceInterval(
            lower=difference - margin,
            upper=difference + margin,
            level=self.level,
        )
        return confidence_interval_result(
            self.name,
            estimate=difference,
            interval=interval,
            sample_size=len(first) + len(second),
            standard_error=std_error,
            assumptions=(
                "The two samples are independent.",
                "Welch's degrees-of-freedom approximation is used.",
            ),
            method="welch_mean_difference_interval",
            metadata={
                "degrees_of_freedom": df,
                "sample_size_first": len(first),
                "sample_size_second": len(second),
            },
        )


def _require_level(level: object) -> float:
    if isinstance(level, bool) or not isinstance(level, (int, float)):
        raise ValidationError("level must be a real number", field="level")
    if not 0.0 < float(level) < 1.0:
        raise ValidationError("level must be between 0 and 1", field="level")
    return float(level)
