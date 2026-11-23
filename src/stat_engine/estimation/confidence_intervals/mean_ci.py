"""Two-sided confidence interval for a population mean."""

from __future__ import annotations

import math

from stat_engine.core.algorithm import StatisticalAlgorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import ConfidenceInterval, StatisticalTestResult
from stat_engine.distributions.continuous.student_t import StudentT
from stat_engine.estimation._interval import confidence_interval_result
from stat_engine.estimation._sample import require_numeric_sample


class MeanCI(StatisticalAlgorithm[object]):
    """Student ``t`` interval for a normal population mean.

    Uses the sample mean and sample standard deviation with ``n - 1``
    degrees of freedom. This is a confidence interval procedure, not a
    hypothesis test.
    """

    name = "mean_ci"

    def __init__(self, *, level: float = 0.95) -> None:
        self.level = _require_level(level)

    def validate(self, data: object) -> None:
        require_numeric_sample(data, min_size=2)

    def execute(self, data: object) -> StatisticalTestResult:
        values, _missing = require_numeric_sample(data, min_size=2)
        n = len(values)
        mean = sum(values) / n
        variance = sum((value - mean) ** 2 for value in values) / (n - 1)
        std_error = math.sqrt(variance / n)
        df = n - 1
        critical = StudentT(df).ppf(0.5 + self.level / 2.0)
        margin = critical * std_error
        interval = ConfidenceInterval(
            lower=mean - margin,
            upper=mean + margin,
            level=self.level,
        )
        return confidence_interval_result(
            self.name,
            estimate=mean,
            interval=interval,
            sample_size=n,
            standard_error=std_error,
            assumptions=(
                "Observations are an independent random sample.",
                "The population is normally distributed or the sample is large.",
            ),
            method="student_t_mean_interval",
            metadata={"degrees_of_freedom": df},
        )


def _require_level(level: object) -> float:
    if isinstance(level, bool) or not isinstance(level, (int, float)):
        raise ValidationError("level must be a real number", field="level")
    if not 0.0 < float(level) < 1.0:
        raise ValidationError("level must be between 0 and 1", field="level")
    return float(level)
