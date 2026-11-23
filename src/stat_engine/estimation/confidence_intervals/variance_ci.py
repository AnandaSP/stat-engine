"""Chi-square interval for a normal population variance."""

from __future__ import annotations

from stat_engine.core.algorithm import StatisticalAlgorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import ConfidenceInterval, StatisticalTestResult
from stat_engine.distributions.continuous.chi_square import ChiSquare
from stat_engine.estimation._interval import confidence_interval_result
from stat_engine.estimation._sample import require_numeric_sample


class VarianceCI(StatisticalAlgorithm[object]):
    """Two-sided interval for ``sigma^2`` under normality."""

    name = "variance_ci"

    def __init__(self, *, level: float = 0.95) -> None:
        self.level = _require_level(level)

    def validate(self, data: object) -> None:
        require_numeric_sample(data, min_size=2)

    def execute(self, data: object) -> StatisticalTestResult:
        values, _missing = require_numeric_sample(data, min_size=2)
        n = len(values)
        mean = sum(values) / n
        sample_variance = sum((value - mean) ** 2 for value in values) / (n - 1)
        df = n - 1
        lower_quantile = (1.0 - self.level) / 2.0
        upper_quantile = 1.0 - lower_quantile
        chi = ChiSquare(df)
        lower = df * sample_variance / chi.ppf(upper_quantile)
        upper = df * sample_variance / chi.ppf(lower_quantile)
        interval = ConfidenceInterval(lower=lower, upper=upper, level=self.level)
        return confidence_interval_result(
            self.name,
            estimate=sample_variance,
            interval=interval,
            sample_size=n,
            standard_error=None,
            assumptions=(
                "Observations are an independent sample from a normal distribution.",
            ),
            method="chi_square_variance_interval",
            metadata={"degrees_of_freedom": df},
        )


def _require_level(level: object) -> float:
    if isinstance(level, bool) or not isinstance(level, (int, float)):
        raise ValidationError("level must be a real number", field="level")
    if not 0.0 < float(level) < 1.0:
        raise ValidationError("level must be between 0 and 1", field="level")
    return float(level)
