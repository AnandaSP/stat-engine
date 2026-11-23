"""Wilson score interval for a binomial proportion."""

from __future__ import annotations

import math

from stat_engine.core.algorithm import StatisticalAlgorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import ConfidenceInterval, StatisticalTestResult
from stat_engine.distributions.continuous.normal import standard_normal_ppf
from stat_engine.estimation._interval import confidence_interval_result
from stat_engine.estimation._sample import require_bernoulli_sample


class ProportionCI(StatisticalAlgorithm[object]):
    """Wilson score confidence interval for a population proportion."""

    name = "proportion_ci"

    def __init__(self, *, level: float = 0.95) -> None:
        self.level = _require_level(level)

    def validate(self, data: object) -> None:
        require_bernoulli_sample(data)

    def execute(self, data: object) -> StatisticalTestResult:
        values, _missing = require_bernoulli_sample(data)
        n = len(values)
        successes = sum(values)
        proportion = successes / n
        z = standard_normal_ppf(0.5 + self.level / 2.0)
        denominator = 1.0 + z**2 / n
        center = (proportion + z**2 / (2 * n)) / denominator
        margin = (
            z
            * math.sqrt(proportion * (1.0 - proportion) / n + z**2 / (4 * n**2))
            / denominator
        )
        interval = ConfidenceInterval(
            lower=max(0.0, center - margin),
            upper=min(1.0, center + margin),
            level=self.level,
        )
        standard_error = math.sqrt(proportion * (1.0 - proportion) / n)
        return confidence_interval_result(
            self.name,
            estimate=proportion,
            interval=interval,
            sample_size=n,
            standard_error=standard_error,
            assumptions=(
                "Observations are independent Bernoulli trials with a common "
                "success probability.",
            ),
            method="wilson_score",
            metadata={"successes": successes},
        )


def _require_level(level: object) -> float:
    if isinstance(level, bool) or not isinstance(level, (int, float)):
        raise ValidationError("level must be a real number", field="level")
    if not 0.0 < float(level) < 1.0:
        raise ValidationError("level must be between 0 and 1", field="level")
    return float(level)
