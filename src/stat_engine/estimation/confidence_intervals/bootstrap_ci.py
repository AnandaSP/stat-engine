"""Percentile bootstrap confidence interval."""

from __future__ import annotations

import random
from collections.abc import Callable

from stat_engine.core._rng import require_sample_size, resolve_generator
from stat_engine.core.algorithm import StatisticalAlgorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import ConfidenceInterval, StatisticalTestResult
from stat_engine.descriptive.quantile import linear_quantile
from stat_engine.estimation._interval import confidence_interval_result
from stat_engine.estimation._sample import require_numeric_sample


class BootstrapCI(StatisticalAlgorithm[object]):
    """Percentile bootstrap interval for a numeric statistic."""

    name = "bootstrap_ci"

    def __init__(
        self,
        *,
        level: float = 0.95,
        n_resamples: int = 2000,
        statistic: Callable[[list[float]], float] | None = None,
        generator: random.Random | None = None,
        seed: int | None = None,
    ) -> None:
        self.level = _require_level(level)
        self.n_resamples = require_sample_size(n_resamples, field="n_resamples")
        self.statistic = statistic or _mean
        self.generator = generator
        self.seed = seed

    def validate(self, data: object) -> None:
        require_numeric_sample(data, min_size=2)

    def execute(self, data: object) -> StatisticalTestResult:
        sample, missing = require_numeric_sample(data, min_size=2)
        rng, seeded, seed = resolve_generator(
            generator=self.generator,
            seed=self.seed,
        )
        warnings: list[str] = []
        if not seeded:
            warnings.append(
                "No seed or generator was supplied. The interval is not reproducible.",
            )
        if missing:
            warnings.append(f"Omitted {missing} missing values before bootstrapping.")
        n = len(sample)
        observed = float(self.statistic(sample))
        replicates: list[float] = []
        for _ in range(self.n_resamples):
            draw = [sample[rng.randrange(n)] for _ in range(n)]
            replicates.append(float(self.statistic(draw)))
        alpha = 1.0 - self.level
        lower = linear_quantile(replicates, alpha / 2.0)
        upper = linear_quantile(replicates, 1.0 - alpha / 2.0)
        interval = ConfidenceInterval(lower=lower, upper=upper, level=self.level)
        return confidence_interval_result(
            self.name,
            estimate=observed,
            interval=interval,
            sample_size=n,
            standard_error=None,
            assumptions=(
                "The sample is treated as the empirical population for resampling.",
                "The percentile method uses bootstrap quantiles of the statistic.",
            ),
            method="percentile_bootstrap",
            warnings=tuple(warnings),
            metadata={
                "n_resamples": self.n_resamples,
                "seeded": seeded,
                "seed": seed,
            },
        )


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _require_level(level: object) -> float:
    if isinstance(level, bool) or not isinstance(level, (int, float)):
        raise ValidationError("level must be a real number", field="level")
    if not 0.0 < float(level) < 1.0:
        raise ValidationError("level must be between 0 and 1", field="level")
    return float(level)
