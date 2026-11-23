"""Leave-one-out jackknife replicates."""

from __future__ import annotations

from collections.abc import Callable

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.estimation._sample import require_numeric_sample


class Jackknife(Algorithm[object, AnalysisResult]):
    """Evaluate a statistic on every leave-one-out subsample.

    Supported ``data`` is a one-dimensional numeric sequence with at least
    two observations.
    """

    name = "jackknife"

    def __init__(
        self,
        *,
        statistic: Callable[[list[float]], float] | None = None,
    ) -> None:
        self.statistic = statistic or _mean

    def validate(self, data: object) -> None:
        require_numeric_sample(data, min_size=2)

    def execute(self, data: object) -> AnalysisResult:
        sample, missing = require_numeric_sample(data, min_size=2)
        warnings: tuple[str, ...] = ()
        if missing:
            warnings = (f"Omitted {missing} missing values before jackknife.",)
        n = len(sample)
        full = float(self.statistic(sample))
        replicates: list[float] = []
        for leave_out in range(n):
            subset = sample[:leave_out] + sample[leave_out + 1 :]
            replicates.append(float(self.statistic(subset)))
        pseudo = [n * full - (n - 1) * value for value in replicates]
        return AnalysisResult(
            algorithm_name=self.name,
            warnings=warnings,
            metadata={
                "evidence": {
                    "sample_size": n,
                    "observed_statistic": full,
                    "leave_one_out_statistics": tuple(replicates),
                    "jackknife_pseudovalues": tuple(pseudo),
                    "assumptions": (
                        "Jackknife subsamples leave out exactly one observation.",
                        "The statistic is defined on every leave-one-out subset.",
                    ),
                },
            },
        )


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)
