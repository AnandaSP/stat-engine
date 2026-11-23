"""Method-of-moments point estimates."""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.estimation._estimators import method_of_moments
from stat_engine.estimation._family import ParametricFamily, require_family
from stat_engine.estimation._interval import point_estimate_result
from stat_engine.estimation._sample import (
    require_bernoulli_sample,
    require_numeric_sample,
)

_ASSUMPTIONS = {
    ParametricFamily.NORMAL: (
        "Sample moments estimate normal population moments.",
        "Observations are treated as an independent sample.",
    ),
    ParametricFamily.EXPONENTIAL: (
        "The sample mean matches the exponential scale parameter.",
    ),
    ParametricFamily.POISSON: (
        "The sample mean estimates the Poisson rate.",
    ),
    ParametricFamily.BERNOULLI: (
        "The sample mean estimates the success probability.",
    ),
}


class MethodOfMoments(Algorithm[object, AnalysisResult]):
    """Match sample moments to parametric population moments."""

    name = "method_of_moments"

    def __init__(self, family: ParametricFamily) -> None:
        self.family = require_family(family)

    def validate(self, data: object) -> None:
        self._parse(data)

    def execute(self, data: object) -> AnalysisResult:
        values = self._parse(data)
        estimates = method_of_moments(self.family, values)
        return point_estimate_result(
            self.name,
            estimates=estimates,
            sample_size=len(values),
            method="method_of_moments",
            assumptions=_ASSUMPTIONS[self.family],
        )

    def _parse(self, data: object) -> list[float]:
        if self.family is ParametricFamily.BERNOULLI:
            binary, _missing = require_bernoulli_sample(data)
            return [float(value) for value in binary]
        minimum = 2 if self.family is ParametricFamily.NORMAL else 1
        values, _missing = require_numeric_sample(data, min_size=minimum)
        return values
