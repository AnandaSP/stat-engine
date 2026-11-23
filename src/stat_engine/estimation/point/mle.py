"""Maximum likelihood point estimates for parametric families."""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.estimation._estimators import maximum_likelihood, mle_standard_errors
from stat_engine.estimation._family import ParametricFamily, require_family
from stat_engine.estimation._interval import point_estimate_result
from stat_engine.estimation._sample import (
    require_bernoulli_sample,
    require_numeric_sample,
)

_FAMILY_ASSUMPTIONS = {
    ParametricFamily.NORMAL: (
        "Observations are an independent sample from a normal distribution.",
    ),
    ParametricFamily.EXPONENTIAL: (
        "Observations are an independent exponential sample.",
    ),
    ParametricFamily.POISSON: (
        "Observations are independent Poisson counts.",
    ),
    ParametricFamily.BERNOULLI: (
        "Observations are independent Bernoulli trials coded as 0 or 1.",
    ),
}


class MLE(Algorithm[object, AnalysisResult]):
    """Return maximum likelihood estimates for a chosen parametric family."""

    name = "mle"

    def __init__(self, family: ParametricFamily) -> None:
        self.family = require_family(family)

    def validate(self, data: object) -> None:
        self._parse(data)

    def execute(self, data: object) -> AnalysisResult:
        values = self._parse(data)
        estimates = maximum_likelihood(self.family, values)
        standard_errors = mle_standard_errors(self.family, values, estimates)
        return point_estimate_result(
            self.name,
            estimates=estimates,
            sample_size=len(values),
            method="maximum_likelihood",
            assumptions=_FAMILY_ASSUMPTIONS[self.family],
            standard_errors=standard_errors,
        )

    def _parse(self, data: object) -> list[float]:
        if self.family is ParametricFamily.BERNOULLI:
            binary, _missing = require_bernoulli_sample(data)
            return [float(value) for value in binary]
        values, _missing = require_numeric_sample(data, min_size=1)
        return values
