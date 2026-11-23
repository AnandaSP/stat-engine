"""Exact binomial test for a single proportion."""

from __future__ import annotations

from stat_engine.core.results import StatisticalTestResult
from stat_engine.estimation._sample import require_bernoulli_sample
from stat_engine.hypothesis_testing._base import HypothesisTest
from stat_engine.hypothesis_testing._hypothesis import (
    Alternative,
    exact_binomial_p_value,
)
from stat_engine.hypothesis_testing._result import hypothesis_test_result
from stat_engine.probability._probability import require_probability


class BinomialProportionTest(HypothesisTest):
    """Test ``H0: p = p0`` with an exact binomial p-value.

    ``data`` is a sequence of ``0`` and ``1``. The test statistic is the
    observed proportion of successes. ``degrees_of_freedom`` and
    ``confidence_interval`` are not reported for this exact test.
    """

    name = "binomial_proportion_test"

    def __init__(
        self,
        null_probability: float,
        *,
        alpha: float = 0.05,
        alternative: Alternative = Alternative.TWO_SIDED,
    ) -> None:
        super().__init__(alpha=alpha, alternative=alternative)
        self.null_probability = require_probability(
            null_probability,
            field="null_probability",
        )

    def validate(self, data: object) -> None:
        require_bernoulli_sample(data)

    def execute(self, data: object) -> StatisticalTestResult:
        values, missing = require_bernoulli_sample(data)
        warnings: list[str] = []
        if missing:
            warnings.append(f"Omitted {missing} missing values before testing.")
        trials = len(values)
        successes = sum(values)
        proportion = successes / trials
        p_value = exact_binomial_p_value(
            successes,
            trials,
            self.null_probability,
            alternative=self.alternative,
        )
        null_text = f"p = {self.null_probability}"
        return hypothesis_test_result(
            self.name,
            null_hypothesis=null_text,
            alternative=self.alternative,
            alpha=self.alpha,
            p_value=p_value,
            statistic=proportion,
            sample_size=trials,
            assumptions=(
                "Observations are independent Bernoulli trials.",
                "The success probability is constant across trials.",
            ),
            diagnostics={
                "successes": successes,
                "trials": trials,
                "null_probability": self.null_probability,
                "observed_proportion": proportion,
            },
            warnings=warnings,
        )