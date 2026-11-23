"""Sign test for paired differences.

Zero differences are excluded. The p-value is the exact two-sided or
one-sided binomial test on positive signs among remaining trials.
"""

from __future__ import annotations

from stat_engine.core.errors import ValidationError
from stat_engine.core.results import StatisticalTestResult
from stat_engine.estimation._sample import require_numeric_sample
from stat_engine.hypothesis_testing._base import HypothesisTest
from stat_engine.hypothesis_testing._hypothesis import (
    exact_binomial_p_value,
)
from stat_engine.hypothesis_testing._result import hypothesis_test_result
from stat_engine.hypothesis_testing.nonparametric._sample import require_paired_samples


class SignTest(HypothesisTest):
    """Exact sign test on paired differences.

    ``data`` may be paired samples ``(first, second)`` or one sequence of
    differences. Zero differences are excluded. Under the null, positive and
    negative signs are equally likely; the p-value is an exact binomial test
    on the number of positive signs among non-zero differences.
    """

    name = "sign_test"

    def validate(self, data: object) -> None:
        _sign_differences(data, validate_only=True)

    def execute(self, data: object) -> StatisticalTestResult:
        differences, missing, positives, negatives, zeros = _sign_differences(
            data,
            validate_only=False,
        )
        warnings: list[str] = []
        if missing:
            noun = "value" if missing == 1 else "values"
            warnings.append(f"Omitted {missing} missing {noun} before testing.")

        trials = positives + negatives
        if trials == 0:
            raise ValidationError(
                "no non-zero differences remain for the sign test",
                field="data",
            )
        if zeros:
            warnings.append(f"Excluded {zeros} zero difference(s) from the test.")

        p_value = exact_binomial_p_value(
            positives,
            trials,
            0.5,
            alternative=self.alternative,
        )
        statistic = float(positives)

        return hypothesis_test_result(
            self.name,
            null_hypothesis=(
                "Positive and negative differences are equally likely (median 0)."
            ),
            alternative=self.alternative,
            alpha=self.alpha,
            p_value=p_value,
            statistic=statistic,
            sample_size=len(differences),
            assumptions=(
                "Differences are independent.",
                "Zero differences provide no information and are excluded.",
            ),
            diagnostics={
                "positive_signs": positives,
                "negative_signs": negatives,
                "zero_differences": zeros,
                "nonzero_trials": trials,
                "p_value_method": "exact_binomial",
            },
            warnings=warnings,
        )


def _sign_differences(
    data: object,
    *,
    validate_only: bool,
) -> tuple[list[float], int, int, int, int]:
    if isinstance(data, tuple) and len(data) == 2:
        first, second, missing = require_paired_samples(data[0], data[1], min_size=1)
        differences = [left - right for left, right in zip(first, second, strict=True)]
    else:
        differences, missing = require_numeric_sample(data, min_size=1, field="data")

    positives = sum(1 for value in differences if value > 0.0)
    negatives = sum(1 for value in differences if value < 0.0)
    zeros = sum(1 for value in differences if value == 0.0)
    if validate_only:
        return [], 0, positives, negatives, zeros
    return differences, missing, positives, negatives, zeros