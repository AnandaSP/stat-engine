"""Mann-Whitney U test for two independent samples."""

from __future__ import annotations

import math

from stat_engine.core.errors import ValidationError
from stat_engine.core.results import StatisticalTestResult
from stat_engine.estimation._sample import require_numeric_sample, require_two_samples
from stat_engine.hypothesis_testing._base import HypothesisTest
from stat_engine.hypothesis_testing._hypothesis import Alternative
from stat_engine.hypothesis_testing._result import hypothesis_test_result
from stat_engine.hypothesis_testing.nonparametric._mann_whitney_null import (
    mann_whitney_exact_sf,
)
from stat_engine.hypothesis_testing.nonparametric._ranks import average_ranks


class MannWhitneyUTest(HypothesisTest):
    """Mann-Whitney U (Wilcoxon rank-sum) test for two independent samples.

    ``data`` is ``(first, second)``. Missing values are omitted. With no ties
    and both sample sizes at most eight, the p-value uses the exact null
    distribution of ``U``; otherwise a normal approximation with tie correction
    and optional continuity correction (default on), following common
    statistical software conventions.
    """

    name = "mann_whitney_u"

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        alternative: Alternative = Alternative.TWO_SIDED,
        use_continuity: bool = True,
    ) -> None:
        super().__init__(alpha=alpha, alternative=alternative)
        self.use_continuity = use_continuity

    def validate(self, data: object) -> None:
        if not isinstance(data, tuple) or len(data) != 2:
            raise ValidationError(
                "data must be a pair of numeric samples",
                field="data",
            )
        require_two_samples(data[0], data[1], min_size=1)

    def execute(self, data: object) -> StatisticalTestResult:
        if not isinstance(data, tuple) or len(data) != 2:
            raise ValidationError(
                "data must be a pair of numeric samples",
                field="data",
            )
        first, missing_first = require_numeric_sample(
            data[0],
            min_size=1,
            field="first",
        )
        second, missing_second = require_numeric_sample(
            data[1],
            min_size=1,
            field="second",
        )
        warnings: list[str] = []
        missing_total = missing_first + missing_second
        if missing_total:
            noun = "value" if missing_total == 1 else "values"
            warnings.append(f"Omitted {missing_total} missing {noun} before testing.")

        n_first = len(first)
        n_second = len(second)
        combined = [(value, 0) for value in first] + [(value, 1) for value in second]
        combined.sort(key=lambda pair: pair[0])
        values = [pair[0] for pair in combined]
        ranks, tie_sizes = average_ranks(values)

        rank_sum_first = sum(
            rank for rank, pair in zip(ranks, combined, strict=True) if pair[1] == 0
        )
        u_first = rank_sum_first - n_first * (n_first + 1) / 2.0
        u_second = n_first * n_second - u_first

        if self.alternative is Alternative.GREATER:
            u_used = u_first
            multiplier = 1
        elif self.alternative is Alternative.LESS:
            u_used = u_second
            multiplier = 1
        else:
            u_used = max(u_first, u_second)
            multiplier = 2

        tie_term = sum(size**3 - size for size in tie_sizes)
        has_ties = bool(tie_sizes)
        method = _choose_mann_whitney_method(n_first, n_second, has_ties)
        if has_ties and method == "exact":
            method = "asymptotic"
        if method == "exact":
            p_value = mann_whitney_exact_sf(int(u_used), n_first, n_second)
            warnings.append("P-value from the exact null distribution of U.")
        else:
            p_value = _mann_whitney_asymptotic_p_value(
                u_used,
                n_first,
                n_second,
                tie_term,
                continuity=self.use_continuity,
            )
            if has_ties:
                warnings.append(
                    "Ties are present; p-value uses the normal approximation "
                    "with tie correction, not an exact distribution.",
                )
            if n_first > 8 or n_second > 8:
                warnings.append(
                    "Sample sizes exceed the exact-test threshold; "
                    "normal approximation used.",
                )

        p_value = min(1.0, multiplier * p_value)

        return hypothesis_test_result(
            self.name,
            null_hypothesis=(
                "The two samples are drawn from the same continuous distribution."
            ),
            alternative=self.alternative,
            alpha=self.alpha,
            p_value=p_value,
            statistic=u_first,
            sample_size=n_first + n_second,
            assumptions=(
                "The two samples are independent.",
                "Observations are continuous or treated as ranks with tie handling.",
                "A location shift is assessed through the rank-sum statistic.",
            ),
            diagnostics={
                "u_first": u_first,
                "u_second": u_second,
                "rank_sum_first": rank_sum_first,
                "sample_size_first": n_first,
                "sample_size_second": n_second,
                "p_value_method": method,
                "use_continuity": self.use_continuity,
            },
            warnings=warnings,
            metadata={"test_statistic": "mann_whitney_u_for_first_sample"},
        )


def _choose_mann_whitney_method(n1: int, n2: int, has_ties: bool) -> str:
    if has_ties:
        return "asymptotic"
    if n1 > 8 or n2 > 8:
        return "asymptotic"
    return "exact"


def _mann_whitney_asymptotic_p_value(
    u_statistic: float,
    n1: int,
    n2: int,
    tie_term: float,
    *,
    continuity: bool,
) -> float:
    mean = n1 * n2 / 2.0
    total = n1 + n2
    if total < 2:
        return 1.0
    variance_factor = (total + 1) - tie_term / (total * (total - 1))
    std_error = math.sqrt(n1 * n2 / 12.0 * variance_factor)
    if std_error == 0.0:
        return 1.0 if u_statistic == mean else 0.0
    numerator = u_statistic - mean
    if continuity:
        numerator -= 0.5
    z_score = numerator / std_error
    return _normal_sf(z_score)


def _normal_sf(z_score: float) -> float:
    return 0.5 * math.erfc(z_score / math.sqrt(2.0))