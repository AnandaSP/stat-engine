"""Wilcoxon signed-rank test for paired or one-sample differences.

Without ties or zero differences and with at most 50 observations, the
p-value uses the exact convolution null for ``R+``. Otherwise the p-value
uses a normal approximation with tie correction. SciPy is not called at
runtime; chi-square or normal tails come from in-repo distributions.
"""

from __future__ import annotations

import math
from enum import Enum

from stat_engine.core.errors import ValidationError
from stat_engine.core.results import StatisticalTestResult
from stat_engine.distributions.continuous.normal import Normal
from stat_engine.estimation._sample import require_numeric_sample
from stat_engine.hypothesis_testing._base import HypothesisTest
from stat_engine.hypothesis_testing._hypothesis import Alternative
from stat_engine.hypothesis_testing._result import hypothesis_test_result
from stat_engine.hypothesis_testing.nonparametric._ranks import average_ranks
from stat_engine.hypothesis_testing.nonparametric._sample import require_paired_samples
from stat_engine.hypothesis_testing.nonparametric._wilcoxon_null import (
    wilcoxon_exact_p_value,
)


class ZeroMethod(Enum):
    """How zero differences are treated (Wilcoxon convention)."""

    WILCOX = "wilcox"
    PRATT = "pratt"
    ZSPLIT = "zsplit"


class WilcoxonSignedRankTest(HypothesisTest):
    """Wilcoxon signed-rank test for paired differences.

    ``data`` may be a single sequence of differences or a pair
    ``(first, second)`` of equal-length samples. Zeros are dropped by default
    (``ZeroMethod.WILCOX``). With at most 50 non-zero differences and no ties,
    the p-value is exact; otherwise a normal approximation with tie correction
    is used (optionally with continuity correction).
    """

    name = "wilcoxon_signed_rank"

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        alternative: Alternative = Alternative.TWO_SIDED,
        zero_method: ZeroMethod = ZeroMethod.WILCOX,
        correction: bool = False,
    ) -> None:
        super().__init__(alpha=alpha, alternative=alternative)
        if not isinstance(zero_method, ZeroMethod):
            raise ValidationError(
                "zero_method must be a ZeroMethod",
                field="zero_method",
            )
        if zero_method is not ZeroMethod.WILCOX:
            raise ValidationError(
                "only ZeroMethod.WILCOX is currently supported",
                field="zero_method",
            )
        self.zero_method = zero_method
        self.correction = correction

    def validate(self, data: object) -> None:
        _parse_wilcoxon_input(data, zero_method=self.zero_method, validate_only=True)

    def execute(self, data: object) -> StatisticalTestResult:
        differences, missing, zero_count = _parse_wilcoxon_input(
            data,
            zero_method=self.zero_method,
            validate_only=False,
        )
        warnings: list[str] = []
        if missing:
            noun = "value" if missing == 1 else "values"
            warnings.append(f"Omitted {missing} missing {noun} before testing.")

        nonzero = [value for value in differences if value != 0.0]
        if not nonzero:
            raise ValidationError(
                "no non-zero differences remain after zero handling",
                field="data",
            )

        absolute_ranks, tie_sizes = average_ranks([abs(value) for value in nonzero])
        pairs = zip(absolute_ranks, nonzero, strict=True)
        r_plus = sum(rank for rank, value in pairs if value > 0)
        pairs = zip(absolute_ranks, nonzero, strict=True)
        r_minus = sum(rank for rank, value in pairs if value < 0)
        count = len(nonzero)
        has_ties = bool(tie_sizes)

        if self.zero_method is ZeroMethod.WILCOX and zero_count:
            warnings.append(
                f"Dropped {zero_count} zero difference(s) (Wilcox convention).",
            )

        method = _choose_wilcoxon_method(count, has_ties, zero_count)
        alt_text = self.alternative.value

        if method == "exact":
            p_value = wilcoxon_exact_p_value(r_plus, count, alternative=alt_text)
            warnings.append("Exact signed-rank null distribution (no ties or zeros).")
        else:
            p_value, _z_statistic = _wilcoxon_asymptotic_p_value(
                r_plus,
                count,
                tie_sizes,
                zero_count=zero_count if self.zero_method is ZeroMethod.PRATT else 0,
                correction=self.correction,
                alternative=alt_text,
            )
            if has_ties or zero_count:
                warnings.append(
                    "Ties and/or zeros present; p-value uses the normal "
                    "approximation with tie correction.",
                )
            if count > 50:
                warnings.append(
                    "Sample size exceeds exact-test limit; normal approximation used.",
                )

        if self.alternative is Alternative.TWO_SIDED:
            statistic = min(r_plus, r_minus)
        else:
            statistic = r_plus

        return hypothesis_test_result(
            self.name,
            null_hypothesis=(
                "The distribution of differences is symmetric about zero."
            ),
            alternative=self.alternative,
            alpha=self.alpha,
            p_value=p_value,
            statistic=float(statistic),
            sample_size=len(differences),
            assumptions=(
                "Differences are independent and identically distributed.",
                "The distribution of differences is symmetric under the null.",
            ),
            diagnostics={
                "r_plus": r_plus,
                "r_minus": r_minus,
                "nonzero_count": count,
                "zero_differences": zero_count,
                "p_value_method": method,
                "zero_method": self.zero_method.value,
                "correction": self.correction,
            },
            warnings=warnings,
        )


def _parse_wilcoxon_input(
    data: object,
    *,
    zero_method: ZeroMethod,
    validate_only: bool,
) -> tuple[list[float], int, int]:
    if isinstance(data, tuple) and len(data) == 2:
        first, second, missing = require_paired_samples(data[0], data[1], min_size=1)
        differences = [left - right for left, right in zip(first, second, strict=True)]
    else:
        differences, missing = require_numeric_sample(data, min_size=1, field="data")

    zero_count = sum(1 for value in differences if value == 0.0)
    if validate_only:
        return [], 0, zero_count
    return differences, missing, zero_count


def _choose_wilcoxon_method(count: int, has_ties: bool, zero_count: int) -> str:
    if has_ties or zero_count:
        return "asymptotic"
    if count > 50:
        return "asymptotic"
    return "exact"


def _wilcoxon_asymptotic_p_value(
    r_plus: float,
    count: int,
    tie_sizes: list[int],
    *,
    zero_count: int,
    correction: bool,
    alternative: str,
) -> tuple[float, float]:
    mean = count * (count + 1) / 4.0
    variance_sum = count * (count + 1) * (2 * count + 1)
    if zero_count:
        mean -= zero_count * (zero_count + 1) / 4.0
        variance_sum -= zero_count * (zero_count + 1) * (2 * zero_count + 1)
    tie_adjustment = sum(size**3 - size for size in tie_sizes) / 2.0
    variance_sum -= tie_adjustment
    std_error = math.sqrt(variance_sum / 24.0)
    if std_error == 0.0:
        if r_plus == mean:
            return 1.0, 0.0
        return 0.0, math.copysign(1.0e100, r_plus - mean)
    z_score = (r_plus - mean) / std_error
    if correction:
        if alternative == "greater":
            z_score -= 0.5 / std_error
        elif alternative == "less":
            z_score += 0.5 / std_error
        else:
            z_score -= math.copysign(0.5 / std_error, z_score)
    p_value = _wilcoxon_normal_p_value(z_score, alternative)
    return p_value, z_score


def _wilcoxon_normal_p_value(z_score: float, alternative: str) -> float:
    if alternative == "greater":
        return _normal_sf(z_score)
    if alternative == "less":
        return Normal().cdf(z_score)
    return min(1.0, 2.0 * _normal_sf(abs(z_score)))


def _normal_sf(z_score: float) -> float:
    return 1.0 - Normal().cdf(z_score)