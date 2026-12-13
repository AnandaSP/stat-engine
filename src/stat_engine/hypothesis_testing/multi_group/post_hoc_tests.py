"""Tukey HSD post hoc comparisons after one-way ANOVA."""

from __future__ import annotations

import math

from stat_engine.core.errors import ValidationError
from stat_engine.core.results import StatisticalTestResult
from stat_engine.hypothesis_testing._base import HypothesisTest
from stat_engine.hypothesis_testing._hypothesis import Alternative
from stat_engine.hypothesis_testing._result import hypothesis_test_result
from stat_engine.hypothesis_testing.multi_group._anova import (
    one_way_anova_table,
    tukey_kramer_tables,
)
from stat_engine.hypothesis_testing.multi_group._studentized_range import (
    studentized_range_sf,
)
from stat_engine.hypothesis_testing.nonparametric._sample import require_grouped_samples


class PostHocTests(HypothesisTest):
    """Tukey-Kramer honestly significant difference comparisons.

    ``data`` is the same tuple-of-groups input as :class:`OneWayAnova`.
    Pairwise mean differences, standard errors, and Tukey-adjusted p-values
    are returned in ``diagnostics["pairwise"]``. Because post-hoc comparisons
    evaluate a family of pairwise contrasts rather than one pre-specified
    hypothesis, ``p_value`` on the result is ``None``; ``statistic`` is the
    largest pairwise ``|difference| / SE`` and ``diagnostics["min_pairwise_p_value"]``
    records the smallest pairwise p-value for reference.

    Tail probabilities for the studentized range use a fixed-seed Monte Carlo
    estimator (not ``scipy.stats``).
    """

    name = "post_hoc_tests"

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        monte_carlo_replicates: int = 60_000,
    ) -> None:
        super().__init__(alpha=alpha, alternative=Alternative.TWO_SIDED)
        if monte_carlo_replicates < 10_000:
            raise ValidationError(
                "monte_carlo_replicates must be at least 10000",
                field="monte_carlo_replicates",
            )
        self.monte_carlo_replicates = monte_carlo_replicates

    def validate(self, data: object) -> None:
        require_grouped_samples(data, min_groups=2, min_size=2)

    def execute(self, data: object) -> StatisticalTestResult:
        groups, missing = require_grouped_samples(data, min_groups=2, min_size=2)
        warnings: list[str] = []
        if missing:
            warnings.append(f"Omitted {missing} missing values before testing.")
        summary = one_way_anova_table(groups)
        means, sizes, mse, error_df = tukey_kramer_tables(groups)
        treatments = len(groups)
        if summary["ms_within"] <= 0 or not math.isfinite(mse):
            raise ValidationError(
                "mean square error is not positive; Tukey HSD is undefined",
                field="data",
            )
        uniform = len(set(sizes)) == 1
        if uniform:
            standard_error = math.sqrt(2.0 * mse / sizes[0])
        else:
            warnings.append(
                "Unequal group sizes; Tukey-Kramer standard errors are used.",
            )

        pairwise: list[dict[str, float]] = []
        max_ratio = 0.0
        minimum_p = 1.0
        for first in range(treatments):
            for second in range(treatments):
                if first == second:
                    continue
                difference = means[first] - means[second]
                if uniform:
                    se = standard_error
                else:
                    inv_sum = 1.0 / sizes[first] + 1.0 / sizes[second]
                    se = math.sqrt(mse * inv_sum / 2.0)
                ratio = abs(difference) / se if se > 0 else float("inf")
                p_value = studentized_range_sf(
                    ratio,
                    treatments,
                    error_df,
                    replicates=self.monte_carlo_replicates,
                )
                if math.isfinite(ratio):
                    max_ratio = max(max_ratio, ratio)
                minimum_p = min(minimum_p, p_value)
                pairwise.append(
                    {
                        "first": float(first),
                        "second": float(second),
                        "difference": difference,
                        "standard_error": se,
                        "q_ratio": ratio,
                        "p_value": p_value,
                    }
                )

        warnings.append(
            "Studentized-range tail probabilities use Monte Carlo estimation.",
        )

        return hypothesis_test_result(
            self.name,
            null_hypothesis="All pairwise mean differences are zero.",
            alternative=self.alternative,
            alpha=self.alpha,
            p_value=None,
            statistic=max_ratio,
            degrees_of_freedom=(float(treatments), error_df),
            sample_size=int(summary["sample_size"]),
            assumptions=(
                "The one-way ANOVA mean square error estimates a common variance.",
                "Groups are independent and normally distributed.",
            ),
            diagnostics={
                "pairwise": pairwise,
                "min_pairwise_p_value": minimum_p,
                "mean_square_error": mse,
                "monte_carlo_replicates": self.monte_carlo_replicates,
            },
            warnings=warnings,
            metadata={"method": "tukey_kramer"},
            interpretation=(
                "Tukey-Kramer pairwise comparisons are reported in "
                "diagnostics['pairwise']; no single omnibus p_value is set."
            ),
        )