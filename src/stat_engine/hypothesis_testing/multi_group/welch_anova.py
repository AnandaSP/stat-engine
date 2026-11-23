"""Welch one-way ANOVA for unequal variances."""

from __future__ import annotations

from stat_engine.core.results import StatisticalTestResult
from stat_engine.hypothesis_testing._base import HypothesisTest
from stat_engine.hypothesis_testing._hypothesis import Alternative
from stat_engine.hypothesis_testing._result import hypothesis_test_result
from stat_engine.hypothesis_testing.multi_group._anova import welch_anova_table
from stat_engine.hypothesis_testing.nonparametric._sample import require_grouped_samples


class WelchAnova(HypothesisTest):
    """Welch's one-way ANOVA without assuming homoscedasticity.

    Each group needs at least two observations so the sample variance is
    defined. The p-value uses Welch-adjusted :class:`FDistribution` degrees
    of freedom.
    """

    name = "welch_anova"

    def __init__(self, *, alpha: float = 0.05) -> None:
        super().__init__(alpha=alpha, alternative=Alternative.TWO_SIDED)

    def validate(self, data: object) -> None:
        require_grouped_samples(data, min_groups=2, min_size=2)

    def execute(self, data: object) -> StatisticalTestResult:
        groups, missing = require_grouped_samples(data, min_groups=2, min_size=2)
        warnings: list[str] = []
        if missing:
            warnings.append(f"Omitted {missing} missing values before testing.")
        table = welch_anova_table(groups)
        return hypothesis_test_result(
            self.name,
            null_hypothesis="All group means are equal (Welch weights).",
            alternative=self.alternative,
            alpha=self.alpha,
            p_value=table["p_value"],
            statistic=table["f_statistic"],
            degrees_of_freedom=(table["df_between"], table["df_within"]),
            sample_size=int(table["sample_size"]),
            assumptions=(
                "Groups are independent.",
                "Group means are compared with inverse-variance weights.",
            ),
            diagnostics={
                "weighted_grand_mean": table["weighted_mean"],
                "lambda_term": table["lambda_term"],
                "group_sizes": [len(group) for group in groups],
                "p_value_method": "welch_f_approximation",
            },
            warnings=warnings,
        )