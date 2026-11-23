"""One-way ANOVA F-test for independent groups."""

from __future__ import annotations

from stat_engine.core.results import StatisticalTestResult
from stat_engine.hypothesis_testing._base import HypothesisTest
from stat_engine.hypothesis_testing._hypothesis import Alternative
from stat_engine.hypothesis_testing._result import hypothesis_test_result
from stat_engine.hypothesis_testing.multi_group._anova import (
    anova_reportable_f,
    one_way_anova_table,
)
from stat_engine.hypothesis_testing.nonparametric._sample import require_grouped_samples


class OneWayAnova(HypothesisTest):
    """Classical one-way ANOVA with pooled within-group variance.

    ``data`` is a tuple of at least two independent numeric samples. The
    p-value is an upper tail of the in-repo :class:`FDistribution`.
    """

    name = "one_way_anova"

    def __init__(self, *, alpha: float = 0.05) -> None:
        super().__init__(alpha=alpha, alternative=Alternative.TWO_SIDED)

    def validate(self, data: object) -> None:
        require_grouped_samples(data, min_groups=2, min_size=1)

    def execute(self, data: object) -> StatisticalTestResult:
        groups, missing = require_grouped_samples(data, min_groups=2, min_size=1)
        warnings: list[str] = []
        if missing:
            warnings.append(f"Omitted {missing} missing values before testing.")
        table = one_way_anova_table(groups)
        statistic, p_value = anova_reportable_f(table["f_statistic"], table["p_value"])
        if statistic is None and table["p_value"] >= 1.0:
            warnings.append("Some groups are constant; the F statistic is undefined.")
        return hypothesis_test_result(
            self.name,
            null_hypothesis="All group means are equal.",
            alternative=self.alternative,
            alpha=self.alpha,
            p_value=p_value,
            statistic=statistic,
            degrees_of_freedom=(table["df_between"], table["df_within"]),
            sample_size=int(table["sample_size"]),
            assumptions=(
                "Groups are independent random samples.",
                "Within-group errors are normal with a common variance.",
            ),
            diagnostics={
                "ss_between": table["ss_between"],
                "ss_within": table["ss_within"],
                "ms_between": table["ms_between"],
                "ms_within": table["ms_within"],
                "group_sizes": [len(group) for group in groups],
                "p_value_method": "f_distribution",
            },
            warnings=warnings,
        )