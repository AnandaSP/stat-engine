"""One-way repeated-measures ANOVA."""

from __future__ import annotations

from stat_engine.core.results import StatisticalTestResult
from stat_engine.hypothesis_testing._base import HypothesisTest
from stat_engine.hypothesis_testing._hypothesis import Alternative
from stat_engine.hypothesis_testing._result import hypothesis_test_result
from stat_engine.hypothesis_testing.multi_group._anova import (
    anova_reportable_f,
    repeated_measures_one_way,
)
from stat_engine.hypothesis_testing.nonparametric._sample import (
    require_equal_length_groups,
)


class RepeatedMeasuresAnova(HypothesisTest):
    """Repeated-measures ANOVA for one within-subject factor.

    ``data`` is a tuple of subject rows; each row is the numeric responses in
    every condition for that subject. Conditions are columns with the same
    number of subjects in each row.
    """

    name = "repeated_measures_anova"

    def __init__(self, *, alpha: float = 0.05) -> None:
        super().__init__(alpha=alpha, alternative=Alternative.TWO_SIDED)

    def validate(self, data: object) -> None:
        require_equal_length_groups(data, min_groups=2, min_size=2)

    def execute(self, data: object) -> StatisticalTestResult:
        matrix, missing = require_equal_length_groups(
            data,
            min_groups=2,
            min_size=2,
        )
        warnings: list[str] = []
        if missing:
            warnings.append(f"Omitted {missing} missing values before testing.")
        subjects = len(matrix[0])
        subject_rows = [
            [matrix[col][subject] for col in range(len(matrix))]
            for subject in range(subjects)
        ]
        table = repeated_measures_one_way(subject_rows)
        statistic, p_value = anova_reportable_f(table["f_statistic"], table["p_value"])
        return hypothesis_test_result(
            self.name,
            null_hypothesis="Condition means are equal across repeated measures.",
            alternative=self.alternative,
            alpha=self.alpha,
            p_value=p_value,
            statistic=statistic,
            degrees_of_freedom=(table["df_conditions"], table["df_error"]),
            sample_size=int(table["sample_size"]),
            assumptions=(
                "Subjects are independent; conditions are repeated on each subject.",
                "Sphericity is assumed for the univariate F reference.",
            ),
            diagnostics={
                "ss_conditions": table["ss_conditions"],
                "ss_subjects": table["ss_subjects"],
                "ss_error": table["ss_error"],
                "n_subjects": subjects,
                "n_conditions": len(matrix),
                "p_value_method": "f_distribution",
            },
            warnings=warnings,
        )