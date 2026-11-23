"""Balanced two-way ANOVA with interaction."""

from __future__ import annotations

from stat_engine.core.errors import ValidationError
from stat_engine.core.results import StatisticalTestResult
from stat_engine.estimation._sample import require_numeric_sample
from stat_engine.hypothesis_testing._base import HypothesisTest
from stat_engine.hypothesis_testing._hypothesis import Alternative
from stat_engine.hypothesis_testing._result import hypothesis_test_result
from stat_engine.hypothesis_testing.multi_group._anova import (
    anova_reportable_f,
    two_way_balanced_anova,
)


class TwoWayAnova(HypothesisTest):
    """Balanced two-way factorial ANOVA.

    ``data`` must be ``(values, factor_a, factor_b)`` with equal-length
    sequences. Every combination of factor levels must have the same number
    of replicates (including at least two for an error term). The primary
    reported p-value is for factor A; all factors are in ``diagnostics``.
    """

    name = "two_way_anova"

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        primary_factor: str = "a",
    ) -> None:
        super().__init__(alpha=alpha, alternative=Alternative.TWO_SIDED)
        if primary_factor not in {"a", "b", "interaction"}:
            raise ValidationError(
                'primary_factor must be "a", "b", or "interaction"',
                field="primary_factor",
            )
        self.primary_factor = primary_factor

    def validate(self, data: object) -> None:
        _parse_two_way_input(data)

    def execute(self, data: object) -> StatisticalTestResult:
        values, factor_a, factor_b = _parse_two_way_input(data)
        table = two_way_balanced_anova(values, factor_a, factor_b)
        effects = {
            "a": ("f_factor_a", "p_factor_a", "df_factor_a", "Factor A"),
            "b": ("f_factor_b", "p_factor_b", "df_factor_b", "Factor B"),
            "interaction": (
                "f_interaction",
                "p_interaction",
                "df_interaction",
                "Interaction",
            ),
        }
        f_key, p_key, df_key, label = effects[self.primary_factor]
        statistic, p_value = anova_reportable_f(table[f_key], table[p_key])
        return hypothesis_test_result(
            self.name,
            null_hypothesis=f"{label} effect is zero.",
            alternative=self.alternative,
            alpha=self.alpha,
            p_value=p_value,
            statistic=statistic,
            degrees_of_freedom=(table[df_key], table["df_error"]),
            sample_size=int(table["sample_size"]),
            assumptions=(
                "The design is balanced with equal cell replication.",
                "Residuals share a common normal variance.",
            ),
            diagnostics={**table, "primary_factor": self.primary_factor},
            warnings=(),
        )


def _parse_two_way_input(
    data: object,
) -> tuple[list[float], list[object], list[object]]:
    if not isinstance(data, tuple) or len(data) != 3:
        raise ValidationError(
            "data must be (values, factor_a, factor_b)",
            field="data",
        )
    values, _missing = require_numeric_sample(data[0], min_size=4, field="values")
    length = len(values)
    factor_a = _labels(data[1], length, field="factor_a")
    factor_b = _labels(data[2], length, field="factor_b")
    return values, factor_a, factor_b


def _labels(raw: object, length: int, *, field: str) -> list[object]:
    if not isinstance(raw, (list, tuple)) or isinstance(raw, (str, bytes)):
        raise ValidationError(f"{field} must be a sequence of labels", field=field)
    if len(raw) != length:
        raise ValidationError(f"{field} must match the length of values", field=field)
    return list(raw)