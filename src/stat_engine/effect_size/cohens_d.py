"""Cohen's d standardized mean difference."""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult, ConfidenceInterval, EffectSize
from stat_engine.effect_size._level import require_confidence_level
from stat_engine.effect_size._rank_biserial import parse_two_group_input
from stat_engine.effect_size._result import effect_size_result
from stat_engine.effect_size._two_sample import (
    d_cohen_confidence_interval,
    pooled_sample_sd,
    standardized_mean_difference,
)
from stat_engine.estimation._sample import require_two_samples


class CohensD(Algorithm[object, AnalysisResult]):
    """Cohen's ``d`` for two independent numeric samples.

    Uses the pooled unbiased sample standard deviation as the denominator.
    A positive value means the first sample mean exceeds the second. This
    procedure does not perform a hypothesis test; it only quantifies magnitude.
    """

    name = "cohens_d"

    def __init__(self, *, confidence_level: float | None = 0.95) -> None:
        self.confidence_level = (
            require_confidence_level(confidence_level)
            if confidence_level is not None
            else None
        )

    def validate(self, data: object) -> None:
        if not isinstance(data, tuple) or len(data) != 2:
            from stat_engine.core.errors import ValidationError

            raise ValidationError(
                "data must be a pair of numeric samples",
                field="data",
            )
        require_two_samples(data[0], data[1], min_size=2)

    def execute(self, data: object) -> AnalysisResult:
        first, second, missing = parse_two_group_input(data)
        warnings: list[str] = []
        if missing:
            warnings.append(f"Omitted {missing} missing values.")
        if len(first) < 2 or len(second) < 2:
            warnings.append(
                "Each sample should have at least two observations for a "
                "stable pooled standard deviation."
            )
        pooled_sd = pooled_sample_sd(first, second)
        point, std_warnings = standardized_mean_difference(
            first,
            second,
            denominator_sd=pooled_sd,
        )
        warnings.extend(std_warnings)
        effect: EffectSize | None = None
        interval: ConfidenceInterval | None = None
        if point is not None:
            effect = EffectSize(name="cohen_d", value=point)
            can_interval = (
                self.confidence_level is not None
                and len(first) >= 2
                and len(second) >= 2
            )
            if can_interval:
                lower, upper = d_cohen_confidence_interval(
                    point,
                    len(first),
                    len(second),
                    level=self.confidence_level,
                )
                interval = ConfidenceInterval(
                    lower=lower,
                    upper=upper,
                    level=self.confidence_level,
                )
        interpretation = (
            "Cohen's d expresses the difference between sample means in units "
            "of the pooled sample standard deviation. Values are not classified "
            "here as small or large; context and design determine materiality."
        )
        if point is None:
            interpretation += (
                " The estimate is undefined because the pooled standard "
                "deviation is zero while the means differ."
            )
        elif point > 0:
            interpretation += " The first sample mean is larger on average."
        elif point < 0:
            interpretation += " The second sample mean is larger on average."
        else:
            interpretation += " The sample means are equal after standardization."
        return effect_size_result(
            self.name,
            effect_size=effect,
            interpretation=interpretation,
            assumptions=(
                "Two independent numeric samples.",
                "Pooled unbiased sample variances with denominator n1+n2-2.",
            ),
            confidence_interval=interval,
            warnings=warnings,
            diagnostics={
                "pooled_standard_deviation": pooled_sd,
                "n_first": len(first),
                "n_second": len(second),
            },
            sample_size=len(first) + len(second),
        )