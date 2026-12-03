"""Glass's delta with control-group standard deviation."""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import AnalysisResult, ConfidenceInterval, EffectSize
from stat_engine.distributions.continuous.normal import Normal
from stat_engine.effect_size._level import require_confidence_level
from stat_engine.effect_size._rank_biserial import parse_two_group_input
from stat_engine.effect_size._result import effect_size_result
from stat_engine.effect_size._two_sample import (
    standardized_mean_difference,
    unbiased_sample_sd,
)


class GlassDelta(Algorithm[object, AnalysisResult]):
    """Glass's ``Δ`` divides the mean difference by the control-group SD only.

    ``control`` must be ``0`` (first sample) or ``1`` (second sample).
    """

    name = "glass_delta"

    def __init__(
        self,
        *,
        control: int = 1,
        confidence_level: float | None = 0.95,
    ) -> None:
        if control not in (0, 1):
            raise ValidationError(
                "control must be 0 (first sample) or 1 (second sample)",
                field="control",
            )
        self.control = control
        self.confidence_level = (
            require_confidence_level(confidence_level)
            if confidence_level is not None
            else None
        )

    def validate(self, data: object) -> None:
        parse_two_group_input(data)

    def execute(self, data: object) -> AnalysisResult:
        first, second, missing = parse_two_group_input(data)
        warnings: list[str] = []
        if missing:
            warnings.append(f"Omitted {missing} missing values.")
        control_values = first if self.control == 0 else second
        if len(control_values) < 2:
            warnings.append(
                "The control sample has fewer than two observations; the "
                "control SD is not defined with Bessel's correction."
            )
        control_sd = unbiased_sample_sd(control_values)
        point, std_warnings = standardized_mean_difference(
            first,
            second,
            denominator_sd=control_sd,
        )
        warnings.extend(std_warnings)
        effect: EffectSize | None = None
        interval: ConfidenceInterval | None = None
        if point is not None and self.confidence_level is not None:
            n_ctrl = len(control_values)
            if n_ctrl >= 2 and control_sd > 0.0:
                # Simplified normal interval using only the control SD.
                diff_se = control_sd * (1.0 / len(first) + 1.0 / len(second)) ** 0.5
                if diff_se > 0.0:
                    z = Normal(0.0, 1.0).ppf(0.5 + self.confidence_level / 2.0)
                    margin = z * (diff_se / control_sd)
                    interval = ConfidenceInterval(
                        lower=point - margin,
                        upper=point + margin,
                        level=self.confidence_level,
                    )
        if point is not None:
            effect = EffectSize(name="glass_delta", value=point)
        interpretation = (
            "Glass's delta standardizes the mean difference with the "
            f"unbiased SD of control sample index {self.control}. It is suited "
            "when the control spread is the clinically or theoretically "
            "relevant reference; no universal magnitude labels apply."
        )
        return effect_size_result(
            self.name,
            effect_size=effect,
            interpretation=interpretation,
            assumptions=(
                "Two independent numeric samples.",
                "Control-group variance alone scales the difference.",
            ),
            confidence_interval=interval,
            warnings=warnings,
            diagnostics={
                "control_index": self.control,
                "control_standard_deviation": control_sd,
            },
            sample_size=len(first) + len(second),
        )