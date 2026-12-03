"""Hedges' g bias-corrected standardized mean difference."""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult, ConfidenceInterval, EffectSize
from stat_engine.effect_size._level import require_confidence_level
from stat_engine.effect_size._rank_biserial import parse_two_group_input
from stat_engine.effect_size._result import effect_size_result
from stat_engine.effect_size._two_sample import (
    d_cohen_confidence_interval,
    hedges_g_bias_corrected,
    hedges_small_sample_factor,
    pooled_sample_sd,
    standardized_mean_difference,
)


class HedgesG(Algorithm[object, AnalysisResult]):
    """Hedges' ``g`` applies Cohen's ``d`` with a small-sample bias correction."""

    name = "hedges_g"

    def __init__(self, *, confidence_level: float | None = 0.95) -> None:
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
        pooled_sd = pooled_sample_sd(first, second)
        raw_d, std_warnings = standardized_mean_difference(
            first,
            second,
            denominator_sd=pooled_sd,
        )
        warnings.extend(std_warnings)
        effect: EffectSize | None = None
        interval: ConfidenceInterval | None = None
        correction = hedges_small_sample_factor(len(first), len(second))
        if raw_d is not None:
            point = hedges_g_bias_corrected(raw_d, len(first), len(second))
            effect = EffectSize(name="hedges_g", value=point)
            can_interval = (
                self.confidence_level is not None
                and len(first) >= 2
                and len(second) >= 2
            )
            if can_interval:
                lower_d, upper_d = d_cohen_confidence_interval(
                    raw_d,
                    len(first),
                    len(second),
                    level=self.confidence_level,
                )
                interval = ConfidenceInterval(
                    lower=lower_d * correction,
                    upper=upper_d * correction,
                    level=self.confidence_level,
                )
        else:
            point = None
        interpretation = (
            "Hedges' g rescales Cohen's d with the factor J(df) for df=n1+n2-2 "
            "to reduce upward bias in small samples. Interpret sign as for Cohen's d."
        )
        return effect_size_result(
            self.name,
            effect_size=effect,
            interpretation=interpretation,
            assumptions=(
                "Two independent numeric samples.",
                "Same pooled standard deviation definition as Cohen's d.",
            ),
            confidence_interval=interval,
            warnings=warnings,
            diagnostics={
                "cohens_d": raw_d,
                "bias_correction_j": correction,
                "pooled_standard_deviation": pooled_sd,
                "point_estimate": point,
            },
            sample_size=len(first) + len(second),
        )