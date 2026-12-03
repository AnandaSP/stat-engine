"""Omega squared (Hay) from a one-way layout."""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult, EffectSize
from stat_engine.effect_size._anova_effect import (
    omega_squared_from_components,
    one_way_variance_components,
)
from stat_engine.effect_size._result import effect_size_result


class OmegaSquared(Algorithm[object, AnalysisResult]):
    """ω² with the between-level bias adjustment from Hay's formula."""

    name = "omega_squared"

    def validate(self, data: object) -> None:
        one_way_variance_components(data)

    def execute(self, data: object) -> AnalysisResult:
        components = one_way_variance_components(data)
        point = omega_squared_from_components(components)
        if components["ss_total"] > 0.0:
            eta = components["ss_between"] / components["ss_total"]
        else:
            eta = 0.0
        warnings: list[str] = []
        effect: EffectSize | None = None
        if point is not None:
            effect = EffectSize(name="omega_squared", value=point)
        else:
            warnings.append(
                "ω² could not be defined from the supplied variance components.",
            )
        interpretation = (
            "ω² adjusts η² downward by subtracting a term involving mean "
            "within-group error before dividing by total SS plus MS_within. "
            "It estimates less variance explained than η² in the same table."
        )
        return effect_size_result(
            self.name,
            effect_size=effect,
            interpretation=interpretation,
            assumptions=(
                "Independent groups in a one-way fixed-effects layout.",
                "Uses the same SS decomposition as η² without an F-test.",
            ),
            warnings=warnings,
            diagnostics={
                **components,
                "eta_squared": eta,
                "point_estimate": point,
            },
            sample_size=int(components["sample_size"]),
        )