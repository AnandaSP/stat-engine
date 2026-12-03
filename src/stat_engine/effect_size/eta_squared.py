"""Eta squared from a one-way layout."""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult, EffectSize
from stat_engine.effect_size._anova_effect import (
    eta_squared_from_components,
    one_way_variance_components,
)
from stat_engine.effect_size._result import effect_size_result


class EtaSquared(Algorithm[object, AnalysisResult]):
    """η²: ratio of between-group sum of squares to total sum of squares.

    ``data`` is a tuple of numeric group samples (at least two groups).
    """

    name = "eta_squared"

    def validate(self, data: object) -> None:
        one_way_variance_components(data)

    def execute(self, data: object) -> AnalysisResult:
        components = one_way_variance_components(data)
        point = eta_squared_from_components(components)
        warnings: list[str] = []
        effect: EffectSize | None = None
        if point is not None:
            effect = EffectSize(name="eta_squared", value=point)
        else:
            warnings.append(
                "Total variance is zero while groups differ; η² is not finite."
            )
        interpretation = (
            "η² is the proportion of total sample variance attributed to "
            "between-group differences in a one-way layout. It equals the "
            "sample R² of group membership and tends to overstate population "
            "variance explained when group sizes are small."
        )
        return effect_size_result(
            self.name,
            effect_size=effect,
            interpretation=interpretation,
            assumptions=(
                "Independent groups in a one-way design.",
                "Uses fixed-effects sums of squares, not a significance test.",
            ),
            warnings=warnings,
            diagnostics={
                **components,
                "point_estimate": point,
            },
            sample_size=int(components["sample_size"]),
        )