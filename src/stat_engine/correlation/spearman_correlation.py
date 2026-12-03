"""Spearman rank correlation (monotonic association)."""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult, ConfidenceInterval
from stat_engine.correlation._core import (
    fisher_z_interval,
    spearman_correlation_parts,
)
from stat_engine.correlation._result import association_result
from stat_engine.correlation._sample import require_paired_vectors
from stat_engine.effect_size._level import require_confidence_level


class SpearmanCorrelation(Algorithm[object, AnalysisResult]):
    """Spearman rho: **monotonic** association via average ranks."""

    name = "spearman_correlation"

    def __init__(self, *, confidence_level: float | None = 0.95) -> None:
        self.confidence_level = (
            require_confidence_level(confidence_level)
            if confidence_level is not None
            else None
        )

    def validate(self, data: object) -> None:
        require_paired_vectors(data, min_size=2)

    def execute(self, data: object) -> AnalysisResult:
        x, y, missing = require_paired_vectors(data, min_size=2)
        warnings: list[str] = []
        if missing:
            warnings.append(f"Omitted {missing} missing pairs.")
        coefficient, x_ties, y_ties = spearman_correlation_parts(x, y)
        if x_ties or y_ties:
            warnings.append("Ties are averaged in both variables before correlating.")
        if coefficient is None:
            warnings.append(
                "At least one ranked variable is constant; Spearman rho is undefined."
            )
        interval: ConfidenceInterval | None = None
        if coefficient is not None and self.confidence_level is not None:
            bounds = fisher_z_interval(
                coefficient,
                len(x),
                level=self.confidence_level,
            )
            if bounds is not None:
                interval = ConfidenceInterval(
                    lower=bounds[0],
                    upper=bounds[1],
                    level=self.confidence_level,
                )
        interpretation = (
            "Spearman rho correlates ranked values and captures monotonic "
            "association. It equals Pearson r applied to ranks (with ties averaged)."
        )
        return association_result(
            self.name,
            coefficient_name="spearman_rho",
            coefficient=coefficient,
            interpretation=interpretation,
            association_kind="monotonic",
            assumptions=(
                "Pairs are jointly observed.",
                "Ordinal information is preserved by ranking.",
            ),
            confidence_interval=interval,
            warnings=warnings,
            diagnostics={"tie_groups_x": len(x_ties), "tie_groups_y": len(y_ties)},
            sample_size=len(x),
        )