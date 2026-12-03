"""Pearson product-moment correlation (linear association)."""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult, ConfidenceInterval
from stat_engine.correlation._core import fisher_z_interval, pearson_correlation
from stat_engine.correlation._result import association_result
from stat_engine.correlation._sample import require_paired_vectors
from stat_engine.effect_size._level import require_confidence_level


class PearsonCorrelation(Algorithm[object, AnalysisResult]):
    """Pearson ``r``: strength of **linear** association between two variables."""

    name = "pearson_correlation"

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
        coefficient = pearson_correlation(x, y)
        if coefficient is None:
            warnings.append(
                "At least one variable is constant; Pearson r is undefined."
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
            "Pearson r measures linear co-movement. It is sensitive to outliers "
            "and should not be read as strength of any monotonic trend."
        )
        return association_result(
            self.name,
            coefficient_name="pearson_r",
            coefficient=coefficient,
            interpretation=interpretation,
            association_kind="linear",
            assumptions=(
                "Pairs are jointly observed and numerically meaningful.",
                "A linear relationship is the quantity of interest.",
            ),
            confidence_interval=interval,
            warnings=warnings,
            sample_size=len(x),
        )