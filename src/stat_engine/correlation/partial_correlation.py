"""Partial Pearson correlation."""

from __future__ import annotations

import math

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult, ConfidenceInterval
from stat_engine.correlation._core import (
    fisher_z_interval_adjusted_df,
    partial_correlation_xy,
)
from stat_engine.correlation._result import association_result
from stat_engine.correlation._sample import require_partial_input
from stat_engine.effect_size._level import require_confidence_level


class PartialCorrelation(Algorithm[object, AnalysisResult]):
    """Linear partial correlation of ``x`` and ``y`` given covariates."""

    name = "partial_correlation"

    def __init__(self, *, confidence_level: float | None = 0.95) -> None:
        self.confidence_level = (
            require_confidence_level(confidence_level)
            if confidence_level is not None
            else None
        )

    def validate(self, data: object) -> None:
        require_partial_input(data, min_size=3)

    def execute(self, data: object) -> AnalysisResult:
        x, y, controls, missing = require_partial_input(data, min_size=3)
        warnings: list[str] = []
        if missing:
            warnings.append(f"Omitted {missing} missing values.")
        coefficient = partial_correlation_xy(x, y, controls)
        if coefficient is None:
            warnings.append(
                "Partial correlation is undefined (singular correlation structure)."
            )
        k = len(controls)
        interval: ConfidenceInterval | None = None
        df = len(x) - k - 2
        if (
            coefficient is not None
            and self.confidence_level is not None
            and df >= 1
            and math.isfinite(coefficient)
            and abs(coefficient) < 1.0
        ):
            bounds = fisher_z_interval_adjusted_df(
                coefficient,
                len(x),
                df,
                level=self.confidence_level,
            )
            if bounds is not None:
                interval = ConfidenceInterval(
                    lower=bounds[0],
                    upper=bounds[1],
                    level=self.confidence_level,
                )
        interpretation = (
            "Partial correlation is Pearson r between x and y after removing "
            "linear association with the listed covariates. It still describes "
            "linear structure, not general monotonic dependence."
        )
        return association_result(
            self.name,
            coefficient_name="partial_pearson_r",
            coefficient=coefficient,
            interpretation=interpretation,
            association_kind="linear_partial",
            assumptions=(
                "Joint linear correlations among all involved variables.",
                "Covariates are included without interaction terms here.",
            ),
            confidence_interval=interval,
            warnings=warnings,
            diagnostics={"n_controls": k, "degrees_of_freedom": float(df)},
            sample_size=len(x),
        )