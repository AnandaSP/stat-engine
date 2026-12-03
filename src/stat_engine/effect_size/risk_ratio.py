"""Risk ratio (relative risk) for a 2×2 count table."""

from __future__ import annotations

import math

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult, ConfidenceInterval, EffectSize
from stat_engine.effect_size._level import require_confidence_level
from stat_engine.effect_size._result import effect_size_result
from stat_engine.effect_size._table import (
    log_risk_ratio_interval,
    require_two_by_two_table,
    risk_ratio_point,
)


class RiskRatio(Algorithm[object, AnalysisResult]):
    """Relative risk: risk in row 0 divided by risk in row 1.

    Each row's risk is the first-column count divided by the row total.
    """

    name = "risk_ratio"

    def __init__(self, *, confidence_level: float | None = 0.95) -> None:
        self.confidence_level = (
            require_confidence_level(confidence_level)
            if confidence_level is not None
            else None
        )

    def validate(self, data: object) -> None:
        require_two_by_two_table(data)

    def execute(self, data: object) -> AnalysisResult:
        table = require_two_by_two_table(data)
        point, rr_warnings = risk_ratio_point(table)
        warnings = list(rr_warnings)
        effect: EffectSize | None = None
        interval: ConfidenceInterval | None = None
        if point is not None and math.isfinite(point):
            effect = EffectSize(name="risk_ratio", value=point)
        if self.confidence_level is not None:
            log_tuple = log_risk_ratio_interval(table, level=self.confidence_level)
            if log_tuple is not None:
                _, log_lower, log_upper = log_tuple
                interval = ConfidenceInterval(
                    lower=math.exp(log_lower),
                    upper=math.exp(log_upper),
                    level=self.confidence_level,
                )
            else:
                warnings.append(
                    "Could not construct a Katz log risk-ratio interval "
                    "(check for zero risks)."
                )
        interpretation = (
            "The risk ratio contrasts the probability of the outcome in row 0 "
            "with row 1. A value of 1.0 indicates equal risks. When the "
            "reference risk is zero the point estimate is not finite."
        )
        return effect_size_result(
            self.name,
            effect_size=effect,
            interpretation=interpretation,
            assumptions=(
                "Independent binomial rows for log interval (Katz et al.).",
                "Optional 0.5 correction applied when any count is zero.",
            ),
            confidence_interval=interval,
            warnings=warnings,
            diagnostics={
                "table": table,
                "point_estimate": point,
                "risk_row_0": table[0][0] / (table[0][0] + table[0][1]),
                "risk_row_1": table[1][0] / (table[1][0] + table[1][1]),
            },
            sample_size=int(sum(sum(row) for row in table)),
        )