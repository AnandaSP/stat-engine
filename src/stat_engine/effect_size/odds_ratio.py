"""Odds ratio for a 2×2 count table."""

from __future__ import annotations

import math

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult, ConfidenceInterval, EffectSize
from stat_engine.effect_size._level import require_confidence_level
from stat_engine.effect_size._result import effect_size_result
from stat_engine.effect_size._table import (
    haldane_adjusted_table,
    log_odds_ratio_interval,
    odds_ratio_point,
    require_two_by_two_table,
)


class OddsRatio(Algorithm[object, AnalysisResult]):
    """Sample odds ratio for a 2×2 frequency table ``[[a, b], [c, d]]``.

    Rows may represent exposure or outcome context; interpret direction in
    diagnostics when labeling rows. Log OR intervals use Wald SE with a 0.5
    Haldane–Anscombe correction when any cell is zero.
    """

    name = "odds_ratio"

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
        warnings: list[str] = []
        if any(cell == 0.0 for row in table for cell in row):
            warnings.append(
                "A zero cell is present; confidence interval uses a 0.5 "
                "correction while the raw point estimate may be infinite."
            )
        raw = odds_ratio_point(table)
        effect: EffectSize | None = None
        interval: ConfidenceInterval | None = None
        if math.isfinite(raw):
            effect = EffectSize(name="odds_ratio", value=raw)
        elif raw == float("inf"):
            warnings.append("Point odds ratio is infinite (no events in one arm).")
        point_for_ci = raw
        if self.confidence_level is not None:
            log_tuple = log_odds_ratio_interval(table, level=self.confidence_level)
            if log_tuple is not None:
                _log_or, log_lower, log_upper = log_tuple
                if not math.isfinite(raw):
                    point_for_ci = math.exp(_log_or)
                interval = ConfidenceInterval(
                    lower=math.exp(log_lower),
                    upper=math.exp(log_upper),
                    level=self.confidence_level,
                )
            else:
                warnings.append("Could not construct a log odds ratio interval.")
        interpretation = (
            "The odds ratio compares odds in the first row with odds in the "
            "second row. A value of 1.0 indicates equal odds; values above 1 "
            "favor the numerator odds (a/c relative to b/d). This is descriptive "
            "only and does not test independence."
        )
        return effect_size_result(
            self.name,
            effect_size=effect,
            interpretation=interpretation,
            assumptions=(
                "Counts are nonnegative and fixed for interval construction.",
                "Wald log interval with optional Haldane–Anscombe correction.",
            ),
            confidence_interval=interval,
            warnings=warnings,
            diagnostics={
                "table": table,
                "raw_point_estimate": raw if math.isfinite(raw) else None,
                "raw_point_is_infinite": raw == float("inf"),
                "adjusted_for_ci": haldane_adjusted_table(table),
                "point_on_ci_scale": (
                    point_for_ci if math.isfinite(point_for_ci) else None
                ),
            },
            sample_size=int(sum(sum(row) for row in table)),
        )