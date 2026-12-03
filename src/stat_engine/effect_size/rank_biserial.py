"""Rank-biserial correlation from two independent samples."""

from __future__ import annotations

import math

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult, ConfidenceInterval, EffectSize
from stat_engine.distributions.continuous.normal import Normal
from stat_engine.effect_size._level import require_confidence_level
from stat_engine.effect_size._rank_biserial import (
    parse_two_group_input,
    rank_biserial_from_samples,
)
from stat_engine.effect_size._result import effect_size_result


class RankBiserial(Algorithm[object, AnalysisResult]):
    """Rank-biserial correlation from the Mann-Whitney U linkage.

    ``r = 2U/(n1*n2) - 1`` with ``U`` the rank-sum statistic for the first
    sample. Values lie in [-1, 1], with positive values when the first sample
    tends toward larger observations.
    """

    name = "rank_biserial"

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
        point, diagnostics = rank_biserial_from_samples(first, second)
        effect = EffectSize(name="rank_biserial", value=point)
        interval: ConfidenceInterval | None = None
        if self.confidence_level is not None:
            n1, n2 = len(first), len(second)
            if n1 > 0 and n2 > 0 and abs(point) < 1.0:
                z_score = 0.5 * math.log((1.0 + point) / (1.0 - point))
                standard_error = math.sqrt((n1 + n2 + 1.0) / (n1 * n2))
                z_critical = Normal(0.0, 1.0).ppf(0.5 + self.confidence_level / 2.0)
                margin = z_critical * standard_error
                lower_z = z_score - margin
                upper_z = z_score + margin
                interval = ConfidenceInterval(
                    lower=math.tanh(lower_z),
                    upper=math.tanh(upper_z),
                    level=self.confidence_level,
                )
            else:
                warnings.append(
                    "Rank-biserial CI is not defined at |r|=1 or empty samples."
                )
        interpretation = (
            "The rank-biserial correlation summarizes how often observations "
            "in the first sample exceed those in the second after ranking. It "
            "does not assume normality and is unrelated to any p-value here."
        )
        return effect_size_result(
            self.name,
            effect_size=effect,
            interpretation=interpretation,
            assumptions=(
                "Two independent samples pooled for ranking.",
                "Tied values use average ranks as in the Mann-Whitney setting.",
            ),
            confidence_interval=interval,
            warnings=warnings,
            diagnostics=diagnostics,
            sample_size=len(first) + len(second),
        )