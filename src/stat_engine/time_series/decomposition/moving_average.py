"""Simple moving average smoothing."""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.time_series._result import time_series_result
from stat_engine.time_series._series import require_positive_int, require_time_series


class MovingAverage(Algorithm[object, AnalysisResult]):
    """Unweighted moving average along the input order.

    ``data`` is a numeric series. ``window`` is the span in observations.
    By default a trailing (right-aligned) average is returned; ``center=True``
    uses a symmetric window with partial windows at the ends.
    """

    name = "moving_average"

    def __init__(self, *, window: int, center: bool = False) -> None:
        self.window = require_positive_int(window, field="window", minimum=2)
        self.center = center

    def validate(self, data: object) -> None:
        require_time_series(data, min_size=self.window)

    def execute(self, data: object) -> AnalysisResult:
        series, missing = require_time_series(data, min_size=self.window)
        smoothed = _moving_average(series, window=self.window, center=self.center)
        alignment = "centered" if self.center else "trailing"
        interpretation = (
            f"Simple {self.window}-point moving average ({alignment}). "
            "End points use only the available observations within the window."
        )
        return time_series_result(
            self.name,
            evidence={
                "window": self.window,
                "alignment": alignment,
                "smoothed_values": smoothed,
            },
            interpretation=interpretation,
            limitations=(
                "This is descriptive smoothing only, not a seasonal model.",
            ),
            sample_size=len(series),
            missing_count=missing,
        )


def _moving_average(
    series: list[float],
    *,
    window: int,
    center: bool,
) -> list[float | None]:
    n = len(series)
    output: list[float | None] = []
    for index in range(n):
        if center:
            start = max(0, index - (window - 1) // 2)
            end = min(n, start + window)
            if end - start < window:
                start = max(0, end - window)
        else:
            start = max(0, index - window + 1)
            end = index + 1
        segment = series[start:end]
        output.append(sum(segment) / len(segment))
    return output