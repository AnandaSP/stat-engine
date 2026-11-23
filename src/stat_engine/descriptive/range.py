"""Sample range.

For a numeric sample, the range is the difference between the largest and
smallest observations:

    range = max(x_i) - min(x_i)

Integer samples subtract in integer arithmetic and convert the endpoints
and the difference to float once. A difference that does not fit in a
finite float raises ``StatEngineError``.
"""

from __future__ import annotations

from collections.abc import Sequence

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import StatEngineError
from stat_engine.core.results import AnalysisResult
from stat_engine.descriptive._numeric import (
    MissingValuePolicy,
    _finite,
    numeric_result,
    parse_numeric_sample,
    require_missing_policy,
)


class Range(Algorithm[Sequence[object], AnalysisResult]):
    """Range of a one-dimensional numeric sample.

    ``metadata["range"]`` is the width. ``metadata["minimum"]`` and
    ``metadata["maximum"]`` are the endpoints.
    """

    name = "range"

    def __init__(
        self,
        *,
        missing: MissingValuePolicy = MissingValuePolicy.ERROR,
    ) -> None:
        self.missing = require_missing_policy(missing)

    def validate(self, data: Sequence[object]) -> None:
        """Raise ``ValidationError`` when ``data`` is not a usable sample."""
        parse_numeric_sample(data, missing=self.missing)

    def execute(self, data: Sequence[object]) -> AnalysisResult:
        """Return the range of a sample that has already been validated."""
        values, missing_count = parse_numeric_sample(data, missing=self.missing)
        minimum, maximum, width = sample_range(values)
        return numeric_result(
            self.name,
            count=len(values),
            missing_count=missing_count,
            missing=self.missing,
            statistics={"minimum": minimum, "maximum": maximum, "range": width},
        )


def sample_range(values: Sequence[int | float]) -> tuple[float, float, float]:
    """Return ``(minimum, maximum, maximum - minimum)``."""
    lowest = min(values)
    highest = max(values)
    if all(isinstance(value, int) for value in values):
        if isinstance(lowest, bool) or not isinstance(lowest, int):
            raise StatEngineError("range received a non-integer minimum")
        if isinstance(highest, bool) or not isinstance(highest, int):
            raise StatEngineError("range received a non-integer maximum")
        width = highest - lowest
        return (
            _as_endpoint(lowest),
            _as_endpoint(highest),
            _finite(float(width), statistic="range"),
        )
    low = float(lowest)
    high = float(highest)
    return (
        _finite(low, statistic="range"),
        _finite(high, statistic="range"),
        _finite(high - low, statistic="range"),
    )


def _as_endpoint(value: int) -> float:
    try:
        number = float(value)
    except OverflowError as exc:
        raise StatEngineError(
            "range is too large to represent as a finite float"
        ) from exc
    return _finite(number, statistic="range")
