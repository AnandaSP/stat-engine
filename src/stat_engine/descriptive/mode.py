"""Sample mode.

A mode is any observation that attains the maximum frequency. Every such
value is returned, sorted by category. If every value appears once, every
value is a mode. Bools are not merged with integers, and ``1`` is not
merged with ``1.0``. ``None`` and NaN follow the missing-value policy.
Infinity is rejected.
"""

from __future__ import annotations

from collections.abc import Sequence

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.descriptive._categorical import frequency_pairs, parse_categories
from stat_engine.descriptive._numeric import (
    MissingValuePolicy,
    numeric_result,
    require_missing_policy,
)


class Mode(Algorithm[Sequence[object], AnalysisResult]):
    """Modes of a one-dimensional sample of categories.

    Categories may be bools, real numbers, or strings.
    ``metadata["modes"]`` lists every mode.
    ``metadata["frequency"]`` is the shared maximum count.
    """

    name = "mode"

    def __init__(
        self,
        *,
        missing: MissingValuePolicy = MissingValuePolicy.ERROR,
    ) -> None:
        self.missing = require_missing_policy(missing)

    def validate(self, data: Sequence[object]) -> None:
        """Raise ``ValidationError`` when ``data`` has no usable categories."""
        parse_categories(data, missing=self.missing)

    def execute(self, data: Sequence[object]) -> AnalysisResult:
        """Return every mode of a validated sample."""
        values, missing_count = parse_categories(data, missing=self.missing)
        modes, frequency = sample_modes(values)
        return numeric_result(
            self.name,
            count=len(values),
            missing_count=missing_count,
            missing=self.missing,
            statistics={"modes": modes, "frequency": frequency},
        )


def sample_modes(values: Sequence[object]) -> tuple[list[object], int]:
    """Return ``(modes, maximum frequency)`` for ``values``."""
    pairs = frequency_pairs(values)
    frequency = max(count for _value, count in pairs)
    modes = [value for value, count in pairs if count == frequency]
    return modes, frequency
