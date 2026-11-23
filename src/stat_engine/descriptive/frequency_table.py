"""One-way frequency table.

For a sample of categories, the frequency of a value is the number of
times it occurs. The table lists each distinct value once, in category
order, with that count. Bools stay distinct from integers, and ``1`` stays
distinct from ``1.0``. ``None`` and NaN follow the missing-value policy.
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


class FrequencyTable(Algorithm[Sequence[object], AnalysisResult]):
    """Counts of each category in a one-dimensional sample.

    ``metadata["levels"]`` and ``metadata["counts"]`` have the same length.
    ``metadata["sample_size"]`` is the number of observations that were counted.
    """

    name = "frequency_table"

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
        """Return category counts for a validated sample."""
        values, missing_count = parse_categories(data, missing=self.missing)
        pairs = frequency_pairs(values)
        return numeric_result(
            self.name,
            count=len(values),
            missing_count=missing_count,
            missing=self.missing,
            statistics={
                "levels": [value for value, _count in pairs],
                "counts": [count for _value, count in pairs],
            },
        )
