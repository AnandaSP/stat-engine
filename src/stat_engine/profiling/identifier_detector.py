"""Evidence that a column behaves like an identifier.

A likely identifier has almost no repeated non-missing values and enough
rows for that pattern to mean something. A UUID pattern raises confidence.
The column name can add a small bonus, and it cannot create an identifier
on its own. Float measurements that happen to be unique are not treated as
identifiers. Nothing in this signal deletes the column.
"""

from __future__ import annotations

import re

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.profiling._profile import column_result
from stat_engine.profiling._table import (
    ColumnSample,
    name_bonus,
    name_has_hint,
    observed,
    require_column_name,
    value_kind,
)
from stat_engine.profiling.cardinality_detector import detect_cardinality

_IDENTIFIER_HINTS = frozenset({"id", "uuid", "guid", "key", "identifier"})
_UUID = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_LIKELY = 0.8


class IdentifierDetector(Algorithm[object, AnalysisResult]):
    """Score how identifier-like one column is.

    ``metadata["evidence"]["likely_identifier"]`` is true when confidence
    reaches 0.8. The warning says the column was not removed.
    """

    name = "identifier_detector"

    def __init__(self, column: str) -> None:
        self.column = require_column_name(column)

    def validate(self, data: object) -> None:
        """Raise ``ValidationError`` when ``column`` cannot be read."""
        column_result(self.name, self.column, data, detect_identifier)

    def execute(self, data: object) -> AnalysisResult:
        """Return identifier evidence for a validated column."""
        return column_result(self.name, self.column, data, detect_identifier)


def detect_identifier(sample: ColumnSample) -> dict[str, object]:
    """Return the identifier signal for ``sample``."""
    values = observed(sample)
    cardinality = detect_cardinality(sample)["evidence"]
    if not isinstance(cardinality, dict):
        raise TypeError("cardinality evidence must be a mapping")
    total = int(cardinality["non_missing_count"])
    ratio = cardinality["cardinality_ratio"]
    uniqueness = 0.0 if not isinstance(ratio, float) else ratio
    uuid_rate = _uuid_rate(values)
    kinds = {value_kind(value) for value in values}
    confidence = _confidence(total, uniqueness, uuid_rate, kinds)
    bonus = name_bonus(sample.name, _IDENTIFIER_HINTS)
    if uniqueness < 0.5 and uuid_rate < 0.8:
        bonus = 0.0
    confidence = min(1.0, confidence + bonus)
    if "float" in kinds and "int" not in kinds and uuid_rate < 0.8:
        confidence = min(confidence, 0.55)
    likely = confidence >= _LIKELY
    warnings: tuple[str, ...] = ()
    if likely:
        warnings = ("Likely identifier. This profile does not remove the column.",)
    return {
        "confidence": confidence,
        "evidence": {
            "likely_identifier": likely,
            "uniqueness_ratio": None if total == 0 else uniqueness,
            "uuid_rate": uuid_rate,
            "name_hint": name_has_hint(sample.name, _IDENTIFIER_HINTS),
            "non_missing_count": total,
        },
        "warnings": warnings,
    }


def _confidence(
    total: int,
    uniqueness: float,
    uuid_rate: float,
    kinds: set[str],
) -> float:
    if uuid_rate >= 0.8 and total >= 3:
        return 0.92
    if total < 8 or uniqueness < 0.9 or not kinds:
        return 0.0
    if uniqueness >= 0.98:
        return 0.85
    return 0.4


def _uuid_rate(values: tuple[object, ...]) -> float:
    if not values:
        return 0.0
    matches = 0
    for value in values:
        if isinstance(value, str) and _UUID.fullmatch(value.strip()) is not None:
            matches += 1
    return matches / len(values)
