"""Provisional semantic type for one column.

The detector collects the other signals and ranks these types:

identifier, continuous, discrete, count, binary, nominal categorical,
ordinal categorical, datetime, duration, and text.

The highest score is ``likely_semantic_type``. Every competing score is kept.
A constant column caps those scores, and two close scores are marked
ambiguous. The choice is evidence for a later recommendation. It does not
change the column.
"""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.profiling._profile import column_result
from stat_engine.profiling._table import ColumnSample, require_column_name
from stat_engine.profiling.categorical_detector import detect_categorical
from stat_engine.profiling.constant_column_detector import detect_constant
from stat_engine.profiling.datetime_detector import detect_datetime
from stat_engine.profiling.identifier_detector import detect_identifier
from stat_engine.profiling.numeric_detector import detect_numeric
from stat_engine.profiling.text_detector import detect_text

_PRIORITY = (
    "identifier",
    "datetime",
    "duration",
    "binary",
    "ordinal_categorical",
    "nominal_categorical",
    "count",
    "discrete",
    "continuous",
    "text",
)
_CONSTANT_CAP = 0.45
_AMBIGUITY_GAP = 0.1
_WEAK = 0.35


class SemanticTypeDetector(Algorithm[object, AnalysisResult]):
    """Rank semantic types for one column without applying one of them.

    ``metadata["evidence"]["candidates"]`` is ordered by confidence. Ties
    follow the documented priority order.
    """

    name = "semantic_type_detector"

    def __init__(self, column: str) -> None:
        self.column = require_column_name(column)

    def validate(self, data: object) -> None:
        """Raise ``ValidationError`` when ``column`` cannot be read."""
        column_result(self.name, self.column, data, detect_semantic_type)

    def execute(self, data: object) -> AnalysisResult:
        """Return ranked semantic types for a validated column."""
        return column_result(self.name, self.column, data, detect_semantic_type)


def detect_semantic_type(sample: ColumnSample) -> dict[str, object]:
    """Return the ranked semantic-type signal for ``sample``."""
    candidates = _candidates(sample)
    constant = detect_constant(sample)
    warnings: list[str] = []
    if _flag(constant, "is_constant"):
        warnings.extend(_warning_list(constant))
        candidates = [_capped(item) for item in candidates]
    ranked = sorted(candidates, key=_sort_key)
    likely: str | None = None
    confidence = 0.0
    ambiguous = False
    if ranked:
        likely = str(ranked[0]["type"])
        confidence = _confidence(ranked[0])
        if len(ranked) > 1:
            second = _confidence(ranked[1])
            if confidence - second < _AMBIGUITY_GAP:
                ambiguous = True
                warnings.append(
                    "Semantic type is ambiguous between "
                    f"{likely} and {ranked[1]['type']}."
                )
        if confidence < _WEAK:
            warnings.append("Semantic evidence is weak.")
    else:
        warnings.append("No semantic type has supporting evidence.")
    return {
        "confidence": confidence,
        "evidence": {
            "likely_semantic_type": likely,
            "semantic_confidence": confidence,
            "ambiguous": ambiguous,
            "candidates": tuple(ranked),
            "constant": _flag(constant, "is_constant"),
        },
        "warnings": tuple(warnings),
    }


def _candidates(sample: ColumnSample) -> list[dict[str, object]]:
    identifier = detect_identifier(sample)
    moment = detect_datetime(sample)
    category = detect_categorical(sample)
    numeric = detect_numeric(sample)
    text = detect_text(sample)
    identifier_score = _suppress_identifier(identifier, moment, text)
    rows = (
        ("identifier", identifier_score, {"source": "identifier_detector"}),
        ("datetime", _confidence(moment), {"source": "datetime_detector"}),
        (
            "duration",
            _nested_confidence(moment, "duration_confidence"),
            {"source": "datetime_detector"},
        ),
        (
            "binary",
            _nested_confidence(category, "binary_confidence"),
            {"source": "categorical_detector"},
        ),
        (
            "ordinal_categorical",
            _nested_confidence(category, "ordinal_confidence"),
            {"source": "categorical_detector"},
        ),
        (
            "nominal_categorical",
            _nested_confidence(category, "nominal_confidence"),
            {"source": "categorical_detector"},
        ),
        (
            "count",
            _nested_confidence(numeric, "count_confidence"),
            {"source": "numeric_detector"},
        ),
        (
            "discrete",
            _nested_confidence(numeric, "discrete_confidence"),
            {"source": "numeric_detector"},
        ),
        (
            "continuous",
            _nested_confidence(numeric, "continuous_confidence"),
            {"source": "numeric_detector"},
        ),
        ("text", _confidence(text), {"source": "text_detector"}),
    )
    return [
        {"type": label, "confidence": score, "evidence": evidence}
        for label, score, evidence in rows
        if score > 0.0
    ]


def _suppress_identifier(
    identifier: dict[str, object],
    moment: dict[str, object],
    text: dict[str, object],
) -> float:
    """Keep unique dates, durations, and prose from outranking their own signal."""
    score = _confidence(identifier)
    evidence = identifier["evidence"]
    uuid_rate = 0.0
    if isinstance(evidence, dict):
        raw_rate = evidence.get("uuid_rate", 0.0)
        if isinstance(raw_rate, (int, float)) and not isinstance(raw_rate, bool):
            uuid_rate = float(raw_rate)
    if uuid_rate >= 0.8:
        return score
    if _confidence(text) >= 0.8:
        score = min(score, 0.45)
    time_score = _nested_confidence(moment, "duration_confidence")
    if max(_confidence(moment), time_score) >= 0.8:
        score = min(score, 0.5)
    return score


def _capped(candidate: dict[str, object]) -> dict[str, object]:
    score = _confidence(candidate)
    return {
        "type": candidate["type"],
        "confidence": min(score, _CONSTANT_CAP),
        "evidence": candidate["evidence"],
    }


def _sort_key(candidate: dict[str, object]) -> tuple[float, int]:
    label = str(candidate["type"])
    return (-_confidence(candidate), _PRIORITY.index(label))


def _confidence(found: dict[str, object]) -> float:
    score = found["confidence"]
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        return 0.0
    return float(score)


def _nested_confidence(found: dict[str, object], key: str) -> float:
    evidence = found["evidence"]
    if not isinstance(evidence, dict):
        return 0.0
    score = evidence.get(key, 0.0)
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        return 0.0
    return float(score)


def _flag(found: dict[str, object], key: str) -> bool:
    evidence = found["evidence"]
    if not isinstance(evidence, dict):
        return False
    return evidence.get(key) is True


def _warning_list(found: dict[str, object]) -> tuple[str, ...]:
    warnings = found["warnings"]
    if isinstance(warnings, str) or not isinstance(warnings, tuple):
        return ()
    return tuple(str(item) for item in warnings)
