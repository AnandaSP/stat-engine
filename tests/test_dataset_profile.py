"""Provisional profiles of synthetic tables."""

import datetime
import json
from collections.abc import Mapping
from typing import Any

import pandas as pd
import pytest

from stat_engine.core import ValidationError
from stat_engine.core.results import AnalysisResult
from stat_engine.profiling import (
    CardinalityDetector,
    ColumnProfile,
    ConstantColumnDetector,
    DatasetProfile,
    DataTypeDetector,
    DatetimeDetector,
    IdentifierDetector,
    NumericDetector,
    SemanticTypeDetector,
    TextDetector,
    UniquenessDetector,
)


class _Frame:
    """Minimal DataFrame stand-in used to show pandas is not imported."""

    def __init__(self, columns: dict[str, list[object]]) -> None:
        self.columns = list(columns)
        self._columns = columns

    def __getitem__(self, name: str) -> list[object]:
        return self._columns[name]

    def __len__(self) -> int:
        return len(next(iter(self._columns.values())))


def test_dataset_profile_keeps_evidence_for_each_role() -> None:
    frame = pd.DataFrame(
        {
            "customer_id": list(range(8)),
            "age": [18.5, 41.2, 33.2, 27.5, 62.1, 19.4, 45.5, 38.8],
            "visits": [0, 1, 2, 0, 3, 1, 4, 2],
            "active": [True, False, True, True, False, True, False, True],
            "city": ["Rome", "Paris", "Rome", "Oslo", "Paris", "Oslo", "Rome", "Paris"],
            "rating": ["low", "medium", "high", "low", "high", "medium", "low", "high"],
            "created_at": [f"2020-01-{day:02d}" for day in range(1, 9)],
            "notes": [
                "The customer asked for a replacement and described the fault.",
                "Shipment arrived late and the box was damaged on one side.",
                "Asked about the warranty after reading the printed manual.",
                "Left a detailed note about the installation appointment.",
                "Requested a callback to discuss the invoice discrepancy.",
                "Described how the device failed during the first week.",
                "Wrote a long complaint about the missing accessories.",
                "Explained the steps already tried before contacting support.",
            ],
        }
    )
    result = DatasetProfile().run(frame)
    document = result.to_dict()
    json.dumps(document)

    assert result.interpretation is None
    assert result.metadata["provisional"] is True
    assert result.metadata["drops_columns"] is False
    assert result.metadata["row_count"] == 8
    assert result.metadata["column_count"] == 8
    assert "drop" not in " ".join(result.warnings).lower()
    assert "delete" not in " ".join(result.warnings).lower()

    profiles = _columns(result)
    assert _column(profiles, "customer_id")["metadata"]["likely_semantic_type"] == (
        "identifier"
    )
    assert _column(profiles, "age")["metadata"]["storage_type"] == "float"
    assert _column(profiles, "age")["metadata"]["likely_semantic_type"] == "continuous"
    assert _column(profiles, "visits")["metadata"]["storage_type"] == "int"
    assert _column(profiles, "visits")["metadata"]["likely_semantic_type"] == "count"
    assert _column(profiles, "active")["metadata"]["storage_type"] == "boolean"
    assert _column(profiles, "active")["metadata"]["likely_semantic_type"] == "binary"
    assert _column(profiles, "city")["metadata"]["likely_semantic_type"] == (
        "nominal_categorical"
    )
    assert _column(profiles, "rating")["metadata"]["likely_semantic_type"] == (
        "ordinal_categorical"
    )
    assert _column(profiles, "created_at")["metadata"]["storage_type"] == "string"
    assert _column(profiles, "created_at")["metadata"]["likely_semantic_type"] == (
        "datetime"
    )
    assert _column(profiles, "notes")["metadata"]["likely_semantic_type"] == "text"
    identifier = _column(profiles, "customer_id")
    assert any("does not remove" in warning for warning in identifier["warnings"])


def test_storage_type_does_not_follow_the_semantic_type() -> None:
    codes = pd.DataFrame({"codes": ["1", "2", "1", "0"]})
    numbers = ColumnProfile(column="codes").run(codes)
    dates = ColumnProfile(column="when").run(
        pd.DataFrame(
            {"when": [datetime.date(2020, 1, 1), datetime.date(2020, 1, 2)]}
        )
    )

    assert numbers.metadata["storage_type"] == "string"
    assert numbers.metadata["likely_semantic_type"] == "count"
    assert dates.metadata["storage_type"] == "datetime"
    assert dates.metadata["likely_semantic_type"] == "datetime"


def test_negative_integers_stay_discrete() -> None:
    result = SemanticTypeDetector(column="delta").run(
        pd.DataFrame({"delta": [-2, -1, 0, 1, -2, 3, 1, 0]})
    )
    evidence = _evidence(result)

    assert evidence["likely_semantic_type"] == "discrete"
    assert "count" not in _candidate_types(evidence)


def test_a_name_hint_does_not_override_binary_values() -> None:
    result = ColumnProfile(column="id").run(
        pd.DataFrame({"id": ["yes", "no", "yes", "no", "yes"]})
    )

    assert result.metadata["likely_semantic_type"] == "binary"
    identifier = _signals(result)["identifier_detector"]
    assert identifier["evidence"]["likely_identifier"] is False
    assert identifier["evidence"]["name_hint"] is True


def test_unique_floats_stay_continuous() -> None:
    result = ColumnProfile(column="reading").run(
        pd.DataFrame({"reading": [0.2, 1.5, 2.8, 3.1, 4.7, 5.6, 6.4, 8.9]})
    )

    assert result.metadata["likely_semantic_type"] == "continuous"
    assert result.metadata["storage_type"] == "float"


def test_likely_identifier_is_a_warning_not_a_deletion() -> None:
    result = IdentifierDetector(column="user_id").run(
        pd.DataFrame({"user_id": [f"U{index:03d}" for index in range(12)]})
    )
    evidence = _evidence(result)

    assert evidence["likely_identifier"] is True
    assert result.metadata["drops_columns"] is False
    assert any("does not remove" in warning for warning in result.warnings)


def test_constant_column_is_kept_and_marked_weak() -> None:
    result = ColumnProfile(column="flag").run(pd.DataFrame({"flag": [7, 7, 7, 7]}))

    assert result.metadata["drops_columns"] is False
    assert _float(result.metadata["semantic_confidence"]) <= 0.45
    assert any("constant" in warning for warning in result.warnings)
    assert any("does not remove" in warning for warning in result.warnings)
    assert ConstantColumnDetector(column="flag").run(
        pd.DataFrame({"flag": [7, 7, 7, 7]})
    ).metadata["confidence"] == 1.0


def test_datetime_strings_and_ambiguous_order() -> None:
    parsed = DatetimeDetector(column="created_at").run(
        pd.DataFrame({"created_at": ["2020-01-03", "2020-05-09", "2021-12-01"]})
    )
    ambiguous = DatetimeDetector(column="event_date").run(
        pd.DataFrame({"event_date": ["01/02/2020", "03/04/2020", "05/06/2020"]})
    )

    assert _float(parsed.metadata["confidence"]) >= 0.8
    assert _evidence(parsed)["matched_format"] == "%Y-%m-%d"
    assert _evidence(ambiguous)["ambiguous_day_month"] is True
    assert any("ambiguous" in warning for warning in ambiguous.warnings)
    ambiguous_score = _float(ambiguous.metadata["confidence"])
    assert ambiguous_score < _float(parsed.metadata["confidence"])


def test_duration_patterns_and_timedeltas() -> None:
    text = ColumnProfile(column="wait").run(
        pd.DataFrame({"wait": ["5 minutes", "10 minutes", "1 hour", "30 seconds"]})
    )
    native = ColumnProfile(column="elapsed").run(
        pd.DataFrame(
            {
                "elapsed": [
                    datetime.timedelta(minutes=5),
                    datetime.timedelta(minutes=10),
                ]
            }
        )
    )

    assert text.metadata["storage_type"] == "string"
    assert text.metadata["likely_semantic_type"] == "duration"
    assert native.metadata["storage_type"] == "other"
    assert native.metadata["likely_semantic_type"] == "duration"


def test_a_duration_name_does_not_relabel_measurements() -> None:
    result = ColumnProfile(column="duration").run(
        pd.DataFrame({"duration": [0.2, 1.4, 2.8, 3.3, 4.1]})
    )

    assert result.metadata["likely_semantic_type"] == "continuous"
    candidates = _candidate_types(result.metadata)
    assert "duration" in candidates
    assert _float(result.metadata["semantic_confidence"]) > _candidate_confidence(
        result.metadata,
        "duration",
    )


def test_cardinality_and_uniqueness_are_counts() -> None:
    frame = pd.DataFrame({"city": ["Rome", "Paris", "Rome", None]})
    cardinality = _evidence(CardinalityDetector(column="city").run(frame))
    uniqueness = _evidence(UniquenessDetector(column="city").run(frame))

    assert cardinality["unique_count"] == 2
    assert cardinality["non_missing_count"] == 3
    assert cardinality["missing_count"] == 1
    assert cardinality["cardinality_level"] == "low"
    assert uniqueness["duplicate_count"] == 1
    assert uniqueness["is_unique"] is False


def test_blank_strings_count_as_missing_without_changing_storage() -> None:
    result = ColumnProfile(column="city").run(
        pd.DataFrame({"city": ["Rome", " ", "Paris", ""]})
    )

    assert result.metadata["blank_count"] == 2
    assert result.metadata["missing_count"] == 2
    assert result.metadata["storage_type"] == "string"
    assert any("blank" in warning for warning in result.warnings)


def test_an_empty_column_has_no_semantic_claim() -> None:
    result = ColumnProfile(column="notes").run(pd.DataFrame({"notes": [None, None]}))

    assert result.metadata["storage_type"] == "empty"
    assert result.metadata["likely_semantic_type"] is None
    assert result.metadata["confidence"] == 0.0
    assert any("non-missing" in warning for warning in result.warnings)


def test_mixed_values_are_not_forced_into_one_storage_type() -> None:
    result = DataTypeDetector(column="value").run(
        pd.DataFrame({"value": [1, "rome", 3]})
    )
    evidence = _evidence(result)

    assert evidence["storage_type"] == "mixed"
    assert _float(result.metadata["confidence"]) < 1.0


def test_numeric_detector_separates_counts_from_continuous_values() -> None:
    counts = _evidence(NumericDetector(column="visits").run(
        pd.DataFrame({"visits": [0, 1, 2, 0, 3]})
    ))
    readings = _evidence(NumericDetector(column="age").run(
        pd.DataFrame({"age": [1.5, 2.5, 3.5]})
    ))

    assert _float(counts["count_confidence"]) > _float(counts["continuous_confidence"])
    assert counts["integer_valued"] is True
    continuous = _float(readings["continuous_confidence"])
    assert continuous > _float(readings["discrete_confidence"])
    assert readings["integer_valued"] is False


def test_text_detector_ignores_a_small_vocabulary() -> None:
    cities = TextDetector(column="city").run(
        pd.DataFrame({"city": ["Rome", "Paris", "Rome", "Oslo"]})
    )
    notes = TextDetector(column="notes").run(
        pd.DataFrame(
            {
                "notes": [
                    "The package arrived late and the seal was broken.",
                    "Customer described a long list of missing parts today.",
                ]
            }
        )
    )

    assert _float(cities.metadata["confidence"]) <= 0.35
    assert _float(notes.metadata["confidence"]) >= 0.8


def test_invalid_frames_and_column_names_are_rejected() -> None:
    frame = pd.DataFrame({"age": [1, 2]})
    with pytest.raises(ValidationError, match="DataFrame"):
        DatasetProfile().run([{"age": 1}])
    with pytest.raises(ValidationError, match="not in the frame") as missing:
        ColumnProfile(column="income").run(frame)
    with pytest.raises(ValidationError, match="non-empty string"):
        NumericDetector(column="")
    with pytest.raises(ValidationError, match="unique"):
        DatasetProfile().run(pd.DataFrame([[1, 2]], columns=["age", "age"]))
    with pytest.raises(ValidationError, match="at least one column"):
        DatasetProfile().run(pd.DataFrame())

    assert missing.value.field == "column"


def test_a_non_pandas_frame_can_be_profiled() -> None:
    result = ColumnProfile(column="visits").run(
        _Frame({"visits": [0, 1, 1, 2, 0]})
    )

    assert result.metadata["likely_semantic_type"] == "count"
    assert result.metadata["storage_type"] == "int"


def _float(value: object) -> float:
    assert isinstance(value, float)
    return value


def _columns(result: AnalysisResult) -> list[dict[str, Any]]:
    evidence = result.metadata["evidence"]
    assert isinstance(evidence, Mapping)
    columns = evidence["columns"]
    assert isinstance(columns, tuple)
    documents: list[dict[str, Any]] = []
    for item in columns:
        assert isinstance(item, Mapping)
        documents.append(dict(item))
    return documents


def _column(columns: list[dict[str, Any]], name: str) -> dict[str, Any]:
    matches = [
        item
        for item in columns
        if isinstance(item.get("metadata"), Mapping)
        and item["metadata"].get("column") == name
    ]
    assert len(matches) == 1
    return matches[0]


def _evidence(result: AnalysisResult) -> Mapping[str, Any]:
    evidence = result.metadata["evidence"]
    assert isinstance(evidence, Mapping)
    return evidence


def _signals(result: AnalysisResult) -> Mapping[str, Any]:
    evidence = _evidence(result)
    signals = evidence["signals"]
    assert isinstance(signals, Mapping)
    return signals


def _candidate_types(evidence: Mapping[str, Any]) -> set[str]:
    candidates = evidence["candidates"]
    assert isinstance(candidates, tuple)
    return {str(item["type"]) for item in candidates if isinstance(item, Mapping)}


def _candidate_confidence(evidence: Mapping[str, Any], label: str) -> float:
    candidates = evidence["candidates"]
    assert isinstance(candidates, tuple)
    for item in candidates:
        if isinstance(item, Mapping) and item.get("type") == label:
            score = item["confidence"]
            assert isinstance(score, float)
            return score
    raise AssertionError(label)
