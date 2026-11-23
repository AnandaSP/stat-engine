"""Tests for mode, frequency tables, and contingency tables."""

import pytest

from stat_engine.core import AnalysisResult, ValidationError
from stat_engine.core._json import JSONValue
from stat_engine.descriptive import (
    ContingencyData,
    ContingencyTable,
    FrequencyTable,
    MissingValuePolicy,
    Mode,
)


def test_mode_returns_every_most_frequent_value() -> None:
    result = Mode().run([3, 1, 3, 2, 2])

    metadata = result.to_dict()["metadata"]
    assert isinstance(metadata, dict)
    assert metadata["modes"] == [2, 3]
    assert result.metadata["frequency"] == 2


def test_unique_values_are_all_modes() -> None:
    result = Mode().run(["b", "a"])

    metadata = result.to_dict()["metadata"]
    assert isinstance(metadata, dict)
    assert metadata["modes"] == ["a", "b"]
    assert result.metadata["frequency"] == 1


def test_bools_are_not_merged_with_integers() -> None:
    table = FrequencyTable().run([True, 1, 1.0, False])
    payload = _metadata(table)

    assert payload["levels"] == [False, True, 1, 1.0]
    assert payload["counts"] == [1, 1, 1, 1]


def test_frequency_table_sorts_strings_and_omits_missing_values() -> None:
    result = FrequencyTable(missing=MissingValuePolicy.OMIT).run(
        ["red", None, "blue", "red"]
    )

    payload = _metadata(result)
    assert payload["levels"] == ["blue", "red"]
    assert payload["counts"] == [1, 2]
    assert result.metadata["sample_size"] == 3
    assert result.metadata["missing_count"] == 1


def test_frequency_table_rejects_infinity_and_a_bare_string() -> None:
    with pytest.raises(ValidationError, match="finite"):
        FrequencyTable().run([1.0, float("inf")])
    with pytest.raises(ValidationError, match="sequence of categories"):
        Mode().run("red")


def test_contingency_table_counts_pairs() -> None:
    result = ContingencyTable().run(
        ContingencyData(rows=["a", "a", "b"], columns=["x", "y", "x"])
    )
    payload = _metadata(result)

    assert payload["row_levels"] == ["a", "b"]
    assert payload["column_levels"] == ["x", "y"]
    assert payload["counts"] == [[1, 1], [1, 0]]
    assert result.metadata["sample_size"] == 3


def test_contingency_table_rejects_unequal_lengths_and_missing_pairs() -> None:
    with pytest.raises(ValidationError, match="same length") as length_error:
        ContingencyTable().run(ContingencyData(rows=["a"], columns=["x", "y"]))
    with pytest.raises(ValidationError, match="missing") as missing_error:
        ContingencyTable().run(ContingencyData(rows=["a", None], columns=["x", "y"]))

    omitted = ContingencyTable(missing=MissingValuePolicy.OMIT).run(
        ContingencyData(rows=["a", None], columns=["x", "y"])
    )

    assert length_error.value.field == "columns"
    assert missing_error.value.field == "rows[1]"
    assert omitted.metadata["sample_size"] == 1
    assert _metadata(omitted)["counts"] == [[1]]


def _metadata(result: AnalysisResult) -> dict[str, JSONValue]:
    metadata = result.to_dict()["metadata"]
    if not isinstance(metadata, dict):
        raise AssertionError(metadata)
    return metadata
