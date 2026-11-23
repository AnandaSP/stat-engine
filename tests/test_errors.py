"""Tests for the validation error model."""

import json

import pytest

from stat_engine.core import StatEngineError, ValidationError
from stat_engine.core.errors import require_text, require_texts


def test_validation_error_is_a_stat_engine_error() -> None:
    error = ValidationError("sample is empty", field="values")

    assert isinstance(error, StatEngineError)
    assert error.field == "values"
    assert str(error) == "sample is empty"


def test_validation_error_field_defaults_to_none() -> None:
    error = ValidationError("input is invalid")

    assert error.field is None


def test_validation_error_serializes() -> None:
    payload = ValidationError("sample is empty", field="values").to_dict()

    assert payload == {
        "type": "ValidationError",
        "message": "sample is empty",
        "field": "values",
    }
    assert json.loads(json.dumps(payload)) == payload


def test_require_text_rejects_blank_and_padded_values() -> None:
    assert require_text("welch_t_test", field="algorithm_name") == "welch_t_test"
    with pytest.raises(ValidationError, match="non-empty") as empty:
        require_text("  ", field="algorithm_name")
    with pytest.raises(ValidationError, match="whitespace") as padded:
        require_text(" welch_t_test ", field="algorithm_name")

    assert empty.value.field == "algorithm_name"
    assert padded.value.field == "algorithm_name"


def test_require_texts_returns_a_tuple() -> None:
    assert require_texts(["independent observations"], field="assumptions") == (
        "independent observations",
    )
    with pytest.raises(ValidationError, match="sequence of strings"):
        require_texts("independent observations", field="assumptions")
