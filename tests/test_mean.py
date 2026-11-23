"""Tests for the arithmetic mean."""

import math
import warnings
from collections.abc import Sequence

import numpy as np
import pytest

from stat_engine.core import AnalysisResult, StatEngineError, ValidationError
from stat_engine.descriptive.mean import Mean, MissingValuePolicy


def test_mean_of_integers() -> None:
    result = Mean().run([1, 2, 3, 4])

    assert isinstance(result, AnalysisResult)
    assert result.algorithm_name == "mean"
    assert result.metadata["mean"] == 2.5
    assert result.metadata["sample_size"] == 4
    assert result.metadata["missing_count"] == 0
    assert result.metadata["missing_policy"] == "error"
    assert result.warnings == ()


def test_mean_of_negative_and_mixed_numbers() -> None:
    assert Mean().run([-5, 5]).metadata["mean"] == 0.0
    assert Mean().run([1, 2.5, 3]).metadata["mean"] == 2.1666666666666665
    assert Mean().run([42]).metadata["mean"] == 42.0
    assert Mean().run((0.0, -0.0, 0.0)).metadata["mean"] == 0.0


def test_rejects_missing_input_empty_data_and_non_numeric_values() -> None:
    with pytest.raises(ValidationError, match="required") as missing:
        Mean().run(None)  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="at least one") as empty:
        Mean().run([])
    with pytest.raises(ValidationError, match="one-dimensional sequence") as text:
        Mean().run("123")
    with pytest.raises(ValidationError, match="real number") as word:
        Mean().run([1, "2", 3])
    with pytest.raises(ValidationError, match="one-dimensional") as grid:
        Mean().run([[1, 2], [3, 4]])
    with pytest.raises(ValidationError, match="real number") as boolean:
        Mean().run([True, False])

    assert missing.value.field == "data"
    assert empty.value.field == "data"
    assert text.value.field == "data"
    assert word.value.field == "data[1]"
    assert grid.value.field == "data[0]"
    assert boolean.value.field == "data[0]"


def test_error_policy_rejects_nan_none_and_infinity() -> None:
    with pytest.raises(ValidationError, match="missing") as nan:
        Mean().run([1.0, float("nan"), 3.0])
    with pytest.raises(ValidationError, match="missing") as none:
        Mean().run([1, None, 3])
    with pytest.raises(ValidationError, match="finite") as positive:
        Mean().run([1.0, float("inf")])
    with pytest.raises(ValidationError, match="finite") as negative:
        Mean(missing=MissingValuePolicy.OMIT).run([1.0, float("-inf")])

    assert nan.value.field == "data[1]"
    assert none.value.field == "data[1]"
    assert positive.value.field == "data[1]"
    assert negative.value.field == "data[1]"


def test_omit_policy_drops_missing_values_and_warns() -> None:
    result = Mean(missing=MissingValuePolicy.OMIT).run([1.0, None, float("nan"), 3.0])

    assert result.metadata["mean"] == 2.0
    assert result.metadata["sample_size"] == 2
    assert result.metadata["missing_count"] == 2
    assert result.warnings == ("Omitted 2 missing values.",)


def test_omit_policy_rejects_a_sample_with_no_remaining_values() -> None:
    with pytest.raises(ValidationError, match="no numeric values") as error:
        Mean(missing=MissingValuePolicy.OMIT).run([None, float("nan")])

    assert error.value.field == "data"


def test_rejects_an_invalid_missing_policy() -> None:
    with pytest.raises(ValidationError, match="MissingValuePolicy") as error:
        Mean(missing="omit")  # type: ignore[arg-type]

    assert error.value.field == "missing"


def test_integer_mean_too_large_for_float() -> None:
    with pytest.raises(StatEngineError, match="finite float"):
        Mean().run([10**400, 10**400])


def test_matches_numpy_on_well_conditioned_samples() -> None:
    samples = (
        [1, 2, 3, 4],
        [-2.5, 0.5, 3.0],
        [0.1] * 10,
        [1.0, -1.0, 2.5, 4.5],
        list(range(50)),
    )
    for sample in samples:
        ours = _mean_of(sample)
        reference = _numpy_mean(sample)
        assert math.isclose(ours, reference, rel_tol=0.0, abs_tol=1e-15)


def test_compensated_sum_keeps_a_small_term_numpy_drops() -> None:
    sample = [1e16, 1.0, -1e16]
    ours = _mean_of(sample)
    reference = _numpy_mean(sample)

    exact = 1.0 / 3.0
    assert reference == 0.0
    assert math.isclose(ours, exact, rel_tol=0.0, abs_tol=1e-16)
    assert abs(ours - exact) < abs(reference - exact)


def test_exact_integer_sum_is_closer_than_numpy_for_large_integers() -> None:
    sample = [2**53, 2**53, 1]
    ours = _mean_of(sample)
    exact = sum(sample) / len(sample)
    reference = _numpy_mean(sample)

    assert ours == exact
    assert ours - reference == 1.0


def test_huge_finite_values_stay_finite() -> None:
    sample = [1e308, 1e308, -1e308]
    ours = _mean_of(sample)

    assert math.isfinite(ours)
    assert math.isclose(ours, 1e308 / 3.0, rel_tol=1e-15)
    assert math.isinf(_numpy_mean(sample))


def _mean_of(sample: Sequence[object]) -> float:
    value = Mean().run(sample).metadata["mean"]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AssertionError(f"mean must be a real number, got {value!r}")
    return float(value)


def _numpy_mean(sample: Sequence[object]) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return float(np.mean(np.asarray(sample, dtype=np.float64)))
