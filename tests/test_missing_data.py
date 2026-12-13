"""Missing-data diagnosis and imputation on synthetic frames."""

import json
import random
from collections.abc import Mapping
from typing import Any, cast

import pandas as pd
import pytest

from stat_engine.core import ValidationError
from stat_engine.data_quality.missing_data import (
    BackwardFill,
    BlankStringPolicy,
    ConstantImputation,
    ForwardFill,
    Interpolation,
    MCARTest,
    MeanImputation,
    MedianImputation,
    MissingCount,
    MissingnessCorrelation,
    MissingPattern,
    MissingPercentage,
    ModeImputation,
    ModeTiePolicy,
    RandomSampleImputation,
)


def test_diagnosis_does_not_change_partial_missing_data() -> None:
    frame = _frame()
    original = frame.copy(deep=True)
    result = MissingCount().run(frame)

    pd.testing.assert_frame_equal(frame, original)
    assert result.metadata["modifies_dataset"] is False
    assert result.metadata["number_changed"] == 0
    assert result.metadata["original_missing_count"] == 2
    assert result.metadata["resulting_missing_count"] == 2
    assert result.metadata["columns_affected"] == ()
    assert "does not change" in _limitations(result)[0]
    evidence = _evidence(result)
    columns = evidence["columns"]
    assert isinstance(columns, tuple)
    counts = {
        item["column"]: item["missing_count"]
        for item in columns
        if isinstance(item, Mapping)
    }
    assert counts == {"age": 1, "city": 1}
    assert evidence["rows_with_any_missing"] == 2


def test_percentages_patterns_and_correlations() -> None:
    frame = pd.DataFrame(
        {
            "age": [1.0, None, 3.0, None],
            "income": [None, None, 9.0, 10.0],
        }
    )
    percentage = MissingPercentage().run(frame)
    pattern = MissingPattern().run(frame)
    correlation = MissingnessCorrelation().run(frame)

    assert _evidence(percentage)["overall_missing_percentage"] == pytest.approx(0.5)
    patterns = _evidence(pattern)["patterns"]
    assert isinstance(patterns, tuple)
    assert isinstance(patterns[0], Mapping)
    assert patterns[0]["missing_columns"] == ()
    matrix = _evidence(correlation)["correlations"]
    assert isinstance(matrix, tuple)
    assert isinstance(matrix[0], tuple)
    assert matrix[0][0] == pytest.approx(1.0)
    assert matrix[0][1] == pytest.approx(0.0, abs=1e-12)
    assert all(item.metadata["modifies_dataset"] is False for item in (
        percentage,
        pattern,
        correlation,
    ))


def test_no_missing_and_all_missing_counts() -> None:
    complete = MissingCount().run(pd.DataFrame({"age": [1, 2], "city": ["a", "b"]}))
    empty_frame = pd.DataFrame({"age": [None, None], "city": [None, None]})
    empty = MissingCount().run(empty_frame)

    assert complete.metadata["original_missing_count"] == 0
    assert _evidence(complete)["rows_with_any_missing"] == 0
    assert empty.metadata["original_missing_count"] == 4
    assert _evidence(empty)["rows_with_any_missing"] == 2
    empty_percentage = MissingPercentage().run(pd.DataFrame({"age": []}))
    assert _evidence(empty_percentage)["overall_missing_percentage"] is None


def test_blank_strings_follow_the_selected_policy() -> None:
    frame = pd.DataFrame({"city": ["Rome", " ", ""]})
    missing = MissingCount(blanks=BlankStringPolicy.MISSING).run(frame)
    kept = MissingCount(blanks=BlankStringPolicy.KEEP).run(frame)

    assert missing.metadata["blank_policy"] == "missing"
    assert missing.metadata["original_missing_count"] == 2
    assert kept.metadata["blank_policy"] == "keep"
    assert kept.metadata["original_missing_count"] == 0


def test_mcar_screen_is_not_a_causal_claim() -> None:
    frame = pd.DataFrame(
        {
            "age": [1.0, 2.0, 3.0, None, None, None],
            "income": [1.0, 2.0, 3.0, 8.0, 9.0, 10.0],
        }
    )
    result = MCARTest().run(frame)
    evidence = _evidence(result)

    assert result.metadata["modifies_dataset"] is False
    assert evidence["method"] == "welch_mean_screening"
    assert evidence["departure_screen"] is True
    comparisons = evidence["comparisons"]
    assert isinstance(comparisons, tuple)
    assert isinstance(comparisons[0], Mapping)
    assert cast(float, comparisons[0]["p_value"]) < 0.05
    text = " ".join(_limitations(result))
    assert "Little" in text
    assert "MAR" in text
    assert "MNAR" in text


def test_mcar_screen_is_empty_when_nothing_is_missing() -> None:
    from stat_engine.core import StatisticalTestResult  # noqa: PLC0415

    result = MCARTest().run(pd.DataFrame({"age": [1.0, 2.0], "income": [3.0, 4.0]}))

    assert isinstance(result, StatisticalTestResult)
    assert result.metadata["identifies_issue"] is False
    assert result.statistic is None
    assert result.p_value is None
    assert _evidence(result)["comparison_count"] == 0
    assert _evidence(result)["departure_screen"] is False


def test_mean_and_median_imputation_return_a_new_table() -> None:
    frame = _frame()
    original = frame.copy(deep=True)
    mean = MeanImputation(columns=("age",)).run(frame)
    median = MedianImputation(columns=("age",)).run(frame)

    pd.testing.assert_frame_equal(frame, original)
    assert mean.metadata["modifies_dataset"] is True
    assert mean.metadata["number_changed"] == 1
    assert mean.metadata["columns_affected"] == ("age",)
    assert mean.metadata["original_missing_count"] == 2
    assert mean.metadata["resulting_missing_count"] == 1
    assert "was not modified" in _limitations(mean)[0]
    assert mean.dataset_values[0] == (1.0, 2.0, 3.0)
    assert median.dataset_values[0] == (1.0, 2.0, 3.0)
    document = mean.to_dict()
    json.dumps(document)
    dataset = document["dataset"]
    assert isinstance(dataset, dict)
    assert dataset["columns"] == ["age", "city"]


def test_imputations_cover_the_required_shapes() -> None:
    partial = MeanImputation().run(pd.DataFrame({"age": [1.0, None, 3.0]}))
    none = MeanImputation().run(pd.DataFrame({"age": [1.0, 2.0]}))
    all_missing = MeanImputation().run(pd.DataFrame({"age": [None, None]}))
    single_observed = MeanImputation().run(pd.DataFrame({"age": [4.0]}))
    single_missing = MeanImputation().run(pd.DataFrame({"age": [None]}))

    assert partial.dataset_values[0] == (1.0, 2.0, 3.0)
    assert none.metadata["number_changed"] == 0
    assert none.dataset_values[0] == (1.0, 2.0)
    assert all_missing.metadata["number_changed"] == 0
    assert all_missing.metadata["resulting_missing_count"] == 2
    assert single_observed.metadata["number_changed"] == 0
    assert single_missing.metadata["number_changed"] == 0
    assert single_missing.metadata["resulting_missing_count"] == 1


def test_categorical_mode_and_constant_fills() -> None:
    frame = pd.DataFrame({"city": ["Rome", None, "Rome", "Oslo"]})
    original = frame.copy(deep=True)
    mode = ModeImputation().run(frame)
    constant = ConstantImputation("unknown", columns=("city",)).run(frame)

    pd.testing.assert_frame_equal(frame, original)
    assert mode.dataset_values[0] == ("Rome", "Rome", "Rome", "Oslo")
    assert constant.dataset_values[0] == ("Rome", "unknown", "Rome", "Oslo")
    assert constant.metadata["modifies_dataset"] is True
    assert _evidence(constant)["fill"] == "unknown"


def test_tied_modes_require_an_explicit_policy() -> None:
    frame = pd.DataFrame({"city": ["Rome", "Oslo", None]})
    with pytest.raises(ValidationError, match="tied modes") as error:
        ModeImputation().run(frame)
    filled = ModeImputation(ties=ModeTiePolicy.FIRST_OBSERVED).run(frame)

    assert error.value.field == "city"
    assert filled.dataset_values[0] == ("Rome", "Oslo", "Rome")
    assert _evidence(filled)["tie_policy"] == "first_observed"


def test_mean_imputation_skips_a_category_unless_it_was_requested() -> None:
    frame = pd.DataFrame({"age": [1.0, None], "city": ["Rome", None]})
    result = MeanImputation().run(frame)

    assert result.metadata["columns_affected"] == ("age",)
    assert result.dataset_values[1] == ("Rome", None)
    assert any("Skipped city" in warning for warning in result.warnings)
    with pytest.raises(ValidationError, match="not numeric"):
        MeanImputation(columns=("city",)).run(frame)


def test_random_sample_is_reproducible_and_stays_inside_the_observed_values() -> None:
    frame = pd.DataFrame({"city": ["Rome", None, "Oslo", None]})
    first = RandomSampleImputation(generator=random.Random(1)).run(frame)
    second = RandomSampleImputation(generator=random.Random(1)).run(frame)

    assert first.dataset_values == second.dataset_values
    assert set(first.dataset_values[0]).issubset({"Rome", "Oslo"})
    assert first.metadata["number_changed"] == 2
    assert _evidence(first)["seeded"] is True


def test_time_ordered_fills_follow_row_order() -> None:
    frame = pd.DataFrame(
        {
            "day": ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"],
            "value": [10.0, None, None, 40.0],
        }
    )
    original = frame.copy(deep=True)
    forward = ForwardFill(columns=("value",)).run(frame)
    backward = BackwardFill(columns=("value",)).run(frame)
    interpolated = Interpolation(columns=("value",)).run(frame)

    pd.testing.assert_frame_equal(frame, original)
    assert forward.dataset_values[1] == (10.0, 10.0, 10.0, 40.0)
    assert backward.dataset_values[1] == (10.0, 40.0, 40.0, 40.0)
    assert interpolated.dataset_values[1] == (10.0, 20.0, 30.0, 40.0)
    assert forward.dataset_values[0] == tuple(frame["day"])
    assert "row order" in " ".join(_limitations(forward)).lower()
    assert "not a forecast" in " ".join(_limitations(interpolated)).lower()


def test_edge_fills_leave_unbounded_gaps_missing() -> None:
    values = pd.DataFrame({"value": [None, 10.0, None]})
    single = pd.DataFrame({"value": [None]})

    assert ForwardFill().run(values).dataset_values[0] == (None, 10.0, 10.0)
    assert BackwardFill().run(values).dataset_values[0] == (10.0, 10.0, None)
    assert Interpolation().run(values).metadata["number_changed"] == 0
    assert Interpolation().run(single).metadata["resulting_missing_count"] == 1
    assert ForwardFill().run(pd.DataFrame({"city": [None, "Rome"]})).dataset_values[
        0
    ] == (None, "Rome")


def test_invalid_settings_are_rejected() -> None:
    frame = pd.DataFrame({"age": [1.0, None]})
    with pytest.raises(ValidationError, match="DataFrame"):
        MissingCount().run([1, None])
    with pytest.raises(ValidationError, match="BlankStringPolicy"):
        MissingPercentage(blanks="missing").run(frame)  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="fill") as error:
        ConstantImputation(None).run(frame)
    with pytest.raises(ValidationError, match="not in the frame"):
        ForwardFill(columns=("income",)).run(frame)

    assert error.value.field == "fill"


def _frame() -> pd.DataFrame:
    return pd.DataFrame({"age": [1.0, None, 3.0], "city": ["Rome", "Oslo", None]})


def _evidence(result: object) -> Mapping[str, Any]:
    metadata = result.metadata  # type: ignore[attr-defined]
    evidence = metadata["evidence"]
    assert isinstance(evidence, Mapping)
    return evidence


def _limitations(result: object) -> tuple[str, ...]:
    metadata = result.metadata  # type: ignore[attr-defined]
    limitations = metadata["limitations"]
    assert isinstance(limitations, tuple)
    return limitations
