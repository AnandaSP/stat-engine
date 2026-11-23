"""Tests for analysis and statistical test results."""

import json
from dataclasses import FrozenInstanceError

import pytest

from stat_engine.core import (
    AnalysisResult,
    ConfidenceInterval,
    EffectSize,
    StatisticalTestResult,
    ValidationError,
)


def test_analysis_result_defaults_and_serialization() -> None:
    result = AnalysisResult(algorithm_name="row_count")

    assert result.warnings == ()
    assert result.interpretation is None
    assert result.metadata == {}
    payload = result.to_dict()
    assert payload == {
        "algorithm_name": "row_count",
        "warnings": [],
        "interpretation": None,
        "metadata": {},
    }
    assert json.loads(json.dumps(payload)) == payload


def test_analysis_result_is_immutable_and_copies_metadata() -> None:
    groups = ["a", "b"]
    metadata: dict[str, object] = {"groups": groups}
    result = AnalysisResult(algorithm_name="row_count", metadata=metadata)

    groups.append("c")
    metadata["added"] = True
    with pytest.raises(TypeError):
        result.metadata["groups"] = ()  # type: ignore[index]
    with pytest.raises(FrozenInstanceError):
        result.algorithm_name = "other"  # type: ignore[misc]

    assert result.to_dict()["metadata"] == {"groups": ["a", "b"]}


def test_analysis_result_rejects_invalid_fields() -> None:
    with pytest.raises(ValidationError, match="algorithm_name") as blank:
        AnalysisResult(algorithm_name=" ")
    with pytest.raises(ValidationError, match="interpretation") as interpretation:
        AnalysisResult(algorithm_name="row_count", interpretation=" ")
    with pytest.raises(ValidationError, match="finite") as non_finite:
        AnalysisResult(algorithm_name="row_count", metadata={"mean": float("nan")})

    assert blank.value.field == "algorithm_name"
    assert interpretation.value.field == "interpretation"
    assert non_finite.value.field == "metadata.mean"


def test_statistical_test_result_allows_optional_inferential_fields() -> None:
    result = StatisticalTestResult(algorithm_name="bootstrap_mean")

    assert result.statistic is None
    assert result.p_value is None
    assert result.degrees_of_freedom == ()
    assert result.effect_size is None
    assert result.confidence_interval is None
    assert result.sample_size is None
    assert result.assumptions == ()
    assert isinstance(result, AnalysisResult)


def test_statistical_test_result_serializes_inferential_fields() -> None:
    result = StatisticalTestResult(
        algorithm_name="welch_t_test",
        statistic=2.5,
        p_value=0.02,
        degrees_of_freedom=[12.5],
        effect_size=EffectSize(name="cohen_d", value=-0.4),
        confidence_interval=ConfidenceInterval(lower=-1.0, upper=0.2, level=0.95),
        sample_size=30,
        assumptions=["independent observations"],
        warnings=["variance differs by group"],
        interpretation="The group means differ.",
        metadata={"alpha": 0.05},
    )

    payload = result.to_dict()
    assert payload == {
        "algorithm_name": "welch_t_test",
        "test_name": "welch_t_test",
        "null_hypothesis": None,
        "alternative_hypothesis": None,
        "statistic": 2.5,
        "p_value": 0.02,
        "degrees_of_freedom": [12.5],
        "effect_size": {"name": "cohen_d", "value": -0.4},
        "confidence_interval": {"lower": -1.0, "upper": 0.2, "level": 0.95},
        "sample_size": 30,
        "assumptions": ["independent observations"],
        "diagnostics": {},
        "warnings": ["variance differs by group"],
        "interpretation": "The group means differ.",
        "metadata": {"alpha": 0.05},
    }
    assert json.loads(json.dumps(payload)) == payload


def test_statistical_test_result_rejects_invalid_inference() -> None:
    cases = (
        {"p_value": 1.1},
        {"p_value": True},
        {"statistic": float("inf")},
        {"degrees_of_freedom": [-1.0]},
        {"sample_size": 0},
        {"sample_size": 1.5},
        {"assumptions": "independent observations"},
        {"effect_size": {"name": "cohen_d", "value": 0.2}},
    )

    for kwargs in cases:
        with pytest.raises(ValidationError):
            StatisticalTestResult(algorithm_name="welch_t_test", **kwargs)


def test_confidence_interval_rejects_inverted_bounds_and_bad_level() -> None:
    with pytest.raises(ValidationError, match="lower") as inverted:
        ConfidenceInterval(lower=1.0, upper=0.0, level=0.95)
    with pytest.raises(ValidationError, match="level") as level:
        ConfidenceInterval(lower=0.0, upper=1.0, level=1.0)

    assert inverted.value.field == "confidence_interval"
    assert level.value.field == "confidence_interval.level"
    assert ConfidenceInterval(lower=1.0, upper=1.0, level=0.9).to_dict()["lower"] == 1.0


def test_effect_size_rejects_a_blank_name() -> None:
    with pytest.raises(ValidationError, match="effect_size.name"):
        EffectSize(name=" ", value=0.2)

    assert EffectSize(name="odds_ratio", value=1).value == 1.0
