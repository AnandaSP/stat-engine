"""Tests for algorithm recommendations."""

import json
from dataclasses import FrozenInstanceError

import pytest

from stat_engine.core import Recommendation, ValidationError


def test_recommendation_serializes_without_a_target() -> None:
    recommendation = Recommendation(
        algorithm_name="welch_t_test",
        rationale="Two numeric groups have unequal sample sizes.",
        parameters={"alpha": 0.05},
        warnings=["group sizes differ"],
    )

    payload = recommendation.to_dict()
    assert payload == {
        "algorithm_name": "welch_t_test",
        "rationale": "Two numeric groups have unequal sample sizes.",
        "parameters": {"alpha": 0.05},
        "warnings": ["group sizes differ"],
    }
    assert "target" not in payload
    assert json.loads(json.dumps(payload)) == payload


def test_recommendation_is_immutable_and_copies_parameters() -> None:
    alternatives = ["two-sided"]
    parameters: dict[str, object] = {"alpha": 0.05, "alternatives": alternatives}
    recommendation = Recommendation(
        algorithm_name="welch_t_test",
        rationale="Two numeric groups have unequal sample sizes.",
        parameters=parameters,
    )

    parameters["alpha"] = 0.1
    alternatives.append("greater")
    with pytest.raises(TypeError):
        recommendation.parameters["alpha"] = 0.2  # type: ignore[index]
    with pytest.raises(FrozenInstanceError):
        recommendation.rationale = "changed"  # type: ignore[misc]

    assert recommendation.to_dict()["parameters"] == {
        "alpha": 0.05,
        "alternatives": ["two-sided"],
    }


def test_recommendation_requires_a_name_and_rationale() -> None:
    with pytest.raises(ValidationError, match="algorithm_name"):
        Recommendation(algorithm_name=" ", rationale="Two numeric groups.")
    with pytest.raises(ValidationError, match="rationale"):
        Recommendation(algorithm_name="welch_t_test", rationale=" ")
