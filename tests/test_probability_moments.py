"""Expectation, probability variance, and covariance."""

import math
from collections.abc import Sequence
from typing import cast

import numpy as np
import pytest

from stat_engine.core import StatEngineError, ValidationError
from stat_engine.descriptive import Variance as SampleVariance
from stat_engine.probability import (
    Covariance,
    DiscreteDistribution,
    Expectation,
    JointDistribution,
    Variance,
)
from stat_engine.probability.covariance import calculate_covariance

_BERNOULLI = DiscreteDistribution(
    outcomes=[0, 1],
    probabilities=[0.25, 0.75],
)
_THREE = DiscreteDistribution(
    outcomes=[1, 2, 3],
    probabilities=[0.25, 0.25, 0.5],
)


def test_expectation_of_a_bernoulli_is_the_success_probability() -> None:
    result = Expectation().run(_BERNOULLI)

    assert result.algorithm_name == "expectation"
    assert result.metadata["expectation"] == 0.75
    assert result.metadata["support_size"] == 2


def test_variance_matches_the_expectation_identity() -> None:
    distribution = _THREE
    squares = DiscreteDistribution(
        outcomes=[1, 4, 9],
        probabilities=[0.25, 0.25, 0.5],
    )
    mean = Expectation().run(distribution).metadata["expectation"]
    second = Expectation().run(squares).metadata["expectation"]
    result = Variance().run(distribution)

    assert result.algorithm_name == "probability_variance"
    assert isinstance(mean, float)
    assert isinstance(second, float)
    assert mean == 2.25
    assert second == 5.75
    assert result.metadata["expectation"] == mean
    assert result.metadata["second_moment"] == second
    assert result.metadata["variance"] == second - mean**2
    assert result.metadata["variance"] == 0.6875


def test_variance_matches_the_centered_definition_and_numpy() -> None:
    outcomes = [1.5, -2.0, 4.0]
    probabilities = [0.2, 0.5, 0.3]
    result = Variance().run(
        DiscreteDistribution(outcomes=outcomes, probabilities=probabilities)
    )
    mean = float(np.average(outcomes, weights=probabilities))
    centered = math.fsum(
        probability * (outcome - mean) ** 2
        for outcome, probability in zip(outcomes, probabilities, strict=True)
    )
    reference = float(np.average(outcomes, weights=probabilities))
    second = float(np.average([value**2 for value in outcomes], weights=probabilities))

    assert _close(result.metadata["expectation"], reference)
    assert _close(result.metadata["variance"], second - reference**2)
    assert _close(result.metadata["variance"], centered)


def test_bernoulli_variance_is_p_times_one_minus_p() -> None:
    result = Variance().run(_BERNOULLI)

    assert result.metadata["variance"] == 0.25 * 0.75


def test_a_constant_distribution_has_variance_zero() -> None:
    distribution = DiscreteDistribution(outcomes=[4, 4], probabilities=[0.5, 0.5])

    assert Expectation().run(distribution).metadata["expectation"] == 4.0
    assert Variance().run(distribution).metadata["variance"] == 0.0


def test_fair_die_expectation_and_variance() -> None:
    faces = list(range(1, 7))
    die = DiscreteDistribution(outcomes=faces, probabilities=[1 / 6] * 6)
    result = Variance().run(die)

    second_moment = result.metadata["second_moment"]
    assert isinstance(second_moment, float)
    assert Expectation().run(die).metadata["expectation"] == 3.5
    assert _close(result.metadata["variance"], 35 / 12)
    assert _close(result.metadata["variance"], second_moment - 3.5**2)


def test_expectation_is_linear() -> None:
    outcomes = [1, 2, 3]
    probabilities = [0.25, 0.25, 0.5]
    mean = Expectation().run(
        DiscreteDistribution(outcomes=outcomes, probabilities=probabilities)
    ).metadata["expectation"]
    shifted = Expectation().run(
        DiscreteDistribution(
            outcomes=[2 * value + 3 for value in outcomes],
            probabilities=probabilities,
        )
    ).metadata["expectation"]

    assert isinstance(mean, float)
    assert shifted == 2 * mean + 3


def test_probability_variance_is_not_the_sample_variance() -> None:
    probabilistic = Variance().run(_THREE).metadata["variance"]
    sample = SampleVariance().run([1, 2, 3]).metadata["variance"]

    assert probabilistic == 0.6875
    assert sample == 1.0


def test_covariance_identity_and_symmetry() -> None:
    joint = JointDistribution(
        x=[0, 0, 1, 1],
        y=[0, 1, 0, 1],
        probabilities=[0.125, 0.25, 0.125, 0.5],
    )
    swapped = JointDistribution(
        x=joint.y,
        y=joint.x,
        probabilities=joint.probabilities,
    )
    result = Covariance().run(joint)
    covariance = result.metadata["covariance"]
    mean_x = result.metadata["expectation_x"]
    mean_y = result.metadata["expectation_y"]
    product = result.metadata["expectation_product"]

    assert result.algorithm_name == "covariance"
    assert isinstance(mean_x, float)
    assert isinstance(mean_y, float)
    assert isinstance(product, float)
    assert covariance == product - mean_x * mean_y
    assert Covariance().run(swapped).metadata["covariance"] == covariance
    direct = calculate_covariance(
        [0, 0, 1, 1],
        [0, 1, 0, 1],
        [0.125, 0.25, 0.125, 0.5],
    )
    assert direct[0] == covariance


def test_covariance_of_a_variable_with_itself_is_its_variance() -> None:
    probabilities = [0.5, 0.5]
    covariance = Covariance().run(
        JointDistribution(x=[0, 1], y=[0, 1], probabilities=probabilities)
    )
    variance = Variance().run(
        DiscreteDistribution(outcomes=[0, 1], probabilities=probabilities)
    )

    assert covariance.metadata["covariance"] == 0.25
    assert covariance.metadata["covariance"] == variance.metadata["variance"]


def test_independent_joint_has_zero_covariance_and_variance_adds() -> None:
    probabilities = [0.25, 0.25, 0.25, 0.25]
    x_values = [0, 0, 1, 1]
    y_values = [0, 1, 0, 1]
    covariance = Covariance().run(
        JointDistribution(x=x_values, y=y_values, probabilities=probabilities)
    )
    variance_x = Variance().run(
        DiscreteDistribution(outcomes=x_values, probabilities=probabilities)
    )
    variance_y = Variance().run(
        DiscreteDistribution(outcomes=y_values, probabilities=probabilities)
    )
    variance_sum = Variance().run(
        DiscreteDistribution(
            outcomes=[
                left + right
                for left, right in zip(x_values, y_values, strict=True)
            ],
            probabilities=probabilities,
        )
    )
    cov = covariance.metadata["covariance"]
    var_x = variance_x.metadata["variance"]
    var_y = variance_y.metadata["variance"]
    var_sum = variance_sum.metadata["variance"]

    assert cov == 0.0
    assert isinstance(var_x, float)
    assert isinstance(var_y, float)
    assert var_sum == var_x + var_y + 2 * cov


def test_perfect_negative_dependence_has_negative_covariance() -> None:
    result = Covariance().run(
        JointDistribution(x=[0, 1], y=[1, 0], probabilities=[0.5, 0.5])
    )

    assert result.metadata["covariance"] == -0.25
    assert result.metadata["expectation_product"] == 0.0


def test_covariance_matches_numpy() -> None:
    x_values = [1.5, -2.0, 4.0]
    y_values = [0.5, 2.0, -1.0]
    probabilities = [0.2, 0.5, 0.3]
    result = Covariance().run(
        JointDistribution(x=x_values, y=y_values, probabilities=probabilities)
    )
    mean_x = float(np.average(x_values, weights=probabilities))
    mean_y = float(np.average(y_values, weights=probabilities))
    product = float(
        np.average(
            [left * right for left, right in zip(x_values, y_values, strict=True)],
            weights=probabilities,
        )
    )

    assert _close(result.metadata["covariance"], product - mean_x * mean_y)


def test_zero_probability_atoms_do_not_change_the_expectation() -> None:
    with_zero = Expectation().run(
        DiscreteDistribution(outcomes=[2, 9], probabilities=[1.0, 0.0])
    )
    point = Expectation().run(DiscreteDistribution(outcomes=[2], probabilities=[1]))

    assert with_zero.metadata["expectation"] == point.metadata["expectation"] == 2.0
    assert with_zero.metadata["support_size"] == 2


def test_distribution_inputs_are_rejected() -> None:
    cases: tuple[tuple[object, str], ...] = (
        (None, "DiscreteDistribution"),
        (
            DiscreteDistribution(outcomes=[], probabilities=[]),
            "at least one",
        ),
        (
            DiscreteDistribution(outcomes=[1, 2], probabilities=[1.0]),
            "same length",
        ),
        (
            DiscreteDistribution(outcomes=[1, 2], probabilities=[0.2, 0.2]),
            "sum to 1",
        ),
        (
            DiscreteDistribution(outcomes=[True], probabilities=[1]),
            "real number",
        ),
        (
            DiscreteDistribution(outcomes=[1], probabilities=[True]),
            "real number",
        ),
        (
            DiscreteDistribution(outcomes=[float("nan")], probabilities=[1.0]),
            "finite",
        ),
        (
            DiscreteDistribution(outcomes=[float("inf")], probabilities=[1.0]),
            "finite",
        ),
        (
            DiscreteDistribution(outcomes=[10**400], probabilities=[1]),
            "finite",
        ),
        (
            DiscreteDistribution(outcomes=[1], probabilities=[-0.1]),
            "between 0 and 1",
        ),
        (
            DiscreteDistribution(outcomes=[1], probabilities=[1.5]),
            "between 0 and 1",
        ),
        (
            DiscreteDistribution(outcomes="12", probabilities=[1]),
            "sequence",
        ),
        (
            DiscreteDistribution(
                outcomes=cast(Sequence[object], (value for value in [1])),
                probabilities=[1],
            ),
            "sequence",
        ),
        (
            DiscreteDistribution(outcomes=[[1]], probabilities=[1]),
            "real number",
        ),
    )
    for data, match in cases:
        with pytest.raises(ValidationError, match=match):
            Expectation().run(data)  # type: ignore[arg-type]
        with pytest.raises(ValidationError, match=match):
            Variance().run(data)  # type: ignore[arg-type]


def test_joint_inputs_are_rejected() -> None:
    with pytest.raises(ValidationError, match="JointDistribution"):
        Covariance().run(None)  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="same length"):
        Covariance().run(
            JointDistribution(x=[0, 1], y=[0], probabilities=[1.0])
        )
    with pytest.raises(ValidationError, match="sum to 1"):
        Covariance().run(
            JointDistribution(x=[0, 1], y=[1, 0], probabilities=[0.2, 0.2])
        )


def test_squared_outcomes_that_overflow_raise() -> None:
    huge = 10**200
    distribution = DiscreteDistribution(outcomes=[huge], probabilities=[1])

    expectation = Expectation().run(distribution).metadata["expectation"]
    assert isinstance(expectation, float)
    assert math.isfinite(expectation)
    with pytest.raises(StatEngineError, match="weighted sum"):
        Variance().run(distribution)


def _close(actual: object, expected: float) -> bool:
    if isinstance(actual, bool) or not isinstance(actual, (int, float)):
        return False
    return math.isclose(float(actual), expected, rel_tol=0.0, abs_tol=1e-12)
