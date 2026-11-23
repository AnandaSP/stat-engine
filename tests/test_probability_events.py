"""Conditional probability, Bayes' theorem, and independence."""

import pytest

from stat_engine.core import ValidationError
from stat_engine.probability import (
    BayesData,
    BayesTheorem,
    ConditionalIndependence,
    ConditionalIndependenceData,
    ConditionalProbability,
    ConditionalProbabilityData,
    Independence,
    IndependenceData,
)


def test_conditional_probability_on_a_quarter_inside_a_half() -> None:
    # P(A and B) = 1/4 and P(B) = 1/2, so half of B is also A.
    result = ConditionalProbability().run(
        ConditionalProbabilityData(joint=0.25, condition=0.5)
    )

    assert result.algorithm_name == "conditional_probability"
    assert result.metadata["conditional_probability"] == 0.5
    assert result.metadata["joint_probability"] == 0.25
    assert result.metadata["condition_probability"] == 0.5


def test_conditional_probability_rejects_an_impossible_condition() -> None:
    with pytest.raises(ValidationError, match="probability 0") as error:
        ConditionalProbability().run(
            ConditionalProbabilityData(joint=0.0, condition=0.0)
        )

    assert error.value.field == "condition"
    with pytest.raises(ValidationError, match="cannot exceed") as exceeded:
        ConditionalProbability().run(
            ConditionalProbabilityData(joint=0.4, condition=0.25)
        )

    assert exceeded.value.field == "joint"


def test_bayes_direct_evidence_matches_conditioning_on_the_joint() -> None:
    # P(H) = 1/2, P(E | H) = 3/4, P(E) = 1/2.
    # P(H and E) = 3/8, so P(H | E) = (3/8) / (1/2) = 3/4.
    prior = 0.5
    likelihood = 0.75
    evidence = 0.5
    posterior = BayesTheorem().run(
        BayesData(prior=prior, likelihood=likelihood, evidence=evidence)
    )
    conditional = ConditionalProbability().run(
        ConditionalProbabilityData(joint=likelihood * prior, condition=evidence)
    )

    assert posterior.algorithm_name == "bayes_theorem"
    assert posterior.metadata["posterior"] == 0.75
    assert posterior.metadata["evidence_source"] == "given"
    assert posterior.metadata["posterior"] == conditional.metadata[
        "conditional_probability"
    ]
    assert "likelihood_complement" not in posterior.metadata


def test_bayes_total_probability_matches_the_direct_form() -> None:
    # P(H) = 1/4, P(E | H) = 1/2, P(E | not H) = 1/4.
    # P(E) = (1/2)(1/4) + (1/4)(3/4) = 5/16.
    # P(H | E) = (1/8) / (5/16) = 2/5.
    direct = BayesTheorem().run(
        BayesData(prior=0.25, likelihood=0.5, evidence=0.3125)
    )
    expanded = BayesTheorem().run(
        BayesData(prior=0.25, likelihood=0.5, likelihood_complement=0.25)
    )
    both = BayesTheorem().run(
        BayesData(
            prior=0.25,
            likelihood=0.5,
            evidence=0.3125,
            likelihood_complement=0.25,
        )
    )

    assert direct.metadata["posterior"] == 0.4
    assert expanded.metadata["posterior"] == direct.metadata["posterior"]
    assert expanded.metadata["evidence"] == 0.3125
    assert expanded.metadata["evidence_source"] == "total_probability"
    assert expanded.metadata["likelihood_complement"] == 0.25
    assert both.metadata["posterior"] == 0.4
    assert both.metadata["evidence_source"] == "given"


def test_certain_hypothesis_keeps_the_likelihood_as_the_evidence() -> None:
    result = BayesTheorem().run(
        BayesData(prior=1, likelihood=0.5, evidence=0.5)
    )

    assert result.metadata["posterior"] == 1.0


def test_impossible_hypothesis_has_posterior_zero_when_evidence_remains() -> None:
    result = BayesTheorem().run(
        BayesData(prior=0, likelihood=0.9, evidence=0.2)
    )

    assert result.metadata["posterior"] == 0.0


def test_bayes_rejects_inconsistent_evidence() -> None:
    with pytest.raises(ValidationError, match="required") as missing:
        BayesTheorem().run(BayesData(prior=0.5, likelihood=0.5))

    assert missing.value.field == "evidence"
    with pytest.raises(ValidationError, match="probability 0"):
        BayesTheorem().run(BayesData(prior=0.5, likelihood=0.5, evidence=0.0))
    with pytest.raises(ValidationError, match="smaller"):
        BayesTheorem().run(BayesData(prior=0.5, likelihood=1.0, evidence=0.1))
    with pytest.raises(ValidationError, match="larger"):
        BayesTheorem().run(BayesData(prior=0.5, likelihood=0.0, evidence=0.9))
    with pytest.raises(ValidationError, match="total probability"):
        BayesTheorem().run(
            BayesData(
                prior=0.5,
                likelihood=0.5,
                evidence=0.5,
                likelihood_complement=0.0,
            )
        )
    with pytest.raises(ValidationError, match="between 0 and 1") as bad_prior:
        BayesTheorem().run(BayesData(prior=1.2, likelihood=0.5, evidence=0.5))

    assert bad_prior.value.field == "prior"
    with pytest.raises(ValidationError, match="BayesData"):
        BayesTheorem().run(None)  # type: ignore[arg-type]


def test_independent_events_match_the_product() -> None:
    # Two fair coin tosses: P(first head) = P(second head) = 1/2,
    # P(both heads) = 1/4.
    result = Independence().run(
        IndependenceData(first=0.5, second=0.5, joint=0.25)
    )

    assert result.algorithm_name == "independence"
    assert result.metadata["independent"] is True
    assert result.metadata["product"] == 0.25
    assert result.metadata["absolute_difference"] == 0.0


def test_equal_events_are_dependent() -> None:
    result = Independence().run(IndependenceData(first=0.5, second=0.5, joint=0.5))

    assert result.metadata["independent"] is False
    assert result.metadata["product"] == 0.25
    assert result.metadata["absolute_difference"] == 0.25


def test_mutually_exclusive_events_can_be_dependent() -> None:
    result = Independence().run(IndependenceData(first=0.5, second=0.5, joint=0.0))

    assert result.metadata["independent"] is False
    assert result.metadata["joint_probability"] == 0.0


def test_independence_tolerance_is_an_absolute_gap() -> None:
    data = IndependenceData(first=0.5, second=0.5, joint=0.3)

    assert Independence().run(data).metadata["independent"] is False
    assert Independence(tolerance=0.05).run(data).metadata["independent"] is True
    assert Independence(tolerance=0.04).run(data).metadata["independent"] is False
    with pytest.raises(ValidationError, match="between 0 and 1") as error:
        Independence(tolerance=2)

    assert error.value.field == "tolerance"
    with pytest.raises(ValidationError, match="real number"):
        Independence(tolerance=True)


def test_independence_rejects_a_joint_outside_the_frechet_bounds() -> None:
    with pytest.raises(ValidationError, match="bounds") as error:
        Independence().run(IndependenceData(first=0.2, second=0.2, joint=0.9))

    assert error.value.field == "joint"
    with pytest.raises(ValidationError, match="IndependenceData"):
        Independence().run(None)  # type: ignore[arg-type]


def test_conditional_independence_uses_conditional_probability() -> None:
    # P(C) = 1/2, P(A and C) = P(B and C) = 1/4, P(A and B and C) = 1/8.
    # Given C, each event has probability 1/2 and the joint has probability 1/4.
    data = ConditionalIndependenceData(
        condition=0.5,
        first_and_condition=0.25,
        second_and_condition=0.25,
        both_and_condition=0.125,
    )
    result = ConditionalIndependence().run(data)
    first = ConditionalProbability().run(
        ConditionalProbabilityData(joint=0.25, condition=0.5)
    )
    second = ConditionalProbability().run(
        ConditionalProbabilityData(joint=0.25, condition=0.5)
    )
    both = ConditionalProbability().run(
        ConditionalProbabilityData(joint=0.125, condition=0.5)
    )

    assert result.algorithm_name == "conditional_independence"
    assert result.metadata["conditionally_independent"] is True
    assert result.metadata["first_given_condition"] == first.metadata[
        "conditional_probability"
    ]
    assert result.metadata["second_given_condition"] == second.metadata[
        "conditional_probability"
    ]
    assert result.metadata["joint_given_condition"] == both.metadata[
        "conditional_probability"
    ]
    assert result.metadata["product"] == 0.25
    assert result.metadata["joint_given_condition"] == result.metadata["product"]


def test_conditionally_identical_events_are_dependent_given_the_condition() -> None:
    result = ConditionalIndependence().run(
        ConditionalIndependenceData(
            condition=0.5,
            first_and_condition=0.25,
            second_and_condition=0.25,
            both_and_condition=0.25,
        )
    )

    assert result.metadata["first_given_condition"] == 0.5
    assert result.metadata["joint_given_condition"] == 0.5
    assert result.metadata["product"] == 0.25
    assert result.metadata["conditionally_independent"] is False


def test_conditional_independence_rejects_impossible_intersections() -> None:
    with pytest.raises(ValidationError, match="probability 0") as missing:
        ConditionalIndependence().run(
            ConditionalIndependenceData(
                condition=0.0,
                first_and_condition=0.0,
                second_and_condition=0.0,
                both_and_condition=0.0,
            )
        )

    assert missing.value.field == "condition"
    with pytest.raises(ValidationError, match="triple intersection cannot exceed"):
        ConditionalIndependence().run(
            ConditionalIndependenceData(
                condition=0.5,
                first_and_condition=0.125,
                second_and_condition=0.25,
                both_and_condition=0.25,
            )
        )
    with pytest.raises(ValidationError, match="pairwise bound"):
        ConditionalIndependence().run(
            ConditionalIndependenceData(
                condition=0.5,
                first_and_condition=0.5,
                second_and_condition=0.5,
                both_and_condition=0.0,
            )
        )
    with pytest.raises(ValidationError, match="ConditionalIndependenceData"):
        ConditionalIndependence().run(None)  # type: ignore[arg-type]


def test_event_probabilities_reject_non_probabilities() -> None:
    with pytest.raises(ValidationError, match="between 0 and 1"):
        ConditionalProbability().run(
            ConditionalProbabilityData(joint=-0.1, condition=0.5)
        )
    with pytest.raises(ValidationError, match="real number"):
        Independence().run(IndependenceData(first=True, second=0.5, joint=0.0))
    with pytest.raises(ValidationError, match="finite"):
        BayesTheorem().run(
            BayesData(prior=float("nan"), likelihood=0.5, evidence=0.5)
        )
