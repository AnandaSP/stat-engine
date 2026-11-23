"""Conditional independence of two events given a third.

The definition used here is

    A and B are conditionally independent given C
    if and only if P(A and B | C) = P(A | C) P(B | C)

when ``P(C) > 0``. Each conditional probability is
:func:`stat_engine.probability.conditional_probability.calculate_conditional_probability`:

    P(A | C) = P(A and C) / P(C)

and likewise for ``B`` and for ``A and B``.

Assumptions: ``P(C)``, ``P(A and C)``, ``P(B and C)``, and
``P(A and B and C)`` are finite probabilities. The intersections cannot
exceed the events that contain them, and they satisfy the lower bound

    P(A and B and C) >= P(A and C) + P(B and C) - P(C)

up to an absolute tolerance of ``1e-12``. ``P(C)`` must be positive.
The independence decision uses the tolerance passed to the algorithm,
which defaults to ``1e-12``.
"""

from __future__ import annotations

from dataclasses import dataclass

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import AnalysisResult
from stat_engine.probability._probability import (
    PROBABILITY_TOLERANCE,
    exceeds,
    falls_short,
    require_probability,
    require_tolerance,
)
from stat_engine.probability.conditional_probability import (
    calculate_conditional_probability,
)
from stat_engine.probability.independence import calculate_independence


@dataclass(frozen=True)
class ConditionalIndependenceData:
    """Probabilities on a common conditioning event.

    ``condition`` is ``P(C)``. ``first_and_condition`` is ``P(A and C)``,
    ``second_and_condition`` is ``P(B and C)``, and ``both_and_condition``
    is ``P(A and B and C)``.
    """

    condition: object
    first_and_condition: object
    second_and_condition: object
    both_and_condition: object


class ConditionalIndependence(Algorithm[ConditionalIndependenceData, AnalysisResult]):
    """Decide whether two events are conditionally independent.

    ``metadata["conditionally_independent"]`` is the decision. The metadata
    stores the three conditional probabilities and the product
    ``P(A | C) P(B | C)``.
    """

    name = "conditional_independence"

    def __init__(self, *, tolerance: float = PROBABILITY_TOLERANCE) -> None:
        self.tolerance = require_tolerance(tolerance)

    def validate(self, data: ConditionalIndependenceData) -> None:
        """Raise ``ValidationError`` when conditioning is undefined."""
        parse_conditional_independence(data)

    def execute(self, data: ConditionalIndependenceData) -> AnalysisResult:
        """Return the decision for probabilities that have already been validated."""
        condition, first, second, both = parse_conditional_independence(data)
        resolved = calculate_conditional_independence(
            condition,
            first,
            second,
            both,
            tolerance=self.tolerance,
        )
        return AnalysisResult(
            algorithm_name=self.name,
            metadata={
                "conditionally_independent": resolved.conditionally_independent,
                "condition_probability": condition,
                "first_given_condition": resolved.first_given_condition,
                "second_given_condition": resolved.second_given_condition,
                "joint_given_condition": resolved.joint_given_condition,
                "product": resolved.product,
                "absolute_difference": resolved.absolute_difference,
                "tolerance": self.tolerance,
            },
        )


def parse_conditional_independence(data: object) -> tuple[float, float, float, float]:
    """Return the four probabilities when the intersections are feasible."""
    if not isinstance(data, ConditionalIndependenceData):
        raise ValidationError(
            "data must be a ConditionalIndependenceData",
            field="data",
        )
    condition = require_probability(data.condition, field="condition")
    first = require_probability(data.first_and_condition, field="first_and_condition")
    second = require_probability(
        data.second_and_condition,
        field="second_and_condition",
    )
    both = require_probability(data.both_and_condition, field="both_and_condition")
    _require_intersections(condition, first, second, both)
    return condition, first, second, both


@dataclass(frozen=True)
class _ConditionalIndependence:
    conditionally_independent: bool
    first_given_condition: float
    second_given_condition: float
    joint_given_condition: float
    product: float
    absolute_difference: float


def calculate_conditional_independence(
    condition: float,
    first_and_condition: float,
    second_and_condition: float,
    both_and_condition: float,
    *,
    tolerance: float,
) -> _ConditionalIndependence:
    """Return the conditional-independence decision and the conditional probabilities.

    The four probabilities must already be feasible intersections with ``C``.
    """
    first_given = calculate_conditional_probability(
        first_and_condition,
        condition,
        joint_field="first_and_condition",
        condition_field="condition",
    )
    second_given = calculate_conditional_probability(
        second_and_condition,
        condition,
        joint_field="second_and_condition",
        condition_field="condition",
    )
    joint_given = calculate_conditional_probability(
        both_and_condition,
        condition,
        joint_field="both_and_condition",
        condition_field="condition",
    )
    independent, product, difference = calculate_independence(
        first_given,
        second_given,
        joint_given,
        tolerance=tolerance,
    )
    return _ConditionalIndependence(
        conditionally_independent=independent,
        first_given_condition=first_given,
        second_given_condition=second_given,
        joint_given_condition=joint_given,
        product=product,
        absolute_difference=difference,
    )


def _require_intersections(
    condition: float,
    first: float,
    second: float,
    both: float,
) -> None:
    if condition == 0.0:
        raise ValidationError(
            "conditional probability is undefined when the condition has probability 0",
            field="condition",
        )
    if exceeds(first, condition):
        raise ValidationError(
            "joint probability cannot exceed the condition probability",
            field="first_and_condition",
        )
    if exceeds(second, condition):
        raise ValidationError(
            "joint probability cannot exceed the condition probability",
            field="second_and_condition",
        )
    if exceeds(both, first) or exceeds(both, second):
        raise ValidationError(
            "the triple intersection cannot exceed either pairwise intersection",
            field="both_and_condition",
        )
    lower = first + second - condition
    if falls_short(both, lower):
        raise ValidationError(
            "the triple intersection is below the pairwise bound",
            field="both_and_condition",
        )
