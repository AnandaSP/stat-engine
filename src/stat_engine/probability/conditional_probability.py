"""Conditional probability of two events.

The definition used here is

    P(A | B) = P(A and B) / P(B)

when ``P(B) > 0``.

Assumptions: ``P(A and B)`` and ``P(B)`` are finite probabilities in
``[0, 1]``, and the joint does not exceed the condition by more than an
absolute tolerance of ``1e-12``. The condition must have positive
probability. The events themselves are not enumerated; the caller supplies
the two probabilities. This is the division
:func:`calculate_conditional_probability`, which conditional independence
uses for each event given the conditioning event.
"""

from __future__ import annotations

from dataclasses import dataclass

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import AnalysisResult
from stat_engine.probability._probability import exceeds, require_probability


@dataclass(frozen=True)
class ConditionalProbabilityData:
    """Joint and conditioning probabilities for ``P(A | B)``.

    ``joint`` is ``P(A and B)`` and ``condition`` is ``P(B)``.
    """

    joint: object
    condition: object


class ConditionalProbability(Algorithm[ConditionalProbabilityData, AnalysisResult]):
    """Conditional probability from a joint and a conditioning probability.

    ``metadata["conditional_probability"]`` is ``P(A | B)``. The metadata
    also stores ``joint_probability`` and ``condition_probability``.
    """

    name = "conditional_probability"

    def validate(self, data: ConditionalProbabilityData) -> None:
        """Raise ``ValidationError`` when the conditional probability is undefined."""
        parse_conditional_probability(data)

    def execute(self, data: ConditionalProbabilityData) -> AnalysisResult:
        """Return ``P(A | B)`` for probabilities that have already been validated."""
        joint, condition = parse_conditional_probability(data)
        return AnalysisResult(
            algorithm_name=self.name,
            metadata={
                "conditional_probability": calculate_conditional_probability(
                    joint,
                    condition,
                ),
                "joint_probability": joint,
                "condition_probability": condition,
            },
        )


def parse_conditional_probability(data: object) -> tuple[float, float]:
    """Return ``(P(A and B), P(B))`` from conditional-probability input."""
    if not isinstance(data, ConditionalProbabilityData):
        raise ValidationError(
            "data must be a ConditionalProbabilityData",
            field="data",
        )
    joint = require_probability(data.joint, field="joint")
    condition = require_probability(data.condition, field="condition")
    calculate_conditional_probability(joint, condition)
    return joint, condition


def calculate_conditional_probability(
    joint: float,
    condition: float,
    *,
    joint_field: str = "joint",
    condition_field: str = "condition",
) -> float:
    """Return ``P(A | B) = P(A and B) / P(B)``."""
    if condition == 0.0:
        raise ValidationError(
            "conditional probability is undefined when the condition has probability 0",
            field=condition_field,
        )
    if exceeds(joint, condition):
        raise ValidationError(
            "joint probability cannot exceed the condition probability",
            field=joint_field,
        )
    if joint >= condition:
        return 1.0
    return joint / condition
