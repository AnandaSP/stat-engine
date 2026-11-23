"""Independence of two events.

The definition used here is

    A and B are independent if and only if P(A and B) = P(A) P(B)

Comparison uses an absolute tolerance on the probability scale. The
default tolerance is ``1e-12``. A tolerance of 0 requires exact equality
of the two floats.

Assumptions: ``P(A)``, ``P(B)``, and ``P(A and B)`` are finite
probabilities, and the joint lies within the Fréchet bounds

    max(0, P(A) + P(B) - 1) <= P(A and B) <= min(P(A), P(B))

up to the shared absolute tolerance of ``1e-12``. Those bounds are the
requirement that the three numbers can be events in one probability
space. The independence decision then uses the tolerance passed to the
algorithm.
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


@dataclass(frozen=True)
class IndependenceData:
    """Event probabilities for an independence check.

    ``first`` is ``P(A)``, ``second`` is ``P(B)``, and ``joint`` is
    ``P(A and B)``.
    """

    first: object
    second: object
    joint: object


class Independence(Algorithm[IndependenceData, AnalysisResult]):
    """Decide whether two events are independent.

    ``metadata["independent"]`` is the decision. ``metadata["product"]`` is
    ``P(A) P(B)`` and ``metadata["absolute_difference"]`` is its distance
    from the joint.
    """

    name = "independence"

    def __init__(self, *, tolerance: float = PROBABILITY_TOLERANCE) -> None:
        self.tolerance = require_tolerance(tolerance)

    def validate(self, data: IndependenceData) -> None:
        """Raise ``ValidationError`` when the three probabilities cannot be events."""
        parse_independence(data)

    def execute(self, data: IndependenceData) -> AnalysisResult:
        """Return the independence decision for probabilities already validated."""
        first, second, joint = parse_independence(data)
        independent, product, difference = calculate_independence(
            first,
            second,
            joint,
            tolerance=self.tolerance,
        )
        return AnalysisResult(
            algorithm_name=self.name,
            metadata={
                "independent": independent,
                "first_probability": first,
                "second_probability": second,
                "joint_probability": joint,
                "product": product,
                "absolute_difference": difference,
                "tolerance": self.tolerance,
            },
        )


def parse_independence(data: object) -> tuple[float, float, float]:
    """Return ``(P(A), P(B), P(A and B))`` when the joint is feasible."""
    if not isinstance(data, IndependenceData):
        raise ValidationError("data must be an IndependenceData", field="data")
    first = require_probability(data.first, field="first")
    second = require_probability(data.second, field="second")
    joint = require_probability(data.joint, field="joint")
    upper = min(first, second)
    lower = max(0.0, first + second - 1.0)
    if exceeds(joint, upper) or falls_short(joint, lower):
        raise ValidationError(
            "joint probability is outside the bounds of the two event probabilities",
            field="joint",
        )
    return first, second, joint


def calculate_independence(
    first: float,
    second: float,
    joint: float,
    *,
    tolerance: float,
) -> tuple[bool, float, float]:
    """Return whether ``joint`` matches ``first * second`` within ``tolerance``.

    The return value is ``(independent, product, absolute_difference)``.
    ``first``, ``second``, and ``joint`` must already be a feasible triple
    of probabilities.
    """
    product = first * second
    difference = abs(joint - product)
    return difference <= tolerance, float(product), float(difference)
