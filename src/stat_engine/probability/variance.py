"""Variance of a finite discrete random variable.

The definition used here is

    Var(X) = E[X^2] - (E[X])^2

Both expectations are
:func:`stat_engine.probability.expectation.calculate_expectation`: the
first on the squared outcomes, the second on the outcomes themselves.
Algebraically the same number is ``sum p_i (x_i - E[X])^2``. A constant
random variable has variance 0.

Assumptions match :class:`~stat_engine.probability.expectation.Expectation`.
The second raw moment must fit in a finite float. A result that is negative
only by a rounding error on the scale of that moment is returned as 0. A
materially negative result raises :class:`~stat_engine.core.StatEngineError`.

Sample variance, which divides a sum of squares by ``n`` or ``n - 1``, stays
in :mod:`stat_engine.descriptive.variance`. The algorithm name here is
``probability_variance`` so the two results stay distinct.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import StatEngineError
from stat_engine.core.results import AnalysisResult
from stat_engine.probability._probability import PROBABILITY_TOLERANCE
from stat_engine.probability.expectation import (
    DiscreteDistribution,
    calculate_expectation,
    parse_discrete_distribution,
)


class Variance(Algorithm[DiscreteDistribution, AnalysisResult]):
    """Probability variance of a discrete distribution.

    ``metadata["variance"]`` is ``Var(X)``. ``metadata["expectation"]`` is
    ``E[X]`` and ``metadata["second_moment"]`` is the raw moment ``E[X^2]``,
    so the stored variance is their computational difference.
    """

    name = "probability_variance"

    def validate(self, data: DiscreteDistribution) -> None:
        """Raise ``ValidationError`` when ``data`` is not a discrete distribution."""
        parse_discrete_distribution(data)

    def execute(self, data: DiscreteDistribution) -> AnalysisResult:
        """Return ``Var(X)`` for a distribution that has already been validated."""
        outcomes, probabilities = parse_discrete_distribution(data)
        variance, expectation, second_moment = calculate_variance(
            outcomes,
            probabilities,
        )
        return AnalysisResult(
            algorithm_name=self.name,
            metadata={
                "variance": variance,
                "expectation": expectation,
                "second_moment": second_moment,
                "support_size": len(outcomes),
            },
        )


def calculate_variance(
    outcomes: Sequence[int | float],
    probabilities: Sequence[float],
) -> tuple[float, float, float]:
    """Return ``(Var(X), E[X], E[X^2])`` from the expectation identity."""
    expectation = calculate_expectation(outcomes, probabilities)
    squares = tuple(_square(outcome) for outcome in outcomes)
    second_moment = calculate_expectation(squares, probabilities)
    variance = second_moment - expectation * expectation
    variance = _nonnegative_variance(variance, second_moment, expectation)
    return variance, expectation, second_moment


def _square(outcome: int | float) -> int | float:
    return outcome * outcome


def _nonnegative_variance(
    variance: float,
    second_moment: float,
    expectation: float,
) -> float:
    if not math.isfinite(variance):
        raise StatEngineError(
            "variance is too large to represent as a finite float"
        )
    if variance >= 0.0:
        return float(variance)
    scale = max(abs(second_moment), expectation * expectation, 1.0)
    if abs(variance) <= PROBABILITY_TOLERANCE * scale:
        return 0.0
    raise StatEngineError("variance computed from expectation is negative")
