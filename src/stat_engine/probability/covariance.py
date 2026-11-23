"""Covariance of a pair of finite discrete random variables.

The definition used here is

    Cov(X, Y) = E[XY] - E[X] E[Y]

Each term is
:func:`stat_engine.probability.expectation.calculate_expectation`. ``E[X]``
and ``E[Y]`` use the marginal atoms with the joint probabilities, so an
atom listed twice is kept rather than merged. ``E[XY]`` uses the products
of each paired atom.

Assumptions: the joint support is finite. Each index is one atom
``(x_i, y_i)`` with probability ``p_i``. Probabilities are finite, lie in
``[0, 1]``, and sum to 1 within an absolute tolerance of ``1e-12``.
Outcomes are finite reals. Booleans are rejected.

:func:`calculate_covariance` is the reuse point for a later correlation
algorithm. Correlation would divide this covariance by the product of the
standard deviations. Those deviations are square roots of
:func:`stat_engine.probability.variance.calculate_variance`. This module
does not compute correlation.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.errors import StatEngineError, ValidationError
from stat_engine.core.results import AnalysisResult
from stat_engine.probability._probability import (
    require_probabilities,
    require_reals,
    require_total_probability,
)
from stat_engine.probability.expectation import calculate_expectation


@dataclass(frozen=True)
class JointDistribution:
    """Finite joint support of two real-valued random variables.

    Index ``i`` is the atom ``(x[i], y[i])`` with probability
    ``probabilities[i]``.
    """

    x: Sequence[object]
    y: Sequence[object]
    probabilities: Sequence[object]


class Covariance(Algorithm[JointDistribution, AnalysisResult]):
    """Covariance of a discrete joint distribution.

    ``metadata["covariance"]`` is ``Cov(X, Y)``. The metadata also stores
    ``expectation_x``, ``expectation_y``, and ``expectation_product``
    (``E[XY]``), which are the three terms of the definition.
    """

    name = "covariance"

    def validate(self, data: JointDistribution) -> None:
        """Raise ``ValidationError`` when ``data`` is not a joint distribution."""
        parse_joint_distribution(data)

    def execute(self, data: JointDistribution) -> AnalysisResult:
        """Return ``Cov(X, Y)`` for a joint distribution already validated."""
        x_values, y_values, probabilities = parse_joint_distribution(data)
        covariance, expectation_x, expectation_y, expectation_product = (
            calculate_covariance(x_values, y_values, probabilities)
        )
        return AnalysisResult(
            algorithm_name=self.name,
            metadata={
                "covariance": covariance,
                "expectation_x": expectation_x,
                "expectation_y": expectation_y,
                "expectation_product": expectation_product,
                "support_size": len(probabilities),
            },
        )


def parse_joint_distribution(
    data: object,
) -> tuple[tuple[int | float, ...], tuple[int | float, ...], tuple[float, ...]]:
    """Return the paired outcomes and probabilities of a joint distribution."""
    if not isinstance(data, JointDistribution):
        raise ValidationError("data must be a JointDistribution", field="data")
    x_values = require_reals(data.x, field="x")
    y_values = require_reals(data.y, field="y")
    probabilities = require_probabilities(data.probabilities, field="probabilities")
    if not (len(x_values) == len(y_values) == len(probabilities)):
        raise ValidationError(
            "x, y, and probabilities must have the same length",
            field="data",
        )
    require_total_probability(probabilities)
    return x_values, y_values, probabilities


def calculate_covariance(
    x: Sequence[int | float],
    y: Sequence[int | float],
    probabilities: Sequence[float],
) -> tuple[float, float, float, float]:
    """Return ``(Cov(X, Y), E[X], E[Y], E[XY])``.

    ``probabilities`` must already be a probability mass on the paired
    outcomes. A later correlation algorithm can call this function and
    scale the covariance by standard deviations. Those deviations are not
    computed here.
    """
    if not (len(x) == len(y) == len(probabilities)):
        raise StatEngineError("covariance received sequences of different lengths")
    expectation_x = calculate_expectation(x, probabilities)
    expectation_y = calculate_expectation(y, probabilities)
    products = tuple(left * right for left, right in zip(x, y, strict=True))
    expectation_product = calculate_expectation(products, probabilities)
    covariance = expectation_product - expectation_x * expectation_y
    if not math.isfinite(covariance):
        raise StatEngineError(
            "covariance is too large to represent as a finite float"
        )
    return (
        float(covariance),
        expectation_x,
        expectation_y,
        expectation_product,
    )
