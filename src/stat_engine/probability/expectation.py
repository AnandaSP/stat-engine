"""Expectation of a finite discrete random variable.

The definition used here is

    E[X] = x_1 p_1 + ... + x_n p_n

The sum is ``math.fsum`` of the products, so a probability vector such as
six copies of ``1/6`` is accepted when the compensated sum is 1 even if a
plain ``sum`` stops just short of 1.

Assumptions: the support is finite and listed as one atom per pair. Atoms
need not be unique. Probabilities are finite, lie in ``[0, 1]``, and sum to
1 within an absolute tolerance of ``1e-12``. Outcomes are finite reals.
Booleans are rejected because ``bool`` is a subclass of ``int``. A
distribution has no missing-value policy: every atom is supplied.

:func:`calculate_expectation` is the weighted sum used by the probability
variance and covariance. Sample means of observed data stay in
:mod:`stat_engine.descriptive.mean`.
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


@dataclass(frozen=True)
class DiscreteDistribution:
    """Finite support of a real-valued random variable.

    ``outcomes[i]`` is an atom and ``probabilities[i]`` is its probability.
    """

    outcomes: Sequence[object]
    probabilities: Sequence[object]


class Expectation(Algorithm[DiscreteDistribution, AnalysisResult]):
    """Expectation of a discrete distribution.

    ``metadata["expectation"]`` is ``E[X]``. ``metadata["support_size"]``
    is the number of listed atoms, including any atom with probability 0.
    """

    name = "expectation"

    def validate(self, data: DiscreteDistribution) -> None:
        """Raise ``ValidationError`` when ``data`` is not a discrete distribution."""
        parse_discrete_distribution(data)

    def execute(self, data: DiscreteDistribution) -> AnalysisResult:
        """Return ``E[X]`` for a distribution that has already been validated."""
        outcomes, probabilities = parse_discrete_distribution(data)
        return AnalysisResult(
            algorithm_name=self.name,
            metadata={
                "expectation": calculate_expectation(outcomes, probabilities),
                "support_size": len(outcomes),
            },
        )


def parse_discrete_distribution(
    data: object,
) -> tuple[tuple[int | float, ...], tuple[float, ...]]:
    """Return outcomes and probabilities for a :class:`DiscreteDistribution`."""
    if not isinstance(data, DiscreteDistribution):
        raise ValidationError("data must be a DiscreteDistribution", field="data")
    outcomes = require_reals(data.outcomes, field="outcomes")
    probabilities = require_probabilities(data.probabilities, field="probabilities")
    if len(outcomes) != len(probabilities):
        raise ValidationError(
            "outcomes and probabilities must have the same length",
            field="data",
        )
    require_total_probability(probabilities)
    return outcomes, probabilities


def calculate_expectation(
    outcomes: Sequence[int | float],
    probabilities: Sequence[float],
) -> float:
    """Return the weighted sum of outcomes that already form a distribution.

    Variance and covariance call this on the original outcomes and on
    transformed outcomes such as squares or products. The probabilities
    stay the probabilities of the original atoms.
    """
    if len(outcomes) == 0:
        raise StatEngineError("expectation requires at least one outcome")
    if len(outcomes) != len(probabilities):
        raise StatEngineError("expectation received sequences of different lengths")
    terms: list[float] = []
    for outcome, probability in zip(outcomes, probabilities, strict=True):
        product = _product(outcome, probability)
        if not math.isfinite(product):
            raise StatEngineError(
                "weighted sum is too large to represent as a finite float"
            )
        terms.append(product)
    total = math.fsum(terms)
    if not math.isfinite(total):
        raise StatEngineError(
            "weighted sum is too large to represent as a finite float"
        )
    return float(total)


def _product(outcome: int | float, probability: float) -> float:
    try:
        return float(outcome) * float(probability)
    except OverflowError as exc:
        raise StatEngineError(
            "weighted sum is too large to represent as a finite float"
        ) from exc
