"""Parametric families for point estimation."""

from __future__ import annotations

from enum import Enum

from stat_engine.core.errors import ValidationError


class ParametricFamily(Enum):
    """Distribution families with closed-form estimators."""

    NORMAL = "normal"
    EXPONENTIAL = "exponential"
    POISSON = "poisson"
    BERNOULLI = "bernoulli"


def require_family(family: object) -> ParametricFamily:
    if not isinstance(family, ParametricFamily):
        raise ValidationError(
            "family must be a ParametricFamily",
            field="family",
        )
    return family
