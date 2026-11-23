"""Closed-form estimators shared by point estimation algorithms."""

from __future__ import annotations

import math

from stat_engine.core.errors import ValidationError
from stat_engine.estimation._family import ParametricFamily


def maximum_likelihood(
    family: ParametricFamily,
    values: list[float],
) -> dict[str, float]:
    if family is ParametricFamily.NORMAL:
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        return {"mu": mean, "sigma": math.sqrt(variance)}
    if family is ParametricFamily.EXPONENTIAL:
        mean = sum(values) / len(values)
        if mean <= 0.0:
            raise ValidationError(
                "exponential MLE requires a positive sample mean",
                field="data",
            )
        return {"rate": 1.0 / mean}
    if family is ParametricFamily.POISSON:
        mean = sum(values) / len(values)
        if mean < 0.0:
            raise ValidationError(
                "poisson MLE requires a non-negative sample mean",
                field="data",
            )
        if any(value < 0.0 or value != int(value) for value in values):
            raise ValidationError(
                "poisson MLE requires non-negative integer counts",
                field="data",
            )
        return {"mu": mean}
    if family is ParametricFamily.BERNOULLI:
        proportion = sum(values) / len(values)
        return {"p": proportion}
    raise ValidationError("unsupported parametric family", field="family")


def method_of_moments(
    family: ParametricFamily,
    values: list[float],
) -> dict[str, float]:
    if family is ParametricFamily.NORMAL:
        mean = sum(values) / len(values)
        if len(values) < 2:
            raise ValidationError(
                "normal method of moments requires at least two observations",
                field="data",
            )
        variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
        return {"mu": mean, "sigma": math.sqrt(variance)}
    if family is ParametricFamily.EXPONENTIAL:
        mean = sum(values) / len(values)
        if mean <= 0.0:
            raise ValidationError(
                "exponential method of moments requires a positive sample mean",
                field="data",
            )
        return {"rate": 1.0 / mean}
    if family is ParametricFamily.POISSON:
        mean = sum(values) / len(values)
        return {"mu": mean}
    if family is ParametricFamily.BERNOULLI:
        return {"p": sum(values) / len(values)}
    raise ValidationError("unsupported parametric family", field="family")


def mle_standard_errors(
    family: ParametricFamily,
    values: list[float],
    estimates: dict[str, float],
) -> dict[str, float]:
    n = len(values)
    if family is ParametricFamily.NORMAL:
        sigma = estimates["sigma"]
        return {
            "mu": sigma / math.sqrt(n),
            "sigma": sigma / math.sqrt(2 * n),
        }
    if family is ParametricFamily.EXPONENTIAL:
        rate = estimates["rate"]
        return {"rate": rate / math.sqrt(n)}
    if family is ParametricFamily.POISSON:
        mu = estimates["mu"]
        return {"mu": math.sqrt(mu / n)}
    if family is ParametricFamily.BERNOULLI:
        p = estimates["p"]
        return {"p": math.sqrt(p * (1.0 - p) / n)}
    return {}
