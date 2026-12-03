"""GLM coefficient inference from a fitted IRLS model."""

from __future__ import annotations

from typing import cast

import numpy as np

from stat_engine.core.results import ConfidenceInterval
from stat_engine.distributions.continuous.normal import Normal
from stat_engine.regression.glm._irls import GlmFit


def glm_inference(
    fit: GlmFit,
    *,
    confidence_level: float = 0.95,
) -> dict[str, object]:
    """Wald standard errors and normal-reference intervals for GLM coefficients."""
    design = np.asarray(fit.design_matrix, dtype=float)
    weights = np.asarray(fit.final_weights, dtype=float)
    root_weights = np.sqrt(weights)
    weighted_design = design * root_weights[:, None]
    gram = weighted_design.T @ weighted_design
    covariance = np.linalg.inv(gram)
    standard_errors = np.sqrt(np.diag(covariance))
    coefficients = np.asarray(fit.coefficients, dtype=float)
    z_statistics = np.divide(
        coefficients,
        standard_errors,
        out=np.zeros_like(coefficients),
        where=standard_errors > 0.0,
    )
    distribution = Normal()
    p_values: list[float] = []
    intervals: list[dict[str, object]] = []
    critical = distribution.ppf(0.5 + confidence_level / 2.0)
    for index, statistic in enumerate(z_statistics):
        survival = 1.0 - distribution.cdf(abs(float(statistic)))
        p_values.append(max(0.0, min(1.0, 2.0 * survival)))
        margin = critical * float(standard_errors[index])
        lower = float(coefficients[index] - margin)
        upper = float(coefficients[index] + margin)
        intervals.append(
            cast(
                dict[str, object],
                ConfidenceInterval(
                    lower=lower,
                    upper=upper,
                    level=confidence_level,
                ).to_dict(),
            )
        )
    return {
        "standard_errors": [float(value) for value in standard_errors],
        "z_statistics": [float(value) for value in z_statistics],
        "p_values": p_values,
        "confidence_intervals": intervals,
        "confidence_level": confidence_level,
        "dispersion_alpha": fit.dispersion_alpha,
    }