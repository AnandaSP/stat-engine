"""OLS coefficient inference from a fitted model."""

from __future__ import annotations

import math

import numpy as np

from stat_engine.core.errors import ValidationError
from stat_engine.core.results import ConfidenceInterval
from stat_engine.distributions.continuous.student_t import StudentT
from stat_engine.regression.linear._ols import OlsFit


def ols_inference(
    fit: OlsFit,
    *,
    confidence_level: float = 0.95,
) -> dict[str, object]:
    """Standard errors, t tests, and confidence intervals for OLS coefficients."""
    design = np.asarray(fit.design_matrix, dtype=float)
    residuals = np.asarray(fit.residuals, dtype=float)
    df_residual = fit.n_observations - fit.n_parameters
    if df_residual <= 0:
        raise ValidationError(
            "residual degrees of freedom must be positive",
            field="data",
        )
    mean_squared_error = float(np.dot(residuals, residuals) / df_residual)
    gram = design.T @ design
    covariance = mean_squared_error * np.linalg.inv(gram)
    standard_errors = np.sqrt(np.diag(covariance))
    coefficients = np.asarray(fit.coefficients, dtype=float)
    t_statistics = np.divide(
        coefficients,
        standard_errors,
        out=np.zeros_like(coefficients),
        where=standard_errors > 0.0,
    )
    distribution = StudentT(float(df_residual))
    p_values: list[float] = []
    intervals: list[dict[str, float]] = []
    critical = distribution.ppf(0.5 + confidence_level / 2.0)
    for index, statistic in enumerate(t_statistics):
        survival = 1.0 - distribution.cdf(abs(float(statistic)))
        p_values.append(max(0.0, min(1.0, 2.0 * survival)))
        margin = critical * float(standard_errors[index])
        lower = float(coefficients[index] - margin)
        upper = float(coefficients[index] + margin)
        intervals.append(
            ConfidenceInterval(
                lower=lower,
                upper=upper,
                level=confidence_level,
            ).to_dict()
        )
    return {
        "standard_errors": [float(value) for value in standard_errors],
        "t_statistics": [float(value) for value in t_statistics],
        "p_values": p_values,
        "confidence_intervals": intervals,
        "residual_degrees_of_freedom": float(df_residual),
        "mean_squared_error": mean_squared_error,
        "root_mean_squared_error": math.sqrt(mean_squared_error),
        "confidence_level": confidence_level,
    }