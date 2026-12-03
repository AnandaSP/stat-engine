"""Variance inflation factors from auxiliary regressions."""

from __future__ import annotations

import numpy as np

from stat_engine.core.errors import ValidationError
from stat_engine.diagnostics._ols_context import OlsDiagnosticContext
from stat_engine.regression.linear._ols import fit_ols


def variance_inflation_factors(
    context: OlsDiagnosticContext,
) -> dict[str, object]:
    """VIF per design column; intercept columns are reported as null."""
    design = context.design
    names = list(context.fit.coefficient_names)
    n_obs, n_cols = design.shape
    if n_cols <= 1:
        raise ValidationError(
            "VIF requires at least two columns in the design matrix",
            field="data",
        )
    values: list[float | None] = []
    for index in range(n_cols):
        if np.allclose(design[:, index], 1.0):
            values.append(None)
            continue
        other_indices = [j for j in range(n_cols) if j != index]
        response = design[:, index].tolist()
        predictors = [design[:, j].tolist() for j in other_indices]
        aux = fit_ols(response, predictors, include_intercept=False)
        if aux.r_squared >= 1.0 - 1e-12:
            values.append(float("inf"))
        else:
            values.append(float(1.0 / (1.0 - aux.r_squared)))
    max_finite = max(
        (value for value in values if value is not None and np.isfinite(value)),
        default=float("nan"),
    )
    return {
        "coefficient_names": names,
        "variance_inflation_factors": values,
        "max_vif": max_finite,
    }