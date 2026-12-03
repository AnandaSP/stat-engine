"""Results for penalized regression fits."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from stat_engine.core.results import AnalysisResult
from stat_engine.regression.linear._penalized import PenalizedFit


def penalized_fitting_payload(fit: PenalizedFit) -> dict[str, object]:
    return {
        "coefficient_names": list(fit.coefficient_names),
        "coefficients": list(fit.coefficients),
        "fitted_values": list(fit.fitted_values),
        "residuals": list(fit.residuals),
        "sse": fit.sse,
        "sst": fit.sst,
        "ssr": fit.ssr,
        "r_squared": fit.r_squared,
        "adjusted_r_squared": fit.adjusted_r_squared,
        "n_observations": fit.n_observations,
        "n_parameters": fit.n_parameters,
        "response_mean": fit.response_mean,
        "penalty_alpha": fit.penalty_alpha,
        "l1_ratio": fit.l1_ratio,
        "n_nonzero_slopes": fit.n_nonzero_slopes,
        "converged": fit.converged,
        "iterations": fit.iterations,
    }


def penalized_regression_result(
    algorithm_name: str,
    *,
    fit: PenalizedFit,
    diagnostics: Mapping[str, object],
    assumptions: Sequence[str],
    warnings: Sequence[str] = (),
    interpretation: str | None = None,
) -> AnalysisResult:
    inference = {
        "available": False,
        "reason": (
            "Penalized models do not use classical OLS standard errors in this "
            "implementation."
        ),
    }
    return AnalysisResult(
        algorithm_name=algorithm_name,
        interpretation=interpretation,
        warnings=tuple(warnings),
        metadata={
            "evidence": {
                "fitting": penalized_fitting_payload(fit),
                "inference": inference,
                "diagnostics": dict(diagnostics),
                "assumptions": tuple(assumptions),
            },
        },
    )