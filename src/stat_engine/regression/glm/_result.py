"""Assemble GLM :class:`~stat_engine.core.results.AnalysisResult`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from stat_engine.core.results import AnalysisResult
from stat_engine.regression.glm._irls import GlmFit


def fitting_payload(fit: GlmFit) -> dict[str, object]:
    return {
        "family": fit.family.value,
        "coefficient_names": list(fit.coefficient_names),
        "coefficients": list(fit.coefficients),
        "linear_predictor": list(fit.linear_predictor),
        "fitted_values": list(fit.fitted_values),
        "residuals": list(fit.residuals),
        "deviance": fit.deviance,
        "null_deviance": fit.null_deviance,
        "pseudo_r_squared": fit.pseudo_r_squared,
        "log_likelihood": fit.log_likelihood,
        "n_observations": fit.n_observations,
        "n_parameters": fit.n_parameters,
        "dispersion_alpha": fit.dispersion_alpha,
        "converged": fit.converged,
        "iterations": fit.iterations,
    }


def glm_regression_result(
    algorithm_name: str,
    *,
    fit: GlmFit,
    inference: Mapping[str, object],
    diagnostics: Mapping[str, object],
    assumptions: Sequence[str],
    warnings: Sequence[str] = (),
    interpretation: str | None = None,
) -> AnalysisResult:
    return AnalysisResult(
        algorithm_name=algorithm_name,
        interpretation=interpretation,
        warnings=tuple(warnings),
        metadata={
            "evidence": {
                "fitting": fitting_payload(fit),
                "inference": dict(inference),
                "diagnostics": dict(diagnostics),
                "assumptions": tuple(assumptions),
            },
        },
    )