"""Assemble linear regression :class:`~stat_engine.core.results.AnalysisResult`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from stat_engine.core.results import AnalysisResult
from stat_engine.regression.linear._ols import OlsFit


def fitting_payload(fit: OlsFit) -> dict[str, object]:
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
    }


def linear_regression_result(
    algorithm_name: str,
    *,
    fit: OlsFit,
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