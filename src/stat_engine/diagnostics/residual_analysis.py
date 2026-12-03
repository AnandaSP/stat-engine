"""Residual summaries for a fitted OLS model."""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.diagnostics._ols_context import ols_diagnostic_context, require_ols_fit
from stat_engine.diagnostics._residuals import residual_evidence
from stat_engine.diagnostics._result import diagnostic_result
from stat_engine.regression.linear._ols import OlsFit


class ResidualAnalysis(Algorithm[OlsFit, AnalysisResult]):
    """Describe residuals from an existing :class:`~OlsFit` without refitting."""

    name = "residual_analysis"

    def validate(self, data: object) -> None:
        require_ols_fit(data)

    def execute(self, data: object) -> AnalysisResult:
        fit = require_ols_fit(data)
        context = ols_diagnostic_context(fit)
        evidence = residual_evidence(context)
        warnings: list[str] = []
        corr = evidence["fitted_residual_correlation"]
        if isinstance(corr, float) and abs(corr) > 0.2:
            warnings.append(
                "Residuals correlate noticeably with fitted values; "
                "inspect linearity and variance patterns."
            )
        return diagnostic_result(
            self.name,
            evidence=evidence,
            limitations=(
                "Standardized and studentized residuals use the supplied "
                "in-sample MSE and leverages.",
            ),
            warnings=warnings,
            interpretation=(
                "Residual structure for one OLS fit: location, spread, and "
                "leverage-scaled outliers."
            ),
        )