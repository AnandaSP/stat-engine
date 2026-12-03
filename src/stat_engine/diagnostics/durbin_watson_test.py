"""Durbin--Watson statistic on OLS residuals in row order."""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.diagnostics._autocorrelation import durbin_watson_statistic
from stat_engine.diagnostics._ols_context import ols_diagnostic_context, require_ols_fit
from stat_engine.diagnostics._result import diagnostic_result
from stat_engine.regression.linear._ols import OlsFit


class DurbinWatsonTest(Algorithm[OlsFit, AnalysisResult]):
    """Durbin--Watson autocorrelation screen (no p-value)."""

    name = "durbin_watson_test"

    def validate(self, data: object) -> None:
        require_ols_fit(data)

    def execute(self, data: object) -> AnalysisResult:
        fit = require_ols_fit(data)
        context = ols_diagnostic_context(fit)
        statistic = durbin_watson_statistic(context.residuals)
        warnings: list[str] = []
        if statistic < 1.5 or statistic > 2.5:
            warnings.append(
                "Durbin--Watson is far from 2; residual serial correlation "
                "may be present if rows are time-ordered."
            )
        evidence = {
            "statistic": statistic,
            "reference_near": 2.0,
            "assumes_row_order_time": True,
        }
        return diagnostic_result(
            self.name,
            evidence=evidence,
            limitations=(
                "No exact p-value is reported. The statistic assumes residuals "
                "are in meaningful time order.",
            ),
            warnings=warnings,
            interpretation=(
                "Durbin--Watson compares successive residual differences to "
                "total squared residuals."
            ),
        )