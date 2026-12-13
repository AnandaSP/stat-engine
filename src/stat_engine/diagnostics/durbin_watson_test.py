"""Durbin--Watson statistic on OLS residuals in row order."""

from __future__ import annotations

from stat_engine.core.algorithm import StatisticalAlgorithm
from stat_engine.core.results import StatisticalTestResult
from stat_engine.diagnostics._autocorrelation import durbin_watson_statistic
from stat_engine.diagnostics._ols_context import ols_diagnostic_context, require_ols_fit
from stat_engine.diagnostics._result import diagnostic_test_result
from stat_engine.regression.linear._ols import OlsFit


class DurbinWatsonTest(StatisticalAlgorithm[OlsFit]):
    """Durbin--Watson autocorrelation screen (no p-value)."""

    name = "durbin_watson_test"

    def validate(self, data: object) -> None:
        require_ols_fit(data)

    def execute(self, data: object) -> StatisticalTestResult:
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
        return diagnostic_test_result(
            self.name,
            statistic=statistic,
            p_value=None,
            sample_size=fit.n_observations,
            null_hypothesis="No first-order serial correlation in residuals.",
            alternative_hypothesis="First-order serial correlation in residuals.",
            assumptions=(
                "Residuals are ordered in meaningful time sequence.",
                "Model includes an intercept and strictly exogenous regressors.",
            ),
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