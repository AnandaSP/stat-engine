"""Ljung--Box portmanteau test on OLS residuals."""

from __future__ import annotations

from stat_engine.core.algorithm import StatisticalAlgorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import StatisticalTestResult
from stat_engine.diagnostics._autocorrelation import ljung_box_statistic
from stat_engine.diagnostics._ols_context import ols_diagnostic_context, require_ols_fit
from stat_engine.diagnostics._result import diagnostic_test_result
from stat_engine.diagnostics.breusch_pagan_test import _require_alpha
from stat_engine.regression.linear._ols import OlsFit


class LjungBoxTest(StatisticalAlgorithm[OlsFit]):
    """Ljung--Box Q test on residual autocorrelation."""

    name = "ljung_box_test"

    def __init__(self, *, lags: int = 10, alpha: float = 0.05) -> None:
        if lags < 1:
            raise ValidationError("lags must be at least 1", field="lags")
        self.lags = lags
        self.alpha = _require_alpha(alpha)

    def validate(self, data: object) -> None:
        require_ols_fit(data)

    def execute(self, data: object) -> StatisticalTestResult:
        fit = require_ols_fit(data)
        context = ols_diagnostic_context(fit)
        statistic, p_value = ljung_box_statistic(context.residuals, lags=self.lags)
        warnings: list[str] = []
        if p_value < self.alpha:
            warnings.append(
                f"Ljung--Box p-value {p_value:.4g} is below alpha={self.alpha}; "
                "autocorrelation may remain (screening only)."
            )
        evidence = {
            "statistic": statistic,
            "p_value": p_value,
            "lags": float(self.lags),
            "alpha": self.alpha,
        }
        return diagnostic_test_result(
            self.name,
            statistic=statistic,
            p_value=p_value,
            degrees_of_freedom=(float(self.lags),),
            sample_size=fit.n_observations,
            null_hypothesis=(
                f"Residual autocorrelations up to lag {self.lags} are jointly zero."
            ),
            alternative_hypothesis=(
                f"At least one residual autocorrelation up to lag {self.lags} "
                "is non-zero."
            ),
            assumptions=(
                "Residuals are ordered in meaningful time sequence.",
                "Asymptotic chi-square calibration of the portmanteau Q statistic.",
            ),
            evidence=evidence,
            limitations=(
                "Residuals are tested in the order supplied; "
                "the chi-square p-value is asymptotic.",
            ),
            warnings=warnings,
            interpretation=(
                "Portmanteau test aggregating residual autocorrelations up "
                "to the chosen lag."
            ),
        )