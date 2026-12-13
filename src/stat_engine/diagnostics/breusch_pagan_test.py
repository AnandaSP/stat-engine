"""Breusch--Pagan heteroskedasticity screen for OLS residuals."""

from __future__ import annotations

from stat_engine.core.algorithm import StatisticalAlgorithm
from stat_engine.core.errors import ValidationError
from stat_engine.core.results import StatisticalTestResult
from stat_engine.diagnostics._heteroskedasticity import breusch_pagan_statistic
from stat_engine.diagnostics._ols_context import ols_diagnostic_context, require_ols_fit
from stat_engine.diagnostics._result import diagnostic_test_result
from stat_engine.regression.linear._ols import OlsFit


def _require_alpha(alpha: object) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise ValidationError("alpha must be a real number", field="alpha")
    value = float(alpha)
    if not 0.0 < value < 1.0:
        raise ValidationError("alpha must be between 0 and 1", field="alpha")
    return value


class BreuschPaganTest(StatisticalAlgorithm[OlsFit]):
    """Koenker robust LM test on squared residuals (auxiliary regression only)."""

    name = "breusch_pagan_test"

    def __init__(self, *, alpha: float = 0.05) -> None:
        self.alpha = _require_alpha(alpha)

    def validate(self, data: object) -> None:
        require_ols_fit(data)

    def execute(self, data: object) -> StatisticalTestResult:
        fit = require_ols_fit(data)
        context = ols_diagnostic_context(fit)
        statistic, p_value, degrees = breusch_pagan_statistic(context)
        warnings: list[str] = []
        if p_value < self.alpha:
            warnings.append(
                f"LM p-value {p_value:.4g} is below alpha={self.alpha}; "
                "variance may depend on regressors (screening only)."
            )
        evidence = {
            "statistic": statistic,
            "p_value": p_value,
            "degrees_of_freedom": float(degrees),
            "alpha": self.alpha,
            "test_variant": "koenker_robust_lm",
        }
        return diagnostic_test_result(
            self.name,
            statistic=statistic,
            p_value=p_value,
            degrees_of_freedom=(float(degrees),),
            sample_size=fit.n_observations,
            null_hypothesis="Error variance is homoskedastic across regressors.",
            alternative_hypothesis="Error variance depends on the regressors.",
            assumptions=(
                "Linear conditional mean specification is adequate.",
                "Asymptotic chi-square calibration of the Koenker LM statistic.",
            ),
            evidence=evidence,
            limitations=(
                "The Breusch--Pagan LM screen uses an auxiliary regression "
                "on squared residuals; small samples can exaggerate significance.",
            ),
            warnings=warnings,
            interpretation=(
                "Tests whether squared residuals covary with the original "
                "regressors (heteroskedasticity screen)."
            ),
        )