"""White heteroskedasticity screen for OLS residuals."""

from __future__ import annotations

from stat_engine.core.algorithm import StatisticalAlgorithm
from stat_engine.core.results import StatisticalTestResult
from stat_engine.diagnostics._heteroskedasticity import white_statistic
from stat_engine.diagnostics._ols_context import ols_diagnostic_context, require_ols_fit
from stat_engine.diagnostics._result import diagnostic_test_result
from stat_engine.diagnostics.breusch_pagan_test import _require_alpha
from stat_engine.regression.linear._ols import OlsFit


class WhiteTest(StatisticalAlgorithm[OlsFit]):
    """White LM test with upper-triangle regressors on squared residuals."""

    name = "white_test"

    def __init__(self, *, alpha: float = 0.05, interaction_terms: bool = True) -> None:
        self.alpha = _require_alpha(alpha)
        self.interaction_terms = interaction_terms

    def validate(self, data: object) -> None:
        require_ols_fit(data)

    def execute(self, data: object) -> StatisticalTestResult:
        fit = require_ols_fit(data)
        context = ols_diagnostic_context(fit)
        statistic, p_value, degrees = white_statistic(
            context,
            interaction_terms=self.interaction_terms,
        )
        warnings: list[str] = []
        if p_value < self.alpha:
            warnings.append(
                f"LM p-value {p_value:.4g} is below alpha={self.alpha}; "
                "variance structure may be misspecified (screening only)."
            )
        evidence = {
            "statistic": statistic,
            "p_value": p_value,
            "degrees_of_freedom": float(degrees),
            "alpha": self.alpha,
            "interaction_terms": self.interaction_terms,
        }
        return diagnostic_test_result(
            self.name,
            statistic=statistic,
            p_value=p_value,
            degrees_of_freedom=(float(degrees),),
            sample_size=fit.n_observations,
            null_hypothesis="Error variance is homoskedastic.",
            alternative_hypothesis=(
                "Error variance depends on regressors or their squares/cross-products."
            ),
            assumptions=(
                "Linear conditional mean specification is adequate.",
                "Asymptotic chi-square calibration of the White LM statistic.",
            ),
            evidence=evidence,
            limitations=(
                "White's test is sensitive to auxiliary regressor "
                "specification and sample size.",
            ),
            warnings=warnings,
            interpretation=(
                "LM test using products of design columns as variance regressors."
            ),
        )