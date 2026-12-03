"""Simple linear regression (one predictor)."""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.correlation._level import require_confidence_level
from stat_engine.regression.linear._diagnostics import ols_diagnostics
from stat_engine.regression.linear._inference import ols_inference
from stat_engine.regression.linear._ols import fit_ols
from stat_engine.regression.linear._result import linear_regression_result
from stat_engine.regression.linear._sample import require_simple_regression_input


class SimpleLinearRegression(Algorithm[object, AnalysisResult]):
    """OLS with ``y = beta0 + beta1 * x`` (intercept included by default)."""

    name = "simple_linear_regression"

    def __init__(
        self,
        *,
        include_intercept: bool = True,
        confidence_level: float = 0.95,
    ) -> None:
        self.include_intercept = include_intercept
        self.confidence_level = require_confidence_level(confidence_level)

    def validate(self, data: object) -> None:
        require_simple_regression_input(data)

    def execute(self, data: object) -> AnalysisResult:
        response, predictor, missing = require_simple_regression_input(data)
        warnings: list[str] = []
        if missing:
            warnings.append(f"Omitted {missing} missing values.")
        if not self.include_intercept:
            warnings.append(
                "Regression without an intercept forces the line through the origin."
            )
        fit = fit_ols(
            response,
            [predictor],
            include_intercept=self.include_intercept,
            coefficient_names=(
                ["intercept", "predictor"]
                if self.include_intercept
                else ["predictor"]
            ),
        )
        inference = ols_inference(fit, confidence_level=self.confidence_level)
        diagnostics = ols_diagnostics(fit)
        interpretation = (
            "Ordinary least squares fit with separate fitting, inference, and "
            "diagnostic blocks. Coefficients describe a linear trend between "
            "one predictor and the response."
        )
        return linear_regression_result(
            self.name,
            fit=fit,
            inference=inference,
            diagnostics=diagnostics,
            assumptions=(
                "Linear conditional mean with homoscedastic, uncorrelated errors.",
                "Predictors are treated as fixed during inference.",
                "Inference uses Student t reference with OLS standard errors.",
            ),
            warnings=warnings,
            interpretation=interpretation,
        )