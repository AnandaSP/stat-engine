"""Multiple linear regression."""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.correlation._level import require_confidence_level
from stat_engine.regression.linear._diagnostics import ols_diagnostics
from stat_engine.regression.linear._inference import ols_inference
from stat_engine.regression.linear._ols import fit_ols
from stat_engine.regression.linear._result import linear_regression_result
from stat_engine.regression.linear._sample import require_multiple_regression_input


class MultipleLinearRegression(Algorithm[object, AnalysisResult]):
    """OLS with multiple predictors and optional intercept."""

    name = "multiple_linear_regression"

    def __init__(
        self,
        *,
        include_intercept: bool = True,
        confidence_level: float = 0.95,
        coefficient_names: tuple[str, ...] | None = None,
    ) -> None:
        self.include_intercept = include_intercept
        self.confidence_level = require_confidence_level(confidence_level)
        self.coefficient_names = coefficient_names

    def validate(self, data: object) -> None:
        require_multiple_regression_input(data)

    def execute(self, data: object) -> AnalysisResult:
        response, predictors, missing = require_multiple_regression_input(data)
        warnings: list[str] = []
        if missing:
            warnings.append(f"Omitted {missing} missing values.")
        names = list(self.coefficient_names) if self.coefficient_names else None
        if names is not None:
            expected = len(predictors) + (1 if self.include_intercept else 0)
            if len(names) != expected:
                warnings.append(
                    "coefficient_names length mismatch; default names used instead."
                )
                names = None
        fit = fit_ols(
            response,
            predictors,
            include_intercept=self.include_intercept,
            coefficient_names=names,
        )
        inference = ols_inference(fit, confidence_level=self.confidence_level)
        diagnostics = ols_diagnostics(fit)
        interpretation = (
            "Multiple OLS fit: coefficients are partial slopes holding other "
            "included predictors fixed. R-squared measures explained variation "
            "in the sample only."
        )
        return linear_regression_result(
            self.name,
            fit=fit,
            inference=inference,
            diagnostics=diagnostics,
            assumptions=(
                "Linear conditional mean with homoscedastic, uncorrelated errors.",
                "Predictors are fixed; multicollinearity can inflate standard errors.",
                "Inference uses Gaussian errors with in-repo Student t quantiles.",
            ),
            warnings=warnings,
            interpretation=interpretation,
        )