"""Ridge (L2) penalized linear regression."""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.regression.linear._penalized import fit_ridge
from stat_engine.regression.linear._penalized_diagnostics import penalized_diagnostics
from stat_engine.regression.linear._penalized_result import penalized_regression_result
from stat_engine.regression.linear._sample import require_multiple_regression_input


class RidgeRegression(Algorithm[object, AnalysisResult]):
    """Ridge regression with unpenalized intercept."""

    name = "ridge_regression"

    def __init__(
        self,
        *,
        alpha: float = 1.0,
        include_intercept: bool = True,
        coefficient_names: tuple[str, ...] | None = None,
    ) -> None:
        self.alpha = alpha
        self.include_intercept = include_intercept
        self.coefficient_names = coefficient_names

    def validate(self, data: object) -> None:
        require_multiple_regression_input(data)

    def execute(self, data: object) -> AnalysisResult:
        response, predictors, missing = require_multiple_regression_input(data)
        warnings: list[str] = []
        if missing:
            warnings.append(f"Omitted {missing} missing values.")
        names = list(self.coefficient_names) if self.coefficient_names else None
        fit = fit_ridge(
            response,
            predictors,
            alpha=self.alpha,
            include_intercept=self.include_intercept,
            coefficient_names=names,
        )
        diagnostics = penalized_diagnostics(fit)
        interpretation = (
            "Ridge shrinks slope coefficients toward zero with an L2 penalty. "
            "R-squared here is on the training sample and is not adjusted for "
            "penalization degrees of freedom."
        )
        return penalized_regression_result(
            self.name,
            fit=fit,
            diagnostics=diagnostics,
            assumptions=(
                "Linear mean with L2 shrinkage on predictors (not the intercept).",
                "Penalty strength alpha is on the sum of squared slopes.",
            ),
            warnings=warnings,
            interpretation=interpretation,
        )