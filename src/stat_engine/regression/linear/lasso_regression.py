"""Lasso (L1) penalized linear regression."""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.regression.linear._penalized import fit_lasso
from stat_engine.regression.linear._penalized_diagnostics import penalized_diagnostics
from stat_engine.regression.linear._penalized_result import penalized_regression_result
from stat_engine.regression.linear._sample import require_multiple_regression_input


class LassoRegression(Algorithm[object, AnalysisResult]):
    """Lasso via coordinate descent; intercept is unpenalized."""

    name = "lasso_regression"

    def __init__(
        self,
        *,
        alpha: float = 0.1,
        include_intercept: bool = True,
        coefficient_names: tuple[str, ...] | None = None,
        max_iter: int = 5000,
        tol: float = 1e-4,
    ) -> None:
        self.alpha = alpha
        self.include_intercept = include_intercept
        self.coefficient_names = coefficient_names
        self.max_iter = max_iter
        self.tol = tol

    def validate(self, data: object) -> None:
        require_multiple_regression_input(data)

    def execute(self, data: object) -> AnalysisResult:
        response, predictors, missing = require_multiple_regression_input(data)
        warnings: list[str] = []
        if missing:
            warnings.append(f"Omitted {missing} missing values.")
        names = list(self.coefficient_names) if self.coefficient_names else None
        fit = fit_lasso(
            response,
            predictors,
            alpha=self.alpha,
            include_intercept=self.include_intercept,
            coefficient_names=names,
            max_iter=self.max_iter,
            tol=self.tol,
        )
        if not fit.converged:
            warnings.append(
                "Coordinate descent did not converge within "
                f"{self.max_iter} iterations.",
            )
        diagnostics = penalized_diagnostics(fit)
        interpretation = (
            "Lasso performs variable selection through L1 shrinkage. "
            "Coefficients are sparse; interpret magnitudes only relative to alpha."
        )
        return penalized_regression_result(
            self.name,
            fit=fit,
            diagnostics=diagnostics,
            assumptions=(
                "Linear mean with L1 penalty on predictor slopes.",
                "Coordinate descent tolerates collinearity but paths may be unstable.",
            ),
            warnings=warnings,
            interpretation=interpretation,
        )