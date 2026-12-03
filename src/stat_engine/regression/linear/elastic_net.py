"""Elastic net (L1 + L2) penalized linear regression."""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.regression.linear._penalized import fit_elastic_net_coordinate_descent
from stat_engine.regression.linear._penalized_diagnostics import penalized_diagnostics
from stat_engine.regression.linear._penalized_result import penalized_regression_result
from stat_engine.regression.linear._sample import require_multiple_regression_input


class ElasticNet(Algorithm[object, AnalysisResult]):
    """Elastic net blending L1 and L2 penalties."""

    name = "elastic_net"

    def __init__(
        self,
        *,
        alpha: float = 0.1,
        l1_ratio: float = 0.5,
        include_intercept: bool = True,
        coefficient_names: tuple[str, ...] | None = None,
        max_iter: int = 5000,
        tol: float = 1e-4,
    ) -> None:
        self.alpha = alpha
        self.l1_ratio = l1_ratio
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
        fit = fit_elastic_net_coordinate_descent(
            response,
            predictors,
            alpha=self.alpha,
            l1_ratio=self.l1_ratio,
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
            f"Elastic net uses l1_ratio={self.l1_ratio}: 1 is pure lasso, "
            "0 is ridge on slopes. The intercept is never penalized."
        )
        return penalized_regression_result(
            self.name,
            fit=fit,
            diagnostics=diagnostics,
            assumptions=(
                "Linear mean with composite L1/L2 shrinkage on slopes.",
                "alpha scales both penalty components.",
            ),
            warnings=warnings,
            interpretation=interpretation,
        )