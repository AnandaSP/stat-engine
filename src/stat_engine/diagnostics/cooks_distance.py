"""Cook's distance for a fitted OLS model."""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.diagnostics._influence import cooks_distance
from stat_engine.diagnostics._ols_context import ols_diagnostic_context, require_ols_fit
from stat_engine.diagnostics._result import diagnostic_result
from stat_engine.regression.linear._ols import OlsFit


class CooksDistance(Algorithm[OlsFit, AnalysisResult]):
    """Cook's distance per observation from an existing fit."""

    name = "cooks_distance"

    def validate(self, data: object) -> None:
        require_ols_fit(data)

    def execute(self, data: object) -> AnalysisResult:
        fit = require_ols_fit(data)
        context = ols_diagnostic_context(fit)
        values = cooks_distance(context)
        threshold = 4.0 / context.n_observations
        warnings: list[str] = []
        if float(values.max()) > threshold:
            warnings.append(
                "At least one Cook's distance exceeds 4/n; "
                "consider reviewing those rows."
            )
        evidence = {
            "cooks_distance": [float(value) for value in values],
            "max_cooks_distance": float(values.max()),
            "threshold_rule_of_thumb": threshold,
        }
        return diagnostic_result(
            self.name,
            evidence=evidence,
            limitations=(
                "Cook's distance is a screening measure for joint "
                "coefficient and fit influence.",
            ),
            warnings=warnings,
            interpretation=(
                "Cook's D combines residual size and leverage; large values "
                "suggest influential observations."
            ),
        )