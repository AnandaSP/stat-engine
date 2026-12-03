"""DFBETAS for a fitted OLS model."""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.diagnostics._influence import dfbetas
from stat_engine.diagnostics._ols_context import ols_diagnostic_context, require_ols_fit
from stat_engine.diagnostics._result import diagnostic_result
from stat_engine.regression.linear._ols import OlsFit


class Dfbetas(Algorithm[OlsFit, AnalysisResult]):
    """Standardized coefficient changes (one-step approximation)."""

    name = "dfbetas"

    def validate(self, data: object) -> None:
        require_ols_fit(data)

    def execute(self, data: object) -> AnalysisResult:
        fit = require_ols_fit(data)
        context = ols_diagnostic_context(fit)
        values = dfbetas(context)
        threshold = 1.0
        warnings: list[str] = []
        if float(abs(values).max()) > threshold:
            warnings.append(
                "At least one |DFBETAS| exceeds 1; "
                "a coefficient may be sensitive to a single row."
            )
        evidence = {
            "coefficient_names": list(fit.coefficient_names),
            "dfbetas": [[float(entry) for entry in row] for row in values],
            "max_absolute_dfbetas": float(abs(values).max()),
            "threshold_rule_of_thumb": threshold,
        }
        return diagnostic_result(
            self.name,
            evidence=evidence,
            limitations=(
                "DFBETAS use a one-step approximation without refitting "
                "leave-one-out models.",
            ),
            warnings=warnings,
            interpretation=(
                "Scaled change in each coefficient when an observation is "
                "removed (approximate)."
            ),
        )