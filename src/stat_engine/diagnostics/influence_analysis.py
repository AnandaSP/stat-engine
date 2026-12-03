"""Combined influence diagnostics for a fitted OLS model."""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.diagnostics._influence import summarize_influence
from stat_engine.diagnostics._ols_context import ols_diagnostic_context, require_ols_fit
from stat_engine.diagnostics._result import diagnostic_result
from stat_engine.regression.linear._ols import OlsFit


class InfluenceAnalysis(Algorithm[OlsFit, AnalysisResult]):
    """Leverage, Cook's D, and DFBETAS in one pass (single context build)."""

    name = "influence_analysis"

    def validate(self, data: object) -> None:
        require_ols_fit(data)

    def execute(self, data: object) -> AnalysisResult:
        fit = require_ols_fit(data)
        context = ols_diagnostic_context(fit)
        evidence = summarize_influence(context)
        warnings: list[str] = []
        flags = evidence["screening_flags"]
        if isinstance(flags, tuple) and flags:
            label = ", ".join(str(item) for item in flags)
            warnings.append(f"Screening flags raised: {label}.")
        return diagnostic_result(
            self.name,
            evidence=evidence,
            limitations=(
                "Rule-of-thumb thresholds are informal screens, not formal tests.",
            ),
            warnings=warnings,
            interpretation=(
                "Joint influence summary from the fixed OLS fit without "
                "leave-one-out refitting."
            ),
        )