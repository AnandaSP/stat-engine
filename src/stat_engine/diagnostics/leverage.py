"""Leverage (hat) values for a fitted OLS model."""

from __future__ import annotations

from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult
from stat_engine.diagnostics._influence import leverage_values
from stat_engine.diagnostics._ols_context import ols_diagnostic_context, require_ols_fit
from stat_engine.diagnostics._result import diagnostic_result
from stat_engine.regression.linear._ols import OlsFit


class Leverage(Algorithm[OlsFit, AnalysisResult]):
    """Hat-matrix diagonal from an existing fit."""

    name = "leverage"

    def validate(self, data: object) -> None:
        require_ols_fit(data)

    def execute(self, data: object) -> AnalysisResult:
        fit = require_ols_fit(data)
        context = ols_diagnostic_context(fit)
        hat = leverage_values(context)
        threshold = 2.0 * context.n_parameters / context.n_observations
        warnings: list[str] = []
        if float(hat.max()) > threshold:
            warnings.append(
                "At least one observation exceeds the 2p/n leverage "
                "rule-of-thumb; inspect influential points."
            )
        evidence = {
            "leverage_values": [float(value) for value in hat],
            "max_leverage": float(hat.max()),
            "mean_leverage": float(hat.mean()),
            "threshold_rule_of_thumb": threshold,
            "n_observations": context.n_observations,
            "n_parameters": context.n_parameters,
        }
        return diagnostic_result(
            self.name,
            evidence=evidence,
            limitations=(
                "Leverage is a property of the fixed design matrix, not "
                "a significance test.",
            ),
            warnings=warnings,
            interpretation="Diagonal entries of the OLS hat matrix H = X(X'X)⁻¹X'.",
        )