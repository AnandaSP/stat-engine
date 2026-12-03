"""Instrument relevance, strength, and stated exclusion assumptions."""

from __future__ import annotations

from stat_engine.causal.instrumental_variables._iv import (
    InstrumentalVariableData,
    TwoStageLeastSquaresFit,
    fit_two_stage_least_squares,
    iv_diagnostics_result,
    parse_iv_data,
)
from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult


class IvDiagnostics(Algorithm[InstrumentalVariableData, AnalysisResult]):
    """Summarize IV identification assumptions and first-stage strength.

    Relevance is assessed via the first-stage F statistic and R-squared.
    The exclusion restriction is documented and explicitly not validated.
    Optional 2SLS output compares IV with naive OLS.
    """

    name = "iv_diagnostics"

    def __init__(self, *, run_two_stage: bool = True) -> None:
        self.run_two_stage = run_two_stage

    def validate(self, data: InstrumentalVariableData) -> None:
        parse_iv_data(data)

    def execute(self, data: InstrumentalVariableData) -> AnalysisResult:
        sample = parse_iv_data(data)
        fit: TwoStageLeastSquaresFit | None = None
        if self.run_two_stage:
            fit = fit_two_stage_least_squares(sample)
        return iv_diagnostics_result(self.name, data=sample, fit=fit)