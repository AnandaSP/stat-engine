"""Propensity score estimation and overlap diagnostics."""

from __future__ import annotations

from stat_engine.causal.propensity._propensity import (
    PropensityCausalData,
    collect_overlap_warnings,
    fit_propensity_model,
    parse_propensity_causal_data,
    propensity_score_only_result,
)
from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult


class PropensityScore(Algorithm[PropensityCausalData, AnalysisResult]):
    """Estimate ``e(X)=P(T=1|X)`` and summarize overlap.

    Specifies treatment, covariates, and (for overlap) outcome counts. No causal
    effect estimate is returned from this algorithm alone.
    """

    name = "propensity_score"

    def __init__(
        self,
        *,
        include_intercept: bool = True,
        max_iter: int = 50,
        clip_lower: float = 1e-3,
        clip_upper: float = 1.0 - 1e-3,
    ) -> None:
        self.include_intercept = include_intercept
        self.max_iter = max_iter
        self.clip_bounds = (clip_lower, clip_upper)

    def validate(self, data: PropensityCausalData) -> None:
        parse_propensity_causal_data(data)

    def execute(self, data: PropensityCausalData) -> AnalysisResult:
        sample = parse_propensity_causal_data(data)
        model = fit_propensity_model(
            sample,
            include_intercept=self.include_intercept,
            max_iter=self.max_iter,
            clip_bounds=self.clip_bounds,
        )
        warnings = collect_overlap_warnings(model.overlap)
        if not model.propensity_fit.converged:
            warnings.append("Propensity logistic model did not converge.")
        return propensity_score_only_result(self.name, model, warnings=warnings)