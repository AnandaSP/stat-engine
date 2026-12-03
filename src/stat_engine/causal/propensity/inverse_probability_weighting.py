"""Inverse probability weighting for ATE and ATT."""

from __future__ import annotations

import math

from stat_engine.causal._causal import observed_mean_difference
from stat_engine.causal.propensity._propensity import (
    CausalEstimandTarget,
    PropensityCausalData,
    collect_overlap_warnings,
    fit_propensity_model,
    ipw_ate_estimate,
    ipw_att_estimate,
    parse_propensity_causal_data,
    propensity_estimator_result,
)
from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult


class InverseProbabilityWeighting(
    Algorithm[PropensityCausalData, AnalysisResult],
):
    """Horvitz-Thompson-style IPW for ``ATE`` or ATT-style ratio weights."""

    name = "inverse_probability_weighting"

    def __init__(
        self,
        *,
        target: CausalEstimandTarget = CausalEstimandTarget.ATE,
        include_intercept: bool = True,
        max_iter: int = 50,
        clip_lower: float = 1e-3,
        clip_upper: float = 1.0 - 1e-3,
    ) -> None:
        self.target = target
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
        association = observed_mean_difference(sample.treatment, sample.outcome)
        estimate: float | None
        if self.target is CausalEstimandTarget.ATE:
            estimate = ipw_ate_estimate(
                sample.treatment,
                sample.outcome,
                model.propensity_scores,
            )
            description = "IPW Horvitz-Thompson estimator for the ATE."
        else:
            estimate = ipw_att_estimate(
                sample.treatment,
                sample.outcome,
                model.propensity_scores,
            )
            description = "IPW ratio-weighted estimator for the ATT."
        warnings = collect_overlap_warnings(model.overlap)
        if math.isnan(estimate):
            estimate = None
            warnings.append("IPW estimate undefined; check overlap and group sizes.")
        return propensity_estimator_result(
            self.name,
            target=self.target,
            point_estimate=estimate,
            propensity=model,
            observed_association=association,
            estimator_description=description,
            diagnostics={"weighting_scheme": self.target.value},
            warnings=warnings,
        )