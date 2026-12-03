"""1:1 propensity score matching for the ATT."""

from __future__ import annotations

from stat_engine.causal._causal import observed_mean_difference
from stat_engine.causal.propensity._propensity import (
    CausalEstimandTarget,
    PropensityCausalData,
    collect_overlap_warnings,
    default_caliper,
    fit_propensity_model,
    matching_att,
    parse_propensity_causal_data,
    propensity_estimator_result,
)
from stat_engine.core.algorithm import Algorithm
from stat_engine.core.results import AnalysisResult


class PropensityMatching(Algorithm[PropensityCausalData, AnalysisResult]):
    """Greedy nearest-neighbor matching on the propensity score (ATT)."""

    name = "propensity_matching"

    def __init__(
        self,
        *,
        include_intercept: bool = True,
        max_iter: int = 50,
        clip_lower: float = 1e-3,
        clip_upper: float = 1.0 - 1e-3,
        caliper: float | None = None,
        use_default_caliper: bool = True,
    ) -> None:
        self.include_intercept = include_intercept
        self.max_iter = max_iter
        self.clip_bounds = (clip_lower, clip_upper)
        self.caliper = caliper
        self.use_default_caliper = use_default_caliper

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
        caliper = self.caliper
        if caliper is None and self.use_default_caliper:
            caliper = default_caliper(model.propensity_scores)
        estimate, match_diag = matching_att(
            sample.treatment,
            sample.outcome,
            model.propensity_scores,
            caliper=caliper,
        )
        association = observed_mean_difference(sample.treatment, sample.outcome)
        warnings = collect_overlap_warnings(model.overlap)
        if estimate is None:
            warnings.append("No matches found within the caliper; ATT not estimated.")
        else:
            raw_fraction = match_diag.get("match_fraction", 0.0)
            if isinstance(raw_fraction, (int, float)):
                fraction = float(raw_fraction)
            else:
                fraction = 0.0
            if fraction < 0.5:
                warnings.append("Fewer than half of treated units were matched.")
        if caliper is not None:
            match_diag = {**match_diag, "caliper": caliper}
        return propensity_estimator_result(
            self.name,
            target=CausalEstimandTarget.ATT,
            point_estimate=estimate,
            propensity=model,
            observed_association=association,
            estimator_description=(
                "1:1 nearest-neighbor matching on estimated propensity scores."
            ),
            diagnostics=match_diag,
            warnings=warnings,
        )